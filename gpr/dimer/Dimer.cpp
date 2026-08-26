// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * Dimer.cpp
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Dimer.h"

#include "gpr/ml/UncertaintyAwareSaddle.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../managers/io/ErrorManager.h"
#include "../../managers/io/LogManager.h"
#include "../optimization/LBFGS.h"

namespace dimer {
using gpr::Index_t;

double project_out_rot_trans_with_feedback(const gpr::Coord& R,
                                           Eigen::VectorXd& step)
{
    const gpr::Index_t num_atoms = R.cols() / 3;
    const gpr::Index_t dof = num_atoms * 3;

    if (num_atoms == 0) {
        throw;
    }

    // 1. Calculate the Center of Mass (COM)
    gpr::vector3_reg com(0.0, 0.0, 0.0);
    for (Index_t i = 0; i < num_atoms; ++i) {
        com += gpr::coord::at(R, 0, i);
    }
    com /= static_cast<double>(num_atoms);

    // 2. Construct the 6 basis vectors for translation and rotation
    std::vector<Eigen::VectorXd> basis;
    basis.reserve(6);

    // Translational basis vectors
    for (int i = 0; i < 3; ++i) {
        Eigen::VectorXd t = Eigen::VectorXd::Zero(dof);
        for (Index_t j = 0; j < num_atoms; ++j) {
            t(3 * j + i) = 1.0;
        }
        basis.push_back(t);
    }

    // Rotational basis vectors (using coordinates relative to COM)
    Eigen::VectorXd r_x = Eigen::VectorXd::Zero(dof);
    Eigen::VectorXd r_y = Eigen::VectorXd::Zero(dof);
    Eigen::VectorXd r_z = Eigen::VectorXd::Zero(dof);

    for (Index_t i = 0; i < num_atoms; ++i) {
        gpr::vector3_reg pos = gpr::coord::at(R, 0, i) - com;
        // Rotation around x-axis: dR = a * (i x R) = a * (0, -z, y)
        r_x(3 * i + 1) = -pos(2);
        r_x(3 * i + 2) = pos(1);
        // Rotation around y-axis: dR = a * (j x R) = a * (z, 0, -x)
        r_y(3 * i + 0) = pos(2);
        r_y(3 * i + 2) = -pos(0);
        // Rotation around z-axis: dR = a * (k x R) = a * (-y, x, 0)
        r_z(3 * i + 0) = -pos(1);
        r_z(3 * i + 1) = pos(0);
    }
    basis.push_back(r_x);
    basis.push_back(r_y);
    basis.push_back(r_z);

    // 3. Orthonormalize the basis using Gram-Schmidt
    std::vector<Eigen::VectorXd> ortho_basis;
    ortho_basis.reserve(6);

    for (auto& v: basis) {
        Eigen::VectorXd u = v;
        for (const auto& ou: ortho_basis) {
            u -= v.dot(ou) * ou;
        }

        // This check correctly handles linear molecules, where one rotational
        // basis vector will be linearly dependent on the others.
        if (u.norm() > 1e-9) {
            u.normalize();
            ortho_basis.push_back(u);
        }
    }

    // Calculate the projection and its magnitude before modifying the step
    Eigen::VectorXd removed_component = Eigen::VectorXd::Zero(dof);
    for (const auto& u: ortho_basis) {
        removed_component += step.dot(u) * u;
    }

    // Now, modify the step
    step -= removed_component;

    // Return the norm of what was removed
    return removed_component.norm();
}

void Dimer::translate(const gpr::Coord& R, const gpr::Coord& orient,
                      const gpr::Coord& F, const double curv,
                      const gpr::TransitionParameters& param_trans,
                      gpr::LBFGSInfo& transinfo, gpr::Coord& R_new)
{
    R_new.resize(0, 0);
    R_new = R;

    if (curv < 0.) {
        translateDimerForNegCurv(orient, F, param_trans, transinfo, R_new);
    } else {
        translateDimerForPosCurv(orient, F, param_trans, transinfo, R_new);
    }
}

void Dimer::translateDimerForNegCurv(
    const gpr::Coord& orient, const gpr::Coord& F,
    const gpr::TransitionParameters& param_trans, gpr::LBFGSInfo& transinfo,
    gpr::Coord& R)
{
    gpr::Index_t m = transinfo.deltaOrient.cols();
    gpr::Coord F_trans;
    gpr::optim::LBFGS lbfgs;
    Eigen::VectorXd r_raw;
    translateForce(F, orient, F_trans);

    bool have_step = false;
#ifdef USE_RGMIN
    if (use_rgmin_translation_ && rgmin_trans_ != nullptr) {
        // Persistent session on AtomicDimer, one gradient per outer.
        // empty_scale 0.01 is the in-tree two-loop H0. A full -g first
        // step (dest empty memory) overshoots max_step_length every
        // outer and the search cycles for hundreds of phases.
        const Eigen::Index n = F_trans.size();
        Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(R.data(), n);
        const Eigen::VectorXd x_before = x;
        const Eigen::VectorXd g =
            -Eigen::Map<const Eigen::VectorXd>(F_trans.data(), n);
        if (rgmin_trans_->step(x, g, param_trans.max_step_length, 0.01)) {
            r_raw = x_before - x;
            have_step = true;
        }
    }
#endif
    if (!have_step) {
        if (m > 0) {
            gpr::field::appendRows(transinfo.deltaF,
                                   gpr::FieldMatrixd(F_trans -
                                                     transinfo.F_old));
        }
        lbfgs.execute(F_trans, transinfo, r_raw);
    }
    Eigen::VectorXd r_final;

    if (this->is_subsystem) {
        r_final = r_raw;
    } else {
        // Always project rigid rotation/translation out of the GPR step:
        // a raw-step fallback feeds torqued s/y pairs into the L-BFGS
        // memory, and nothing catches steps under max_step_length
        // (updateLBFGSInfoStructTrans only rescales overlong steps).
        r_final = r_raw;
        (void)project_out_rot_trans_with_feedback(R, r_final);
    }

    // The session keeps its own curvature pairs. Feeding its step to
    // the in-tree memory as well drives the overlong-step branch, which
    // rescales the step a second time and clears the history it just
    // recorded.
    if (!have_step) {
        updateLBFGSInfoStructTrans(param_trans, F_trans, r_final, transinfo);
    }
    Eigen::Map<Eigen::VectorXd>(R.data(), R.size()) -= r_final;
}

void Dimer::translateDimerForPosCurv(
    const gpr::Coord& orient, const gpr::Coord& F,
    const gpr::TransitionParameters& param_trans, gpr::LBFGSInfo& transinfo,
    gpr::Coord& R)
{
    gpr::Coord F_trans;
    gpr::Coord orient_search;

    F_trans.resize(1, R.cols());
    F_trans.setZero();

    F_trans = orient * gpr::field::flatDot(F, orient);
    F_trans *= -1.;
    const double f_norm = F_trans.norm();
    transinfo.F_old.setZero();
    transinfo.deltaOrient.resize(0, 0);
    transinfo.deltaF.resize(0, 0);
    if (!(f_norm > 0.0) || !std::isfinite(f_norm)) return;
    orient_search = F_trans / f_norm;
    R = R + orient_search * param_trans.step_length;
}

void Dimer::rotate(const gpr::Coord& R, const gpr::Coord& orient,
                   const gpr::Coord& G01, const uint8_t potential,
                   const double T_anglerot, const bool estim_Curv,
                   [[maybe_unused]] const gpr::Observation& all_obs,
                   gpr::GaussianProcessRegression* gpr_model,
                   gpr::LBFGSInfo& rotinfo, gpr::Coord& orient_new,
                   double& Curv, gpr::Observation& image1)
{
    auto image1_evaluator = [&](gpr::Observation& candidate) {
        calculatePotential(potential, gpr_model, candidate);
        return candidate.G.rows() == 1 && candidate.G.cols() == G01.cols() &&
               candidate.G.allFinite() && candidate.E.rows() >= 1 &&
               candidate.E.cols() >= 1 && candidate.E.allFinite();
    };
    (void)rotateWithImage1Evaluator(R, orient, G01, T_anglerot, estim_Curv,
                                    image1_evaluator, rotinfo, orient_new, Curv,
                                    image1);
}

#ifdef USE_RGMIN
namespace {

const double* destTensorData(const DLManagedTensorVersioned* t)
{
    if (t == nullptr || t->dl_tensor.data == nullptr) return nullptr;
    return reinterpret_cast<const double*>(
        static_cast<const uint8_t*>(t->dl_tensor.data) +
        static_cast<std::size_t>(t->dl_tensor.byte_offset));
}

double* destTensorDataMut(DLManagedTensorVersioned* t)
{
    if (t == nullptr || t->dl_tensor.data == nullptr) return nullptr;
    return reinterpret_cast<double*>(
        static_cast<uint8_t*>(t->dl_tensor.data) +
        static_cast<std::size_t>(t->dl_tensor.byte_offset));
}

struct DestDimerHvp {
    const gpr::Coord* R = nullptr;
    const gpr::Coord* G01 = nullptr;
    const gpr::Coord* orient = nullptr;
    Eigen::VectorXd g0;
    const Dimer::Image1Evaluator* eval = nullptr;
    double dr = 0.0;
    Eigen::VectorXd basis_v[2];
    Eigen::VectorXd basis_hv[2];
    int nbasis = 0;

    void remember(const Eigen::VectorXd& v, const Eigen::VectorXd& hv)
    {
        if (nbasis >= 2) return;
        basis_v[nbasis] = v;
        basis_hv[nbasis] = hv;
        ++nbasis;
    }

    bool reconstruct(const Eigen::VectorXd& nvec, Eigen::VectorXd& hn) const
    {
        if (nbasis <= 0) return false;
        Eigen::VectorXd rem = nvec;
        hn = Eigen::VectorXd::Zero(nvec.size());
        for (int i = 0; i < nbasis; ++i) {
            const double a = rem.dot(basis_v[i]);
            rem.noalias() -= a * basis_v[i];
            hn.noalias() += a * basis_hv[i];
        }
        return rem.norm() <= 1e-10 * std::max(1.0, nvec.norm());
    }
};

rgmin_status_t destDimerHvp(void* user, const DLManagedTensorVersioned* /*x*/,
                            const DLManagedTensorVersioned* v,
                            DLManagedTensorVersioned* hv_out)
{
    auto* ctx = static_cast<DestDimerHvp*>(user);
    if (ctx == nullptr || ctx->R == nullptr || ctx->eval == nullptr ||
        !(ctx->dr > 0.0)) {
        return RGMIN_INVALID_PARAMETER;
    }
    const Eigen::Index n = ctx->R->cols();
    const double* vp = destTensorData(v);
    double* hvp = destTensorDataMut(hv_out);
    if (vp == nullptr || hvp == nullptr || n <= 0) return RGMIN_INVALID_PARAMETER;
    Eigen::Map<const Eigen::VectorXd> dir(vp, n);
    if (!dir.allFinite()) return RGMIN_INVALID_PARAMETER;
    const double nrm = dir.norm();
    if (!(nrm > 0.0) || !std::isfinite(nrm)) return RGMIN_INVALID_PARAMETER;
    const Eigen::VectorXd u = dir / nrm;
    // H n is (G_image - G_mid)/Δ when v is the current dimer axis.
    if (ctx->G01 != nullptr && ctx->orient != nullptr &&
        ctx->G01->rows() >= 2 && ctx->orient->cols() == n) {
        const double align = std::abs(u.dot(ctx->orient->row(0).transpose()));
        if (align > 1.0 - 1e-12) {
            Eigen::Map<Eigen::VectorXd> hv(hvp, n);
            hv = (ctx->G01->row(1) - ctx->G01->row(0)).transpose() / ctx->dr;
            ctx->remember(u, hv);
            return RGMIN_SUCCESS;
        }
    }
    gpr::Observation cand;
    cand.R = *ctx->R;
    cand.R.row(0) += ctx->dr * u.transpose();
    if (!(*ctx->eval)(cand) || cand.G.rows() < 1 || cand.G.cols() != n ||
        !cand.G.allFinite()) {
        return RGMIN_INTERNAL_ERROR;
    }
    const Eigen::VectorXd g1 = cand.G.row(0).transpose();
    Eigen::Map<Eigen::VectorXd> hv(hvp, n);
    hv = (g1 - ctx->g0) / ctx->dr;
    ctx->remember(u, hv);
    return RGMIN_SUCCESS;
}

}  // namespace

Dimer::RotationStepResult Dimer::rotateWithDestDimer(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const bool estim_Curv, const Image1Evaluator& image1_evaluator,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1)
{
    if (R.rows() != 1 || orient.rows() != 1 || G01.rows() < 1 ||
        G01.cols() != R.cols() || orient.cols() != R.cols() ||
        !(dimer_sep > 0.0)) {
        return RotationStepResult::EvaluationFailed;
    }
    const Eigen::Index n = R.cols();
    std::vector<double> xbuf(static_cast<std::size_t>(n));
    std::vector<double> seed(static_cast<std::size_t>(n));
    std::vector<double> mode(static_cast<std::size_t>(n));
    Eigen::Map<Eigen::VectorXd>(xbuf.data(), n) = R.row(0).transpose();
    Eigen::Map<Eigen::VectorXd>(seed.data(), n) = orient.row(0).transpose();
    DestDimerHvp ctx;
    ctx.R = &R;
    ctx.G01 = &G01;
    ctx.orient = &orient;
    ctx.g0 = G01.row(0).transpose();
    ctx.eval = &image1_evaluator;
    ctx.dr = dimer_sep;
    if (!ctx.g0.allFinite()) return RotationStepResult::EvaluationFailed;

    DLManagedTensorVersioned* xt =
        rgmin_tensor_borrow_cpu_f64(xbuf.data(), xbuf.size());
    DLManagedTensorVersioned* st =
        rgmin_tensor_borrow_cpu_f64(seed.data(), seed.size());
    DLManagedTensorVersioned* mt =
        rgmin_tensor_borrow_cpu_f64(mode.data(), mode.size());
    if (xt == nullptr || st == nullptr || mt == nullptr) {
        if (xt != nullptr) rgmin_tensor_free(xt);
        if (st != nullptr) rgmin_tensor_free(st);
        if (mt != nullptr) rgmin_tensor_free(mt);
        return RotationStepResult::EvaluationFailed;
    }
    rgmin_eigen_params_t params{};
    params.kind = RGMIN_EIGEN_DIMER;
    params.nev = 1;
    params.krylov = 8;
    // One rotate() is one Heyden/RR plane (two Hessian actions), the
    // same grain as one in-tree Fourier step. The AtomicDimer inner
    // loop already iterates. max_iter=20 solved to 1e-8 inside a
    // single call and spent the cap on every cell.
    params.max_iter = 1;
    params.tol = 1e-8;
    rgmin_lowest_mode_t out{};
    const rgmin_status_t rc = rgmin_lowest_eigenpair(
        destDimerHvp, &ctx, xt, st, mt, &params, &out);
    rgmin_tensor_free(xt);
    rgmin_tensor_free(st);
    rgmin_tensor_free(mt);
    if (rc != RGMIN_SUCCESS || !std::isfinite(out.value)) {
        return RotationStepResult::EvaluationFailed;
    }
    Eigen::Map<Eigen::VectorXd> nvec(mode.data(), n);
    if (!nvec.allFinite()) return RotationStepResult::EvaluationFailed;
    const double nrm = nvec.norm();
    if (!(nrm > 0.0)) return RotationStepResult::EvaluationFailed;
    nvec /= nrm;
    orient_new.resize(1, n);
    orient_new.row(0) = nvec.transpose();
    Curv = estim_Curv ? out.value : 0.0;
    image1.R = R;
    image1.R.row(0) += dimer_sep * orient_new.row(0);
    Eigen::VectorXd hn;
    if (ctx.reconstruct(nvec, hn)) {
        image1.G.resize(1, n);
        image1.G.row(0) = (ctx.g0 + dimer_sep * hn).transpose();
        image1.E.resize(1, 1);
        image1.E(0, 0) = dimer_sep * ctx.g0.dot(nvec) +
                         0.5 * dimer_sep * dimer_sep * nvec.dot(hn);
        return RotationStepResult::Updated;
    }
    if (!image1_evaluator(image1)) {
        image1.R.resize(0, 0);
        image1.E.resize(0, 0);
        image1.G.resize(0, 0);
    }
    return RotationStepResult::Updated;
}
#endif

Dimer::RotationStepResult Dimer::rotateWithImage1Evaluator(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const double T_anglerot, const bool estim_Curv,
    const Image1Evaluator& image1_evaluator, gpr::LBFGSInfo& rotinfo,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1)
{
#ifdef USE_RGMIN
    if (use_rgmin_rotation_) {
        const RotationStepResult dest = rotateWithDestDimer(
            R, orient, G01, estim_Curv, image1_evaluator, orient_new, Curv,
            image1);
        if (dest != RotationStepResult::EvaluationFailed) {
            gpr::Coord F_rot;
            rotateForce(G01, orient, F_rot);
            updateLBFGSInfoStructRot(image1, orient, orient_new, F_rot,
                                     rotinfo);
            return dest;
        }
    }
#endif
    gpr::Index_t m = rotinfo.deltaOrient.rows();
    gpr::Coord F_rot;
    gpr::optim::LBFGS lbfgs;
    Eigen::VectorXd r;

    rotateForce(G01, orient, F_rot);

    if (m > 0) {
        gpr::field::appendRows(rotinfo.deltaF,
                               gpr::FieldMatrixd(F_rot - rotinfo.F_old));
    }

    // L-BFGS supplies the rotation-plane direction for the modified Newton
    // angle step.
    lbfgs.execute(F_rot, rotinfo, r);

    const RotationStepResult result = optimizeRotationAngle(
        R, orient, G01, T_anglerot, estim_Curv, r, F_rot,
        image1_evaluator, orient_new, Curv, image1);

    if (result != RotationStepResult::EvaluationFailed)
        updateLBFGSInfoStructRot(image1, orient, orient_new, F_rot, rotinfo);
    return result;
}

void Dimer::updateLBFGSInfoStructRot(const gpr::Observation& observation,
                                     const gpr::Coord& orient,
                                     const gpr::Coord& orient_new,
                                     gpr::Coord& F_rot, gpr::LBFGSInfo& rotinfo)
{
    gpr::Index_t m = rotinfo.deltaOrient.rows();
    gpr::Index_t num_lbfgsiter_rot = rotinfo.num_lbfgs_iter;

    if (observation.R.size() == 0) {
        rotinfo.deltaOrient.resize(0, 0);
        rotinfo.deltaF.resize(0, 0);
    } else {
        gpr::field::appendRows(rotinfo.deltaOrient,
                               gpr::FieldMatrixd(orient_new - orient));
        if (m >= num_lbfgsiter_rot) {
            gpr::field::deleteRow(rotinfo.deltaOrient, 0);
            gpr::field::deleteRow(rotinfo.deltaF, 0);
        }
    }

    rotinfo.F_old = F_rot;
}

void Dimer::updateLBFGSInfoStructTrans(
    const gpr::TransitionParameters& param_trans, const gpr::Coord& F_trans,
    Eigen::VectorXd& r, gpr::LBFGSInfo& transinfo)
{
    gpr::Index_t m = transinfo.deltaOrient.rows();
    double steplength = r.norm();

    if (steplength > param_trans.max_step_length) {
        r = r * param_trans.max_step_length / steplength;
        transinfo.F_old.setZero();
        transinfo.deltaOrient.resize(0, 0);
        transinfo.deltaF.resize(0, 0);
#ifdef USE_RGMIN
        if (rgmin_trans_ != nullptr) rgmin_trans_->forget();
#endif
    } else {
        Eigen::VectorXd tmp(F_trans.cols());
        tmp = -r;
        gpr::field::appendVector(transinfo.deltaOrient, tmp);
        if (m >= transinfo.num_lbfgs_iter) {
            gpr::field::deleteRow(transinfo.deltaOrient, 0);
            gpr::field::deleteRow(transinfo.deltaF, 0);
        }
        transinfo.F_old = F_trans;
    }
}

Dimer::RotationStepResult Dimer::optimizeRotationAngle(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const double T_anglerot, const bool estim_Curv,
    const Eigen::VectorXd& r, const gpr::Coord& F_rot,
    const Image1Evaluator& image1_evaluator, gpr::Coord& orient_new,
    double& Curv, gpr::Observation& image1)
{
    gpr::Coord F_rot_oriented;
    gpr::Coord orient_rot_new;
    double F_0 = 0.;
    double C_0 = 0.;
    double omega_est = 0.;  // Estimated rotational angle

    calculateOrientedRotationalForce(orient, r, F_rot, G01, F_rot_oriented);
    gpr::io::LogManager log_man;

    F_0 = F_rot_oriented.norm();
    C_0 = calculateCurvature(G01, orient);

    omega_est = estimateRotationalAngle(orient, G01, F_rot_oriented);

    if (omega_est < T_anglerot) {
        orient_new = orient;
        orient_rot_new.setConstant(0.);
        Curv = 0.;
        image1.R.resize(0, 0);
        image1.E.resize(0, 0);
        image1.G.resize(0, 0);
        log_man << "Dimer rotation converged (omega < T_anglerot); "
                << "skipping image-1 update\n";
        return RotationStepResult::Converged;
    } else {
        gpr::Coord orient_rot;
        gpr::Coord orient_est;
        gpr::Coord orient_rot_est;
        gpr::Coord F_rot_est;
        gpr::Coord tmp_G;
        double a1;
        double b1;
        double omega;  // Rotational angle

        orient_rot = F_rot_oriented / F_0;

        // Estimate orientation and rotation direction
        calculateOrientationVector(orient, orient_rot, omega_est, orient_est);
        calculateRotationDirection(orient, orient_rot, omega_est,
                                   orient_rot_est);

        // New location of image 1
        image1.R = R + orient_est * dimer_sep;

        if (!image1_evaluator(image1) || image1.G.rows() != 1 ||
            image1.G.cols() != G01.cols() || !image1.G.allFinite()) {
            orient_new = orient;
            orient_rot_new.setConstant(0.);
            Curv = 0.;
            image1.R.resize(0, 0);
            image1.E.resize(0, 0);
            image1.G.resize(0, 0);
            return RotationStepResult::EvaluationFailed;
        }

        tmp_G = G01;
        for (gpr::Index_t j = 0; j < tmp_G.cols(); ++j)
            tmp_G(1, j) = image1.G(0, j);

        rotateForce(tmp_G, orient_est, F_rot_est);

        omega = calculateRotationAngle(F_rot_est, orient_rot_est,
                                       F_rot_oriented, omega_est, a1, b1);

        // Calculate orientation and rotation direction
        calculateOrientationVector(orient, orient_rot, omega, orient_new);
        calculateRotationDirection(orient, orient_rot, omega, orient_rot_new);

        // Calculate curvature energy along the new orientation
        if (estim_Curv)
            Curv = C_0 + a1 * (cos(2. * omega) - 1.) + b1 * sin(2. * omega);
        else
            Curv = 0.;

        return RotationStepResult::Updated;
    }
}

void Dimer::rotateForce(const gpr::Coord& G01, const gpr::Coord& orient,
                        gpr::Coord& F_rot)
{
    gpr::Index_t D = G01.cols();
    gpr::FieldMatrixd F1(1, D);
    gpr::FieldMatrixd F2(1, D);
    gpr::FieldMatrixd F1_rot(1, D);
    gpr::FieldMatrixd F2_rot(1, D);

    F_rot.resize(1, G01.cols());

    F1 = G01.row(1);
    F1 *= -1.;

    F2 = G01.row(0);
    F2 *= -2.;
    F2 += G01.row(1);

    // UA-Dimer: with a surrogate force variance the axial component comes off
    // in the Sigma^{-1} metric. The classical branch keeps its exact
    // expression: it assumes a unit orient and does not divide by the norm, so
    // routing it through the general projection would shift every existing
    // rotation in its last bits.
    if (hasForceVariance() &&
        force_variance_.size() == static_cast<Eigen::Index>(D)) {
        const Eigen::VectorXd axis = orient.row(0).transpose();
        F1_rot.row(0) = gpr::uasaddle::projectPerpendicularDiagonal(
                            F1.row(0).transpose(), axis, force_variance_)
                            .transpose();
        F2_rot.row(0) = gpr::uasaddle::projectPerpendicularDiagonal(
                            F2.row(0).transpose(), axis, force_variance_)
                            .transpose();
    } else {
        F1_rot = F1 - orient * gpr::field::flatDot(F1, orient);
        F2_rot = F2 - orient * gpr::field::flatDot(F2, orient);
    }

    F_rot = (F1_rot - F2_rot) / dimer_sep;
}

void Dimer::translateForce(const gpr::Coord& F, const gpr::Coord& orient,
                           gpr::Coord& F_trans)
{
    F_trans = F - orient * (gpr::field::flatDot(F, orient)) * 2.;
}

double Dimer::calculateCurvature(const gpr::Coord& G01,
                                 const gpr::Coord& orient)
{
    if (G01.rows() < 2 || G01.cols() != orient.cols() ||
        !(dimer_sep > 0.0) || !std::isfinite(dimer_sep)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double C = 0.;

    for (gpr::Index_t n = 0; n < G01.cols(); ++n) {
        C += (G01(1, n) - G01(0, n)) * orient(0, n);
    }
    C /= dimer_sep;

    return C;
}

void Dimer::calculatePotential(const uint8_t potential,
                               gpr::GaussianProcessRegression* gpr_model,
                               gpr::Observation& image1)
{
    gpr::io::ErrorManager err;

    switch (potential) {
        case POTENTIAL_GP:
            gpr::assertMsg(gpr_model != nullptr,
                           "Error! NULL pointer is passed!");
            // Dispatched predict: the inner calculatePotential returns the
            // standardized residual E~ = (E - y_mean_)/y_scale_; only the
            // dispatched wrapper restores physical units and the prior
            // mean. The dimer's energies meet raw oracle energies in the
            // saddle certificates, so they must be physical.
            gpr_model->calculatePotentialDispatched(image1);
            break;

        // This case is used in unit tests
        case POTENTIAL_TEST1:
            image1.E.resize(1, 1);
            image1.G.resize(1, 2 * 3);

            image1.E(0, 0) = 140.981934401792e-006;

            image1.G(0, 0) = 22.0169292639464e-003;
            image1.G(0, 1) = -25.3799869163130e-003;
            image1.G(0, 2) = 20.4383773983493e-003;
            image1.G(0, 3) = -17.5501833843735e-003;
            image1.G(0, 4) = 21.9491835909580e-003;
            image1.G(0, 5) = -28.6553826196841e-003;

            break;

        // This case is used in unit tests
        case POTENTIAL_TEST2:
            image1.E.resize(1, 1);
            image1.G.resize(1, 2 * 3);

            image1.E(0, 0) = 268.422097239501e-006;

            image1.G(0, 0) = 21.4263025463240e-003;
            image1.G(0, 1) = -30.4813824740716e-003;
            image1.G(0, 2) = 26.0833530773849e-003;
            image1.G(0, 3) = -16.2806875633080e-003;
            image1.G(0, 4) = 21.0852193621926e-003;
            image1.G(0, 5) = -35.3650094447835e-003;

            break;

        default:
            err << "Error! The type of the potential is unknown!";

            break;
    }
}

void Dimer::calculateOrientedRotationalForce(
    const gpr::Coord& orient, const Eigen::VectorXd& r, const gpr::Coord& F_rot,
    [[maybe_unused]] const gpr::Coord& G01, gpr::Coord& F_rot_oriented)
{
    Eigen::VectorXd orient_rot(r.rows());
    double tmp = 0.;

    for (gpr::Index_t n = 0; n < r.rows(); ++n) {
        tmp += *(orient.data() + n) * r(n);
    }
    for (gpr::Index_t n = 0; n < r.rows(); ++n) {
        orient_rot(n) = r(n) - tmp * *(orient.data() + n);
    }

    orient_rot /= orient_rot.norm();
    F_rot_oriented.resize(1, (gpr::Index_t)orient_rot.rows());

    tmp = 0.;
    for (gpr::Index_t n = 0; n < orient_rot.rows(); ++n) {
        tmp += *(F_rot.data() + n) * orient_rot(n);
    }
    for (gpr::Index_t n = 0; n < F_rot_oriented.size(); ++n) {
        *(F_rot_oriented.data() + n) = tmp * orient_rot[n];
    }
}

double Dimer::estimateRotationalAngle(const gpr::Coord& orient,
                                      const gpr::Coord& G01,
                                      const gpr::Coord& F_rot_oriented)
{
    double F_0 = F_rot_oriented.norm();
    double C_0 = calculateCurvature(G01, orient);

    return 0.5 * atan(0.5 * F_0 / fabs(C_0));
}

double Dimer::calculateRotationAngle(const gpr::Coord& F_rot_omega_est,
                                     const gpr::Coord& orient_rot_omega_est,
                                     const gpr::Coord& F_rot_oriented,
                                     const double omega_est, double& a1,
                                     double& b1)
{
    double F_0 = F_rot_oriented.norm();
    double F_omega_est;
    double omega = 0.;

    F_omega_est = gpr::field::flatDot(F_rot_omega_est, orient_rot_omega_est);

    a1 = (F_omega_est - F_0 * cos(2. * omega_est)) / (2. * sin(2. * omega_est));
    b1 = -0.5 * F_0;
    omega = 0.5 * atan(b1 / a1);

    if (omega < 0.) omega = M_PI_2 + omega;

    return omega;
}

void Dimer::calculateOrientationVector(const gpr::Coord& orient,
                                       const gpr::Coord orient_rot,
                                       const double omega,
                                       gpr::Coord& orient_new)
{
    orient_new = orient * cos(omega) + orient_rot * sin(omega);
    orient_new /= orient_new.norm();
}

void Dimer::calculateRotationDirection(const gpr::Coord& orient,
                                       const gpr::Coord orient_rot,
                                       const double omega,
                                       gpr::Coord& orient_rot_new)
{
    orient_rot_new = orient_rot * cos(omega) - orient * sin(omega);
    orient_rot_new /= orient_rot_new.norm();
}

} /* namespace dimer */
