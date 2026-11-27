// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * Dimer.cpp
 *
 *  Created on: 30 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Dimer.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "../../managers/io/ErrorManager.h"
#include "../../managers/io/LogManager.h"
#include "../ml/PhaseTimers.h"
#include "../optimization/LBFGS.h"
#include "SphereRotation.h"
#include "gpr/ml/UncertaintyAwareSaddle.h"

namespace dimer {
using gpr::Index_t;

Eigen::MatrixXd rigid_motion_basis(const gpr::Coord& R, bool rotations)
{
    const gpr::Index_t num_atoms = R.cols() / 3;
    const gpr::Index_t dof = num_atoms * 3;

    if (num_atoms == 0 || R.rows() != 1 || R.cols() % 3 != 0) {
        return Eigen::MatrixXd(R.cols(), 0);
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
    if (rotations) {
        basis.push_back(r_x);
        basis.push_back(r_y);
        basis.push_back(r_z);
    }

    // 3. Orthonormalize the basis using Gram-Schmidt. The quotient of
    // configuration space by rigid motions is singular on the linear
    // stratum: rotation about the molecular axis fixes the geometry, its
    // generator vanishes and the rigid subspace drops to rank five. The
    // rank is read from the generators themselves: a generator below the
    // roundoff of the cross products that built it (machine epsilon times
    // the extent of the geometry about its centre) is the zero generator.
    double extent = 0.0;
    for (Index_t i = 0; i < num_atoms; ++i)
        extent += (gpr::coord::at(R, 0, i) - com).squaredNorm();
    const double resolution = std::numeric_limits<double>::epsilon() *
                              static_cast<double>(dof) *
                              std::max(std::sqrt(extent), 1.0);
    std::vector<Eigen::VectorXd> ortho_basis;
    ortho_basis.reserve(6);

    for (auto& v: basis) {
        Eigen::VectorXd u = v;
        for (int pass = 0; pass < 2; ++pass)
            for (const auto& ou: ortho_basis) {
                u -= u.dot(ou) * ou;
            }
        if (u.norm() > resolution) {
            u.normalize();
            ortho_basis.push_back(u);
        }
    }

    Eigen::MatrixXd result(dof, static_cast<Eigen::Index>(ortho_basis.size()));
    for (Eigen::Index i = 0; i < result.cols(); ++i)
        result.col(i) = ortho_basis[static_cast<std::size_t>(i)];
    return result;
}

double project_out_rot_trans_with_feedback(const gpr::Coord& R,
                                           Eigen::VectorXd& step)
{
    const Eigen::MatrixXd basis = rigid_motion_basis(R);
    if (basis.rows() != step.size())
        throw std::invalid_argument(
            "rigid projection position/step dimensions");
    const Eigen::VectorXd removed = basis * (basis.transpose() * step);
    step -= removed;
    return removed.norm();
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
    gpr::Coord F_trans;
    translateForce(F, orient, F_trans);
    translateWithForce(R, F_trans, param_trans, transinfo, R);
}

void Dimer::translateWithForce(const gpr::Coord& positions,
                               const gpr::Coord& F_trans,
                               const gpr::TransitionParameters& param_trans,
                               gpr::LBFGSInfo& transinfo, gpr::Coord& R)
{
    R = positions;
    const gpr::Index_t m = transinfo.deltaOrient.cols();
    gpr::optim::LBFGS lbfgs;
    Eigen::VectorXd r_raw;
    bool have_step = false;
#ifdef USE_RGMIN
    if (use_rgmin_translation_ && rgmin_trans_ != nullptr) {
        // Persistent session on AtomicDimer, one gradient per outer.
        // empty_scale 0.01 is the in-tree two-loop H0. A full -g first
        // step (rgmin empty memory) overshoots max_step_length every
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
            gpr::field::appendRows(
                transinfo.deltaF, gpr::FieldMatrixd(F_trans - transinfo.F_old));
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
        const Eigen::MatrixXd basis = rigid_motion_basis(R, project_rotations_);
        r_final -= basis * (basis.transpose() * r_final);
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
#ifdef USE_RGMIN
    if (rgmin_trans_ != nullptr) rgmin_trans_->forget();
#endif
    transinfo.F_old.setZero();
    transinfo.deltaOrient.resize(0, 0);
    transinfo.deltaF.resize(0, 0);
    if (!(f_norm > 0.0) || !std::isfinite(f_norm)) return;
    orient_search = F_trans / f_norm;
    R = R + orient_search * param_trans.step_length;
}

Dimer::RotationStepResult Dimer::rotate(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const uint8_t potential, const double T_anglerot, const bool estim_Curv,
    [[maybe_unused]] const gpr::Observation& all_obs,
    gpr::GaussianProcessRegression* gpr_model, gpr::LBFGSInfo& rotinfo,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1)
{
    auto image1_evaluator = [&](gpr::Observation& candidate) {
        calculatePotential(potential, gpr_model, candidate);
        return candidate.G.rows() == 1 && candidate.G.cols() == G01.cols() &&
               candidate.G.allFinite() && candidate.E.rows() >= 1 &&
               candidate.E.cols() >= 1 && candidate.E.allFinite();
    };
    return rotateWithImage1Evaluator(R, orient, G01, T_anglerot, estim_Curv,
                                     image1_evaluator, rotinfo, orient_new,
                                     Curv, image1);
}

Dimer::RotationStepResult Dimer::rotateWithHessian(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const bool estim_Curv, const Image1Evaluator& image1_evaluator,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1,
    const HessianVectorEvaluator& hessian_evaluator)
{
#ifdef USE_RGMIN
    return rotateWithRgminDimer(R, orient, G01, estim_Curv, image1_evaluator,
                                orient_new, Curv, image1, hessian_evaluator);
#else
    if (!hessian_evaluator || !image1_evaluator || R.rows() != 1 ||
        R.cols() == 0 || orient.rows() != 1 || orient.cols() != R.cols() ||
        G01.rows() < 2 || G01.cols() != R.cols() || !R.allFinite() ||
        !orient.allFinite() || !G01.allFinite() || !(dimer_sep > 0.0) ||
        !std::isfinite(dimer_sep))
        return RotationStepResult::EvaluationFailed;
    const Eigen::Index n = R.cols();
    Eigen::VectorXd seed = orient.row(0).transpose();
    if (rotation_basis_.rows() > 0) {
        if (rotation_basis_.rows() != n || !rotation_basis_.allFinite())
            return RotationStepResult::EvaluationFailed;
        seed = (rotation_basis_ * (rotation_basis_.transpose() * seed)).eval();
    }
    const double seed_norm = seed.stableNorm();
    if (!(seed_norm > 0.0) || !std::isfinite(seed_norm))
        return RotationStepResult::EvaluationFailed;
    seed /= seed_norm;
    const auto action = [&](const Eigen::VectorXd& direction,
                            Eigen::VectorXd& value) {
        if (!hessian_evaluator(direction, value) || value.size() != n ||
            !value.allFinite())
            return false;
        if (rotation_basis_.rows() > 0)
            value = (rotation_basis_ * (rotation_basis_.transpose() * value))
                        .eval();
        return value.allFinite();
    };
    Eigen::VectorXd hseed;
    if (!action(seed, hseed)) return RotationStepResult::EvaluationFailed;
    double curvature = seed.dot(hseed);
    Eigen::VectorXd tangent = hseed - curvature * seed;
    tangent -= seed * seed.dot(tangent);
    const double tangent_norm = tangent.stableNorm();
    const double roundoff =
        8.0 * std::numeric_limits<double>::epsilon() * n * hseed.stableNorm();
    Eigen::VectorXd mode = seed;
    if (tangent_norm > roundoff) {
        tangent /= tangent_norm;
        Eigen::VectorXd htangent;
        if (!action(tangent, htangent))
            return RotationStepResult::EvaluationFailed;
        // The spherical Rayleigh gradient supplies this plane. Its lower
        // Ritz vector minimizes the analytic curvature in that plane.
        Eigen::Matrix2d projected;
        projected(0, 0) = curvature;
        projected(0, 1) = projected(1, 0) =
            0.5 * (seed.dot(htangent) + tangent.dot(hseed));
        projected(1, 1) = tangent.dot(htangent);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(projected);
        if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite())
            return RotationStepResult::EvaluationFailed;
        mode = seed * eig.eigenvectors()(0, 0) +
               tangent * eig.eigenvectors()(1, 0);
        mode.normalize();
        curvature = eig.eigenvalues()(0);
        if (mode.dot(seed) < 0.0) mode *= -1.0;
    }
    if (!mode.allFinite() || !std::isfinite(curvature))
        return RotationStepResult::EvaluationFailed;
    // The Hessian selects a direction; its linear gradient model cannot
    // replace the potential's energy and gradient at the finite endpoint.
    gpr::Observation endpoint;
    endpoint.R = R;
    endpoint.R.row(0) += dimer_sep * mode.transpose();
    if (!image1_evaluator(endpoint) || endpoint.G.rows() != 1 ||
        endpoint.G.cols() != n || !endpoint.G.allFinite() ||
        endpoint.E.rows() != 1 || endpoint.E.cols() != 1 ||
        !endpoint.E.allFinite())
        return RotationStepResult::EvaluationFailed;
    orient_new = mode.transpose();
    Curv = estim_Curv ? curvature : 0.0;
    image1 = std::move(endpoint);
    return RotationStepResult::Updated;
#endif
}

#ifdef USE_RGMIN
Dimer::RotationStepResult Dimer::rotateWithRgminDimer(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const bool estim_Curv, const Image1Evaluator& image1_evaluator,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1)
{
    return rotateWithRgminDimer(R, orient, G01, estim_Curv, image1_evaluator,
                                orient_new, Curv, image1, {});
}

Dimer::RotationStepResult Dimer::rotateWithRgminDimer(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const bool estim_Curv, const Image1Evaluator& image1_evaluator,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1,
    const HessianVectorEvaluator& hessian_evaluator)
{
    if (R.rows() != 1 || R.cols() == 0 || orient.rows() != 1 ||
        G01.rows() < 2 || G01.cols() != R.cols() || orient.cols() != R.cols() ||
        !R.allFinite() || !(dimer_sep > 0.0) || !std::isfinite(dimer_sep)) {
        return RotationStepResult::EvaluationFailed;
    }
    const Eigen::Index n = R.cols();
    Eigen::VectorXd seed = orient.row(0).transpose();
    if (rotation_basis_.rows() > 0) {
        if (rotation_basis_.rows() != n || !rotation_basis_.allFinite())
            return RotationStepResult::EvaluationFailed;
        seed = rotation_basis_ * (rotation_basis_.transpose() * seed);
    }
    const double seed_norm = seed.norm();
    if (!(seed_norm > 0.0) || !std::isfinite(seed_norm)) {
        return RotationStepResult::EvaluationFailed;
    }
    seed /= seed_norm;
    const Eigen::VectorXd g0 = G01.row(0).transpose();
    if (!g0.allFinite()) return RotationStepResult::EvaluationFailed;

    struct Context {
        const gpr::Coord& center;
        const Eigen::VectorXd& gradient;
        const Image1Evaluator& evaluate;
        const HessianVectorEvaluator& hessian;
        const Eigen::MatrixXd& physical;
        double separation;
        bool failed = false;
    } context{
        R, g0, image1_evaluator, hessian_evaluator, rotation_basis_, dimer_sep};
    const auto action = [](void* user, const DLManagedTensorVersioned*,
                           const DLManagedTensorVersioned* direction,
                           DLManagedTensorVersioned* output) noexcept {
        auto& ctx = *static_cast<Context*>(user);
        if (ctx.failed) return RGMIN_INTERNAL_ERROR;
        try {
            const Eigen::Index size = ctx.center.cols();
            const auto* vp = reinterpret_cast<const double*>(
                static_cast<const uint8_t*>(direction->dl_tensor.data) +
                direction->dl_tensor.byte_offset);
            auto* hp = reinterpret_cast<double*>(
                static_cast<uint8_t*>(output->dl_tensor.data) +
                output->dl_tensor.byte_offset);
            const Eigen::Map<const Eigen::VectorXd> v(vp, size);
            Eigen::Map<Eigen::VectorXd> hv(hp, size);
            if (ctx.hessian) {
                Eigen::VectorXd value;
                if (!ctx.hessian(v, value) || value.size() != size ||
                    !value.allFinite()) {
                    ctx.failed = true;
                    return RGMIN_INTERNAL_ERROR;
                }
                hv = value;
            } else {
                gpr::Observation trial;
                trial.R = ctx.center;
                trial.R.row(0) += ctx.separation * v.transpose();
                if (!ctx.evaluate(trial) || trial.G.rows() != 1 ||
                    trial.G.cols() != size || !trial.G.allFinite()) {
                    ctx.failed = true;
                    return RGMIN_INTERNAL_ERROR;
                }
                hv = (trial.G.row(0).transpose() - ctx.gradient) /
                     ctx.separation;
            }
            if (ctx.physical.rows() > 0)
                hv = (ctx.physical * (ctx.physical.transpose() * hv)).eval();
            if (!hv.allFinite()) {
                ctx.failed = true;
                return RGMIN_INTERNAL_ERROR;
            }
            return RGMIN_SUCCESS;
        } catch (...) {
            ctx.failed = true;
            return RGMIN_INTERNAL_ERROR;
        }
    };
    Eigen::VectorXd center = R.row(0).transpose();
    Eigen::VectorXd mode(n);
    using Tensor =
        std::unique_ptr<DLManagedTensorVersioned, decltype(&rgmin_tensor_free)>;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    Tensor xt(rgmin_tensor_borrow_cpu_f64(center.data(), n), rgmin_tensor_free);
    Tensor st(rgmin_tensor_borrow_cpu_f64(seed.data(), n), rgmin_tensor_free);
    Tensor mt(rgmin_tensor_borrow_cpu_f64(mode.data(), n), rgmin_tensor_free);
    if (!xt || !st || !mt) return RotationStepResult::EvaluationFailed;

    // The caller owns rotation convergence; rgmin owns each plane solve.
    const rgmin_eigen_params_t params{RGMIN_EIGEN_DIMER, 1, 2, 1, 1e-8};
    rgmin_lowest_mode_t result{};
    const auto status = rgmin_lowest_eigenpair(
        action, &context, xt.get(), st.get(), mt.get(), &params, &result);
    if (status != RGMIN_SUCCESS || context.failed || !mode.allFinite() ||
        !(mode.norm() > 0.0)) {
        return RotationStepResult::EvaluationFailed;
    }
    mode.normalize();
    if (mode.dot(seed) < 0.0) mode *= -1.0;

    // Finite dimer differences are not a linear operator on a nonquadratic
    // surface. Endpoint measurements must come from the endpoint query.
    gpr::Observation endpoint;
    endpoint.R = R;
    endpoint.R.row(0) += dimer_sep * mode.transpose();
    if (!image1_evaluator(endpoint) || endpoint.G.rows() != 1 ||
        endpoint.G.cols() != n || !endpoint.G.allFinite() ||
        endpoint.E.rows() != 1 || endpoint.E.cols() != 1 ||
        !endpoint.E.allFinite()) {
        return RotationStepResult::EvaluationFailed;
    }
    const double curvature =
        hessian_evaluator
            ? result.value
            : (endpoint.G.row(0).transpose() - g0).dot(mode) / dimer_sep;
    if (!std::isfinite(curvature)) return RotationStepResult::EvaluationFailed;
    orient_new.resize(1, n);
    orient_new.row(0) = mode.transpose();
    Curv = estim_Curv ? curvature : 0.0;
    image1 = std::move(endpoint);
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
        if (R.cols() > 2) {
            if (R.rows() != 1 || orient.rows() != 1 ||
                orient.cols() != R.cols() || G01.rows() < 2 ||
                G01.cols() != R.cols() || !R.allFinite() || !G01.allFinite() ||
                !(dimer_sep > 0.0) || !std::isfinite(dimer_sep))
                return RotationStepResult::EvaluationFailed;
            Eigen::MatrixXd physical = rotation_basis_;
            if (physical.rows() == 0)
                physical = Eigen::MatrixXd::Identity(R.cols(), R.cols());
            if (!rotinfo.sphere_rotation || !rotinfo.sphere_rotation.unique()) {
                // The measured Rayleigh-Ritz initializer resolves a two-mode
                // quadratic directly. The sphere session retains curvature
                // across all subsequent tangent directions. It is published
                // only after start accepts the measured endpoint, so a refused
                // start leaves this history untouched and the retry repeats
                // Rayleigh-Ritz.
                gpr::Observation seed_endpoint;
                const auto initialize = [&](gpr::Observation& endpoint) {
                    if (!image1_evaluator(endpoint)) return false;
                    if (seed_endpoint.R.size() == 0) seed_endpoint = endpoint;
                    return true;
                };
                gpr::Coord trial_orient;
                double trial_curv = 0.0;
                gpr::Observation trial_image;
                const auto result =
                    rotateWithRgminDimer(R, orient, G01, estim_Curv, initialize,
                                         trial_orient, trial_curv, trial_image);
                if (result == RotationStepResult::EvaluationFailed)
                    return result;
                auto session = std::make_shared<SphereRotation>();
                if (!session->start(
                        R, G01.row(0).transpose(), dimer_sep, physical,
                        std::max<gpr::Index_t>(rotinfo.num_lbfgs_iter, 1),
                        trial_image, &seed_endpoint))
                    return RotationStepResult::EvaluationFailed;
                rotinfo.sphere_rotation = std::move(session);
                orient_new = std::move(trial_orient);
                Curv = trial_curv;
                image1 = std::move(trial_image);
                return result;
            }
            if (!rotinfo.sphere_rotation->step(
                    R, orient, G01.row(0).transpose(), dimer_sep, physical,
                    std::max<gpr::Index_t>(rotinfo.num_lbfgs_iter, 1),
                    image1_evaluator, rotation_observation_, orient_new,
                    image1))
                return RotationStepResult::EvaluationFailed;
            Curv = estim_Curv
                       ? (image1.G.row(0) - G01.row(0)).dot(orient_new.row(0)) /
                             dimer_sep
                       : 0.0;
            return RotationStepResult::Updated;
        }
        // A two-coordinate problem has only one tangent direction.
        return rotateWithRgminDimer(R, orient, G01, estim_Curv,
                                    image1_evaluator, orient_new, Curv, image1);
    }
#endif
    // The curvature row pairs with the orientation already stored. It is
    // visible to this step's L-BFGS direction, and it is written back only
    // after the trial is accepted. A refused image leaves the entry history
    // unchanged for every caller of this function.
    gpr::LBFGSInfo trial = rotinfo;
    const gpr::Index_t m = trial.deltaOrient.rows();
    gpr::Coord F_rot;
    gpr::optim::LBFGS lbfgs;
    Eigen::VectorXd r;

    rotateForce(G01, orient, F_rot);

    if (m > 0) {
        gpr::field::appendRows(trial.deltaF,
                               gpr::FieldMatrixd(F_rot - trial.F_old));
    }

    // L-BFGS supplies the rotation-plane direction for the modified Newton
    // angle step.
    lbfgs.execute(F_rot, trial, r);

    const RotationStepResult result =
        optimizeRotationAngle(R, orient, G01, T_anglerot, estim_Curv, r, F_rot,
                              image1_evaluator, orient_new, Curv, image1);

    if (result != RotationStepResult::EvaluationFailed) {
        rotinfo = std::move(trial);
        updateLBFGSInfoStructRot(image1, orient, orient_new, F_rot, rotinfo);
    }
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
    const double T_anglerot, const bool estim_Curv, const Eigen::VectorXd& r,
    const gpr::Coord& F_rot, const Image1Evaluator& image1_evaluator,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1)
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
    if (rotation_basis_.rows() > 0) {
        if (rotation_basis_.rows() != D || !rotation_basis_.allFinite())
            throw std::invalid_argument("invalid dimer rotation basis");
        // The rotation plane belongs to the same physical subspace as the
        // measured mode; rigid-force noise cannot supply a tangent direction.
        F_rot = (rotation_basis_ *
                 (rotation_basis_.transpose() * F_rot.row(0).transpose()))
                    .transpose()
                    .eval();
    }
}

void Dimer::translateForce(const gpr::Coord& F, const gpr::Coord& orient,
                           gpr::Coord& F_trans)
{
    F_trans = F - orient * (gpr::field::flatDot(F, orient)) * 2.;
}

double Dimer::calculateCurvature(const gpr::Coord& G01,
                                 const gpr::Coord& orient)
{
    if (G01.rows() < 2 || G01.cols() != orient.cols() || !(dimer_sep > 0.0) ||
        !std::isfinite(dimer_sep)) {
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
            {
                gpr::ScopedPredictTimer predict_timer;
                gpr_model->calculatePotentialDispatched(image1);
            }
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

    // A step parallel to the mode has no perpendicular direction. Dividing
    // by that norm would make the oriented force non-finite.
    const double perpendicular = orient_rot.norm();
    F_rot_oriented.resize(1, (gpr::Index_t)orient_rot.rows());
    if (!(perpendicular > 0.0) || !std::isfinite(perpendicular)) {
        F_rot_oriented.setZero();
        return;
    }
    orient_rot /= perpendicular;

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
