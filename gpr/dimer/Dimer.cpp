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
#include "../linalg/SafeMath.h"
#include "../ml/PhaseTimers.h"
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
                u -= gpr::safemath::dot2(u, ou) * ou;
            }
        const double unorm = gpr::safemath::blueNorm2(u);
        if (unorm > resolution) {
            u /= unorm;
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

    // NaN is not < 0, so a non-finite curvature used to take the convex step.
    if (!std::isfinite(curv)) return;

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
                               [[maybe_unused]] gpr::LBFGSInfo& transinfo,
                               gpr::Coord& R)
{
    R = positions;
    if (positions.size() == 0 || positions.size() != F_trans.size() ||
        !positions.allFinite() || !F_trans.allFinite())
        return;
    // The owner's persistent session keeps the curvature pairs across outer
    // iterations, one gradient per outer. Without one the step is rgmin's
    // empty-memory step. empty_scale 0.01 bounds that first step: a full -g
    // overshoots max_step_length every outer and the search cycles for
    // hundreds of phases.
    gpr::optim::RgminStep transient;
    gpr::optim::RgminStep& session =
        rgmin_trans_ != nullptr ? *rgmin_trans_ : transient;
    const Eigen::Index n = F_trans.size();
    Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(R.data(), n);
    const Eigen::VectorXd x_before = x;
    const Eigen::VectorXd g =
        -Eigen::Map<const Eigen::VectorXd>(F_trans.data(), n);
    // A refusal after a pushed pair forgets the whole session, so the
    // retry is the empty-memory step from the same point. A second refusal
    // is a zero or unusable force, and the dimer stays where it is.
    if (!session.step(x, g, param_trans.max_step_length, 0.01) &&
        !session.step(x, g, param_trans.max_step_length, 0.01))
        return;
    Eigen::VectorXd r_final = x_before - x;

    if (!this->is_subsystem) {
        // Rigid rotation/translation comes off the step: a torqued step
        // feeds the session's next curvature pair with rigid motion.
        const Eigen::MatrixXd basis = rigid_motion_basis(R, project_rotations_);
        // Basis rows follow R.cols(); a multi-row coordinate must not multiply.
        if (basis.rows() != r_final.size()) return;
        r_final -= basis * (basis.transpose() * r_final);
    }
    Eigen::Map<Eigen::VectorXd>(R.data(), R.size()) -= r_final;
}

void Dimer::translateDimerForPosCurv(
    const gpr::Coord& orient, const gpr::Coord& F,
    const gpr::TransitionParameters& param_trans,
    [[maybe_unused]] gpr::LBFGSInfo& transinfo, gpr::Coord& R)
{
    gpr::Coord F_trans;
    gpr::Coord orient_search;

    if (rgmin_trans_ != nullptr) rgmin_trans_->forget();
    if (F.rows() < 1 || orient.rows() != F.rows() ||
        orient.cols() != F.cols() || F.cols() != R.cols() ||
        R.rows() != F.rows() || !F.allFinite() || !orient.allFinite() ||
        !R.allFinite())
        return;
    F_trans = orient * gpr::field::flatDot(F, orient);
    F_trans *= -1.;
    const double f_norm = F_trans.norm();
    if (!(f_norm > 0.0) || !std::isfinite(f_norm)) return;
    if (!(param_trans.step_length > 0.0) ||
        !std::isfinite(param_trans.step_length))
        return;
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
    const gpr::Coord axis_before = orient_new;
    const RotationStepResult step = rotateWithImage1Evaluator(
        R, orient, G01, T_anglerot, estim_Curv, image1_evaluator, rotinfo,
        orient_new, Curv, image1);
    // EvaluationFailed that does not write a new axis leaves no image.
    // The caller owns the angle test, and that test is the rotation
    // tolerance of a completed step. A step that wrote an axis keeps the
    // image it wrote.
    if (step != RotationStepResult::EvaluationFailed) return;
    const bool same_shape = orient_new.rows() == axis_before.rows() &&
                            orient_new.cols() == axis_before.cols();
    if (!same_shape) return;
    const bool empty = orient_new.size() == 0;
    const bool unchanged =
        empty || (orient_new.array() == axis_before.array()).all();
    // NaN compares unequal to itself, so an unwritten NaN axis is not a
    // completed step. +Inf compares equal and stays on that test.
    bool nan_axis = false;
    if (!empty) {
        const double* written = orient_new.data();
        const double* prior = axis_before.data();
        for (Eigen::Index i = 0; i < orient_new.size(); ++i) {
            if (std::isnan(written[i]) || std::isnan(prior[i])) {
                nan_axis = true;
                break;
            }
        }
    }
    if (unchanged || nan_axis) image1.clear();
}

Dimer::RotationStepResult Dimer::rotateWithHessian(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    const bool estim_Curv, const Image1Evaluator& image1_evaluator,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1,
    const HessianVectorEvaluator& hessian_evaluator)
{
    return rotateWithRgminDimer(R, orient, G01, estim_Curv, image1_evaluator,
                                orient_new, Curv, image1, hessian_evaluator);
}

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

Dimer::RotationStepResult Dimer::rotateWithImage1Evaluator(
    const gpr::Coord& R, const gpr::Coord& orient, const gpr::Coord& G01,
    [[maybe_unused]] const double T_anglerot, const bool estim_Curv,
    const Image1Evaluator& image1_evaluator, gpr::LBFGSInfo& rotinfo,
    gpr::Coord& orient_new, double& Curv, gpr::Observation& image1)
{
    if (R.cols() > 2) {
        if (R.rows() != 1 || orient.rows() != 1 || orient.cols() != R.cols() ||
            G01.rows() < 2 || G01.cols() != R.cols() || !R.allFinite() ||
            !G01.allFinite() || !(dimer_sep > 0.0) || !std::isfinite(dimer_sep))
            return RotationStepResult::EvaluationFailed;
        Eigen::MatrixXd physical = rotation_basis_;
        if (physical.rows() == 0)
            physical = Eigen::MatrixXd::Identity(R.cols(), R.cols());
        if (!rotinfo.sphere_rotation ||
            rotinfo.sphere_rotation.use_count() != 1) {
            // The measured Rayleigh-Ritz initializer resolves a two-mode
            // quadratic directly. The sphere session retains curvature
            // across all subsequent tangent directions.
            gpr::Observation seed_endpoint;
            const auto initialize = [&](gpr::Observation& endpoint) {
                if (!image1_evaluator(endpoint)) return false;
                if (seed_endpoint.R.size() == 0) seed_endpoint = endpoint;
                return true;
            };
            const auto result =
                rotateWithRgminDimer(R, orient, G01, estim_Curv, initialize,
                                     orient_new, Curv, image1);
            if (result == RotationStepResult::EvaluationFailed) return result;
            rotinfo.sphere_rotation = std::make_shared<SphereRotation>();
            if (!rotinfo.sphere_rotation->start(
                    R, G01.row(0).transpose(), dimer_sep, physical,
                    std::max<gpr::Index_t>(rotinfo.num_lbfgs_iter, 1), image1,
                    &seed_endpoint))
                return RotationStepResult::EvaluationFailed;
            return result;
        }
        if (!rotinfo.sphere_rotation->step(
                R, orient, G01.row(0).transpose(), dimer_sep, physical,
                std::max<gpr::Index_t>(rotinfo.num_lbfgs_iter, 1),
                image1_evaluator, rotation_observation_, orient_new, image1))
            return RotationStepResult::EvaluationFailed;
        Curv = estim_Curv
                   ? (image1.G.row(0) - G01.row(0)).dot(orient_new.row(0)) /
                         dimer_sep
                   : 0.0;
        return RotationStepResult::Updated;
    }
    // A two-coordinate problem has only one tangent direction.
    return rotateWithRgminDimer(R, orient, G01, estim_Curv, image1_evaluator,
                                orient_new, Curv, image1);
}

void Dimer::rotateForce(const gpr::Coord& G01, const gpr::Coord& orient,
                        gpr::Coord& F_rot)
{
    if (G01.rows() < 2 || orient.rows() < 1 || orient.cols() != G01.cols() ||
        !(dimer_sep > 0.0) || !std::isfinite(dimer_sep)) {
        F_rot.resize(0, 0);
        return;
    }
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
    if (F.rows() < 1 || orient.rows() != F.rows() ||
        orient.cols() != F.cols()) {
        F_trans.resize(0, 0);
        return;
    }
    F_trans = F - orient * (gpr::field::flatDot(F, orient)) * 2.;
}

double Dimer::calculateCurvature(const gpr::Coord& G01,
                                 const gpr::Coord& orient)
{
    if (G01.rows() < 2 || orient.rows() < 1 || G01.cols() != orient.cols() ||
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

double Dimer::estimateRotationalAngle(const gpr::Coord& orient,
                                      const gpr::Coord& G01,
                                      const gpr::Coord& F_rot_oriented)
{
    const double F_0 = F_rot_oriented.norm();
    const double C_0 = calculateCurvature(G01, orient);
    // 0/0 is NaN, and a vanished torque is a zero rotation. F > 0 and C == 0
    // still saturates at pi/4 through atan(inf).
    if (std::isnan(F_0) || std::isnan(C_0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (!(F_0 > 0.0)) return 0.0;
    return 0.5 * std::atan((0.5 * F_0) / std::fabs(C_0));
}

} /* namespace dimer */
