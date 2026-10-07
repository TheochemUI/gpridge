// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_DIMER_SPHERE_ROTATION_H_
#define GPR_DIMER_SPHERE_ROTATION_H_

#ifdef USE_RGMIN

#include <rgmin.h>

#include <Eigen/Dense>
#include <cmath>
#include <functional>
#include <memory>

#include "../../structures/Structures.h"
#include "../ml/RgminAbi.h"

namespace dimer {

/// A persistent orientation solve at one measured midpoint. The objective
/// is [E(R+h v)-E(reference)-g(R).(R+h v-reference)]/h^2 on v=Q u,
/// |u|=1. Its gradient is Q^T [g(R+h v)-g(R)]/h.
class SphereRotation {
public:
    using Evaluator = std::function<bool(gpr::Observation&)>;

    bool start(const gpr::Coord& center, const Eigen::VectorXd& gradient,
               double separation, const Eigen::MatrixXd& physical,
               std::size_t memory, const gpr::Observation& endpoint,
               const gpr::Observation* previous = nullptr)
    {
        center_ = center;
        gradient_ = gradient;
        physical_ = physical;
        separation_ = separation;
        if (!valid(endpoint) || physical.cols() == 0) return false;
        reference_ = endpoint;
        accepted_ = endpoint;
        accepted_axis_.resize(0);
        accepted_orientation_.resize(0, 0);
        rgmin_control_t control{};
        control.maxiter = 1;
        control.gtol = 0.0;
        control.istep = 1.0;
        control.memory = memory;
        ::gpr::rgmin_abi::requireCompatibleLibrary();
        solver_.reset(
            rgmin_solver_create(RGMIN_LBFGS, &control, physical.cols()));
        if (!solver_) return false;
        rgmin_solver_set_manifold(solver_.get(), RGMIN_MANIFOLD_SPHERE);
        rgmin_solver_set_accept(solver_.get(), RGMIN_ACCEPT_ENERGY);
        if (previous && valid(*previous)) {
            const Eigen::VectorXd old_axis =
                (physical_.transpose() *
                 (previous->R - center_).row(0).transpose())
                    .normalized();
            const Eigen::VectorXd axis =
                (physical_.transpose() *
                 (endpoint.R - center_).row(0).transpose())
                    .normalized();
            Eigen::VectorXd old_gradient =
                physical_.transpose() *
                (previous->G.row(0).transpose() - gradient_) / separation_;
            Eigen::VectorXd new_gradient =
                physical_.transpose() *
                (endpoint.G.row(0).transpose() - gradient_) / separation_;
            old_gradient -= old_axis.dot(old_gradient) * old_axis;
            new_gradient -= axis.dot(new_gradient) * axis;
            Eigen::VectorXd displacement = axis - old_axis;
            displacement -= axis.dot(displacement) * axis;
            const Eigen::VectorXd change =
                new_gradient - old_gradient + axis.dot(old_gradient) * axis;
            rgmin_solver_push_pair(solver_.get(), displacement.data(),
                                   change.data(), axis.size());
        }
        return true;
    }

    bool step(const gpr::Coord& center, const gpr::Coord& orientation,
              const Eigen::VectorXd& gradient, double separation,
              const Eigen::MatrixXd& physical, std::size_t memory,
              const Evaluator& evaluate,
              const gpr::Observation* initial_endpoint, gpr::Coord& rotated,
              gpr::Observation& endpoint)
    {
        if (physical.rows() != center.cols() || physical.cols() == 0 ||
            !physical.allFinite())
            return false;
        const bool same_problem =
            solver_ && separation_ == separation && equal(center_, center) &&
            equal(gradient_, gradient) && equal(physical_, physical);
        Eigen::VectorXd axis;
        if (same_problem && equal(orientation, accepted_orientation_)) {
            // The accepted reduced coordinate belongs to the solver state.
            // A Cartesian round trip must not introduce an external secant.
            axis = accepted_axis_;
        } else {
            axis = physical.transpose() * orientation.row(0).transpose();
            const double norm = axis.norm();
            if (!(norm > 0.0) || !std::isfinite(norm)) return false;
            axis /= norm;
        }
        if (!same_problem) {
            center_ = center;
            gradient_ = gradient;
            physical_ = physical;
            separation_ = separation;
            gpr::Observation seed;
            seed.R = geometry(axis);
            if (initial_endpoint && initial_endpoint->R.isApprox(seed.R)) {
                seed = *initial_endpoint;
            } else if (!evaluate(seed)) {
                return false;
            }
            if (!start(center, gradient, separation, physical, memory, seed))
                return false;
        }

        struct Context {
            SphereRotation& rotation;
            const Evaluator& evaluate;
            gpr::Observation last;
            bool failed = false;
        } context{*this, evaluate, accepted_};
        const auto callback = [](void* user, const DLManagedTensorVersioned* x,
                                 double* value,
                                 DLManagedTensorVersioned* g) noexcept {
            auto& ctx = *static_cast<Context*>(user);
            auto& state = ctx.rotation;
            try {
                const auto* xp = reinterpret_cast<const double*>(
                    static_cast<const uint8_t*>(x->dl_tensor.data) +
                    x->dl_tensor.byte_offset);
                auto* gp = reinterpret_cast<double*>(
                    static_cast<uint8_t*>(g->dl_tensor.data) +
                    g->dl_tensor.byte_offset);
                const Eigen::Map<const Eigen::VectorXd> u(
                    xp, state.physical_.cols());
                gpr::Observation image;
                image.R = state.geometry(u);
                if (equal(image.R, state.accepted_.R)) {
                    image = state.accepted_;
                } else if (!ctx.evaluate(image)) {
                    ctx.failed = true;
                    return RGMIN_INTERNAL_ERROR;
                }
                if (!state.valid(image)) {
                    ctx.failed = true;
                    return RGMIN_INTERNAL_ERROR;
                }
                const double linear =
                    state.gradient_.dot((image.R - state.reference_.R).row(0));
                *value = (image.E(0, 0) - state.reference_.E(0, 0) - linear) /
                         (state.separation_ * state.separation_);
                Eigen::Map<Eigen::VectorXd> output(gp, state.physical_.cols());
                output = state.physical_.transpose() *
                         (image.G.row(0).transpose() - state.gradient_) /
                         state.separation_;
                ctx.last = std::move(image);
                return RGMIN_SUCCESS;
            } catch (...) {
                ctx.failed = true;
                return RGMIN_INTERNAL_ERROR;
            }
        };
        using Tensor = std::unique_ptr<DLManagedTensorVersioned,
                                       decltype(&rgmin_tensor_free)>;
        Tensor tensor(rgmin_tensor_borrow_cpu_f64(axis.data(), axis.size()),
                      rgmin_tensor_free);
        rgmin_report_t report{};
        if (!tensor ||
            rgmin_solver_step_fg(solver_.get(), callback, &context,
                                 tensor.get(), &report) != RGMIN_SUCCESS ||
            context.failed || !axis.allFinite())
            return false;
        const gpr::Coord position = geometry(axis);
        if (equal(position, context.last.R)) {
            endpoint = std::move(context.last);
        } else if (equal(position, accepted_.R)) {
            endpoint = accepted_;
        } else {
            endpoint.R = position;
            if (!evaluate(endpoint) || !valid(endpoint)) return false;
        }
        rotated = (physical_ * axis).transpose();
        accepted_axis_ = axis;
        accepted_orientation_ = rotated;
        accepted_ = endpoint;
        return true;
    }

private:
    template <class A, class B>
    static bool equal(const A& a, const B& b)
    {
        return a.rows() == b.rows() && a.cols() == b.cols() &&
               (a.array() == b.array()).all();
    }

    gpr::Coord geometry(const Eigen::VectorXd& axis) const
    {
        return center_ + separation_ * (physical_ * axis).transpose();
    }

    bool valid(const gpr::Observation& image) const
    {
        return image.G.rows() == 1 && image.G.cols() == center_.cols() &&
               image.G.allFinite() && image.E.rows() == 1 &&
               image.E.cols() == 1 && image.E.allFinite();
    }

    std::unique_ptr<rgmin_solver_t, decltype(&rgmin_solver_free)> solver_{
        nullptr, rgmin_solver_free};
    gpr::Coord center_;
    Eigen::VectorXd gradient_;
    Eigen::MatrixXd physical_;
    double separation_ = 0.0;
    gpr::Observation reference_;
    gpr::Observation accepted_;
    Eigen::VectorXd accepted_axis_;
    gpr::Coord accepted_orientation_;
};

}  // namespace dimer
#endif
#endif
