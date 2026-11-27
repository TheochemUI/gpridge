// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_DIMER_SPHERE_ROTATION_H_
#define GPR_DIMER_SPHERE_ROTATION_H_

#ifdef USE_RGMIN

#include <rgmin.h>

#include <Eigen/Dense>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "../../structures/Structures.h"
#include "../ml/RgminAbi.h"

namespace dimer {

/// A persistent orientation solve at one measured midpoint. The objective
/// is [E(R+h v)-E(reference)-g(R).(R+h v-reference)]/h^2 on v=Q u,
/// |u|=1. Its gradient is Q^T [g(R+h v)-g(R)]/h. A refused evaluation
/// leaves the center, the solver, and its curvature pairs as they were.
class SphereRotation {
public:
    using Evaluator = std::function<bool(gpr::Observation&)>;

    bool start(const gpr::Coord& center, const Eigen::VectorXd& gradient,
               double separation, const Eigen::MatrixXd& physical,
               std::size_t memory, const gpr::Observation& endpoint,
               const gpr::Observation* previous = nullptr)
    {
        // Build the replacement session aside from this object. A refused
        // endpoint or a solver that cannot be created leaves the previous
        // session, or the absence of one, exactly as it was.
        ::gpr::rgmin_abi::requireCompatibleLibrary();
        if (!problem_ok(center, gradient, separation, physical) ||
            !valid_image(center, endpoint) ||
            !on_trial_sphere(center, separation, physical, endpoint))
            return false;

        const bool have_previous = previous && valid_image(center, *previous);
        SolverPtr solver = make_solver(memory, physical.cols());
        if (!solver) return false;
        if (have_previous)
            push_initial_pair(solver.get(), center, gradient, separation,
                              physical, endpoint, *previous);

        center_ = center;
        gradient_ = gradient;
        physical_ = physical;
        separation_ = separation;
        reference_ = endpoint;
        accepted_ = endpoint;
        accepted_axis_.resize(0);
        accepted_orientation_.resize(0, 0);
        solver_ = std::move(solver);
        journal_ = Journal{};
        journal_.engaged = true;
        journal_.memory = memory;
        journal_.have_previous = have_previous;
        if (have_previous) journal_.previous = *previous;
        journal_.endpoint = endpoint;
        return true;
    }

    bool step(const gpr::Coord& center, const gpr::Coord& orientation,
              const Eigen::VectorXd& gradient, double separation,
              const Eigen::MatrixXd& physical, std::size_t memory,
              const Evaluator& evaluate,
              const gpr::Observation* initial_endpoint, gpr::Coord& rotated,
              gpr::Observation& endpoint)
    {
        if (!problem_ok(center, gradient, separation, physical)) return false;
        const bool same_problem =
            solver_ && separation_ == separation && equal(center_, center) &&
            equal(gradient_, gradient) && equal(physical_, physical);
        Eigen::VectorXd axis;
        if (same_problem && equal(orientation, accepted_orientation_)) {
            // The accepted reduced coordinate belongs to the solver state.
            // A Cartesian round trip must not introduce an external secant.
            axis = accepted_axis_;
        } else {
            if (orientation.rows() != 1 ||
                orientation.cols() != center.cols() || !orientation.allFinite())
                return false;
            axis = physical.transpose() * orientation.row(0).transpose();
            const double norm = axis.norm();
            if (!(norm > 0.0) || !std::isfinite(norm)) return false;
            axis /= norm;
        }
        if (!same_problem) {
            // The seed is this problem's first image. It is installed
            // only together with a step that is accepted in full.
            gpr::Observation seed;
            seed.R = placed(center, separation, physical, axis);
            if (initial_endpoint && initial_endpoint->R.isApprox(seed.R)) {
                seed = *initial_endpoint;
            } else if (!evaluate(seed)) {
                return false;
            }
            const Checkpoint saved = capture();
            if (!start(center, gradient, separation, physical, memory, seed))
                return false;
            if (!accept_step(std::move(axis), evaluate, rotated, endpoint)) {
                restore(saved);
                return false;
            }
            return true;
        }
        if (!accept_step(std::move(axis), evaluate, rotated, endpoint)) {
            rebuild();
            return false;
        }
        return true;
    }

private:
    using SolverPtr =
        std::unique_ptr<rgmin_solver_t, decltype(&rgmin_solver_free)>;

    // One accepted rgmin evaluation. Replayed to rebuild a solver, because
    // a refused trial still makes rgmin_solver_step_fg drop the pairs and
    // return success, and the C API has no checkpoint of that session.
    struct Call {
        Eigen::VectorXd x;
        double value = 0.0;
        Eigen::VectorXd gradient;
    };
    struct StepLog {
        Eigen::VectorXd axis;
        std::vector<Call> calls;
    };
    struct Journal {
        bool engaged = false;
        std::size_t memory = 0;
        bool have_previous = false;
        gpr::Observation previous;
        gpr::Observation endpoint;
        std::vector<StepLog> steps;
    };
    struct Checkpoint {
        gpr::Coord center;
        Eigen::VectorXd gradient;
        Eigen::MatrixXd physical;
        double separation = 0.0;
        gpr::Observation reference;
        gpr::Observation accepted;
        Eigen::VectorXd accepted_axis;
        gpr::Coord accepted_orientation;
        Journal journal;
    };

    template <class A, class B>
    static bool equal(const A& a, const B& b)
    {
        return a.rows() == b.rows() && a.cols() == b.cols() &&
               (a.array() == b.array()).all();
    }

    static bool problem_ok(const gpr::Coord& center,
                           const Eigen::VectorXd& gradient, double separation,
                           const Eigen::MatrixXd& physical)
    {
        return center.rows() == 1 && center.cols() > 0 && center.allFinite() &&
               gradient.size() == center.cols() && gradient.allFinite() &&
               separation > 0.0 && std::isfinite(separation) &&
               physical.rows() == center.cols() && physical.cols() > 0 &&
               physical.allFinite();
    }

    static bool valid_image(const gpr::Coord& center,
                            const gpr::Observation& image)
    {
        return image.R.rows() == 1 && image.R.cols() == center.cols() &&
               image.R.allFinite() && image.G.rows() == 1 &&
               image.G.cols() == center.cols() && image.G.allFinite() &&
               image.E.rows() == 1 && image.E.cols() == 1 &&
               image.E.allFinite();
    }

    static gpr::Coord placed(const gpr::Coord& center, double separation,
                             const Eigen::MatrixXd& physical,
                             const Eigen::VectorXd& axis)
    {
        return center + separation * (physical * axis).transpose();
    }

    // The endpoint has to be the image at separation along some unit reduced
    // coordinate. A shifted or non-finite position is not this problem's seed.
    static bool on_trial_sphere(const gpr::Coord& center, double separation,
                                const Eigen::MatrixXd& physical,
                                const gpr::Observation& endpoint)
    {
        const Eigen::VectorXd displacement =
            (endpoint.R - center).row(0).transpose();
        if (!displacement.allFinite()) return false;
        Eigen::VectorXd reduced = physical.transpose() * displacement;
        const double norm = reduced.norm();
        if (!(norm > 0.0) || !std::isfinite(norm)) return false;
        reduced /= norm;
        return placed(center, separation, physical, reduced)
            .isApprox(endpoint.R, 1e-6);
    }

    static void push_initial_pair(rgmin_solver_t* solver,
                                  const gpr::Coord& center,
                                  const Eigen::VectorXd& gradient,
                                  double separation,
                                  const Eigen::MatrixXd& physical,
                                  const gpr::Observation& endpoint,
                                  const gpr::Observation& previous)
    {
        const Eigen::VectorXd old_axis =
            (physical.transpose() * (previous.R - center).row(0).transpose())
                .normalized();
        const Eigen::VectorXd axis =
            (physical.transpose() * (endpoint.R - center).row(0).transpose())
                .normalized();
        Eigen::VectorXd old_gradient =
            physical.transpose() * (previous.G.row(0).transpose() - gradient) /
            separation;
        Eigen::VectorXd new_gradient =
            physical.transpose() * (endpoint.G.row(0).transpose() - gradient) /
            separation;
        old_gradient -= old_axis.dot(old_gradient) * old_axis;
        new_gradient -= axis.dot(new_gradient) * axis;
        Eigen::VectorXd displacement = axis - old_axis;
        displacement -= axis.dot(displacement) * axis;
        const Eigen::VectorXd change =
            new_gradient - old_gradient + axis.dot(old_gradient) * axis;
        rgmin_solver_push_pair(solver, displacement.data(), change.data(),
                               axis.size());
    }

    gpr::Coord geometry(const Eigen::VectorXd& axis) const
    {
        return placed(center_, separation_, physical_, axis);
    }

    bool valid(const gpr::Observation& image) const
    {
        return valid_image(center_, image);
    }

    static SolverPtr make_solver(std::size_t memory, Eigen::Index dim)
    {
        rgmin_control_t control{};
        control.maxiter = 1;
        control.gtol = 0.0;
        control.istep = 1.0;
        control.memory = memory;
        SolverPtr solver{rgmin_solver_create(RGMIN_LBFGS, &control, dim),
                         rgmin_solver_free};
        if (!solver) return solver;
        rgmin_solver_set_manifold(solver.get(), RGMIN_MANIFOLD_SPHERE);
        rgmin_solver_set_accept(solver.get(), RGMIN_ACCEPT_ENERGY);
        return solver;
    }

    Checkpoint capture() const
    {
        return Checkpoint{
            center_,    gradient_, physical_,      separation_,
            reference_, accepted_, accepted_axis_, accepted_orientation_,
            journal_};
    }

    void restore(const Checkpoint& saved)
    {
        center_ = saved.center;
        gradient_ = saved.gradient;
        physical_ = saved.physical;
        separation_ = saved.separation;
        reference_ = saved.reference;
        accepted_ = saved.accepted;
        accepted_axis_ = saved.accepted_axis;
        accepted_orientation_ = saved.accepted_orientation;
        journal_ = saved.journal;
        rebuild();
    }

    // Replace solver_ with one built only from accepted steps. The refused
    // attempt is not part of that record.
    bool rebuild()
    {
        if (!journal_.engaged) {
            solver_.reset();
            return true;
        }
        SolverPtr solver = make_solver(journal_.memory, physical_.cols());
        if (!solver) return false;
        if (journal_.have_previous)
            push_initial_pair(solver.get(), center_, gradient_, separation_,
                              physical_, journal_.endpoint, journal_.previous);
        for (const StepLog& step: journal_.steps) {
            if (!replay(solver.get(), step)) return false;
        }
        solver_ = std::move(solver);
        return true;
    }

    bool replay(rgmin_solver_t* solver, const StepLog& step)
    {
        struct Replay {
            const std::vector<Call>* calls = nullptr;
            std::size_t index = 0;
            bool matched = true;
        } replay{&step.calls, 0, true};
        const auto callback = [](void* user, const DLManagedTensorVersioned* x,
                                 double* value,
                                 DLManagedTensorVersioned* g) noexcept {
            auto& played = *static_cast<Replay*>(user);
            try {
                if (!x || !g || !value || !played.calls ||
                    played.index >= played.calls->size()) {
                    played.matched = false;
                    return RGMIN_INTERNAL_ERROR;
                }
                const Call& call = (*played.calls)[played.index];
                const Eigen::Index n = call.x.size();
                const auto* xp = reinterpret_cast<const double*>(
                    static_cast<const uint8_t*>(x->dl_tensor.data) +
                    x->dl_tensor.byte_offset);
                auto* gp = reinterpret_cast<double*>(
                    static_cast<uint8_t*>(g->dl_tensor.data) +
                    g->dl_tensor.byte_offset);
                if (call.gradient.size() != n) {
                    played.matched = false;
                    return RGMIN_INTERNAL_ERROR;
                }
                for (Eigen::Index i = 0; i < n; ++i) {
                    if (xp[i] != call.x[i]) {
                        played.matched = false;
                        return RGMIN_INTERNAL_ERROR;
                    }
                }
                *value = call.value;
                for (Eigen::Index i = 0; i < n; ++i)
                    gp[i] = call.gradient[i];
                ++played.index;
                return RGMIN_SUCCESS;
            } catch (...) {
                played.matched = false;
                return RGMIN_INTERNAL_ERROR;
            }
        };
        Eigen::VectorXd axis = step.axis;
        using Tensor = std::unique_ptr<DLManagedTensorVersioned,
                                       decltype(&rgmin_tensor_free)>;
        Tensor tensor(rgmin_tensor_borrow_cpu_f64(axis.data(), axis.size()),
                      rgmin_tensor_free);
        rgmin_report_t report{};
        if (!tensor ||
            rgmin_solver_step_fg(solver, callback, &replay, tensor.get(),
                                 &report) != RGMIN_SUCCESS ||
            !replay.matched || replay.index != step.calls.size() ||
            !axis.allFinite())
            return false;
        return true;
    }

    bool accept_step(Eigen::VectorXd axis, const Evaluator& evaluate,
                     gpr::Coord& rotated, gpr::Observation& endpoint)
    {
        StepLog log;
        log.axis = axis;
        struct Context {
            SphereRotation& rotation;
            const Evaluator& evaluate;
            gpr::Observation last;
            std::vector<Call> calls;
            bool failed = false;
        } context{*this, evaluate, accepted_, {}, false};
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
                const Eigen::Index n = state.physical_.cols();
                const Eigen::Map<const Eigen::VectorXd> u(xp, n);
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
                Eigen::Map<Eigen::VectorXd> output(gp, n);
                output = state.physical_.transpose() *
                         (image.G.row(0).transpose() - state.gradient_) /
                         state.separation_;
                Call call;
                call.x = u;
                call.value = *value;
                call.gradient = output;
                ctx.calls.push_back(std::move(call));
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
        if (!solver_ || !tensor ||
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
        log.calls = std::move(context.calls);
        journal_.steps.push_back(std::move(log));
        return true;
    }

    SolverPtr solver_{nullptr, rgmin_solver_free};
    Journal journal_;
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
