// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPRIDGEIZATION_RGMIN_STEP_H_
#define GPRIDGEIZATION_RGMIN_STEP_H_

namespace gpr {
namespace optim {
class RgminStep;
}
}  // namespace gpr

#include <rgmin.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../ml/RgminAbi.h"

namespace gpr {
namespace optim {

/// One bounded quasi-Newton step from a persistent rgmin session.
///
/// The removed in-tree LBFGS returned a direction from its own two-loop
/// and the caller applied it as the step, rescaling afterwards only when
/// the result was longer than max_step_length. Nothing bounded a step
/// that was shorter than that but wrong, and a non-finite direction
/// reached the geometry before anything checked it.
///
/// The caller owns the curvature pairs. A dimer supplies one gradient
/// per outer iteration, and a stepping entry that evaluates a trial
/// point is handed that same frozen gradient, so it records y = 0 and
/// the two-loop degenerates. push_pair takes the pair the caller
/// already knows from its own previous outer, and search_direction
/// returns d = -H g without evaluating anything.
class RgminStep {
public:
    /// The function whose gradient a step is taken from. A curvature pair
    /// (s, y) is a secant of one function, so a pair whose two gradients come
    /// from different objectives, such as the surrogate and an exact oracle
    /// evaluation, describes neither. The history is dropped instead.
    /// Unspecified is its own objective: callers that never name one keep a
    /// single history.
    enum class Objective : int { Unspecified = 0, Surrogate = 1, Exact = 2 };

    /// One curvature pair the session was given, with the objectives of the
    /// gradient it started from and the one it ended at.
    struct PairRecord {
        Objective from;
        Objective to;
    };

    /// Receives a PairRecord for every pair pushed on this thread while it is
    /// set. For tests; null in production.
    static std::vector<PairRecord>*& pairTrace() noexcept
    {
        thread_local std::vector<PairRecord>* trace = nullptr;
        return trace;
    }

    RgminStep() = default;
    ~RgminStep()
    {
        release();
    }
    RgminStep(const RgminStep&) = delete;
    RgminStep& operator=(const RgminStep&) = delete;

    /// Drop the curvature history; the next step starts from steepest
    /// descent.
    void forget()
    {
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
        resetHistory();
    }

    /// @brief Use the step policy of the published OTGPD dimer.
    ///
    /// The history holds @p memory pairs, the caller clips after the rigid
    /// projection, and a clipped step drops the history. Zero restores the
    /// default policy.
    void setOtgpdPolicy(std::size_t memory)
    {
        release();
        otgpd_policy_ = memory > 0;
        memory_ = memory > 0 ? memory : 20;
    }
    [[nodiscard]] bool otgpdPolicy() const noexcept
    {
        return otgpd_policy_;
    }

    [[nodiscard]] bool ready() const noexcept
    {
        return solver_ != nullptr;
    }

    /// Curvature pairs the session currently holds.
    [[nodiscard]] std::size_t pairCount() const noexcept
    {
        return solver_ != nullptr ? rgmin_solver_pair_count(solver_) : 0;
    }

    /// x is the geometry, read and written in place: an L-BFGS history
    /// is built from successive iterates, so restarting x at a fixed
    /// point would pair curvature across unrelated geometries.
    ///
    /// `max_move` bounds the norm of the displacement, matching what
    /// the dimer's max_step_length means; a per-atom bound lets the
    /// total exceed it. Non-positive leaves it unbounded.
    ///
    /// Returns false and leaves x untouched when the session refuses
    /// the step, so the caller can fall back rather than propagate a
    /// non-finite geometry.
    /// One bounded quasi-Newton step from the gradient at x.
    ///
    /// x is the geometry, read and written in place. `empty_scale`
    /// scales the first step taken on empty memory, where the two-loop
    /// is plain steepest descent: an unscaled -g overshoots the move
    /// bound on every outer and the search cycles instead of settling.
    ///
    /// Returns false and leaves x untouched when the direction is
    /// unusable, so the caller falls back rather than propagating a
    /// non-finite geometry. A refusal after this call pushed a pair
    /// forgets the whole session: rgmin cannot pop a single pair, so every
    /// stored pair and the previous-point anchor are cleared and the next
    /// step starts from empty memory.
    ///
    /// `objective` names the function `gradient` belongs to. When it differs
    /// from the objective of the previous step the curvature history is
    /// dropped and no pair is formed, so the history only ever holds pairs
    /// whose two gradients are of one objective.
    bool step(Eigen::VectorXd& x, const Eigen::VectorXd& gradient,
              double max_move, double empty_scale,
              Objective objective = Objective::Unspecified)
    {
        if (x.size() <= 0 || gradient.size() != x.size()) return false;
        if (!x.allFinite() || !gradient.allFinite()) return false;
        ensure(static_cast<std::size_t>(x.size()));
        if (solver_ == nullptr) return false;
        const std::size_t n = static_cast<std::size_t>(x.size());

        if (have_previous_ && previous_objective_ != objective) forget();

        // The pair from the caller's own previous outer. Recording it
        // here rather than letting the session evaluate for it is what
        // keeps a frozen gradient from writing y = 0. A step that is
        // not applied forgets the whole session: every stored pair is
        // cleared, not only the pair just pushed, and the previous-point
        // anchor is cleared with them. Otherwise a retry pushes the
        // same (s, y) and two-loops a step the caller did not take.
        bool pushed_pair = false;
        if (have_previous_) {
            const Eigen::VectorXd s_vec = x - previous_x_;
            const Eigen::VectorXd y_vec = gradient - previous_g_;
            const double sy = s_vec.dot(y_vec);
            const double s_norm = s_vec.stableNorm();
            const double y_norm = y_vec.stableNorm();
            const double relative = 1.0e-8 * s_norm * y_norm;
            if (s_vec.allFinite() && y_vec.allFinite() && std::isfinite(sy) &&
                std::isfinite(s_norm) && std::isfinite(y_norm) && sy > 0.0 &&
                sy > relative) {
                rgmin_solver_push_pair(solver_, s_vec.data(), y_vec.data(), n);
                pushed_pair = true;
                if (auto* trace = pairTrace()) {
                    trace->push_back({previous_objective_, objective});
                }
            }
        }

        const auto refuse = [&]() {
            if (pushed_pair) forget();
            return false;
        };

        Eigen::VectorXd direction(x.size());
        const rgmin_status_t st = rgmin_solver_search_direction(
            solver_, gradient.data(), direction.data(), n);
        if (st != RGMIN_SUCCESS || !direction.allFinite()) return refuse();

        if (rgmin_solver_pair_count(solver_) == 0) {
            if (!(empty_scale > 0.0) || !std::isfinite(empty_scale))
                return refuse();
            direction *= empty_scale;
        }

        // norm() squares each entry, so a finite component near 1e308
        // has an infinite length. The length itself is finite; the sum
        // with x is what can overflow.
        const double length = direction.stableNorm();
        if (!std::isfinite(length) || !(length > 0.0)) return refuse();
        if (max_move > 0.0 && length > max_move) {
            direction *= max_move / length;
        }

        // Finite addends can still overflow. Refuse before x or the
        // anchor is written, so the caller keeps the point it offered.
        const Eigen::VectorXd stepped = x + direction;
        if (!stepped.allFinite()) return refuse();

        previous_x_ = x;
        previous_g_ = gradient;
        previous_objective_ = objective;
        have_previous_ = true;
        x = stepped;
        return true;
    }

private:
    void ensure(std::size_t n)
    {
        if (solver_ != nullptr && n_ == n) return;
        release();
        rgmin_control_t ctrl{};
        ctrl.maxiter = 1;
        ctrl.gtol = 0.0;
        ctrl.istep = 1.0;
        ctrl.memory = memory_;
        ::gpr::rgmin_abi::requireCompatibleLibrary();
        solver_ = rgmin_solver_create(RGMIN_LBFGS, &ctrl, n);
        if (solver_ == nullptr) return;
        // The caller bounds the Cartesian step by max_move, so clear the
        // per-atom cap that rgmin installs on a Cartesian session by default.
        rgmin_solver_set_atom_maxmove(solver_, 0.0);
        n_ = n;
    }

    void release()
    {
        if (solver_ != nullptr) {
            rgmin_solver_free(solver_);
            solver_ = nullptr;
        }
        n_ = 0;
        resetHistory();
    }

    void resetHistory()
    {
        have_previous_ = false;
        previous_x_.resize(0);
        previous_g_.resize(0);
        previous_objective_ = Objective::Unspecified;
    }

    rgmin_solver_t* solver_ = nullptr;
    std::size_t n_ = 0;
    std::size_t memory_ = 20;
    bool otgpd_policy_ = false;
    Eigen::VectorXd previous_x_;
    Eigen::VectorXd previous_g_;
    Objective previous_objective_ = Objective::Unspecified;
    bool have_previous_ = false;
};

}  // namespace optim
}  // namespace gpr

#endif  // GPRIDGEIZATION_RGMIN_STEP_H_
