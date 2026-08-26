// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_NEB_DEST_LBFGS_ENGINE_H_
#define GPR_NEB_DEST_LBFGS_ENGINE_H_

#ifdef USE_RGMIN

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "USE_RGMIN requires dest rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>

#include "GPNEB.h"

namespace gpr {
namespace neb {
namespace detail {

/// BandRelaxationEngine over dest RGMIN_LBFGS two-loop.
/// dest search_direction produces d = -H g. Host stepPositions
/// applies the dest-atom-clipped displacement so geodesic /
/// inactive-image / min-distance retraction stay on the host.
/// The next outer pushes s = x+ - x and y = g+ - g at that
/// host-retracted geometry; dest never records a dest-trial s
/// against a retracted y. Host GlobalLBFGSOptions angle_reset
/// and distance_reset clear dest history and fall back to a
/// host inverse-curvature force step, matching
/// InternalLbfgsEngine. Production gpNEB constructs this
/// engine when USE_RGMIN.
class DestLbfgsEngine final : public BandRelaxationEngine {
public:
    explicit DestLbfgsEngine(std::size_t memory = 20)
        : memory_(memory == 0 ? 20 : memory)
    {
        options_.memory = static_cast<int>(memory_);
    }
    explicit DestLbfgsEngine(GlobalLBFGSOptions options)
        : options_(options),
          memory_(options.memory > 0 ? static_cast<std::size_t>(options.memory)
                                     : 20)
    {
    }
    ~DestLbfgsEngine() override { release(); }

    DestLbfgsEngine(const DestLbfgsEngine&) = delete;
    DestLbfgsEngine& operator=(const DestLbfgsEngine&) = delete;

    void reset() override
    {
        iteration_ = 0;
        clearHostPair();
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
    }

    bool step(GlobalLBFGSObjective& objective, double max_move,
              std::optional<double> = std::nullopt) override
    {
        if (!objective.refresh(false)) return false;
        const Eigen::VectorXd pos = objective.positions();
        if (pos.size() <= 0) return false;
        const Eigen::VectorXd force = objective.force();
        if (force.size() != pos.size() || !pos.allFinite() ||
            !force.allFinite()) {
            return false;
        }
        ensure(static_cast<std::size_t>(pos.size()));
        if (solver_ == nullptr) return false;

        const Eigen::VectorXd grad = -force;
        const std::size_t n = static_cast<std::size_t>(pos.size());
        if (have_previous_ && previous_x_.size() == pos.size() &&
            previous_g_.size() == grad.size()) {
            const Eigen::VectorXd s = objective.difference(pos, previous_x_);
            const Eigen::VectorXd y = grad - previous_g_;
            if (s.size() == pos.size() && y.size() == pos.size() &&
                s.allFinite() && y.allFinite()) {
                (void)rgmin_solver_push_pair(solver_, s.data(), y.data(), n);
            }
        }

        Eigen::VectorXd dir(pos.size());
        const rgmin_status_t st = rgmin_solver_search_direction(
            solver_, grad.data(), dir.data(), n);
        if (st != RGMIN_SUCCESS || !dir.allFinite()) return false;
        applyHostResets(objective, force, max_move, dir);
        if (!dir.allFinite()) return false;
        dir = clipAtomMaxmove(dir, max_move);
        if (!dir.allFinite()) return false;

        previous_x_ = pos;
        previous_g_ = grad;
        have_previous_ = true;

        const Eigen::VectorXd next = objective.stepPositions(pos, dir);
        if (!next.allFinite() || next.size() != pos.size()) {
            clearHostPair();
            return false;
        }
        objective.setPositions(next);
        if (!objective.refresh(false)) {
            objective.setPositions(pos);
            (void)objective.refresh(false);
            clearHostPair();
            return false;
        }
        ++iteration_;
        return true;
    }

    void rebuildSketchedH0(
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>&,
        int) override
    {
    }
    void setCurvatureExclusion(Eigen::Index, Eigen::Index) noexcept override {}
    [[nodiscard]] int iteration() const override { return iteration_; }
    [[nodiscard]] int historySize() const override { return 0; }
    [[nodiscard]] double lastCurvatureDot() const override { return 0.0; }
    [[nodiscard]] double lastCurvatureScale() const override { return 0.0; }

private:
    /// dest scale_step_atom: scale the whole step so the largest
    /// per-atom (or leftover) displacement is at most cap.
    static Eigen::VectorXd clipAtomMaxmove(const Eigen::VectorXd& step,
                                           double cap)
    {
        if (!(cap > 0.0) || !std::isfinite(cap)) return step;
        const Eigen::Index n = step.size();
        double max_atom = 0.0;
        Eigen::Index i = 0;
        while (i + 3 <= n) {
            max_atom = std::max(max_atom, step.segment<3>(i).norm());
            i += 3;
        }
        if (i < n) max_atom = std::max(max_atom, step.tail(n - i).norm());
        if (max_atom > cap && max_atom > 0.0) return step * (cap / max_atom);
        return step;
    }

    /// Internal getStep distance-resets a proposal that hits
    /// max_move and angle-resets a >90 deg force/proposal pair.
    /// dest search_direction plus clipAtomMaxmove do not drop dest
    /// pairs on those host conditions; apply the same host guards
    /// here and forget dest history before the inverse-curvature
    /// force fallback.
    void applyHostResets(const GlobalLBFGSObjective& objective,
                         const Eigen::VectorXd& force, double max_move,
                         Eigen::VectorXd& dir)
    {
        const double proposed_motion = objective.maxMotion(dir);
        bool reset = false;
        if (options_.distance_reset && max_move > 0.0 &&
            std::isfinite(max_move) && std::isfinite(proposed_motion) &&
            proposed_motion >= max_move) {
            reset = true;
        }
        const double proposed_norm = dir.norm();
        const double force_norm = force.norm();
        if (!reset && proposed_norm > 0.0 && force_norm > 0.0 &&
            options_.angle_reset) {
            double cos_angle = dir.dot(force) / (proposed_norm * force_norm);
            cos_angle = std::clamp(cos_angle, -1.0, 1.0);
            constexpr double pi = 3.14159265358979323846;
            const double angle = std::acos(cos_angle) * 180.0 / pi;
            if (angle > 90.0) reset = true;
        }
        if (!reset) return;
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
        double H0 = options_.inverse_curvature;
        if (!(H0 > 0.0) || !std::isfinite(H0)) H0 = 0.01;
        dir = H0 * force;
    }

    void clearHostPair()
    {
        have_previous_ = false;
        previous_x_.resize(0);
        previous_g_.resize(0);
    }

    void release()
    {
        if (solver_ != nullptr) {
            rgmin_solver_free(solver_);
            solver_ = nullptr;
            dim_ = 0;
        }
        clearHostPair();
    }

    void ensure(std::size_t dim)
    {
        if (solver_ != nullptr && dim_ == dim) return;
        release();
        rgmin_control_t ctrl{};
        ctrl.maxiter = 1;
        ctrl.gtol = 0.0;
        ctrl.istep = 1.0;
        ctrl.memory = memory_ == 0 ? 20 : memory_;
        ctrl.maxmove = 0.0;
        solver_ = rgmin_solver_create(RGMIN_LBFGS, &ctrl, dim);
        dim_ = dim;
    }

    rgmin_solver_t* solver_ = nullptr;
    GlobalLBFGSOptions options_{};
    std::size_t dim_ = 0;
    std::size_t memory_ = 20;
    int iteration_ = 0;
    Eigen::VectorXd previous_x_;
    Eigen::VectorXd previous_g_;
    bool have_previous_ = false;
};

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif /* USE_RGMIN */
#endif /* GPR_NEB_DEST_LBFGS_ENGINE_H_ */
