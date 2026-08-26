// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_DEST_FIRE_ENGINE_H_
#define GPR_NEB_DEST_FIRE_ENGINE_H_

#ifdef USE_RGMIN

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "USE_RGMIN requires dest rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <cstdint>
#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <vector>

#include "GPNEB.h"

namespace gpr {
namespace neb {
namespace detail {

/// BandRelaxationEngine over dest rgmin FIRE2.
///
/// The NEB force is not a gradient of a potential, so dest takes the
/// clipped step (Accept::None). Dest trial x and the dest displacement
/// both go through GlobalLBFGSObjective::stepPositions so host
/// retraction stays on the host. This is the first-order replacement
/// for InternalLbfgsEngine / DestLbfgsEngine: eOn's band default is
/// FIRE. Production gpNEB constructs DestLbfgsEngine when USE_RGMIN;
/// select this engine at the BandRelaxationEngine seam.
class DestFireEngine final : public BandRelaxationEngine {
public:
    DestFireEngine() = default;
    ~DestFireEngine() override { release(); }

    DestFireEngine(const DestFireEngine&) = delete;
    DestFireEngine& operator=(const DestFireEngine&) = delete;

    void reset() override
    {
        iteration_ = 0;
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
    }

    bool step(GlobalLBFGSObjective& objective, double max_move,
              std::optional<double> = std::nullopt) override
    {
        Eigen::VectorXd pos = objective.positions();
        if (pos.size() <= 0) return false;
        ensure(static_cast<std::size_t>(pos.size()));
        if (solver_ == nullptr) return false;

        std::vector<double> buf(static_cast<std::size_t>(pos.size()));
        Eigen::Map<Eigen::VectorXd>(buf.data(), pos.size()) = pos;
        DLManagedTensorVersioned* xt =
            rgmin_tensor_borrow_cpu_f64(buf.data(), buf.size());
        if (xt == nullptr) return false;

        rgmin_solver_set_maxmove(solver_, 0.0);
        rgmin_solver_set_atom_maxmove(solver_,
                                    max_move > 0.0 ? max_move : 0.0);
        rgmin_solver_set_accept(solver_, RGMIN_ACCEPT_NONE);

        StepCtx ctx{&objective};
        rgmin_report_t report{};
        const rgmin_status_t st = rgmin_solver_step_fg(
            solver_, &stepEvalGrad, &ctx, xt, &report);
        rgmin_tensor_free(xt);
        if (st != RGMIN_SUCCESS || !std::isfinite(report.value)) {
            objective.setPositions(pos);
            return false;
        }
        const Eigen::VectorXd dest_x =
            Eigen::Map<Eigen::VectorXd>(buf.data(), pos.size());
        if (!dest_x.allFinite()) {
            objective.setPositions(pos);
            return false;
        }
        objective.setPositions(objective.stepPositions(pos, dest_x - pos));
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
    struct StepCtx {
        GlobalLBFGSObjective* objective = nullptr;
    };

    static bool applyX(GlobalLBFGSObjective* obj,
                       const DLManagedTensorVersioned* x)
    {
        if (obj == nullptr || x == nullptr || x->dl_tensor.shape == nullptr) {
            return false;
        }
        const int64_t n = x->dl_tensor.shape[0];
        if (n <= 0) return false;
        const auto* p = reinterpret_cast<const double*>(
            static_cast<const uint8_t*>(x->dl_tensor.data) +
            static_cast<std::size_t>(x->dl_tensor.byte_offset));
        const Eigen::Map<const Eigen::VectorXd> dest_x(
            p, static_cast<Eigen::Index>(n));
        if (!dest_x.allFinite()) return false;
        const Eigen::VectorXd current = obj->positions();
        if (dest_x.size() != current.size()) return false;
        if (current.isApprox(dest_x)) return obj->refresh(false);
        const Eigen::VectorXd next =
            obj->stepPositions(current, dest_x - current);
        if (!next.allFinite() || next.size() != current.size()) {
            return false;
        }
        obj->setPositions(next);
        if (!obj->refresh(false)) {
            obj->setPositions(current);
            (void)obj->refresh(false);
            return false;
        }
        return true;
    }

    static rgmin_status_t stepEvalGrad(void* user,
                                     const DLManagedTensorVersioned* x,
                                     double* value_out,
                                     DLManagedTensorVersioned* grad_out)
    {
        auto* ctx = static_cast<StepCtx*>(user);
        if (!applyX(ctx->objective, x)) return RGMIN_INTERNAL_ERROR;
        *value_out = 0.0;
        const Eigen::VectorXd g = -ctx->objective->force();
        auto* gp = reinterpret_cast<double*>(
            static_cast<uint8_t*>(grad_out->dl_tensor.data) +
            static_cast<std::size_t>(grad_out->dl_tensor.byte_offset));
        Eigen::Map<Eigen::VectorXd>(gp, g.size()) = g;
        return RGMIN_SUCCESS;
    }

    void release()
    {
        if (solver_ != nullptr) {
            rgmin_solver_free(solver_);
            solver_ = nullptr;
            dim_ = 0;
        }
    }

    void ensure(std::size_t dim)
    {
        if (solver_ != nullptr && dim_ == dim) return;
        release();
        rgmin_control_t ctrl{};
        ctrl.maxiter = 1;
        ctrl.gtol = 0.0;
        ctrl.istep = 1.0;
        ctrl.memory = 0;
        ctrl.maxmove = 0.0;
        solver_ = rgmin_solver_create(RGMIN_FIRE2, &ctrl, dim);
        dim_ = dim;
    }

    rgmin_solver_t* solver_ = nullptr;
    std::size_t dim_ = 0;
    int iteration_ = 0;
};

}  // namespace detail
}  // namespace neb
}  // namespace gpr

#endif /* USE_RGMIN */
#endif /* GPR_NEB_DEST_FIRE_ENGINE_H_ */
