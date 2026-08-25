// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_OPTIMIZATION_RGMIN_STEP_H_
#define GPR_OPTIMIZATION_RGMIN_STEP_H_

#ifdef USE_RGMIN

#include <rgmin.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace gpr {
namespace optim {

/// One bounded quasi-Newton step from a persistent rgmin session.
///
/// The in-tree LBFGS returns a direction from its own two-loop and the
/// caller applies it as the step, rescaling afterwards only when the
/// result is longer than max_step_length. Nothing bounds a step that is
/// shorter than that but wrong, and a non-finite direction reaches the
/// geometry before anything checks it.
///
/// The session is given a real evaluator and accepts on energy. A
/// bounded step with acceptance off takes the clipped two-loop step
/// every time, and a step clipped to a fixed length cannot shrink as
/// the gradient falls: driven that way on a quadratic bowl the iterate
/// oscillates at the clip radius and never converges, while the same
/// solver with true values reaches the minimum in 26 iterations. The
/// evaluator walks the surrogate, so the retries a line search asks for
/// cost model evaluations rather than oracle calls.
class RgminStep {
public:
    /// Evaluate the objective and its gradient at a trial geometry.
    /// Returning false marks the point unusable and the step is refused.
    using Evaluator = std::function<bool(const Eigen::VectorXd& x,
                                         double& value,
                                         Eigen::VectorXd& gradient)>;

    RgminStep() = default;
    ~RgminStep() { release(); }
    RgminStep(const RgminStep&) = delete;
    RgminStep& operator=(const RgminStep&) = delete;

    /// Drop the curvature history; the next step starts from steepest
    /// descent.
    void forget()
    {
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
    }

    [[nodiscard]] bool ready() const noexcept { return solver_ != nullptr; }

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
    bool step(Eigen::VectorXd& x, const Evaluator& evaluate, double max_move)
    {
        if (x.size() <= 0 || !evaluate || !x.allFinite()) return false;
        ensure(static_cast<std::size_t>(x.size()));
        if (solver_ == nullptr) return false;

        std::vector<double> buf(static_cast<std::size_t>(x.size()));
        Eigen::Map<Eigen::VectorXd>(buf.data(), x.size()) = x;
        DLManagedTensorVersioned* xt =
            rgmin_tensor_borrow_cpu_f64(buf.data(), buf.size());
        if (xt == nullptr) return false;

        rgmin_solver_set_maxmove(solver_, max_move > 0.0 ? max_move : 0.0);
        rgmin_solver_set_atom_maxmove(solver_, 0.0);
        rgmin_solver_set_accept(solver_, RGMIN_ACCEPT_ENERGY);

        Ctx ctx{&evaluate, x.size(), true};
        rgmin_report_t report{};
        const rgmin_status_t st =
            rgmin_solver_step_fg(solver_, &evalGrad, &ctx, xt, &report);
        rgmin_tensor_free(xt);
        if (st != RGMIN_SUCCESS || !ctx.ok) return false;

        Eigen::Map<Eigen::VectorXd> out(buf.data(), x.size());
        if (!out.allFinite()) return false;
        x = out;
        return true;
    }

private:
    struct Ctx {
        const Evaluator* evaluate;
        Eigen::Index n;
        bool ok;
    };

    static rgmin_status_t evalGrad(void* user,
                                   const DLManagedTensorVersioned* xin,
                                   double* value_out,
                                   DLManagedTensorVersioned* grad_out)
    {
        auto* ctx = static_cast<Ctx*>(user);
        if (ctx == nullptr || ctx->evaluate == nullptr || xin == nullptr ||
            grad_out == nullptr) {
            return RGMIN_INTERNAL_ERROR;
        }
        const auto* xp = reinterpret_cast<const double*>(
            static_cast<const uint8_t*>(xin->dl_tensor.data) +
            static_cast<std::size_t>(xin->dl_tensor.byte_offset));
        Eigen::Map<const Eigen::VectorXd> trial(xp, ctx->n);

        double value = 0.0;
        Eigen::VectorXd gradient;
        if (!(*ctx->evaluate)(trial, value, gradient) ||
            gradient.size() != ctx->n || !gradient.allFinite() ||
            !std::isfinite(value)) {
            ctx->ok = false;
            return RGMIN_INTERNAL_ERROR;
        }
        if (value_out != nullptr) *value_out = value;
        auto* gp = reinterpret_cast<double*>(
            static_cast<uint8_t*>(grad_out->dl_tensor.data) +
            static_cast<std::size_t>(grad_out->dl_tensor.byte_offset));
        Eigen::Map<Eigen::VectorXd>(gp, ctx->n) = gradient;
        return RGMIN_SUCCESS;
    }

    void ensure(std::size_t n)
    {
        if (solver_ != nullptr && n_ == n) return;
        release();
        rgmin_control_t ctrl{};
        ctrl.maxiter = 1;
        ctrl.gtol = 0.0;
        ctrl.istep = 1.0;
        ctrl.memory = memory_;
        solver_ = rgmin_solver_create(RGMIN_LBFGS, &ctrl, n);
        n_ = n;
    }

    void release()
    {
        if (solver_ != nullptr) {
            rgmin_solver_free(solver_);
            solver_ = nullptr;
        }
        n_ = 0;
    }

    rgmin_solver_t* solver_ = nullptr;
    std::size_t n_ = 0;
    std::size_t memory_ = 20;
};

}  // namespace optim
}  // namespace gpr

#endif /* USE_RGMIN */

#endif  // GPR_OPTIMIZATION_RGMIN_STEP_H_
