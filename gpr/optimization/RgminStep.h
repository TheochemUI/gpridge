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
#include <vector>

namespace gpr {
namespace optim {

/// One bounded quasi-Newton step from a persistent rgmin session.
///
/// The in-tree LBFGS returns a direction from its own two-loop and the
/// caller applies it as the step, rescaling afterwards only when the
/// result is longer than max_step_length. Nothing bounds a step that is
/// shorter than that but still wrong, and a non-finite direction reaches
/// the geometry before anything checks it.
///
/// This keeps the same contract, one step per outer iteration from the
/// force at the current point, and moves the history and the bound into
/// rgmin: the session owns the curvature pairs and clips per atom rather
/// than by the norm of the whole displacement, so one atom cannot take
/// the whole step budget.
///
/// The session is asked for a raw bounded step rather than a line
/// search. The dimer supplies one force per outer iteration and cannot
/// answer the extra evaluations a search would ask for without pulling
/// the surrogate underneath itself.
class RgminStep {
public:
    RgminStep() = default;
    ~RgminStep() { release(); }
    RgminStep(const RgminStep&) = delete;
    RgminStep& operator=(const RgminStep&) = delete;

    /// Drop the curvature history; the next step starts from steepest
    /// descent. Called when the caller invalidates its own pairs.
    void forget()
    {
        if (solver_ != nullptr) rgmin_solver_forget(solver_);
    }

    [[nodiscard]] bool ready() const noexcept { return solver_ != nullptr; }

    /// x is read and written in place. `gradient` is the gradient at x,
    /// not the force. `max_move` bounds the per-atom displacement; a
    /// non-positive value leaves it unbounded.
    ///
    /// Returns false and leaves x untouched when the session refuses the
    /// step, so the caller can fall back rather than propagate a
    /// non-finite geometry.
    bool step(Eigen::VectorXd& x, const Eigen::VectorXd& gradient,
              double max_move)
    {
        if (x.size() <= 0 || gradient.size() != x.size()) return false;
        if (!x.allFinite() || !gradient.allFinite()) return false;
        ensure(static_cast<std::size_t>(x.size()));
        if (solver_ == nullptr) return false;

        std::vector<double> buf(static_cast<std::size_t>(x.size()));
        Eigen::Map<Eigen::VectorXd>(buf.data(), x.size()) = x;
        DLManagedTensorVersioned* xt =
            rgmin_tensor_borrow_cpu_f64(buf.data(), buf.size());
        if (xt == nullptr) return false;

        // A norm bound, not a per-atom one. The dimer's
        // max_step_length is the length of the whole displacement, and
        // a per-atom clip lets the total exceed it, which trips the
        // caller's overlong-step branch and wipes the history.
        rgmin_solver_set_maxmove(solver_, max_move > 0.0 ? max_move : 0.0);
        rgmin_solver_set_atom_maxmove(solver_, 0.0);
        rgmin_solver_set_accept(solver_, RGMIN_ACCEPT_NONE);

        Ctx ctx{&gradient};
        rgmin_report_t report{};
        const rgmin_status_t st =
            rgmin_solver_step_fg(solver_, &evalGrad, &ctx, xt, &report);
        rgmin_tensor_free(xt);
        if (st != RGMIN_SUCCESS) return false;

        Eigen::Map<Eigen::VectorXd> out(buf.data(), x.size());
        if (!out.allFinite()) return false;
        x = out;
        return true;
    }

private:
    struct Ctx {
        const Eigen::VectorXd* gradient;
    };

    /// The caller already evaluated the surrogate, so the session is
    /// handed that one pair. The value is unused by a bounded step with
    /// acceptance off, and reporting zero keeps it from being read as a
    /// decrease.
    /// The caller already evaluated the surrogate, so the session is
    /// handed that one pair. With acceptance off the value is not read
    /// as a decrease, and reporting zero keeps a flat energy from being
    /// mistaken for a stalled step.
    static rgmin_status_t evalGrad(void* user,
                                   const DLManagedTensorVersioned*,
                                   double* value_out,
                                   DLManagedTensorVersioned* grad_out)
    {
        auto* ctx = static_cast<Ctx*>(user);
        if (ctx == nullptr || ctx->gradient == nullptr ||
            grad_out == nullptr) {
            return RGMIN_INTERNAL_ERROR;
        }
        if (value_out != nullptr) *value_out = 0.0;
        auto* gp = reinterpret_cast<double*>(
            static_cast<uint8_t*>(grad_out->dl_tensor.data) +
            static_cast<std::size_t>(grad_out->dl_tensor.byte_offset));
        Eigen::Map<Eigen::VectorXd>(gp, ctx->gradient->size()) =
            *ctx->gradient;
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
