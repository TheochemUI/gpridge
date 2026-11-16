// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_LBFGS_INL_
#define GPR_ML_RGMIN_LBFGS_INL_

#ifdef USE_RGMIN

#include <cmath>
#include <cstdint>
#include <limits>

#include "RgminObjective.h"

namespace funcmin {
namespace {

template <typename EvalGrad>
struct RgminLbfgsCtx {
    EvalGrad& eval_grad;
    Eigen::VectorXd cached_w;
    Eigen::VectorXd cached_g;
    double cached_e = 0.0;
    bool cache_ok = false;
    RgminCallbackFailure failure;

    void evalAt(const Eigen::VectorXd& w)
    {
        if (cache_ok && cached_w.size() == w.size() &&
            (cached_w - w).lpNorm<Eigen::Infinity>() == 0.0) {
            return;
        }
        cache_ok = false;
        cached_w = w;
        cached_g.resize(w.size());
        cached_e = 0.0;
        eval_grad(w, cached_e, cached_g);
        cache_ok = true;
    }
};

template <typename Ctx>
rgmin_status_t lbfgsEval(void* user, const DLManagedTensorVersioned* x,
                         double* value_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    *value_out = std::numeric_limits<double>::infinity();
    return ctx->failure.invoke("objective", [&] {
        ctx->evalAt(tensorToVec(x));
        if (std::isfinite(ctx->cached_e)) *value_out = ctx->cached_e;
        return RGMIN_SUCCESS;
    });
}

template <typename Ctx>
rgmin_status_t lbfgsGrad(void* user, const DLManagedTensorVersioned* x,
                         DLManagedTensorVersioned* grad_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    auto gout = tensorToVec(grad_out);
    gout.setConstant(std::numeric_limits<double>::quiet_NaN());
    return ctx->failure.invoke("gradient", [&] {
        ctx->evalAt(tensorToVec(x));
        if (ctx->cached_g.size() == gout.size() && std::isfinite(ctx->cached_e))
            gout = ctx->cached_g;
        return RGMIN_SUCCESS;
    });
}

}  // namespace

template <typename EvalGrad>
void RgminLbfgs::minimize(Eigen::VectorXd& x, EvalGrad eval_grad)
{
    failedOptim = false;
    lastSteps = 0;
    lastValue = 0.0;
    lastGradNorm = 0.0;
    if (x.size() == 0) {
        failedOptim = true;
        return;
    }
    std::vector<double> buf(static_cast<std::size_t>(x.size()));
    Eigen::Map<Eigen::VectorXd>(buf.data(), x.size()) = x;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    const RgminTensorHandle xt(
        rgmin_tensor_borrow_cpu_f64(buf.data(), buf.size()));
    if (!xt) {
        failedOptim = true;
        return;
    }
    using Ctx = RgminLbfgsCtx<EvalGrad>;
    Ctx ctx{eval_grad};

    rgmin_control_t ctrl{};
    // A one-shot budget of 0 is zero iterations. An unlimited fit is
    // RgminOpt's step loop, which is where the plateau stop runs.
    ctrl.maxiter = maxiter;
    ctrl.gtol = gtol;
    ctrl.istep = 1.0;
    ctrl.memory = memory;
    // A non-positive maxmove asks rgmin for no step cap at all: the
    // coordinates are hyperparameters, not atoms, so the default
    // per-atom cap of a Cartesian minimizer does not apply.
    ctrl.maxmove = maxmove > 0.0 ? maxmove : -1.0;

    rgmin_report_t report{};
    const rgmin_status_t st =
        rgmin_minimize(&lbfgsEval<Ctx>, &lbfgsGrad<Ctx>, &ctx, xt.get(), &ctrl,
                       RGMIN_LBFGS, &report);
    if (ctx.failure.failed()) {
        ctx.failure.report();
        failedOptim = true;
        return;
    }
    x = Eigen::Map<Eigen::VectorXd>(buf.data(), x.size());
    lastSteps = report.steps;
    lastValue = report.value;
    lastGradNorm = report.grad_norm;
    if (st != RGMIN_SUCCESS) failedOptim = true;
}

}  // namespace funcmin

#endif /* USE_RGMIN */
#endif /* GPR_ML_RGMIN_LBFGS_INL_ */
