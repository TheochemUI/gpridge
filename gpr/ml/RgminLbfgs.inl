// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_LBFGS_INL_
#define GPR_ML_RGMIN_LBFGS_INL_

#ifdef USE_RGMIN

#include <cmath>
#include <cstdint>
#include <limits>

namespace funcmin {
namespace {

template <typename EvalGrad>
struct RgminLbfgsCtx {
    EvalGrad* eval_grad = nullptr;
    Eigen::VectorXd cached_w;
    Eigen::VectorXd cached_g;
    double cached_e = 0.0;
    bool cache_ok = false;

    void evalAt(const Eigen::VectorXd& w)
    {
        if (cache_ok && cached_w.size() == w.size() &&
            (cached_w - w).lpNorm<Eigen::Infinity>() == 0.0) {
            return;
        }
        cached_w = w;
        cached_g.resize(w.size());
        cached_e = 0.0;
        (*eval_grad)(w, cached_e, cached_g);
        cache_ok = true;
    }
};

template <typename Ctx>
rgmin_status_t lbfgsEval(void* user, const DLManagedTensorVersioned* x,
                         double* value_out)
{
    auto* ctx = static_cast<Ctx*>(user);
    const int64_t n = (x && x->dl_tensor.shape) ? x->dl_tensor.shape[0] : 0;
    const auto* p = reinterpret_cast<const double*>(
        static_cast<const uint8_t*>(x->dl_tensor.data) +
        static_cast<std::size_t>(x->dl_tensor.byte_offset));
    Eigen::Map<const Eigen::VectorXd> xv(p, static_cast<Eigen::Index>(n));
    ctx->evalAt(xv);
    if (!std::isfinite(ctx->cached_e)) {
        *value_out = std::numeric_limits<double>::infinity();
        return RGMIN_SUCCESS;
    }
    *value_out = ctx->cached_e;
    return RGMIN_SUCCESS;
}

template <typename Ctx>
rgmin_status_t lbfgsGrad(void* user, const DLManagedTensorVersioned* x,
                         DLManagedTensorVersioned* grad_out)
{
    auto* ctx = static_cast<Ctx*>(user);
    const int64_t n = (x && x->dl_tensor.shape) ? x->dl_tensor.shape[0] : 0;
    const auto* p = reinterpret_cast<const double*>(
        static_cast<const uint8_t*>(x->dl_tensor.data) +
        static_cast<std::size_t>(x->dl_tensor.byte_offset));
    Eigen::Map<const Eigen::VectorXd> xv(p, static_cast<Eigen::Index>(n));
    ctx->evalAt(xv);
    auto* gp = reinterpret_cast<double*>(
        static_cast<uint8_t*>(grad_out->dl_tensor.data) +
        static_cast<std::size_t>(grad_out->dl_tensor.byte_offset));
    Eigen::Map<Eigen::VectorXd> gout(gp, static_cast<Eigen::Index>(n));
    if (ctx->cached_g.size() != n || !std::isfinite(ctx->cached_e)) {
        gout.setConstant(std::numeric_limits<double>::quiet_NaN());
    } else {
        gout = ctx->cached_g;
    }
    return RGMIN_SUCCESS;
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
    DLManagedTensorVersioned* xt =
        rgmin_tensor_borrow_cpu_f64(buf.data(), buf.size());
    if (!xt) {
        failedOptim = true;
        return;
    }
    using Ctx = RgminLbfgsCtx<EvalGrad>;
    Ctx ctx;
    ctx.eval_grad = &eval_grad;

    rgmin_control_t ctrl{};
    ctrl.maxiter = maxiter == 0 ? 1 : maxiter;
    ctrl.gtol = gtol;
    ctrl.istep = 1.0;
    ctrl.memory = memory;
    ctrl.maxmove = maxmove;

    rgmin_report_t report{};
    const rgmin_status_t st =
        rgmin_minimize(&lbfgsEval<Ctx>, &lbfgsGrad<Ctx>, &ctx, xt, &ctrl,
                       RGMIN_LBFGS, &report);
    rgmin_tensor_free(xt);
    x = Eigen::Map<Eigen::VectorXd>(buf.data(), x.size());
    lastSteps = report.steps;
    lastValue = report.value;
    lastGradNorm = report.grad_norm;
    if (st != RGMIN_SUCCESS) failedOptim = true;
}

}  // namespace funcmin

#endif /* USE_RGMIN */
#endif /* GPR_ML_RGMIN_LBFGS_INL_ */
