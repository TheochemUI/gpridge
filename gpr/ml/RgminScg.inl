// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_SCG_INL_
#define GPR_ML_RGMIN_SCG_INL_

#ifdef USE_RGMIN

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace funcmin {
namespace {

inline Eigen::Map<const Eigen::VectorXd> tensorToVec(
    const DLManagedTensorVersioned* t)
{
    const int64_t n = (t && t->dl_tensor.shape) ? t->dl_tensor.shape[0] : 0;
    const auto* p = reinterpret_cast<const double*>(
        static_cast<const uint8_t*>(t->dl_tensor.data) +
        static_cast<std::size_t>(t->dl_tensor.byte_offset));
    return Eigen::Map<const Eigen::VectorXd>(p, static_cast<Eigen::Index>(n));
}

template <typename ClassName, typename FuncName>
struct RgminNlmlCtx {
    const gpr::EigenMatrix* x = nullptr;
    const Eigen::VectorXd* x_ind = nullptr;
    const Eigen::VectorXd* y = nullptr;
    ClassName* holder = nullptr;
    FuncName func = nullptr;
    MapObjectiveConfig map_cfg{};
    bool exact_curvature = false;
    Eigen::VectorXd cached_w;
    Eigen::VectorXd cached_g;
    double cached_energy = 0.0;
    bool cache_ok = false;

    void evalAt(const Eigen::VectorXd& w)
    {
        if (cache_ok && cached_w.size() == w.size() &&
            (cached_w - w).lpNorm<Eigen::Infinity>() == 0.0) {
            return;
        }
        cached_w = w;
        cached_g.resize(w.size());
        cached_energy = 0.0;
        gpr::EnergyAndGradient eg(cached_energy, cached_g);
        (holder->*func)(w, *x, *x_ind, *y, eg);
        cache_ok = true;
    }
};

template <typename Ctx>
rgmin_status_t rgminEval(void* user, const DLManagedTensorVersioned* x,
                         double* value_out)
{
    auto* ctx = static_cast<Ctx*>(user);
    const Eigen::VectorXd w = tensorToVec(x);
    ctx->evalAt(w);
    double energy = ctx->cached_energy;
    Eigen::VectorXd g = ctx->cached_g;
    if (g.size() != w.size() || !std::isfinite(energy)) {
        *value_out = std::numeric_limits<double>::infinity();
        return RGMIN_SUCCESS;
    }
    applyMapPenalty(w, ctx->map_cfg, energy, nullptr);
    *value_out = energy;
    return RGMIN_SUCCESS;
}

template <typename Ctx>
rgmin_status_t rgminGrad(void* user, const DLManagedTensorVersioned* x,
                         DLManagedTensorVersioned* grad_out)
{
    auto* ctx = static_cast<Ctx*>(user);
    const Eigen::VectorXd w = tensorToVec(x);
    ctx->evalAt(w);
    double energy = ctx->cached_energy;
    Eigen::VectorXd g = ctx->cached_g;
    if (g.size() != w.size() || !std::isfinite(energy)) {
        g.setConstant(std::numeric_limits<double>::quiet_NaN());
    } else {
        applyMapPenalty(w, ctx->map_cfg, energy, &g);
        projectMapGradient(ctx->map_cfg, g);
    }
    auto* gp = reinterpret_cast<double*>(
        static_cast<uint8_t*>(grad_out->dl_tensor.data) +
        static_cast<std::size_t>(grad_out->dl_tensor.byte_offset));
    Eigen::Map<Eigen::VectorXd> gout(gp, w.size());
    gout = g;
    return RGMIN_SUCCESS;
}

template <typename Ctx>
rgmin_status_t rgminCurv(void* user, const DLManagedTensorVersioned* x,
                         const DLManagedTensorVersioned* d, double* curv_out)
{
    auto* ctx = static_cast<Ctx*>(user);
    if (!ctx->exact_curvature) return RGMIN_INVALID_PARAMETER;
    const Eigen::VectorXd w = tensorToVec(x);
    const Eigen::VectorXd dir = tensorToVec(d);
    double exact = std::numeric_limits<double>::quiet_NaN();
    if (!ctx->holder->evaluateDirectionalCurvature(*ctx->x_ind, *ctx->x,
                                                   *ctx->y, dir, exact) ||
        !std::isfinite(exact)) {
        return RGMIN_INVALID_PARAMETER;
    }
    *curv_out = exact + mapPenaltyDirectionalCurvature(w, dir, ctx->map_cfg);
    return RGMIN_SUCCESS;
}

}  // namespace

template <typename ClassName, typename FuncName>
void RgminScg::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                        const Eigen::VectorXd& y, Eigen::VectorXd& w,
                        FuncName func_to_min, ClassName& holder,
                        double current_barrier_strength,
                        const Eigen::VectorXd& lengthscale_rho0)
{
    failedOptim = false;
    exhaustedIterationBudget = false;

    const bool use_magn_ceiling = y.size() > 0;
    double signal_variance = 1.0;
    if (use_magn_ceiling) {
        const Eigen::Index dcol = x.cols();
        Eigen::Index n_e = dcol > 0 ? y.size() / dcol : 0;
        if (!(n_e > 0 && n_e < y.size() && n_e * dcol == y.size()))
            n_e = y.size();
        signal_variance = mapRobustSignalVarianceAnchor(x, n_e, y, w);
    }
    const bool have_signal_variance = use_magn_ceiling &&
                                      std::isfinite(signal_variance) &&
                                      signal_variance > 1e-6;
    MapObjectiveConfig map_cfg;
    map_cfg.signal_variance = signal_variance;
    map_cfg.barrier_strength = std::min(current_barrier_strength, 0.5);
    map_cfg.use_magn_ceiling = have_signal_variance;
    map_cfg.max_log_magnSigma2 = mapMaxLogMagnSigma2(signal_variance);
    map_cfg.lengthscale_rho0 = lengthscale_rho0;
    mapConfigFromSettings(settings, map_cfg);

    using Ctx = RgminNlmlCtx<ClassName, FuncName>;
    Ctx ctx;
    ctx.x = &x;
    ctx.x_ind = &x_ind;
    ctx.y = &y;
    ctx.holder = &holder;
    ctx.func = func_to_min;
    ctx.map_cfg = map_cfg;
    ctx.exact_curvature =
        settings.curvature_mode == gpr::ScgCurvatureMode::EXACT;

    std::vector<double> wbuf(static_cast<std::size_t>(w.size()));
    Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size()) = w;
    DLManagedTensorVersioned* xt =
        rgmin_tensor_borrow_cpu_f64(wbuf.data(), wbuf.size());
    if (!xt) {
        failedOptim = true;
        return;
    }

    rgmin_control_t ctrl{};
    ctrl.maxiter = static_cast<size_t>(settings.common.max_iter);
    if (ctrl.maxiter == 0) ctrl.maxiter = 1;
    // Rust run_scg also stops on ||g||_2 < gtol; SCG.inl does not.
    // Leave gtol inert so only ScgParams.tol_sol / tol_func apply.
    ctrl.gtol = 0.0;
    ctrl.istep = 1.0;
    ctrl.memory = 0;
    ctrl.maxmove = 0.0;

    rgmin_scg_params_t params{};
    params.sigma0 = 1e-4;
    params.lambda = settings.lambda;
    params.lambda_limit = settings.lambda_limit;
    params.tol_sol = settings.common.tolerance_sol;
    params.tol_func = settings.common.tolerance_func;
    params.conjugacy = RGMIN_CONJUGACY_LIU_STOREY;

    rgmin_report_t report{};
    const rgmin_status_t st =
        rgmin_minimize_scg(&rgminEval<Ctx>, &rgminGrad<Ctx>,
                           ctx.exact_curvature ? &rgminCurv<Ctx> : nullptr,
                           &ctx, xt, &ctrl, &params, &report);
    rgmin_tensor_free(xt);
    w = Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size());

    if (st != RGMIN_SUCCESS) {
        failedOptim = true;
        return;
    }
    if (report.steps >= ctrl.maxiter) {
        failedOptim = true;
        exhaustedIterationBudget = true;
    }
}

}  // namespace funcmin

#endif /* USE_RGMIN */
#endif /* GPR_ML_RGMIN_SCG_INL_ */
