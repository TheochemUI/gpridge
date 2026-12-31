// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_SCG_INL_
#define GPR_ML_RGMIN_SCG_INL_

#include <algorithm>
#include <cmath>

#include "RgminObjective.h"

namespace funcmin {

#if RGMIN_ABI_VERSION_MINOR >= 81
struct AcceptedScgPoint {
    std::vector<double> value;
    double objective = 0.0;
    double tolerance_sol = 0.0;
    double tolerance_func = 0.0;
    bool seen = false;
    bool stopped = false;
};

// The published OTGPD fit stops on the first accepted step that meets
// either tolerance, with an absolute objective change.
extern "C" inline rgmin_observer_action_t gpr_rgmin_scg_otgpd_observer(
    void* user, size_t, const double* x, size_t n, double objective, double,
    double)
{
    auto* accepted = static_cast<AcceptedScgPoint*>(user);
    if (accepted == nullptr || x == nullptr || accepted->value.size() != n)
        return RGMIN_OBSERVER_CONTINUE;
    double step = 0.0;
    for (size_t i = 0; i < n; ++i)
        step = std::max(step, std::abs(x[i] - accepted->value[i]));
    const double change = std::abs(objective - accepted->objective);
    std::copy_n(x, n, accepted->value.begin());
    accepted->objective = objective;
    accepted->seen = true;
    if (step < accepted->tolerance_sol || change < accepted->tolerance_func) {
        accepted->stopped = true;
        return RGMIN_OBSERVER_STOP;
    }
    return RGMIN_OBSERVER_CONTINUE;
}

// rgmin evaluates the start point first; keep that value for the observer.
template <typename Ctx>
rgmin_status_t rgminOtgpdEval(void* user, const DLManagedTensorVersioned* x,
                              double* value_out) noexcept
{
    auto* ctx = static_cast<Ctx*>(user);
    const rgmin_status_t st = rgminEval<Ctx>(user, x, value_out);
    if (ctx->start_value != nullptr) {
        *ctx->start_value = *value_out;
        ctx->start_value = nullptr;
    }
    return st;
}
#endif

template <typename ClassName, typename FuncName>
void RgminScg::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                        const Eigen::VectorXd& y, Eigen::VectorXd& w,
                        FuncName func_to_min, ClassName& holder,
                        double current_barrier_strength,
                        const Eigen::VectorXd& lengthscale_rho0,
                        const MapObjectiveConfig* objective_config)
{
    failedOptim = false;
    exhaustedIterationBudget = false;
    completedIterations = 0;
    hessianVectorFallback = false;
    if (settings.common.stop_requested && settings.common.stop_requested()) {
        failedOptim = true;
        return;
    }

    // Without the product nlml_hessian_vector runs as finite_difference:
    // no curvature callback, so rgmin probes the gradient itself.
    bool hessian_vector_curvature =
        settings.curvature_mode == gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR;
    if (hessian_vector_curvature && !holderHasNlmlHessianVector(holder)) {
        hessian_vector_curvature = false;
        hessianVectorFallback = true;
        if (settings.common.report_level >= 1) {
            gpr::io::LogManager log_man;
            log_man << " nlml_hessian_vector: this objective has no exact NLML "
                       "Hessian-vector product; finite_difference curvature\n";
        }
    }

    const MapObjectiveConfig map_cfg =
        objective_config != nullptr
            ? *objective_config
            : makeMapObjectiveConfig(x, y, w, current_barrier_strength,
                                     lengthscale_rho0, settings);

    using Ctx = RgminNlmlCtx<ClassName, FuncName>;
    Ctx ctx(x, x_ind, y, holder, func_to_min, map_cfg,
            settings.curvature_mode == gpr::ScgCurvatureMode::EXACT, false,
            settings.common.stop_requested);
    ctx.trace_evaluations = settings.common.report_level >= 3;

    std::vector<double> wbuf(static_cast<std::size_t>(w.size()));
    Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size()) = w;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    const rgmin::TensorHandle xt(
        rgmin::borrow_cpu_f64(wbuf.data(), wbuf.size()));
    if (!xt) {
        failedOptim = true;
        return;
    }

    rgmin_eval_fn eval = &rgminEval<Ctx>;
    rgmin_control_t ctrl{};
    // rgmin_minimize_scg still reads 0 as unlimited and stops its own
    // plateau inside that one-shot. A positive budget is the caller's.
    ctrl.maxiter = static_cast<size_t>(settings.common.max_iter);
#if RGMIN_ABI_VERSION_MINOR >= 81
    const bool keep_accepted =
        objective_config != nullptr && objective_config->barrier_only;
    AcceptedScgPoint accepted;
    if (keep_accepted) {
        accepted.value = wbuf;
        accepted.tolerance_sol = settings.common.tolerance_sol;
        accepted.tolerance_func = settings.common.tolerance_func;
        ctx.start_value = &accepted.objective;
        eval = &rgminOtgpdEval<Ctx>;
        ctrl.observer = gpr_rgmin_scg_otgpd_observer;
        ctrl.observer_user = &accepted;
    }
#endif
    // Rust run_scg also stops on ||g||_2 < gtol. Leave gtol inert so
    // only ScgParams.tol_sol / tol_func apply.
    ctrl.gtol = 0.0;
    ctrl.istep = 1.0;
    ctrl.memory = 0;
    // Hyperparameters, not atoms: no step cap of any kind.
    ctrl.maxmove = -1.0;

    rgmin_scg_params_t params{};
    params.sigma0 = 1e-4;
    params.lambda = settings.lambda;
    params.lambda_limit = settings.lambda_limit;
    params.tol_sol = settings.common.tolerance_sol;
    params.tol_func = settings.common.tolerance_func;
#if RGMIN_ABI_VERSION_MINOR >= 81
    if (keep_accepted) {
        // The observer owns both tests.
        params.tol_sol = 0.0;
        params.tol_func = 0.0;
    }
#endif
    params.conjugacy = RGMIN_CONJUGACY_LIU_STOREY;

    rgmin_scg_options_t options{};
    options.step_tolerance = settings.stationarity_step_stop
                                 ? RGMIN_SCG_RELATIVE_EUCLIDEAN
                                 : RGMIN_SCG_ABSOLUTE_INFINITY;

    rgmin_report_t report{};
    const rgmin_status_t st = rgmin_minimize_scg_with_options(
        eval, &rgminGrad<Ctx>,
        hessian_vector_curvature ? &rgminNlmlHessianVectorCurv<Ctx>
        : ctx.exact_curvature    ? &rgminCurv<Ctx>
                                 : nullptr,
        &ctx, xt.get(), &ctrl, &params, &options, &report);
    completedIterations = static_cast<int>(report.steps);
    if (settings.common.stop_requested && settings.common.stop_requested()) {
        failedOptim = true;
        return;
    }
    if (ctx.hessian_vector_fallback) {
        hessianVectorFallback = true;
        if (settings.common.report_level >= 1) {
            gpr::io::LogManager log_man;
            log_man << " nlml_hessian_vector: the exact NLML Hessian-vector "
                       "product failed during the fit; rgmin's "
                       "finite_difference probe took the later curvatures\n";
        }
    }
#if RGMIN_ABI_VERSION_MINOR >= 81
    const bool point_written = st == RGMIN_SUCCESS ||
                               st == RGMIN_NOT_CONVERGED ||
                               st == RGMIN_UNMET_STOP;
    if (keep_accepted && accepted.seen && !point_written &&
        accepted.value.size() == wbuf.size()) {
        std::copy(accepted.value.begin(), accepted.value.end(), wbuf.begin());
    }
#endif
    if (ctx.failure.failed()) {
        if (settings.common.report_level >= 1) ctx.failure.report();
#if RGMIN_ABI_VERSION_MINOR >= 81
        if (keep_accepted && accepted.seen)
            w = Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size());
#endif
        failedOptim = true;
        return;
    }
    w = Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size());

    if (st != RGMIN_SUCCESS) {
        failedOptim = true;
        return;
    }
    // tol_sol and tol_func can hold on the last iteration the budget
    // allows. rgmin reports that step (steps == maxiter) with a stop that
    // held: step tolerance while ||g|| is still at or above gtol, gradient
    // tolerance, the noise floor, or the energy tolerance. A spent budget
    // is a different stop. Treating every steps >= maxiter report as a
    // budget also sends a converged fit to the L-BFGS fallback.
    const bool stop_held =
#if RGMIN_ABI_VERSION_MINOR >= 81
        accepted.stopped ||
#endif
        report.stop == RGMIN_STOP_TOLERANCE ||
        report.stop == RGMIN_STOP_NOISE_FLOOR ||
        report.stop == RGMIN_STOP_STEP_TOLERANCE ||
        report.stop == RGMIN_STOP_ENERGY_TOLERANCE;
    if (ctrl.maxiter > 0 && report.steps >= ctrl.maxiter && !stop_held) {
        failedOptim = true;
        exhaustedIterationBudget = true;
    }
}

}  // namespace funcmin

#endif /* GPR_ML_RGMIN_SCG_INL_ */
