// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OPT_INL_
#define GPR_ML_RGMIN_OPT_INL_

#ifdef USE_RGMIN

#include <algorithm>
#include <cmath>
#include <cstdint>

// The eval and grad callbacks, the tensor view and the objective context
// are the SCG waist's. Only the entry point differs: this one drives
// rgmin_minimize over the solver axis instead of rgmin_minimize_scg with
// SCG parameters and a curvature callback.
#include "RgminScg.h"

namespace funcmin {

template <typename ClassName, typename FuncName>
void RgminOpt::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                        const Eigen::VectorXd& y, Eigen::VectorXd& w,
                        FuncName func_to_min, ClassName& holder,
                        double current_barrier_strength,
                        const Eigen::VectorXd& lengthscale_rho0)
{
    failedOptim = false;
    exhaustedIterationBudget = false;

    // Identical MAP configuration to RgminScg and SCG.inl: the objective
    // being minimised must not depend on which solver walks it, or a
    // method comparison measures two different problems.
    const bool use_magn_ceiling = y.size() > 0;
    double signal_variance = 1.0;
    if (use_magn_ceiling) {
        const Eigen::Index dcol = x.cols();
        Eigen::Index n_e = dcol > 0 ? y.size() / dcol : 0;
        if (!(n_e > 0 && n_e < y.size() && n_e * dcol == y.size()))
            n_e = y.size();
        signal_variance = mapRobustSignalVarianceAnchor(x, n_e, y, w);
    }
    const bool have_signal_variance =
        use_magn_ceiling && std::isfinite(signal_variance) &&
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
    ctx.exact_curvature = false;  // no curvature callback on this entry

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
    ctrl.gtol = gtol;
    ctrl.istep = 1.0;
    ctrl.memory = memory;
    ctrl.maxmove = maxmove;

    rgmin_report_t report{};
    const rgmin_status_t st = rgmin_minimize(&rgminEval<Ctx>, &rgminGrad<Ctx>,
                                             &ctx, xt, &ctrl, method, &report);
    rgmin_tensor_free(xt);
    w = Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size());

    if (st != RGMIN_SUCCESS) {
        failedOptim = true;
        return;
    }
    // Same reading as the SCG waist: a run that stops on the iteration
    // cap has not converged, and the caller distinguishes that from a
    // numerical failure.
    if (report.steps >= ctrl.maxiter) {
        failedOptim = true;
        exhaustedIterationBudget = true;
    }
}

}  // namespace funcmin

#endif /* USE_RGMIN */

#endif  // GPR_ML_RGMIN_OPT_INL_
