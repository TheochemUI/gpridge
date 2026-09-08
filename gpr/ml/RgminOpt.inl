// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OPT_INL_
#define GPR_ML_RGMIN_OPT_INL_

#ifdef USE_RGMIN

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

// MAP callbacks and tensor views are shared with SCG. A persistent rgmin
// session retains the solver history across minimization iterations.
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

    // A changed observation set can lower the amplitude ceiling below the
    // fitted value. Restore a feasible amplitude at the signal prior scale
    // and optimize the complete MAP objective while retaining every fitted
    // length scale and noise parameter.
    if (map_cfg.use_magn_ceiling && w.size() > 0 && w.allFinite() &&
        !detail::isLogBarrierInterior(map_cfg.max_log_magnSigma2 - w(0)) &&
        (map_cfg.active_parameters.empty() ||
         map_cfg.active_parameters.front())) {
        w(0) = std::log(mapHalfCauchyASq(map_cfg.signal_variance));
    }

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

    rgmin::OptimizeControl ctrl;
    ctrl.max_iterations = static_cast<std::size_t>(settings.common.max_iter);
    ctrl.gtol = gtol > 0.0 ? gtol
                           : std::min(settings.common.tolerance_func,
                                      settings.common.tolerance_sol);
    ctrl.istep = 1.0;
    ctrl.memory = memory;
    ctrl.maxmove = maxmove;

    rgmin::Solver session(method, ctrl.to_control(),
                          static_cast<std::size_t>(w.size()));
    session.set_highs(true);
    if (maxmove > 0.0) session.set_maxmove(maxmove);
    if (box_lo.size() == static_cast<Eigen::Index>(w.size()) ||
        box_hi.size() == static_cast<Eigen::Index>(w.size())) {
        session.set_box(box_lo.size() ? box_lo.data() : nullptr,
                        box_hi.size() ? box_hi.data() : nullptr,
                        static_cast<std::size_t>(w.size()));
    }

    rgmin::Report report{};
    try {
        for (std::size_t iteration = 0;
             ctrl.max_iterations == 0 || iteration < ctrl.max_iterations;
             ++iteration) {
            report = session.step(&rgminEval<Ctx>, &rgminGrad<Ctx>, &ctx, xt);
            if (!std::isfinite(report.value) ||
                !std::isfinite(report.grad_norm) ||
                report.grad_norm <= ctrl.gtol) {
                break;
            }
        }
    } catch (const std::exception& error) {
        if (settings.common.report_level >= 1) {
            std::fprintf(stderr, "rgmin MAP optimizer failed: %s\n",
                         error.what());
        }
        rgmin_tensor_free(xt);
        failedOptim = true;
        return;
    }
    rgmin_tensor_free(xt);
    w = Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size());

    const bool converged = std::isfinite(report.value) &&
                           std::isfinite(report.grad_norm) &&
                           report.grad_norm <= ctrl.gtol;
    failedOptim = !converged;
    exhaustedIterationBudget = !converged && ctrl.max_iterations > 0 &&
                               report.steps >= ctrl.max_iterations;
    if (failedOptim && settings.common.report_level >= 1) {
        std::fprintf(stderr,
                     "rgmin MAP optimizer did not converge: value=%.17g "
                     "gradient_norm=%.17g tolerance=%.17g steps=%zu\n",
                     report.value, report.grad_norm, ctrl.gtol, report.steps);
    }
}

}  // namespace funcmin

#endif /* USE_RGMIN */

#endif  // GPR_ML_RGMIN_OPT_INL_
