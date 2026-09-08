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
                        const Eigen::VectorXd& lengthscale_rho0,
                        const MapObjectiveConfig* objective_config)
{
    failedOptim = false;
    exhaustedIterationBudget = false;

    const MapObjectiveConfig map_cfg =
        objective_config != nullptr
            ? *objective_config
            : makeMapObjectiveConfig(x, y, w, current_barrier_strength,
                                     lengthscale_rho0, settings);

    restoreMapAmplitudeFeasibility(w, map_cfg);

    const bool has_box = box_lo.size() != 0 || box_hi.size() != 0;
    if ((box_lo.size() != 0 && box_lo.size() != w.size()) ||
        (box_hi.size() != 0 && box_hi.size() != w.size())) {
        failedOptim = true;
        return;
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
    const int highs_status = session.set_highs(true);
    if (maxmove > 0.0) session.set_maxmove(maxmove);
    if (has_box) {
        const int box_status =
            session.set_box(box_lo.size() ? box_lo.data() : nullptr,
                            box_hi.size() ? box_hi.data() : nullptr,
                            static_cast<std::size_t>(w.size()));
        if (highs_status != 0 || box_status != 0) {
            rgmin_tensor_free(xt);
            failedOptim = true;
            if (settings.common.report_level >= 1) {
                std::fprintf(
                    stderr,
                    "rgmin MAP optimizer cannot enforce its coordinate box.\n");
            }
            return;
        }
    }

    rgmin::Report report{};
    try {
        for (std::size_t iteration = 0;
             ctrl.max_iterations == 0 || iteration < ctrl.max_iterations;
             ++iteration) {
            const std::vector<double> previous = wbuf;
            report = session.step(&rgminEval<Ctx>, &rgminGrad<Ctx>, &ctx, xt);
            if (!std::isfinite(report.value) ||
                !std::isfinite(report.grad_norm) ||
                report.grad_norm <= ctrl.gtol) {
                break;
            }
            if (wbuf == previous) break;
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
