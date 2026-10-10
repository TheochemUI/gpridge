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

#include "RgminObjective.h"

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
    logical_objective_work = 0;
    physical_objective_work = 0;

    const MapObjectiveConfig map_cfg =
        objective_config != nullptr
            ? *objective_config
            : makeMapObjectiveConfig(x, y, w, current_barrier_strength,
                                     lengthscale_rho0, settings);

    restoreMapAmplitudeFeasibility(w, map_cfg);

    Eigen::VectorXd lower = Eigen::VectorXd::Constant(
        w.size(), -std::numeric_limits<double>::infinity());
    Eigen::VectorXd upper = -lower;
    const auto intersect = [&](const Eigen::VectorXd& side, bool is_lower) {
        if (side.size() == 0) return true;
        if (side.size() != w.size() || side.array().isNaN().any()) return false;
        if (is_lower)
            lower = lower.cwiseMax(side);
        else
            upper = upper.cwiseMin(side);
        return true;
    };
    if (!intersect(box_lo, true) || !intersect(box_hi, false) ||
        !intersect(map_cfg.parameter_lower, true) ||
        !intersect(map_cfg.parameter_upper, false)) {
        failedOptim = true;
        return;
    }
    const bool inertial =
        method == rgmin::Method::Fire || method == rgmin::Method::Fire2;
    if (inertial && map_cfg.use_magn_ceiling && w.size() > 0) {
        upper(0) = std::min(
            upper(0), std::nextafter(map_cfg.max_log_magnSigma2,
                                     -std::numeric_limits<double>::infinity()));
    }
    if ((lower.array() > upper.array()).any()) {
        failedOptim = true;
        return;
    }
    const bool has_box =
        lower.array().isFinite().any() || upper.array().isFinite().any();

    using Ctx = RgminNlmlCtx<ClassName, FuncName>;
    Ctx ctx(x, x_ind, y, holder, func_to_min, map_cfg, false, true);
    const auto record_work = [&] {
        logical_objective_work = ctx.logicalObjectiveWork();
        physical_objective_work = ctx.physicalObjectiveWork();
    };
    ctx.trace_evaluations = settings.common.report_level >= 3;

    std::vector<double> wbuf(static_cast<std::size_t>(w.size()));
    Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size()) = w;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    const RgminTensorHandle xt(
        rgmin_tensor_borrow_cpu_f64(wbuf.data(), wbuf.size()));
    if (!xt) {
        failedOptim = true;
        return;
    }

    rgmin::OptimizeControl ctrl;
    ctrl.max_iterations = static_cast<std::size_t>(settings.common.max_iter);
    ctrl.gtol = gtol > 0.0 ? gtol
                           : std::min(settings.common.tolerance_func,
                                      settings.common.tolerance_sol);
    ctrl.istep = inertial ? 0.1 : 1.0;
    ctrl.memory = memory;
    // A log-space step of norm log(2) bounds every multiplicative change
    // in covariance amplitude and length scales between one half and two.
    ctrl.maxmove = maxmove > 0.0 ? maxmove : (inertial ? std::log(2.0) : 0.0);

    const auto dim = static_cast<std::size_t>(w.size());
    // Empty and all-true masks describe the same tangent space. Solver
    // memory depends on that space, independently of how it is specified.
    const std::vector<bool> active_parameters =
        map_cfg.active_parameters.empty() ? std::vector<bool>(dim, true)
                                          : map_cfg.active_parameters;
    // A kept session's memory describes the previous fit; its opening
    // step, acceptance window and cached point do not transfer to a new
    // objective. Every fit therefore opens a fresh session, and a warm
    // start transplants the previous fit's curvature pairs into it.
    const bool warm =
        persistent_session && session != nullptr && session_dim == dim &&
        session_method == method && session_memory == ctrl.memory &&
        session_gtol == ctrl.gtol && session_maxmove == ctrl.maxmove &&
        session_active == active_parameters && !retained_s.empty();
    if (!warm) {
        retained_s.clear();
        retained_y.clear();
    }
    session.reset();
    // The penalized, projected gradient at the fit's start: the opening
    // step scale, and the first point of the pair record.
    std::vector<double> prev_grad;
    double start_value = std::numeric_limits<double>::quiet_NaN();
    if (!inertial) {
        try {
            const auto& start = ctx.evalAt(w);
            if (start.retainable()) {
                double energy = start.energy;
                Eigen::VectorXd gradient = start.gradient;
                applyMapPenalty(w, map_cfg, energy, &gradient);
                projectMapGradient(map_cfg, gradient);
                start_value = energy;
                prev_grad.assign(gradient.data(),
                                 gradient.data() + gradient.size());
                const double norm = gradient.norm();
                if (initial_log_move > 0.0 && initial_log_move_whole_session &&
                    std::isfinite(norm) && norm > 0.0)
                    ctrl.istep = std::min(ctrl.istep, initial_log_move / norm);
            }
        } catch (...) {
            // The failure latches as it would in the solver's own first
            // evaluation, and the step loop reports it.
            ctx.captureCallbackError("objective");
        }
    }
    session = std::make_unique<rgmin::Solver>(method, ctrl.to_control(), dim);
    // Hager--Zhang (2005), equations (4.1)--(4.3), uses this relative
    // value window with the endpoint slope conditions near a minimum.
    // It is an acceptance policy; gradient stopping remains independent.
    if (session->set_objective_roundoff(1e-6) != RGMIN_SUCCESS) {
        session.reset();
        failedOptim = true;
        return;
    }
    const int highs_status = session->set_highs(true);
    if (maxmove > 0.0) session->set_maxmove(maxmove);
    if (has_box) {
        const int box_status =
            session->set_box(lower.data(), upper.data(), dim);
        if (highs_status != 0 || box_status != 0) {
            session.reset();
            failedOptim = true;
            if (settings.common.report_level >= 1) {
                std::fprintf(stderr,
                             "rgmin MAP optimizer cannot enforce its "
                             "coordinate box.\n");
            }
            return;
        }
    }
    session_dim = dim;
    session_method = method;
    session_memory = ctrl.memory;
    session_gtol = ctrl.gtol;
    session_maxmove = ctrl.maxmove;
    session_has_box = has_box;
    session_lower = lower;
    session_upper = upper;
    session_active = active_parameters;
    last_warm_pairs = 0;
    if (warm) {
        // The record is trusted when it describes this objective: the
        // quasi-Newton move it proposes for the new gradient, gamma |g|
        // with gamma = s.y / y.y of its last pair, stays within the trust
        // every opening step gets, and the objective at the kept point
        // moved by less than a quarter of itself.
        const auto& s_last = retained_s.back();
        const auto& y_last = retained_y.back();
        double sy = 0.0, yy = 0.0, gg = 0.0;
        for (std::size_t k = 0; k < s_last.size(); ++k) {
            sy += s_last[k] * y_last[k];
            yy += y_last[k] * y_last[k];
        }
        for (double g: prev_grad)
            gg += g * g;
        const double gamma = yy > 0.0 ? sy / yy : 0.0;
        const double predicted_move = gamma * std::sqrt(gg);
        const double trust = initial_log_move > 0.0 ? initial_log_move
                             : maxmove > 0.0        ? maxmove
                                                    : 1.0;
        const double value_scale = std::max(std::abs(session_value), 1e-300);
        const double value_jump =
            std::abs(start_value - session_value) / value_scale;
        const bool trusted = std::isfinite(gamma) && gamma > 0.0 &&
                             std::isfinite(predicted_move) &&
                             predicted_move <= trust &&
                             std::isfinite(value_jump) && value_jump <= 0.25;
        if (trusted) {
            for (std::size_t k = 0; k < retained_s.size(); ++k)
                session->push_pair(retained_s[k].data(), retained_y[k].data(),
                                   dim);
            last_warm_pairs = session->pair_count();
        }
        ++warm_starts;
        if (settings.common.report_level >= 1) {
            std::fprintf(
                stderr,
                "rgmin MAP optimizer: warm start, %zu pairs of the "
                "previous fit %s (predicted move %.3g against trust "
                "%.3g, objective moved %.3g of itself).\n",
                trusted ? last_warm_pairs : retained_s.size(),
                trusted ? "transplanted" : "dropped as another objective",
                predicted_move, trust, value_jump);
        }
    }
    retained_s.clear();
    retained_y.clear();
    const std::size_t pair_cap = ctrl.memory > 0 ? ctrl.memory : 10;

    // A cold session's first step moves at most initial_log_move: the
    // Euclidean cap bounds the displacement of every method, and the line
    // searches and the trust radii take their largest trial from it. The
    // session's own opening step stays at ctrl.istep, and the cap is lifted
    // to the caller's maxmove once the first step is taken.
    const bool bound_first_step =
        !inertial && initial_log_move > 0.0 && !initial_log_move_whole_session;
    if (bound_first_step) {
        session->set_maxmove(maxmove > 0.0 ? std::min(maxmove, initial_log_move)
                                           : initial_log_move);
    }
    rgmin::Report report{};
    bool step_converged = false;
    try {
        for (std::size_t iteration = 0;
             ctrl.max_iterations == 0 || iteration < ctrl.max_iterations;
             ++iteration) {
            const std::vector<double> previous = wbuf;
            ctx.pinAt(Eigen::Map<const Eigen::VectorXd>(wbuf.data(), w.size()));
            report =
                session->step(&rgminEval<Ctx>, &rgminGrad<Ctx>, &ctx, xt.get());
            if (bound_first_step && iteration == 0)
                session->set_maxmove(maxmove > 0.0 ? maxmove : 0.0);
            if (ctx.failure.failed()) break;
            ctx.pinAt(Eigen::Map<const Eigen::VectorXd>(wbuf.data(), w.size()));
            if (settings.common.report_level >= 2) {
                std::fprintf(stderr,
                             "[map-rgmin] step=%zu value=%.17g "
                             "gradient_norm=%.17g theta=",
                             report.steps, report.value, report.grad_norm);
                for (const double parameter: wbuf)
                    std::fprintf(stderr, " %.17g", parameter);
                std::fprintf(stderr, "\n");
            }
            if (!std::isfinite(report.value) ||
                !std::isfinite(report.grad_norm) ||
                report.grad_norm <= ctrl.gtol) {
                break;
            }
            if (wbuf == previous) break;
            if (method == rgmin::Method::Lbfgs && !prev_grad.empty()) {
                // The accepted point's evaluation is retained by the
                // context, so the pair costs no objective call.
                const auto& accepted = ctx.evalAt(
                    Eigen::Map<const Eigen::VectorXd>(wbuf.data(), w.size()));
                if (accepted.retainable()) {
                    double energy = accepted.energy;
                    Eigen::VectorXd gradient = accepted.gradient;
                    applyMapPenalty(Eigen::Map<const Eigen::VectorXd>(
                                        wbuf.data(), w.size()),
                                    map_cfg, energy, &gradient);
                    projectMapGradient(map_cfg, gradient);
                    std::vector<double> s_pair(wbuf.size()),
                        y_pair(wbuf.size());
                    for (std::size_t k = 0; k < wbuf.size(); ++k) {
                        s_pair[k] = wbuf[k] - previous[k];
                        y_pair[k] = gradient(static_cast<Eigen::Index>(k)) -
                                    prev_grad[k];
                    }
                    if (retained_s.size() == pair_cap) {
                        retained_s.erase(retained_s.begin());
                        retained_y.erase(retained_y.begin());
                    }
                    retained_s.push_back(std::move(s_pair));
                    retained_y.push_back(std::move(y_pair));
                    prev_grad.assign(gradient.data(),
                                     gradient.data() + gradient.size());
                } else {
                    prev_grad.clear();
                }
            }
            // Stationarity on the step, the scale of the refit-skip test
            // (tolerance_sol times one plus the parameter norm): a move
            // below the shift that would trigger the next refit ends the
            // fit as converged.
            if (settings.stationarity_step_stop) {
                double step_sq = 0.0, norm_sq = 0.0;
                for (std::size_t k = 0; k < wbuf.size(); ++k) {
                    const double d = wbuf[k] - previous[k];
                    step_sq += d * d;
                    norm_sq += wbuf[k] * wbuf[k];
                }
                const double step_tolerance =
                    settings.common.tolerance_sol * (1.0 + std::sqrt(norm_sq));
                if (step_tolerance > 0.0 &&
                    std::sqrt(step_sq) <= step_tolerance) {
                    step_converged = true;
                    break;
                }
            }
        }
        if (!ctx.failure.failed() &&
            ctx.restoreHolderAt(Eigen::Map<const Eigen::VectorXd>(
                wbuf.data(), w.size())) != RGMIN_SUCCESS)
            throw std::runtime_error(
                "rgmin cannot restore final objective state");
    } catch (const std::exception& error) {
        record_work();
        if (settings.common.report_level >= 1) {
            if (ctx.failure.failed())
                ctx.failure.report();
            else
                std::fprintf(stderr, "rgmin MAP optimizer failed: %s\n",
                             error.what());
        }
        session.reset();
        failedOptim = true;
        return;
    }
    record_work();
    if (ctx.failure.failed()) {
        if (settings.common.report_level >= 1) ctx.failure.report();
        session.reset();
        failedOptim = true;
        return;
    }
    if (!persistent_session) session.reset();
    w = Eigen::Map<Eigen::VectorXd>(wbuf.data(), w.size());

    // A fit that stops on an active bound is stationary when the gradient
    // components that point out of the box are discounted: no admissible
    // step remains along them, so the box-projected gradient decides.
    bool box_stationary = false;
    double projected_norm = report.grad_norm;
    if (has_box && std::isfinite(report.value) &&
        std::isfinite(report.grad_norm) && report.grad_norm > ctrl.gtol &&
        !step_converged) {
        try {
            const auto& final_eval = ctx.evalAt(w);
            if (final_eval.retainable()) {
                double energy = final_eval.energy;
                Eigen::VectorXd gradient = final_eval.gradient;
                applyMapPenalty(w, map_cfg, energy, &gradient);
                projectMapGradient(map_cfg, gradient);
                for (Eigen::Index k = 0; k < gradient.size(); ++k) {
                    const double slack = 1e-9 * (1.0 + std::abs(w(k)));
                    const bool out_below = k < lower.size() &&
                                           w(k) <= lower(k) + slack &&
                                           gradient(k) > 0.0;
                    const bool out_above = k < upper.size() &&
                                           w(k) >= upper(k) - slack &&
                                           gradient(k) < 0.0;
                    if (out_below || out_above) gradient(k) = 0.0;
                }
                projected_norm = gradient.norm();
                box_stationary = std::isfinite(projected_norm) &&
                                 projected_norm <= ctrl.gtol;
            }
        } catch (...) {
            // The final point stays as the solver left it; the unprojected
            // norm decides below.
        }
    }

    const bool converged =
        std::isfinite(report.value) && std::isfinite(report.grad_norm) &&
        (report.grad_norm <= ctrl.gtol || step_converged || box_stationary);
    failedOptim = !converged;
    exhaustedIterationBudget = !converged && ctrl.max_iterations > 0 &&
                               report.steps >= ctrl.max_iterations;
    // A fit that did not converge leaves no memory the next fit trusts.
    if (failedOptim || !persistent_session) {
        session.reset();
        retained_s.clear();
        retained_y.clear();
    } else {
        session_value = report.value;
    }
    if (failedOptim && settings.common.report_level >= 1) {
        std::fprintf(stderr,
                     "rgmin MAP optimizer did not converge: value=%.17g "
                     "gradient_norm=%.17g box_projected_norm=%.17g "
                     "tolerance=%.17g steps=%zu\n",
                     report.value, report.grad_norm, projected_norm, ctrl.gtol,
                     report.steps);
    }
}

}  // namespace funcmin

#endif /* USE_RGMIN */

#endif  // GPR_ML_RGMIN_OPT_INL_
