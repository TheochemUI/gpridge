// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_OPT_INL_
#define GPR_ML_RGMIN_OPT_INL_

#ifdef USE_RGMIN

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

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
    optimizeImpl(x, x_ind, y, w, func_to_min, holder, current_barrier_strength,
                 lengthscale_rho0, objective_config, nullptr, nullptr);
}

template <typename ClassName, typename FuncName>
void RgminOpt::optimizeWithObjectiveValues(
    const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& w, FuncName func_to_min,
    ClassName& holder, double current_barrier_strength,
    const Eigen::VectorXd& lengthscale_rho0,
    const MapObjectiveConfig* objective_config, double* opening_value_out,
    double* last_value_out)
{
    optimizeImpl(x, x_ind, y, w, func_to_min, holder, current_barrier_strength,
                 lengthscale_rho0, objective_config, opening_value_out,
                 last_value_out);
}

template <typename ClassName, typename FuncName>
void RgminOpt::optimizeImpl(const gpr::EigenMatrix& x,
                            const Eigen::VectorXd& x_ind,
                            const Eigen::VectorXd& y, Eigen::VectorXd& w,
                            FuncName func_to_min, ClassName& holder,
                            double current_barrier_strength,
                            const Eigen::VectorXd& lengthscale_rho0,
                            const MapObjectiveConfig* objective_config,
                            double* opening_value_out, double* last_value_out)
{
    failedOptim = false;
    step_refused = false;
    exhaustedIterationBudget = false;
    completedIterations = 0;
    newton_route =
        exact_newton ? NewtonRoute::Selected : NewtonRoute::NotSelected;
    if (opening_value_out != nullptr)
        *opening_value_out = std::numeric_limits<double>::quiet_NaN();
    if (last_value_out != nullptr)
        *last_value_out = std::numeric_limits<double>::quiet_NaN();
    logical_objective_work = 0;
    physical_objective_work = 0;
    last_steps = 0;
    accepted_path.clear();
    accepted_path.push_back(w);
    if constexpr (!requires(ClassName& objective, Eigen::MatrixXd& hessian) {
                      objective.assembleExactHessian(
                          x_ind, x, y, static_cast<int>(w.size()), hessian);
                  }) {
        if (exact_newton) {
            std::fprintf(
                stderr,
                "rgmin exact Newton requires an objective with "
                "assembleExactHessian; refusing a first-order fallback\n");
            failedOptim = true;
            step_refused = true;
            newton_route = NewtonRoute::UnavailableHessian;
            return;
        }
    }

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
        step_refused = true;
        if (exact_newton) newton_route = NewtonRoute::InvalidConfiguration;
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
        step_refused = true;
        if (exact_newton) newton_route = NewtonRoute::InvalidConfiguration;
        return;
    }
    const bool has_box =
        lower.array().isFinite().any() || upper.array().isFinite().any();

    using Ctx = RgminNlmlCtx<ClassName, FuncName>;
    Ctx ctx(x, x_ind, y, holder, func_to_min, map_cfg, exact_newton, true,
            settings.common.stop_requested);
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
        step_refused = true;
        if (exact_newton) newton_route = NewtonRoute::SolverFailure;
        return;
    }

    rgmin::OptimizeControl ctrl;
    ctrl.max_iterations = static_cast<std::size_t>(settings.common.max_iter);
    ctrl.gtol = gtol > 0.0 ? gtol
                           : std::min(settings.common.tolerance_func,
                                      settings.common.tolerance_sol);
    ctrl.istep = inertial ? 0.1 : 1.0;
    // A zero memory is "use rgmin's default", not a one-pair history.
    // OptimizeControl::memory is that default; the C ABI maps 0 to the
    // same cap. The warm-start record below uses this value, so the
    // host and the solver keep one history length.
    ctrl.memory = lbfgsPairCap();
    // A log-space step of norm log(2) bounds every multiplicative change
    // in covariance amplitude and length scales between one half and two.
    // A negative value asks rgmin for no step cap at all: the coordinates
    // are hyperparameters, not atoms, so the default per-atom cap of a
    // Cartesian session does not apply.
    ctrl.maxmove = maxmove > 0.0 ? maxmove : (inertial ? std::log(2.0) : -1.0);

    const auto dim = static_cast<std::size_t>(w.size());
    if (!map_cfg.active_parameters.empty() &&
        map_cfg.active_parameters.size() != dim) {
        failedOptim = true;
        step_refused = true;
        if (exact_newton) newton_route = NewtonRoute::InvalidConfiguration;
        return;
    }
    // Empty and all-true masks describe the same tangent space. Solver
    // memory depends on that space, independently of how it is specified.
    const std::vector<bool> active_parameters =
        map_cfg.active_parameters.empty() ? std::vector<bool>(dim, true)
                                          : map_cfg.active_parameters;
    // Newton and RFO answer NeedHessian to a gradient-only step. A false
    // owned decision runs L-BFGS, and the session below is that method.
    if (!exact_newton &&
        (method == rgmin::Method::Newton || method == rgmin::Method::Rfo))
        method = rgmin::Method::Lbfgs;
    // A kept session's memory describes the previous fit; its opening
    // step, acceptance window and cached point do not transfer to a new
    // objective. Every fit therefore opens a fresh session, and a warm
    // start transplants the previous fit's curvature pairs into it.
    const bool warm =
        session != nullptr && session_dim == dim && session_method == method &&
        session_memory == ctrl.memory && session_gtol == ctrl.gtol &&
        session_maxmove == ctrl.maxmove &&
        session_active == active_parameters && !retained_s.empty();
    if (!warm) {
        retained_s.clear();
        retained_y.clear();
    }
    session.reset();
    // The penalized, projected gradient at the fit's start: the opening
    // step scale, and the first point of the pair record.
    std::vector<double> prev_grad;
    if (!inertial || opening_value_out != nullptr) {
        try {
            const auto& start = ctx.evalAt(w);
            if (start.retainable()) {
                double energy = start.energy;
                Eigen::VectorXd gradient = start.gradient;
                applyMapPenalty(w, map_cfg, energy, &gradient);
                if (opening_value_out != nullptr) *opening_value_out = energy;
                if (!inertial) {
                    projectMapGradient(map_cfg, gradient);
                    prev_grad.assign(gradient.data(),
                                     gradient.data() + gradient.size());
                    const double norm = gradient.norm();
                    if (initial_log_move > 0.0 &&
                        initial_log_move_whole_session &&
                        std::isfinite(norm) && norm > 0.0)
                        ctrl.istep =
                            std::min(ctrl.istep, initial_log_move / norm);
                }
            }
        } catch (...) {
            // The failure latches as it would in the solver's own first
            // evaluation, and the step loop reports it.
            ctx.captureCallbackError("objective");
        }
    }
    session = std::make_unique<rgmin::Solver>(method, ctrl.to_control(), dim);
    // Refusal is this session's outcome, not an objective-evaluation
    // count. NeedHessian and any other non-success step status leave
    // rgmin_solver_steps at zero when they return before a callback. The
    // opening probe is not one of those steps. A later failure keeps the
    // steps the session already accepted.
    const auto note_refused_step = [&] {
        const std::size_t accepted =
            session ? rgmin_solver_steps(session->raw()) : 0;
        if (accepted == 0) step_refused = true;
    };
    // The roundoff window below is now consulted under every acceptance.
    // The fit still requests no energy acceptance: that is the mode the
    // window was defined for, and a 0.6 session is created with energy
    // acceptance otherwise. This is not the capped eOn step: its default
    // length is 0.2, and a hyperparameter move is not an atomic
    // displacement.
    session->set_accept(RGMIN_ACCEPT_NONE);
    // Hyperparameters are not atoms: clear the per-atom cap rgmin installs
    // on a Cartesian session by default.
    session->set_atom_maxmove(0.0);
    // Hager--Zhang (2005), equations (4.1)--(4.3), uses this relative
    // value window with the endpoint slope conditions near a minimum.
    // It is an acceptance policy; gradient stopping remains independent.
    if (session->set_objective_roundoff(1e-6) != RGMIN_SUCCESS) {
        note_refused_step();
        session.reset();
        failedOptim = true;
        if (exact_newton) newton_route = NewtonRoute::InvalidConfiguration;
        return;
    }
    const int highs_status = session->set_highs(true);
    if (maxmove > 0.0) session->set_maxmove(maxmove);
    if (has_box) {
        const int box_status =
            session->set_box(lower.data(), upper.data(), dim);
        if (highs_status != 0 || box_status != 0) {
            note_refused_step();
            session.reset();
            failedOptim = true;
            if (exact_newton) newton_route = NewtonRoute::InvalidConfiguration;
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
        // Rows added since the last fit change the objective by the
        // negative log predictive density of those rows, Delta(theta); at the
        // kept optimum the whole gradient is grad Delta. The record's
        // inverse-Hessian model H describes the new objective where the
        // move it proposes for that gradient, d = -H grad Delta, stays
        // inside the trust the fit gives any opening step: beyond it the
        // added rows' curvature is not small against the retained one. d
        // is rgmin's own two-loop product, no evaluation.
        for (std::size_t k = 0; k < retained_s.size(); ++k)
            session->push_pair(retained_s[k].data(), retained_y[k].data(), dim);
        const double trust = initial_log_move > 0.0 ? initial_log_move
                             : maxmove > 0.0        ? maxmove
                                                    : 1.0;
        // The decrease the record claims for the added rows is the Newton
        // decrement -g.d/2. Rows the previous posterior explains carry a
        // gradient whose expected decrement is of order p k/n nats for p
        // parameters and k rows added to n (the score has zero mean and
        // the Fisher information of k rows against that of n); a record
        // claiming more than one nat per parameter describes rows the fit
        // cannot treat as a perturbation of the previous one.
        std::vector<double> direction(dim, 0.0);
        double move = std::numeric_limits<double>::infinity();
        double decrement = std::numeric_limits<double>::infinity();
        if (prev_grad.size() == dim &&
            session->search_direction(prev_grad.data(), direction.data(),
                                      dim) == RGMIN_SUCCESS) {
            double dd = 0.0, gd = 0.0;
            for (std::size_t k = 0; k < dim; ++k) {
                dd += direction[k] * direction[k];
                gd += direction[k] * prev_grad[k];
            }
            move = std::sqrt(dd);
            decrement = -0.5 * gd;
        }
        const double nats_allowed = static_cast<double>(std::count(
            active_parameters.begin(), active_parameters.end(), true));
        const bool trusted = persistent_session && std::isfinite(move) &&
                             move <= trust && std::isfinite(decrement) &&
                             decrement <= nats_allowed;
        if (trusted) {
            last_warm_pairs = session->pair_count();
        } else {
            session->forget();
        }
        ++warm_starts;
        if (settings.common.report_level >= 1) {
            std::fprintf(stderr,
                         "rgmin MAP optimizer: warm start, %zu pairs of the "
                         "previous fit %s (their move for the new gradient "
                         "%.3g against the opening trust %.3g, their claimed "
                         "decrease %.3g nats against %.3g).\n",
                         trusted ? last_warm_pairs : retained_s.size(),
                         trusted              ? "transplanted"
                         : persistent_session ? "dropped as another objective"
                                              : "left aside (record off)",
                         move, trust, decrement, nats_allowed);
        }
    }
    retained_s.clear();
    retained_y.clear();
    const std::size_t pair_cap = ctrl.memory;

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
    bool have_previous_objective = false;
    double previous_objective = 0.0;
    std::size_t flat_steps = 0;
    double flat_best_grad = std::numeric_limits<double>::infinity();
    // ctrl.memory is already the resolved pair cap, including rgmin's
    // default when the caller left memory at 0.
    const std::size_t flat_window = ctrl.memory;
    double objective_min = std::numeric_limits<double>::infinity();
    double objective_max = -std::numeric_limits<double>::infinity();
    bool wall_clock_stopped = false;
    try {
        for (std::size_t iteration = 0;
             ctrl.max_iterations == 0 || iteration < ctrl.max_iterations;
             ++iteration) {
            if (settings.common.stop_requested &&
                settings.common.stop_requested()) {
                wall_clock_stopped = true;
                break;
            }
            const std::vector<double> previous = wbuf;
            ctx.pinAt(Eigen::Map<const Eigen::VectorXd>(wbuf.data(), w.size()));
            // exact_newton selects the Hessian step. The gradient-only
            // step is the first-order method installed above, not Newton
            // or RFO. The C status is the session's own outcome. A
            // gradient-only dogleg step returns NeedHessian before the
            // callback, and that status is not a successful step.
            rgmin_report_t raw_report{};
            const rgmin_status_t step_result =
                exact_newton ? rgmin_solver_step_hess_fg(
                                   session->raw(), &rgminEvalGrad<Ctx>,
                                   &rgminHess<Ctx>, &ctx, xt.get(), &raw_report)
                             : rgmin_solver_step(session->raw(),
                                                 &rgminEval<Ctx>,
                                                 &rgminGrad<Ctx>, &ctx,
                                                 xt.get(), &raw_report);
            if (step_result != RGMIN_SUCCESS) {
                note_refused_step();
                rgmin::detail::raise(
                    step_result, exact_newton
                                     ? "rgmin_solver_step_hess_fg failed"
                                     : "rgmin_solver_step failed");
            }
            report = rgmin::Report{raw_report.value, raw_report.steps,
                                   raw_report.grad_norm, raw_report.stop};
            last_steps = report.steps;
            const Eigen::Map<const Eigen::VectorXd> accepted(
                wbuf.data(), static_cast<Eigen::Index>(wbuf.size()));
            if (accepted_path.back().size() != accepted.size() ||
                std::memcmp(accepted_path.back().data(), accepted.data(),
                            static_cast<std::size_t>(accepted.size()) *
                                sizeof(double)) != 0)
                accepted_path.emplace_back(accepted);
            if (bound_first_step && iteration == 0)
                session->set_maxmove(maxmove > 0.0 ? maxmove : 0.0);
            if (ctx.failure.failed() || ctx.hessian_failed) break;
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
            // An unlimited session (max_iterations == 0) is a caller-driven
            // step loop. rgmin then reports StepTolerance after max(n, 2)
            // accepted steps whose value stays inside the roundoff window
            // and whose gradient norm stays inside sqrt(eps) of the step
            // that opened the run. That step is taken; the fit ends.
            if (ctrl.max_iterations == 0 &&
                report.stop == RGMIN_STOP_STEP_TOLERANCE) {
                step_converged = true;
                break;
            }
            if (have_previous_objective) {
                objective_min = std::min(objective_min, report.value);
                objective_max = std::max(objective_max, report.value);
                // Same flat-objective test as SCG: a step inside
                // tolerance_func of the range already seen. On that stretch
                // the gradient jitters, so the plateau is a run with no new
                // gradient low. A finite iteration budget still spends every
                // step on that plateau.
                const double flat_scale =
                    settings.common.tolerance_func *
                    (1.0 + (objective_max - objective_min));
                const bool objective_flat =
                    std::abs(report.value - previous_objective) < flat_scale;
                // On a flat objective the gradient jitters by more than one
                // step-to-step difference. A new low, lower than the best
                // gradient of this flat stretch by the same flat scale, is
                // still progress. Oscillation inside that band is the plateau.
                if (!objective_flat) {
                    flat_steps = 0;
                    flat_best_grad = report.grad_norm;
                } else if (report.grad_norm < flat_best_grad - flat_scale) {
                    flat_steps = 0;
                    flat_best_grad = report.grad_norm;
                } else {
                    ++flat_steps;
                    flat_best_grad = std::min(flat_best_grad, report.grad_norm);
                }
                if (flat_steps >= flat_window) {
                    step_converged = true;
                    break;
                }
            }
            previous_objective = report.value;
            have_previous_objective = true;
            objective_min = std::min(objective_min, report.value);
            objective_max = std::max(objective_max, report.value);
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
        completedIterations = static_cast<int>(report.steps);
        if (settings.common.report_level >= 1) {
            if (ctx.failure.failed())
                ctx.failure.report();
            else
                std::fprintf(stderr, "rgmin MAP optimizer (%d) failed: %s\n",
                             static_cast<int>(method), error.what());
        }
        note_refused_step();
        session.reset();
        newton_route = exact_newton ? NewtonRoute::SolverFailure : newton_route;
        failedOptim = true;
        return;
    }
    record_work();
    completedIterations = static_cast<int>(report.steps);
    if (last_value_out != nullptr) *last_value_out = report.value;
    if (wall_clock_stopped) {
        note_refused_step();
        session.reset();
        failedOptim = true;
        exhaustedIterationBudget = false;
        if (exact_newton) newton_route = NewtonRoute::WallClockStopped;
        return;
    }
    if (ctx.failure.failed()) {
        if (settings.common.report_level >= 1) ctx.failure.report();
        note_refused_step();
        session.reset();
        newton_route = exact_newton ? NewtonRoute::SolverFailure : newton_route;
        failedOptim = true;
        return;
    }
    if (ctx.hessian_failed) {
        newton_route = NewtonRoute::UnavailableHessian;
        note_refused_step();
        session.reset();
        failedOptim = true;
        return;
    }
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
    if (exact_newton) {
        newton_route =
            converged ? NewtonRoute::Completed
                      : (exhaustedIterationBudget ? NewtonRoute::IterationBudget
                                                  : NewtonRoute::NotConverged);
    }
    // A fit that did not converge leaves no memory the next fit trusts.
    // Zero accepted steps here is still a refusal: the session reported
    // no step, so the start was not a fit.
    if (failedOptim) {
        note_refused_step();
        session.reset();
        retained_s.clear();
        retained_y.clear();
    }
    if (failedOptim && settings.common.report_level >= 1) {
        std::fprintf(stderr,
                     "rgmin MAP optimizer (%d) did not converge: value=%.17g "
                     "gradient_norm=%.17g box_projected_norm=%.17g "
                     "tolerance=%.17g steps=%zu\n",
                     static_cast<int>(method), report.value, report.grad_norm,
                     projected_norm, ctrl.gtol, report.steps);
    }
}

}  // namespace funcmin

#endif /* USE_RGMIN */

#endif  // GPR_ML_RGMIN_OPT_INL_
