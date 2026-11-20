// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

//
//  SCG.inl
//  gpr_dimer
//
//  Created by Maxim Masterov on 24/11/2020.
//

#ifndef SCG_h
#define SCG_h

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "NlmlCurvature.h"

namespace funcmin {

template <typename ClassName, typename FuncName>
void SCG::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                   const Eigen::VectorXd& y, Eigen::VectorXd& w,
                   FuncName func_to_min, ClassName& holder,
                   double current_barrier_strength,
                   const Eigen::VectorXd& lengthscale_rho0,
                   const MapObjectiveConfig* objective_config)
{
    double sigma0 = 1e-4;
    gpr::Index_t func_count = 1;
    gpr::Index_t grad_count = 1;
    gpr::Index_t fail_count = 0;
    double lambdamin = 1.0e-15;
    double lambdamax = 1.0e100;
    gpr::Index_t iter_counter = 0;
    bool success = true;
    this->failedOptim = false;
    this->exhaustedIterationBudget = false;
    this->warmStartInfeasible = false;
    this->hessianVectorFallback = false;
    this->gradientEvaluations = 0;
    this->hessianVectorEvaluations = 0;
    gpr::Index_t nsuccess = 0;
    gpr::Index_t nparams = (gpr::Index_t)w.rows();
    gpr::io::LogManager log_man;

    Eigen::VectorXd r, r_new, r_old;  //, r_plus;
    Eigen::VectorXd p;
    Eigen::VectorXd x_new, x_plus;

    double delta = 0., gamma = 0., kappa = 0., Delta = 0.;
    double alpha = 0., mu = 0., beta = 0., sigma = 0.;

    double f_new = 0., f_old = 0.;
    double tmp = 0.;

    [[maybe_unused]] uint8_t exit_code = 0;
    const char* reason = "running";
    bool wall_clock_stopped = false;

    const MapObjectiveConfig map_cfg =
        objective_config != nullptr
            ? *objective_config
            : makeMapObjectiveConfig(x, y, w, current_barrier_strength,
                                     lengthscale_rho0, settings);
    const double barrier_strength = map_cfg.barrier_strength;
    const double max_log_magnSigma2 = map_cfg.max_log_magnSigma2;
    const bool have_signal_variance = map_cfg.use_magn_ceiling;
    if (settings.common.report_level >= 1)
        log_man << "Effective barrier strength " << barrier_strength << "\n";
    if (settings.common.report_level >= 1 && have_signal_variance)
        log_man << "Barrier at " << max_log_magnSigma2 << "\n";

    // This lambda calls the original objective function and applies the smooth
    // weakly-informative priors and interior-point barriers.
    auto evaluate_penalized = [&](const Eigen::VectorXd& w_current,
                                  double& energy, Eigen::VectorXd& gradient) {
        if (!mapParametersInDomain(w_current, map_cfg)) {
            energy = std::numeric_limits<double>::infinity();
            gradient = Eigen::VectorXd::Zero(w_current.size());
            return;
        }
        // 1. Call the original function to get the base energy and gradient
        gpr::EnergyAndGradient eg_wrapper(energy, gradient);
        (holder.*func_to_min)(w_current, x, x_ind, y, eg_wrapper);
        func_count++;
        grad_count++;
        ++this->gradientEvaluations;

        if (gradient.size() != w_current.size()) {
            if (settings.common.report_level >= 1 && std::isfinite(energy)) {
                log_man << " Warning! Objective returned a gradient of size "
                        << gradient.size() << " for " << w_current.size()
                        << " parameters; treating the step as invalid.\n";
            }
            gradient = Eigen::VectorXd::Zero(w_current.size());
            energy = std::numeric_limits<double>::infinity();
            return;
        }

        if (!std::isfinite(energy)) {
            gradient.setZero();
            return;
        }

        applyMapPenalty(w_current, map_cfg, energy, &gradient);
        projectMapGradient(map_cfg, gradient);
    };

    auto log_nonfinite_step_reason = [&](const Eigen::VectorXd& trial) {
        if (settings.common.report_level < 1) return;

        if (!mapParametersInDomain(trial, map_cfg)) {
            log_man << " Warning! Proposed SCG step left the parameter "
                       "domain; increasing lambda and retrying\n";
            return;
        }

        if (map_cfg.use_magn_ceiling &&
            !detail::isLogBarrierInterior(max_log_magnSigma2 - trial(0))) {
            log_man << " Warning! Proposed SCG step crossed the "
                       "log(magnSigma2) barrier; increasing lambda and "
                       "retrying\n";
            return;
        }

        if (settings.use_tail_lower_barrier && trial.size() > 1) {
            for (Eigen::Index i = 1; i < trial.size(); ++i) {
                if (!detail::isLogBarrierInterior(
                        trial(i) - settings.tail_lower_barrier)) {
                    log_man << " Warning! Proposed SCG step crossed the "
                               "log-lengthscale floor; increasing lambda and "
                               "retrying\n";
                    return;
                }
            }
        }

        log_man << " Warning! Proposed SCG step produced a non-finite GP "
                   "objective (likely non-PD covariance); increasing lambda "
                   "and retrying\n";
    };

    // Initial function value and gradient
    // A warm start can sit outside the MAP amplitude barrier: the ceiling
    // follows the signal-variance anchor of the rows being fitted, so a
    // theta fitted on another row set (a session GP attached to a dimer
    // whose rows span a smaller energy range) lands above it, every trial
    // step then crosses the barrier, lambda climbs to its limit and the
    // fit never moves. Projecting the amplitude alone leaves the rest of
    // theta inconsistent with it (the escape dimer's curvature went to
    // -2918 eV/A^2 on such a state); the flag lets the caller re-seed.
    if (map_cfg.use_magn_ceiling && w.size() > 0 &&
        !detail::isLogBarrierInterior(max_log_magnSigma2 - w(0))) {
        this->warmStartInfeasible = true;
        if (settings.common.report_level >= 1) {
            log_man << " Warm start log(magnSigma2)=" << w(0)
                    << " is outside the barrier at " << max_log_magnSigma2
                    << "; the fit cannot move from it\n";
        }
    }

    if (settings.common.stop_requested &&
        settings.common.stop_requested()) {
        this->failedOptim = true;
        this->completedIterations = 0;
        this->stopReason = "wall-clock limit";
        return;
    }
    // Opt-in: every curvature is the exact NLML Hessian-vector product. An
    // objective without one, or a product that fails, sends this fit to the
    // finite_difference probe below for good, with a log line and
    // hessianVectorFallback set.
    bool hessian_vector_curvature =
        settings.curvature_mode == gpr::ScgCurvatureMode::NLML_HESSIAN_VECTOR;
    const auto fall_back_to_finite_difference = [&](const char* why) {
        hessian_vector_curvature = false;
        this->hessianVectorFallback = true;
        if (settings.common.report_level >= 1) {
            log_man << " nlml_hessian_vector: " << why
                    << "; finite_difference curvature from here on\n";
        }
    };
    if (hessian_vector_curvature && !holderHasNlmlHessianVector(holder)) {
        fall_back_to_finite_difference(
            "this objective has no exact NLML Hessian-vector product");
    }
    evaluate_penalized(w, f_old, r_old);
    if (!std::isfinite(f_old) || !r_old.allFinite()) {
        this->failedOptim = true;
        return;
    }

    r = r_old;
    p = -r;
    double objective_min = f_old;
    double objective_max = f_old;
    // Consecutive accepted steps, inside the objective tolerance, whose
    // gradient never fell below the norm at the start of this flat period.
    // Møller restarts steepest descent after as many successes as there
    // are parameters, so a full period with no gradient reduction repeats.
    std::size_t flat_cycle = 0;
    double flat_grad = 0.0;

    if (settings.common.report_level >= 1) log_man << "\n";

    // Main optimization loop
    while (settings.common.max_iter == 0 ||
           iter_counter < settings.common.max_iter) {
        if (settings.common.stop_requested &&
            settings.common.stop_requested()) {
            wall_clock_stopped = true;
            this->failedOptim = true;
            break;
        }
        if (settings.common.report_level >= 1)
            log_man << " SCG iteration: " << iter_counter << "\n";

        // Step 2
        if (success) {
            mu = p.dot(r);
            if (mu >= 0.) {
                p = -r;
                mu = p.dot(r);
            }

            kappa = p.dot(p);

            if (kappa < DBL_EPSILON) {
                if (r.squaredNorm() < DBL_EPSILON) {
                    this->failedOptim = false;
                    exit_code = 1;
                    break;
                }
                // Conjugate directions can cancel while the gradient remains
                // nonzero. Restart the recurrence along steepest descent.
                p = -r;
                mu = p.dot(r);
                kappa = p.squaredNorm();
                nsuccess = 0;
            }

            const double barrier_curvature =
                mapPenaltyDirectionalCurvature(w, p, map_cfg);

            double exact_curvature = std::numeric_limits<double>::quiet_NaN();
            if (hessian_vector_curvature) {
                ++this->hessianVectorEvaluations;
                if (!holderNlmlDirectionalCurvature(holder, x_ind, x, y, p,
                                                    exact_curvature) ||
                    !std::isfinite(exact_curvature + barrier_curvature)) {
                    fall_back_to_finite_difference(
                        "the exact NLML Hessian-vector product failed along the "
                        "search direction");
                }
            }
            if (hessian_vector_curvature) {
                gamma = exact_curvature + barrier_curvature;
            } else if (settings.curvature_mode ==
                           gpr::ScgCurvatureMode::EXACT &&
                       holder.evaluateDirectionalCurvature(x_ind, x, y, p,
                                                           exact_curvature)) {
                gamma = exact_curvature + barrier_curvature;
            } else {
                sigma = sigma0 / sqrt(kappa);
                x_plus = w + sigma * p;
                evaluate_penalized(x_plus, tmp, r_new);
                // Enlarge only the finite-difference probe step; kappa is
                // |p|^2 and feeds the Levenberg-Marquardt damping (delta =
                // gamma + lambda * kappa, lambda -= gamma / kappa). Scaling
                // kappa 1/4 per retry corrupts that scale (Netlab scg.m /
                // Moller 1993 never touch it); sigma is consumed directly in
                // gamma = p.(r_new-r) / sigma, so doubling it needs no
                // compensation.
                //
                // The retry is bounded: an objective that is non-finite along
                // p for every probe step doubles sigma to infinity, which
                // makes x_plus NaN and the evaluation non-finite forever.
                // Doubling from sigma0/sqrt(kappa), 2000 steps overshoots
                // DBL_MAX, so the cap is unreachable while any finite probe
                // exists.
                int probe_retries = 0;
                while ((!std::isfinite(tmp) || isInfCoeff(r_new) ||
                        isNanCoeff(r_new)) &&
                       !std::isnan(f_old) && std::isfinite(sigma) &&
                       probe_retries < 2000) {
                    sigma = 2. * sigma;
                    x_plus = w + sigma * p;
                    evaluate_penalized(x_plus, tmp, r_new);
                    ++probe_retries;
                }
                if (!std::isfinite(tmp) || isInfCoeff(r_new) ||
                    isNanCoeff(r_new)) {
                    // No finite curvature probe exists along p. Report the
                    // failure rather than folding a NaN gamma into delta.
                    if (settings.common.report_level >= 1) {
                        log_man << " Critical! No finite curvature probe along "
                                   "the search direction\n";
                    }
                    this->failedOptim = true;
                    exit_code = 1;
                    break;
                }
                gamma = (p.dot(r_new - r)) / sigma;
            }
        }

        // Increase effective curvature and evaluate step size alpha
        delta = gamma + settings.lambda * kappa;

        if (delta <= 0.) {
            delta = settings.lambda * kappa;
            settings.lambda -= gamma / kappa;
        }
        if (!std::isfinite(delta) || !(delta > 0.0) || !std::isfinite(mu) ||
            !std::isfinite(settings.lambda)) {
            this->failedOptim = true;
            break;
        }

        // Step 5
        alpha = -mu / delta;

        // Calculate the comparison ratio
        x_new = w + alpha * p;
        evaluate_penalized(x_new, f_new, r_new);

        while (std::isinf(f_new) || std::isnan(f_new)) {
            log_nonfinite_step_reason(x_new);

            settings.lambda = std::min(4. * settings.lambda, lambdamax);
            if (settings.lambda >= settings.lambda_limit) {
                this->failedOptim = true;
                break;
            }
            delta = gamma + settings.lambda * kappa;
            if (delta <= 0) {
                delta = settings.lambda * kappa;
                settings.lambda = settings.lambda - gamma / kappa;
            }
            alpha = -mu / delta;
            x_new = w + alpha * p;
            evaluate_penalized(x_new, f_new, r_new);
            ++func_count;
            ++grad_count;
            fail_count++;
            if (fail_count > 100) {
                if (settings.common.report_level >= 1)
                    log_man << " Critical! Too many failures\n";
                this->failedOptim = true;
                break;
            }
        }
        if (!std::isfinite(f_new) || !r_new.allFinite()) {
            this->failedOptim = true;
            break;
        }

        // Step 6
        // check data types of f_new and f_old
        Delta = 2 * (f_new - f_old) / (alpha * mu);

        // Step 7
        if (Delta >= 0) {
            success = true;
            ++nsuccess;
            w = x_new;
        } else {
            success = false;
        }

        if (success) {
            objective_min = std::min(objective_min, f_new);
            objective_max = std::max(objective_max, f_new);
            // The step is measured against the same stationarity scale
            // the refit-skip test uses on the Newton step
            // (objectiveStationaritySkipThreshold: tolerance_sol times
            // one plus the parameter norm): converging the fit tighter
            // than the shift that would trigger the next refit buys
            // nothing the surrogate can use.
            const bool solution_converged =
                settings.stationarity_step_stop
                    ? (p * alpha).norm() <
                          settings.common.tolerance_sol * (1.0 + w.norm())
                    : findMaxAbsValue(p * alpha) <
                          settings.common.tolerance_sol;
            const bool objective_converged =
                std::isfinite(f_new) && std::isfinite(f_old) &&
                std::fabs(f_new - f_old) <
                    settings.common.tolerance_func *
                        (1.0 + (objective_max - objective_min));
            if (solution_converged && objective_converged) {
                exit_code = 2;
                this->failedOptim = false;
                break;
            }
            // Unlimited SCG has no iteration budget. One accepted step
            // whose gradient does not fall can be the conjugacy update
            // the next step uses, and on a one-parameter fit that single
            // equal-value step is the overshoot, not a repeated period.
            // Møller restarts after as many successes as there are
            // parameters, so the repeated walk is a whole period of
            // max(n, 2) steps that never reduce the gradient, while the
            // objective stays inside its tolerance and the step is still
            // large. A last-bit gradient change is the probe rounding,
            // not a decrease.
            if (objective_converged && !solution_converged &&
                settings.common.max_iter == 0) {
                const double old_norm = r.norm();
                const double new_norm = r_new.norm();
                const double reference = flat_cycle == 0 ? old_norm : flat_grad;
                const double band = reference *
                                    std::sqrt(std::numeric_limits<double>::epsilon());
                if (new_norm + band >= reference) {
                    if (flat_cycle == 0) flat_grad = old_norm;
                    ++flat_cycle;
                    const std::size_t n =
                        static_cast<std::size_t>(std::max(w.size(), Eigen::Index{0}));
                    const std::size_t period = std::max(n, std::size_t{2});
                    if (n > 0 && flat_cycle >= period) {
                        exit_code = 2;
                        this->failedOptim = false;
                        break;
                    }
                } else {
                    flat_cycle = 0;
                }
            } else {
                flat_cycle = 0;
            }
            {
                // The observed objective range sets the relative change scale
                // independently of any additive likelihood constant.
                // Update variables for new position
                f_old = f_new;

                r_old.swap(r);
                r.swap(r_new);

                // If the gradient is zero then we are done.
                if (r.dot(r) < DBL_EPSILON) {  //  && all(isreal(grad_new)
                    this->failedOptim = false;
                    exit_code = 1;
                    break;
                }
            }
        }

        // Step 8
        // Adjust lambda according to comparison ratio.
        if (Delta < 0.25) {
            settings.lambda = std::min(4.0 * settings.lambda, lambdamax);
        }
        if (Delta > 0.75) {
            settings.lambda = std::max(0.5 * settings.lambda, lambdamin);
        }

        // If scale parameter is at its limit, stop optimization
        if (settings.lambda >= settings.lambda_limit) {
            this->failedOptim = true;
            exit_code = 0;
            if (settings.common.report_level >= 1) {
                log_man << " Warning: Optimization stopped because lambda "
                           "parameter reached limit. Check that the analytic "
                           "gradients are correct!"
                        << "\n";
            }
            break;
        }

        // Update search direction using Liu-Storey beta
        // ((r_old - r).dot(r) / mu), or restart along -r after nparams
        // successful steps.
        if (nsuccess == nparams) {
            p = -r;
            nsuccess = 0;
        } else {
            if (success) {
                beta = (r_old - r).dot(r) / mu;
                p = beta * p - r;
            }
        }

        ++iter_counter;
    }

    // A positive explicit iteration limit reports failure when exhausted.
    // Zero leaves termination to convergence and numerical failure checks.
    if (settings.common.max_iter > 0 &&
        iter_counter == settings.common.max_iter) {
        exit_code = 0;
        reason = "budget";
        this->failedOptim = true;
        this->exhaustedIterationBudget = true;
        if (settings.common.report_level >= 1) {
            log_man << " Maximum number of iterations has been exceeded."
                    << "\n";
        }
    }

    if (settings.common.report_level >= 2) {
        log_man << " Func-count " << func_count << ". Final f(x)=" << f_new
                << "."
                << "\n";
    }
    if (settings.common.report_level >= 2) {
        std::fprintf(stderr,
                     "[GPR_TRACE_SCG] iter=%lld max_iter=%llu failed=%d "
                     "exit=%u f=%.17g grad_inf=%.17g\n",
                     static_cast<long long>(iter_counter),
                     static_cast<unsigned long long>(settings.common.max_iter),
                     this->failedOptim ? 1 : 0,
                     static_cast<unsigned>(exit_code), f_new,
                     r.size() > 0 ? r.lpNorm<Eigen::Infinity>() : 0.0);
    }

    if (wall_clock_stopped) {
        reason = "wall-clock limit";
    } else if (!this->exhaustedIterationBudget) {
        if (exit_code == 2) reason = "tolerances";
        else if (this->failedOptim) reason = "numerical";
        else reason = "gradient";
    }
    this->completedIterations = static_cast<int>(iter_counter);
    this->stopReason = reason;

    if (settings.common.report_level >= 1) log_man << "\n";
}

inline double SCG::findMaxAbsValue(const Eigen::VectorXd& vec)
{
    if (vec.size() == 0) return 0.0;
    if (!vec.allFinite()) return std::numeric_limits<double>::infinity();
    return vec.lpNorm<Eigen::Infinity>();
}

inline bool SCG::isNanCoeff(const Eigen::VectorXd& vec)
{
    return vec.array().isNaN().any();
}

inline bool SCG::isInfCoeff(const Eigen::VectorXd& vec)
{
    return vec.array().isInf().any();
}

inline void SCG::setAlgorithmSettings(
    const gpr::ScgOptimizationSettings& _settings)
{
    settings = _settings;
}

} /* namespace funcmin */

#endif /* SCG_h */
