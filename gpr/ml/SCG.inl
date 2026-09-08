// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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

namespace funcmin {

template <typename ClassName, typename FuncName>
void SCG::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                   const Eigen::VectorXd& y, Eigen::VectorXd& w,
                   FuncName func_to_min, ClassName& holder,
                   double current_barrier_strength,
                   const Eigen::VectorXd& lengthscale_rho0)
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

    // --- Lambda wrapper for priors and adaptive barriers ---
    //
    // Data-driven ceiling on log(magnSigma2): tie the barrier to the
    // empirical target variance so it scales with the actual signal
    // (Rasmussen-Williams sec. 5.4.1). c=100 leaves headroom for
    // damped-Newton steps while still preventing kernel-rank collapse at
    // magnSigma2 ~ 1e3 * Var(y). No absolute floor: an eV-scale constant
    // like log(2.0) is unit-carrying and wrong whenever the target scale is
    // not eV (standardized targets, other units, or a genuinely tiny-signal
    // system). The ceiling is 100*signal_variance alone; see
    // have_signal_variance below for the degenerate case.
    const bool use_magn_ceiling = y.size() > 0;
    double signal_variance = 1.0;
    if (use_magn_ceiling) {
        // Split y into its energy and gradient blocks, not Var([E; G]). y
        // concatenates the energies (one per configuration, contiguous head)
        // with the Cartesian gradients; x is N_cfg*(D+1) x (D+1), so the
        // energy block is the leading y.size()/x.cols() entries. Peel the
        // energy block when the [E;G] split is exact; fall back to the whole
        // vector otherwise (mapRobustSignalVarianceAnchor then uses a robust
        // variance over the complete target vector).
        const Eigen::Index dcol = x.cols();
        Eigen::Index n_e = dcol > 0 ? y.size() / dcol : 0;
        if (!(n_e > 0 && n_e < y.size() && n_e * dcol == y.size()))
            n_e = y.size();
        // Anchor to the larger of the energy-block MAD variance and the
        // gradient-implied amplitude floor (mapRobustSignalVarianceAnchor,
        // gpr/ml/MapObjective.h): the GP fits energies AND gradients under
        // one shared amplitude, so an energy-channel anchor can pin magnSigma2
        // (and thus the posterior variance, which is bounded by it) below
        // what the observed force residuals need to be representable as
        // uncertainty (Baker 21). The MAD (both blocks) tracks the physical
        // spread and ignores the active-learning band's clash tail.
        signal_variance = mapRobustSignalVarianceAnchor(x, n_e, y, w);
    }
    // have_signal_variance is true only when the anchor carries a real,
    // data-derived scale. mapRobustSignalVarianceAnchor floors at 1e-6, and
    // a fully degenerate observation (identical energies AND negligible
    // gradients) returns exactly that floor: there is then no data-derived
    // scale to bound magnSigma2 against, so the ceiling barrier switches
    // off rather than pinning to an arbitrary constant. The floor value
    // itself still serves the half-Cauchy magnitude-prior scale, which is
    // unconditional on the ceiling.
    const bool have_signal_variance = use_magn_ceiling &&
                                      std::isfinite(signal_variance) &&
                                      signal_variance > 1e-6;
    const double max_log_magnSigma2 = mapMaxLogMagnSigma2(signal_variance);
    const double barrier_strength = std::min(current_barrier_strength, 0.5);
    MapObjectiveConfig map_cfg;
    map_cfg.signal_variance = signal_variance;
    map_cfg.barrier_strength = barrier_strength;
    map_cfg.use_magn_ceiling = have_signal_variance;
    map_cfg.max_log_magnSigma2 = max_log_magnSigma2;
    map_cfg.lengthscale_rho0 = lengthscale_rho0;
    mapConfigFromSettings(settings, map_cfg);
    if (settings.common.report_level >= 1)
        log_man << "Effective barrier strength " << barrier_strength << "\n";
    if (settings.common.report_level >= 1 && have_signal_variance)
        log_man << "Barrier at " << max_log_magnSigma2 << "\n";

    // This lambda calls the original objective function and applies the smooth
    // weakly-informative priors and interior-point barriers.
    auto evaluate_penalized = [&](const Eigen::VectorXd& w_current,
                                  double& energy, Eigen::VectorXd& gradient) {
        // 1. Call the original function to get the base energy and gradient
        gpr::EnergyAndGradient eg_wrapper(energy, gradient);
        (holder.*func_to_min)(w_current, x, x_ind, y, eg_wrapper);
        func_count++;
        grad_count++;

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

    evaluate_penalized(w, f_old, r_old);
    if (!std::isfinite(f_old) || !r_old.allFinite()) {
        this->failedOptim = true;
        return;
    }

    r = r_old;
    p = -r;

    if (settings.common.report_level >= 1) log_man << "\n";

    // Main optimization loop
    while (settings.common.max_iter == 0 ||
           iter_counter < settings.common.max_iter) {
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
                if (settings.common.report_level >= 2) {
                    log_man << " Gradient smaller than machine precission"
                            << "\n";
                }
                this->failedOptim = true;
                exit_code = 1;
                break;
            }

            const double barrier_curvature =
                mapPenaltyDirectionalCurvature(w, p, map_cfg);

            double exact_curvature = std::numeric_limits<double>::quiet_NaN();
            if (settings.curvature_mode == gpr::ScgCurvatureMode::EXACT &&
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
            const bool solution_converged =
                findMaxAbsValue(p * alpha) < settings.common.tolerance_sol;
            const bool objective_converged =
                std::fabs(f_new - f_old) <
                settings.common.tolerance_func * (std::fabs(f_old) + 1.0);
            if (solution_converged && objective_converged) {
                exit_code = 2;
                this->failedOptim = false;
                break;
            } else {
                // Relative (plus unit-floor) function-change test. An absolute
                // tolerance on |f_new - f_old| is a scale-magic number: the
                // marginal-likelihood objective scales with the target
                // magnitude, so under un-normalized (raw eV) targets the NLML
                // and its per-step change are large and never fall below an
                // O(1)-tuned absolute tolerance -- SCG then runs to the
                // iteration cap (Success: 0) even when f has flattened. Scaling
                // by (|f_old| + 1) converges on the relative change and reduces
                // to the original test when |f| ~ 1.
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

    if (settings.common.report_level >= 1) log_man << "\n";
}

inline double SCG::findMaxAbsValue(const Eigen::VectorXd& vec)
{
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
