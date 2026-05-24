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

#include <cfloat>
#include <cmath>

namespace funcmin {

template <typename ClassName, typename FuncName>
void SCG::optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                   const Eigen::VectorXd& y, Eigen::VectorXd& w,
                   FuncName func_to_min, ClassName& holder,
                   double current_barrier_strength)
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

    // --- Half-Cauchy(0, A) prior on the kernel signal std sigma_m ---
    //
    // Reference: Gelman (2006) Bayesian Analysis 1(3), 515-534;
    // Polson & Scott (2012) Bayesian Analysis 7(4), 887-902. The
    // half-Cauchy is the standard weakly-informative prior on a
    // top-level variance-component scale: a broad peak at zero, a
    // gentle tail so the data dominates when the likelihood is
    // strong, no degeneracy near sigma -> 0 (unlike inverse-gamma)
    // and no hard cliff (unlike the interior-point log-barrier the
    // earlier code used at log(magnSigma2) = log(2.0)).
    //
    // SCG optimises w = log(magnSigma2), so we add the prior in that
    // parameterisation. Let sigma_m = exp(w/2), so
    //
    //   log p(sigma_m | A) = log(2/(pi A)) - log(1 + sigma_m^2 / A^2)
    //
    // Change of variable sigma_m -> w adds the Jacobian
    // log|d sigma_m / d w| = w/2 - log(2). Dropping constants, the
    // contribution to the NLML objective (which SCG minimises) is
    //
    //   nlml_prior(w) = log(1 + sigma_m^2 / A^2) - w/2
    //   d nlml_prior / dw = sigma_m^2 / (A^2 + sigma_m^2) - 1/2
    //
    // A = sqrt(2) matches the implicit ceiling of the prior
    // log-barrier (sigma_m^2 <= 2), keeping the OTGPD / Koistinen
    // GP-dimer / CatLearn-style amplitude regime but as a smooth
    // additive log-prior rather than an interior-point wall.
    //
    // Data-driven scale: place the half-Cauchy PEAK at the empirical
    // signal scale so the prior centres on what the data justifies
    // rather than 100x above it. The half-Cauchy mode is at sigma_m =
    // A, so A^2 = Var(y) puts the prior's mode at sigma_m^2 = Var(y)
    // (sigma_m = empirical signal std). The original SCG log-barrier
    // (commit 46c7ab73) was a HARD CEILING at log(100*Var(y)) -- a
    // gentle 100x headroom for a HARD upper bound. A soft half-Cauchy
    // peak at 100*Var(y) is mathematically incoherent with that
    // intent: a Cauchy mode at 100x empirical lets sigma_m drift to
    // 100x and beyond (heavy tail), the exact failure mode the
    // barrier was preventing. Lower-bound by 2 so in-distribution
    // small-variance cases keep the original A^2 = 2 calibration.
    const double y_mean_for_prior = y.mean();
    const double y_var_for_prior =
        (y.array() - y_mean_for_prior).square().mean();
    const double half_cauchy_A_sq =
        std::max(2.0, std::max(y_var_for_prior, 1e-6));
    // Anneal the Gelman/Koistinen Bayesian priors by the
    // current_barrier_strength schedule:
    // initial_strength + growth_factor * n_obs, capped at 0.5.
    // This keeps the additions near zero on small training sets and lets
    // them grow as evidence accumulates.
    const double bayes_prior_weight = std::min(current_barrier_strength, 0.5);
    if (settings.common.report_level >= 1)
        log_man << "Half-Cauchy prior on sigma_m: A^2 = " << half_cauchy_A_sq
                << ", weight = " << bayes_prior_weight << "\n";
    // The optional lengthscale-lower-barrier path uses an interior-point
    // penalty on log(lengthscale). The half-Cauchy prior owns the
    // magnSigma2 regularisation.
    const double barrier_strength = bayes_prior_weight;

    // This lambda calls the base objective function and applies the penalty
    // terms.
    auto evaluate_penalized = [&](const Eigen::VectorXd& w_current,
                                  double& energy, Eigen::VectorXd& gradient) {
        // 1. Call the base function to get the data energy and gradient.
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

        // 2. Add half-Cauchy(0, A) log-prior on sigma_m (negative log
        //    density on w = log(sigma_m^2)):
        //      nlml_prior   = log(1 + sigma_m^2 / A^2) - w/2
        //      d/dw         = sigma_m^2 / (A^2 + sigma_m^2) - 1/2
        //    The prior is smooth, always finite, never blocks SCG, and
        //    asymptotically ~ 1/sigma_m so the likelihood dominates
        //    when the data justify large amplitudes.
        const double w0 = w_current(0);
        const double sigma_m_sq = std::exp(w0);
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        if (denom > 0.0) {
            energy += bayes_prior_weight *
                      (std::log1p(sigma_m_sq / half_cauchy_A_sq) - 0.5 * w0);
            gradient(0) += bayes_prior_weight * (sigma_m_sq / denom - 0.5);
        }

        // 3. Hard log-barrier on log(magnSigma2) (matches commit
        //    46c7ab73 intent). The half-Cauchy prior centres sigma_m
        //    on the empirical scale but its Cauchy tail does not
        //    bound it, so SCG can still drift to magnSigma2 ~ 1e3 *
        //    Var(y) (kernel-rank collapse, NEB band predictions
        //    become noise). Interior-point barrier prevents the
        //    drift: penalty ~ -log(max_log_w - w0) goes to infinity
        //    at the boundary. The cap is 100 * Var(y) (the original
        //    OTGPD headroom), lower-bounded at log(2) for low-
        //    variance / in-distribution cases.
        const double max_log_magnSigma2 =
            std::max(std::log(2.0),
                     std::log(100.0 * std::max(y_var_for_prior, 1e-6)));
        const double bgap = max_log_magnSigma2 - w0;
        if (bgap > 1e-9) {
            energy -= bayes_prior_weight * std::log(bgap);
            gradient(0) += bayes_prior_weight / bgap;
        } else {
            energy = std::numeric_limits<double>::infinity();
            gradient.setZero();
            return;
        }

        // Half-Student-t(nu=4, scale=1) prior on each lengthscale,
        // per Koistinen, Asgeirsson, Vehtari, Jonsson 2017 JCP /
        // 2019 JCTC (the GP-dimer / GP-NEB reference). Same
        // weakly-informative shape as the half-Cauchy on sigma_m
        // (broad peak at 0, gentle tail) but with finite second
        // moment. Negative log-prior on w_i = log(lengthscale_i):
        //   nlml_prior(w_i)   = (5/2) * log1p(ell_i^2 / 4) - w_i
        //   d/dw_i            = 5 * ell_i^2 / (4 + ell_i^2) - 1
        //   d^2/dw_i^2        = 40 * ell_i^2 / (4 + ell_i^2)^2
        // The kernel's PriorGaussian on lengthscale (set by
        // setHyperparameters) is independent and additive; it
        // remains the data-driven seed but with the priors here
        // taking over the regularisation through SCG.
        constexpr double student_t_nu = 4.0;
        constexpr double student_t_sigma_sq = 1.0;
        const double student_t_norm = 0.5 * (student_t_nu + 1.0);
        for (Eigen::Index i = 1; i < w_current.size(); ++i) {
            const double wi = w_current(i);
            const double ell_sq = std::exp(2.0 * wi);
            const double denom_ls = student_t_nu * student_t_sigma_sq + ell_sq;
            if (denom_ls > 0.0) {
                energy += bayes_prior_weight *
                          (student_t_norm *
                               std::log1p(ell_sq /
                                          (student_t_nu * student_t_sigma_sq)) -
                           wi);
                gradient(i) +=
                    bayes_prior_weight *
                    ((2.0 * student_t_norm) * ell_sq / denom_ls - 1.0);
            }
        }

        if (!std::isfinite(energy)) return;

        if (settings.use_tail_lower_barrier && w_current.size() > 1) {
            for (Eigen::Index i = 1; i < w_current.size(); ++i) {
                const double gap = w_current(i) - settings.tail_lower_barrier;
                if (gap <= 1e-9) {
                    energy = std::numeric_limits<double>::infinity();
                    gradient.setZero();
                    return;
                }
                energy -= barrier_strength * std::log(gap);
                gradient(i) -= barrier_strength / gap;
            }
        }
    };

    auto log_nonfinite_step_reason = [&](const Eigen::VectorXd& trial) {
        if (settings.common.report_level < 1) return;

        // Half-Cauchy prior on sigma_m has no hard boundary; the
        // only way SCG can hit a non-finite GP objective via w(0) is
        // a non-PD covariance at very large magnSigma2, which the
        // lambda-retry path handles below.

        if (settings.use_tail_lower_barrier && trial.size() > 1) {
            for (Eigen::Index i = 1; i < trial.size(); ++i) {
                if (trial(i) <= settings.tail_lower_barrier + 1e-9) {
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
    evaluate_penalized(w, f_old, r_old);

    r = r_old;
    p = -r;

    if (settings.common.report_level >= 1) log_man << "\n";

    // Main optimization loop
    while (iter_counter < settings.common.max_iter) {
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

            // Bayesian-prior curvature contribution to the SCG step.
            //
            // Half-Cauchy(0, A) on sigma_m, w(0) = log(magnSigma2):
            //   d^2/dw^2 nlml_prior = (A^2 sigma_m^2) / (A^2 + sigma_m^2)^2
            //
            // Half-Student-t(nu=4, sigma=1) on each lengthscale,
            // w(i) = log(lengthscale_i):
            //   d^2/dw_i^2 nlml_prior = 40 ell_i^2 / (4 + ell_i^2)^2
            //
            // Combined per-dimension curvatures are folded into the
            // SCG quadratic-model curvature via the directional
            // step vector p (sum over dims of curv_d * p_d^2). Always
            // finite and non-negative.
            const double w0 = w(0);
            const double sigma_m_sq_step = std::exp(w0);
            const double denom_step = half_cauchy_A_sq + sigma_m_sq_step;
            const double half_cauchy_curv =
                denom_step > 0.0 ? half_cauchy_A_sq * sigma_m_sq_step /
                                       (denom_step * denom_step)
                                 : 0.0;
            double barrier_curvature =
                bayes_prior_weight * half_cauchy_curv * p(0) * p(0);
            for (Eigen::Index i = 1; i < w.size(); ++i) {
                const double wi = w(i);
                const double ell_sq_step = std::exp(2.0 * wi);
                const double denom_ls_step = 4.0 + ell_sq_step;
                if (denom_ls_step > 0.0) {
                    const double ls_curv =
                        40.0 * ell_sq_step / (denom_ls_step * denom_ls_step);
                    barrier_curvature +=
                        bayes_prior_weight * ls_curv * p(i) * p(i);
                }
            }
            if (settings.use_tail_lower_barrier && w.size() > 1) {
                for (Eigen::Index i = 1; i < w.size(); ++i) {
                    const double gap = w(i) - settings.tail_lower_barrier;
                    if (gap <= 1e-9) {
                        barrier_curvature =
                            std::numeric_limits<double>::infinity();
                        break;
                    }
                    barrier_curvature +=
                        barrier_strength * p(i) * p(i) / (gap * gap);
                }
            }

            double exact_curvature = std::numeric_limits<double>::quiet_NaN();
            if (settings.curvature_mode == gpr::ScgCurvatureMode::EXACT &&
                holder.evaluateDirectionalCurvature(x_ind, x, y, p,
                                                    exact_curvature)) {
                gamma = exact_curvature + barrier_curvature;
            } else {
                sigma = sigma0 / sqrt(kappa);
                x_plus = w + sigma * p;
                evaluate_penalized(x_plus, tmp, r_new);
                while ((!std::isfinite(tmp) || isInfCoeff(r_new) ||
                        isNanCoeff(r_new)) &&
                       !std::isnan(f_old)) {
                    sigma = 2. * sigma;
                    kappa = 0.25 * kappa;
                    x_plus = w + sigma * p;
                    evaluate_penalized(x_plus, tmp, r_new);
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

        // Step 5
        alpha = -mu / delta;

        // Calculate the comparison ratio
        x_new = w + alpha * p;
        evaluate_penalized(x_new, f_new, r_new);

        while (std::isinf(f_new) || std::isnan(f_new)) {
            log_nonfinite_step_reason(x_new);

            settings.lambda = std::min(4. * settings.lambda, lambdamax);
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
            if (findMaxAbsValue(p * alpha) < settings.common.tolerance_sol) {
                exit_code = 2;
                this->failedOptim = false;
                break;
            } else if (std::fabs(f_new - f_old) <
                       settings.common.tolerance_func) {
                exit_code = 3;
                this->failedOptim = false;
                break;
            } else {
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

        // Update search direction using Polak-Ribiere formula, or re-start
        // in direction of negative gradient after nparams steps.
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

    // If we get here, then we haven't terminated in the given number of
    // iterations.
    exit_code = 0;
    if (settings.common.report_level >= 1 &&
        iter_counter == settings.common.max_iter) {
        this->failedOptim = true;
        log_man << " Maximum number of iterations has been exceeded."
                << "\n";
    }

    if (settings.common.report_level >= 2) {
        log_man << " Func-count " << func_count << ". Final f(x)=" << f_new
                << "."
                << "\n";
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
