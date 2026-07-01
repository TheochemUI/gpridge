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
#include <vector>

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

    // --- Lambda wrapper for priors and adaptive barriers ---
    //
    // Data-driven ceiling on log(magnSigma2): tie the barrier to the
    // empirical target variance so it scales with the actual signal
    // (Rasmussen-Williams sec. 5.4.1). c=100 leaves headroom for
    // damped-Newton steps while still preventing kernel-rank collapse
    // at magnSigma2 ~ 1e3 * Var(y). Lower-bound by log(2.0) so small-
    // variance, in-distribution cases keep the original ceiling.
    const bool use_magn_ceiling = y.size() > 0;
    double y_var = 0.0;
    if (use_magn_ceiling) {
        // Anchor the magnSigma2 prior/ceiling to the ENERGY signal variance,
        // not Var([E ; G]). y concatenates the energies (one per configuration,
        // contiguous head) with the Cartesian gradients; x is N_cfg*(D+1) x
        // (D+1), so the energy block is the leading y.size()/x.cols() entries.
        // The gradients are far larger and far more numerous, so a single
        // Var(y) is force-dominated: it inflates the ceiling and lets
        // magnSigma2 chase the gradient scale, over-smoothing the energy until
        // the predicted interior band goes flat. Peel the energy block when the
        // [E;G] split is exact; fall back to the whole vector otherwise.
        const Eigen::Index dcol = x.cols();
        Eigen::Index n_e = dcol > 0 ? y.size() / dcol : 0;
        if (!(n_e > 0 && n_e < y.size() && n_e * dcol == y.size()))
            n_e = y.size();
        // ROBUST energy signal variance via the median absolute deviation:
        // sigma_robust = 1.4826 * median(|E - median(E)|), var = sigma_robust^2.
        // The active-learning band transiently samples clash geometries (tens of
        // eV above the reaction path); a plain Var(E) is dominated by those
        // outliers, which inflates the magnSigma2 ceiling (100 * signal_variance)
        // so SCG ratchets magnSigma2 to ~1e5, the posterior variance (bounded by
        // magnSigma2) blows up, the trust region explodes, and the band
        // oscillates without ever converging (Baker 01). The MAD tracks the
        // physical barrier-scale spread of the reaction path and ignores the
        // clash tail. 1.4826 is the standard consistency constant for a normal;
        // no problem tunable. Falls back to the plain variance if the MAD is
        // degenerate (all energies equal).
        std::vector<double> e_sorted(n_e);
        for (Eigen::Index i = 0; i < n_e; ++i) e_sorted[i] = y(i);
        std::sort(e_sorted.begin(), e_sorted.end());
        const auto median_of = [](std::vector<double>& v) {
            const std::size_t m = v.size();
            if (m == 0) return 0.0;
            return (m % 2) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
        };
        const double e_median = median_of(e_sorted);
        std::vector<double> abs_dev(n_e);
        for (Eigen::Index i = 0; i < n_e; ++i)
            abs_dev[i] = std::abs(y(i) - e_median);
        std::sort(abs_dev.begin(), abs_dev.end());
        const double mad = median_of(abs_dev);
        const double robust_var = (1.4826 * mad) * (1.4826 * mad);
        if (std::isfinite(robust_var) && robust_var > 0.0) {
            y_var = robust_var;
        } else {
            const double y_mean = y.head(n_e).mean();
            y_var = (y.head(n_e).array() - y_mean).square().mean();
        }
    }
    const double signal_variance = use_magn_ceiling ? std::max(y_var, 1e-6)
                                                    : 1.0;
    const double max_log_magnSigma2 =
        std::max(std::log(2.0), std::log(100.0 * signal_variance));
    const double barrier_strength = std::min(current_barrier_strength, 0.5);
    const double bayes_prior_weight = barrier_strength;
    // Half-Cauchy C+(0, A) scale on sigma_m = sqrt(magnSigma2). The scale
    // tracks the target variance, with standardized or empty targets using the
    // Gelman weakly-informative default A^2 = 2.
    const double half_cauchy_A_sq = 2.0 * signal_variance;
    constexpr double student_t_nu = 4.0;
    constexpr double student_t_sigma_sq = 1.0;
    constexpr double student_t_norm = 0.5 * (student_t_nu + 1.0);
    if (settings.common.report_level >= 1)
        log_man << "Effective barrier strength " << barrier_strength << "\n";
    if (settings.common.report_level >= 1 && use_magn_ceiling)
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

        const double sigma_m_sq = std::exp(w_current(0));
        const double denom = half_cauchy_A_sq + sigma_m_sq;
        if (denom > 0.0) {
            energy += bayes_prior_weight *
                      (std::log1p(sigma_m_sq / half_cauchy_A_sq) -
                       0.5 * w_current(0));
            gradient(0) += bayes_prior_weight *
                           (sigma_m_sq / denom - 0.5);
        }

        for (Eigen::Index i = 1; i < w_current.size(); ++i) {
            const double ell_sq = std::exp(2.0 * w_current(i));
            const double denom_ls = student_t_nu * student_t_sigma_sq + ell_sq;
            if (denom_ls > 0.0) {
                energy += bayes_prior_weight *
                          (student_t_norm *
                               std::log1p(
                                   ell_sq /
                                   (student_t_nu * student_t_sigma_sq)) -
                           w_current(i));
                gradient(i) += bayes_prior_weight *
                               ((2.0 * student_t_norm) * ell_sq / denom_ls -
                                1.0);
            }
        }

        if (use_magn_ceiling) {
            const double boundary_gap = max_log_magnSigma2 - w_current(0);
            if (!detail::addLogBarrierPenalty(boundary_gap, -1.0,
                                              barrier_strength, energy,
                                              &gradient(0))) {
                energy = std::numeric_limits<double>::infinity();
            }
        }

        if (!std::isfinite(energy)) return;

        if (settings.use_tail_lower_barrier && w_current.size() > 1) {
            for (Eigen::Index i = 1; i < w_current.size(); ++i) {
                const double gap =
                    w_current(i) - settings.tail_lower_barrier;
                if (!detail::addLogBarrierPenalty(gap, 1.0, barrier_strength,
                                                  energy, &gradient(i))) {
                    energy = std::numeric_limits<double>::infinity();
                    gradient.setZero();
                    return;
                }
            }
        }
    };

    auto log_nonfinite_step_reason = [&](const Eigen::VectorXd& trial) {
        if (settings.common.report_level < 1) return;

        if (use_magn_ceiling &&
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

            const double sigma_m_sq_step = std::exp(w(0));
            const double denom_step = half_cauchy_A_sq + sigma_m_sq_step;
            const double half_cauchy_curv =
                denom_step > 0.0 ? half_cauchy_A_sq * sigma_m_sq_step /
                                       (denom_step * denom_step)
                                 : 0.0;
            double barrier_curvature =
                bayes_prior_weight * half_cauchy_curv * p(0) * p(0);
            for (Eigen::Index i = 1; i < w.size(); ++i) {
                const double ell_sq_step = std::exp(2.0 * w(i));
                const double denom_ls_step =
                    student_t_nu * student_t_sigma_sq + ell_sq_step;
                if (denom_ls_step > 0.0) {
                    const double ls_curv =
                        4.0 * student_t_nu * student_t_norm *
                        student_t_sigma_sq * ell_sq_step /
                        (denom_ls_step * denom_ls_step);
                    barrier_curvature +=
                        bayes_prior_weight * ls_curv * p(i) * p(i);
                }
            }
            if (use_magn_ceiling) {
                const double boundary_gap = max_log_magnSigma2 - w(0);
                barrier_curvature += detail::logBarrierDirectionalCurvature(
                    boundary_gap, -p(0), barrier_strength);
            }
            if (settings.use_tail_lower_barrier && w.size() > 1) {
                for (Eigen::Index i = 1; i < w.size(); ++i) {
                    const double gap = w(i) - settings.tail_lower_barrier;
                    barrier_curvature +=
                        detail::logBarrierDirectionalCurvature(
                            gap, p(i), barrier_strength);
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
                       settings.common.tolerance_func *
                           (std::fabs(f_old) + 1.0)) {
                // Relative (plus unit-floor) function-change test. An absolute
                // tolerance on |f_new - f_old| is a scale-magic number: the
                // marginal-likelihood objective scales with the target
                // magnitude, so under un-normalized (raw eV) targets the NLML
                // and its per-step change are large and never fall below an
                // O(1)-tuned absolute tolerance -- SCG then runs to the
                // iteration cap (Success: 0) even when f has flattened. Scaling
                // by (|f_old| + 1) converges on the relative change and reduces
                // to the original test when |f| ~ 1.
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
