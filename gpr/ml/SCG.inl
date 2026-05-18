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

    // --- Soft log-barrier on log(magnSigma2) (linalg-style) ---
    // Interior-point penalty: ~-strength * log(gap)~ where
    // ~gap = max_log_magnSigma2 - w(0)~. Strength scales with
    // training-set size (see ~current_barrier_strength~ in
    // ~Optimize.cpp~: starts at 1e-4, grows by 1e-3 per added point,
    // capped at 0.5 here) so the penalty is essentially free on
    // small data and grows softly as evidence accumulates. The
    // boundary at ~log(2.0)~ matches the OTGPD / CatLearn / MATLAB
    // GPR-dimer ceiling: ~magnSigma2 = 2~ already represents a
    // posterior std of ~1.4 on the kernel output, which is
    // physically the largest plausible energy-scale variance for
    // the per-pairtype SExp kernel under PET-MAD / Baker /
    // Sella-class systems. Removing this barrier let SCG drift
    // ~magnSigma2~ up to whatever the likelihood + prior favoured
    // (often >10) and inflated the predictive variance enough that
    // the worst-image picker started oscillating between high-var
    // chain configurations -- precisely the "extending variance is
    // always bad" pathology.
    const double max_log_magnSigma2 = std::log(2.0);
    const double barrier_strength = std::min(current_barrier_strength, 0.5);
    if (settings.common.report_level >= 1)
        log_man << "Effective barrier strength " << barrier_strength << "\n";
    if (settings.common.report_level >= 1)
        log_man << "Barrier at " << max_log_magnSigma2 << "\n";

    // This lambda calls the original objective function and applies the barrier
    // penalty.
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

        // 2. Apply the barrier penalty
        const double boundary_gap = max_log_magnSigma2 - w_current(0);

        if (boundary_gap <= 1e-9) {  // Use a small tolerance
            // Hit or crossed the boundary. This is an invalid state for the
            // optimizer.
            energy = std::numeric_limits<double>::infinity();
            // if (settings.report_level >= 2)
            //     log_man << "Invalid, hit barrier\n";
        } else {
            // Add the barrier's contribution to the energy and gradient
            energy -= barrier_strength * std::log(boundary_gap);
            gradient(0) += barrier_strength / boundary_gap;
            // if (settings.report_level >= 2)
            //     log_man << "Barrier contribution (-e,g) " << energy << ", "
            //             << gradient(0) << "\n";
        }

        if (!std::isfinite(energy)) return;

        if (settings.use_tail_lower_barrier && w_current.size() > 1) {
            for (Eigen::Index i = 1; i < w_current.size(); ++i) {
                const double gap =
                    w_current(i) - settings.tail_lower_barrier;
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

        if (trial(0) >= max_log_magnSigma2 - 1e-9) {
            log_man << " Warning! Proposed SCG step crossed the "
                       "log(magnSigma2) barrier; increasing lambda and "
                       "retrying\n";
            return;
        }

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

            const double boundary_gap = max_log_magnSigma2 - w(0);
            double barrier_curvature =
                boundary_gap > 1e-9 ? barrier_strength * p(0) * p(0) /
                                          (boundary_gap * boundary_gap)
                                    : std::numeric_limits<double>::infinity();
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
                while ((isInfCoeff(r_new) || isNanCoeff(r_new)) &&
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
