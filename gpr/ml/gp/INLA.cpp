// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// INLA (Integrated Nested Laplace Approximation) hyperparameter
// optimisation. Three methods that bracket the log-box, find the
// posterior mode under the bracket, and run the full optimization
// loop with the INLA-specific stopping criteria.

#include "../GaussianProcessRegression.h"

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../LaplaceINLA.h"
#include "../laplace/ScopedKernelState.h"
#include "Helpers.h"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr {

using detail::inlaClipToLogBox;
using detail::kInlaMaxLogMagnSigma2;

void GaussianProcessRegression::calculateInlaModeLogBounds(
    const Eigen::VectorXd& theta_seed, const double min_lengthscale,
    Eigen::VectorXd& lower, Eigen::VectorXd& upper) const
{
    lower.resize(0);
    upper.resize(0);
    if (theta_seed.size() == 0 || sexpat_cov_func == nullptr) return;

    lower.resize(theta_seed.size());
    upper.resize(theta_seed.size());

    const PriorBase amplitude_prior =
        sexpat_cov_func->getPriorParametersSqrtt();
    const double amplitude_scale2 =
        (amplitude_prior.getS2() > 0.0) ? amplitude_prior.getS2() : 1.0;
    lower(0) = std::log(std::max(1.0e-12, 1.0e-6 * amplitude_scale2));
    upper(0) = kInlaMaxLogMagnSigma2;
    if (lower(0) >= upper(0)) lower(0) = upper(0) - std::log(1.0e6);

    const PriorBase length_prior =
        sexpat_cov_func->getPriorParametersGaussian();
    const double prior_length_scale =
        (length_prior.getS2() > 0.0) ? std::sqrt(length_prior.getS2()) : 1.0;
    const double length_center = std::abs(length_prior.getMu());
    const double lower_length = std::max(1.0e-6, min_lengthscale);
    const double upper_length =
        std::max({10.0 * lower_length,
                  length_center + 30.0 * prior_length_scale, 1.0e-2});

    const bool has_noise = hasTrailingLikelihoodNoiseParameter(theta_seed);
    const Eigen::Index length_end =
        has_noise ? theta_seed.size() - 1 : theta_seed.size();
    for (Eigen::Index i = 1; i < length_end; ++i) {
        lower(i) = std::log(lower_length);
        upper(i) = std::log(upper_length);
        if (lower(i) >= upper(i)) lower(i) = upper(i) - std::log(1.0e6);
    }

    if (has_noise) {
        const Eigen::Index noise_idx = theta_seed.size() - 1;
        const double seed_noise = std::exp(theta_seed(noise_idx));
        const double lower_noise =
            std::max(1.0e-12, std::min(seed_noise * 1.0e-4, 1.0e-8));
        const double upper_noise =
            std::max({1.0e-2, seed_noise * 1.0e4, lower_noise * 1.0e6});
        lower(noise_idx) = std::log(lower_noise);
        upper(noise_idx) = std::log(upper_noise);
        if (lower(noise_idx) >= upper(noise_idx)) {
            lower(noise_idx) = upper(noise_idx) - std::log(1.0e6);
        }
    }
}

bool GaussianProcessRegression::computeInlaPosteriorMode(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& theta_mode)
{
    theta_mode.resize(0);
    if (sexpat_cov_func == nullptr || y.rows() != x.rows()) return false;

    laplace::ScopedKernelState kernel_guard(*sexpat_cov_func, sigma2,
                                            lik_gaussian.get());
    Eigen::VectorXd theta_seed = packInlaHyperparameters();
    if (theta_seed.size() == 0 || !theta_seed.allFinite()) return false;

    aux::Distance distance;
    FieldMatrixd dist;
    FieldMatrixd unit_lengthscale(1, 1);
    unit_lengthscale.setConstant(1.0);
    distance.dist_at(x, x, atoms_config, unit_lengthscale, dist);
    const double range_x = dist.size() == 0 ? 0.0 : dist.maxCoeff();
    const double min_lengthscale = std::max(1.0e-6, range_x * 1.0e-3);
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;
    calculateInlaModeLogBounds(theta_seed, min_lengthscale * 1.05, lower,
                               upper);
    const int p = static_cast<int>(theta_seed.size());
    if (lower.size() != p || upper.size() != p) return false;

    auto clip_to_bounds = [&](const Eigen::VectorXd& theta) {
        return inlaClipToLogBox(theta, lower, upper);
    };

    // Warm-start: if the previous successful call left a feasible
    // (theta_star, H^{-1}) pair, seed the BFGS loop from it. Subsequent
    // outer dimer iters add at most a handful of observations; the mode
    // moves only slightly, so a near-optimal seed lets the gradient-norm
    // check exit in one or two iterations instead of paying the full
    // cold-start budget. Falls back to theta_seed + identity if cached
    // state is unusable.
    const bool can_warm_start = inla_warm_valid_ &&
        inla_warm_theta_.size() == p && inla_warm_theta_.allFinite() &&
        inla_warm_inverse_hessian_.rows() == p &&
        inla_warm_inverse_hessian_.cols() == p &&
        inla_warm_inverse_hessian_.allFinite();
    Eigen::VectorXd theta = clip_to_bounds(
        can_warm_start ? inla_warm_theta_ : theta_seed);
    if (theta.size() != p || !theta.allFinite()) return false;
    if (can_warm_start) {
        ++inla_warm_start_hits_for_testing_;
    } else {
        ++inla_warm_start_misses_for_testing_;
    }

    Eigen::VectorXd best_theta = theta;
    double best_phi = std::numeric_limits<double>::infinity();
    Eigen::MatrixXd inverse_hessian =
        can_warm_start ? inla_warm_inverse_hessian_
                       : Eigen::MatrixXd::Identity(p, p);
    Eigen::VectorXd pending_step;
    Eigen::VectorXd pending_gradient;
    bool has_pending_bfgs_update = false;
    double trust_radius = 3.0;
    constexpr int kMaxIterations = 10;
    constexpr int kMaxLineSearch = 12;
    constexpr double kArmijo = 1.0e-4;
    constexpr double kGradientTolerance = 1.0e-4;
    constexpr double kStepTolerance = 1.0e-6;
    constexpr double kMinTrustRadius = 1.0e-4;
    constexpr double kMaxTrustRadius = 6.0;

    auto bounded_line_search =
        [&](const Eigen::VectorXd& theta_current, const double phi_current,
            const Eigen::VectorXd& gradient,
            const Eigen::VectorXd& proposed_step,
            const double initial_alpha,
            Eigen::VectorXd& accepted_theta, double& accepted_phi) -> bool {
        if (proposed_step.size() != p || !proposed_step.allFinite()) {
            return false;
        }
        double alpha = initial_alpha;
        for (int ls = 0; ls < kMaxLineSearch; ++ls) {
            const Eigen::VectorXd candidate =
                clip_to_bounds(theta_current + alpha * proposed_step);
            const Eigen::VectorXd actual_step = candidate - theta_current;
            if (actual_step.norm() <=
                kStepTolerance * (1.0 + theta_current.norm())) {
                break;
            }
            const double directional_derivative =
                gradient.dot(actual_step);
            if (std::isfinite(directional_derivative) &&
                directional_derivative < 0.0) {
                const double phi_candidate =
                    evaluateEnergyLocalOnly(candidate, x, x_ind, y);
                if (std::isfinite(phi_candidate) &&
                    phi_candidate <=
                        phi_current + kArmijo * directional_derivative) {
                    accepted_theta = candidate;
                    accepted_phi = phi_candidate;
                    return true;
                }
            }
            alpha *= 0.5;
        }
        return false;
    };

    for (int iter = 0; iter < kMaxIterations; ++iter) {
        double phi_iter = 0.0;
        Eigen::VectorXd gradient_iter(p);
        EnergyAndGradient eg(phi_iter, gradient_iter);
        evaluateEnergyAndGradient(theta, x, x_ind, y, eg);
        if (!std::isfinite(phi_iter) || !is_decomposed_succesfully ||
            eg.gradient.size() != p || !eg.gradient.allFinite()) {
            return false;
        }
        gradient_iter = eg.gradient;
        if (phi_iter < best_phi) {
            best_phi = phi_iter;
            best_theta = theta;
        }

        if (gradient_iter.norm() <=
            kGradientTolerance * (1.0 + std::abs(phi_iter))) {
            break;
        }

        if (has_pending_bfgs_update) {
            const Eigen::VectorXd y_update =
                gradient_iter - pending_gradient;
            const double sy = pending_step.dot(y_update);
            const double scale =
                pending_step.norm() * y_update.norm();
            if (std::isfinite(sy) && std::isfinite(scale) &&
                sy > 1.0e-10 * std::max(1.0, scale)) {
                const double rho = 1.0 / sy;
                const Eigen::MatrixXd identity =
                    Eigen::MatrixXd::Identity(p, p);
                const Eigen::MatrixXd V =
                    identity - rho * pending_step * y_update.transpose();
                inverse_hessian =
                    V * inverse_hessian * V.transpose() +
                    rho * pending_step * pending_step.transpose();
                inverse_hessian =
                    0.5 * (inverse_hessian + inverse_hessian.transpose());
                if (!inverse_hessian.allFinite()) {
                    inverse_hessian =
                        Eigen::MatrixXd::Identity(p, p);
                }
            } else {
                inverse_hessian = Eigen::MatrixXd::Identity(p, p);
            }
            has_pending_bfgs_update = false;
        }

        Eigen::VectorXd step = -inverse_hessian * gradient_iter;
        if (step.size() != p || !step.allFinite() ||
            !(gradient_iter.dot(step) < 0.0)) {
            step = -gradient_iter;
            inverse_hessian = Eigen::MatrixXd::Identity(p, p);
        }
        const double step_norm = step.norm();
        if (!(step_norm > 0.0) || !std::isfinite(step_norm)) break;
        if (step_norm > trust_radius) {
            step *= trust_radius / step_norm;
        }

        // Barzilai-Borwein-initialised line search. The classical
        // Wolfe / Armijo BFGS line search starts at alpha=1.0 (the
        // unit Newton step). When the BFGS Hessian estimate is still
        // converging on the local curvature, alpha=1.0 frequently
        // overshoots and the line search rejects then halves; each
        // rejection costs one evaluateEnergyLocalOnly. Barzilai-
        // Borwein (1988) computes a scalar step size from the
        // previous (s, y) = (theta_k - theta_{k-1}, grad_k -
        // grad_{k-1}) pair: alpha_BB1 = ||s||^2 / s^T y. That alpha
        // is the secant-equation-consistent scalar that aligns with
        // the local curvature without the BFGS rank-2 update's
        // history-warmup. Use BB alpha as the initial line-search
        // alpha (rather than replacing the BFGS direction); the
        // line search's existing Armijo guard preserves monotone
        // descent if BB over-predicts. Falls back to alpha=1.0 when
        // the BB ratio is undefined or out of the safe range.
        double initial_alpha = 1.0;
        if (has_pending_bfgs_update) {
            const Eigen::VectorXd y_for_bb =
                gradient_iter - pending_gradient;
            const double sy = pending_step.dot(y_for_bb);
            const double ss = pending_step.squaredNorm();
            if (std::isfinite(sy) && std::isfinite(ss) && sy > 0.0 &&
                ss > 0.0) {
                const double bb_alpha = ss / sy;
                // Clamp to a safe range. BB ratios outside [0.05, 5]
                // imply either a near-stationary gradient (bb_alpha
                // -> 0) or a near-zero curvature (bb_alpha -> inf);
                // both are tail cases where alpha=1.0 is the safer
                // anchor.
                if (std::isfinite(bb_alpha) && bb_alpha >= 0.05 &&
                    bb_alpha <= 5.0) {
                    initial_alpha = bb_alpha;
                }
            }
        }

        Eigen::VectorXd accepted_theta = theta;
        double accepted_phi = phi_iter;
        const bool accepted =
            bounded_line_search(theta, phi_iter, gradient_iter, step,
                                initial_alpha, accepted_theta, accepted_phi);
        if (!accepted) break;

        const double actual_step_norm = (accepted_theta - theta).norm();
        pending_step = accepted_theta - theta;
        pending_gradient = gradient_iter;
        has_pending_bfgs_update = true;
        theta = accepted_theta;
        if (accepted_phi < best_phi) {
            best_phi = accepted_phi;
            best_theta = theta;
        }
        if (actual_step_norm <= kStepTolerance * (1.0 + theta.norm())) {
            break;
        }
        if (accepted_phi <= phi_iter - 1.0e-3 * (1.0 + std::abs(phi_iter))) {
            trust_radius = std::min(kMaxTrustRadius, 1.5 * trust_radius);
        } else {
            trust_radius = std::max(kMinTrustRadius, 0.5 * trust_radius);
        }
    }

    if (!std::isfinite(best_phi) || best_theta.size() != p ||
        !best_theta.allFinite()) {
        return false;
    }

    setParameters(best_theta);
    const double phi_mode = evaluateEnergy(x, x_ind, y);
    if (!std::isfinite(phi_mode) || !is_decomposed_succesfully) {
        return false;
    }
    theta_mode = best_theta;
    if (best_theta.size() == p && best_theta.allFinite() &&
        inverse_hessian.rows() == p && inverse_hessian.cols() == p &&
        inverse_hessian.allFinite()) {
        inla_warm_theta_ = best_theta;
        inla_warm_inverse_hessian_ = inverse_hessian;
        inla_warm_valid_ = true;
    }
    return true;
}

void GaussianProcessRegression::optimizeLaplaceINLA(
    const Observation& observation)
{
    failedOptimizer = false;
    const Eigen::VectorXd fallback_parameters = packInlaHyperparameters();

    Observation optimization_observation =
        selectOptimizationSubset(observation);

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;
    aux_func.assembleMatrixOfRepetitiveCoordinates(optimization_observation.R,
                                                   opt_R_matrix,
                                                   opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(optimization_observation,
                                                 opt_energy_and_gradient);

    // The BFGS-Newton mode-finder (computeInlaPosteriorMode) walks
    // through ~5-15 NLML evaluations per outer dimer iter on the
    // optimisation subset. Each evaluateEnergyLocalOnly rebuilds the
    // training covariance matrix; without a distance cache, every
    // rebuild recomputes the per-pair inverse distances even though
    // the subset coordinates are fixed across the inner loop. Mirror
    // the SCG path's cacheDistances / clearDistanceCache discipline
    // (see performHyperparameterOptimization in Optimize.cpp) so the
    // inner NLML evals hit the dist_calculator_ cache. Only the
    // hyperparameters change between inner iters; positions are
    // constant.
    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->cacheDistances(optimization_observation.R,
                                        optimization_observation.R);
    }

    Eigen::VectorXd theta_mode;
    const bool mode_ok = computeInlaPosteriorMode(opt_R_matrix, opt_R_indices,
                                                  opt_energy_and_gradient,
                                                  theta_mode);

    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->clearDistanceCache();
    }

    if (!mode_ok) {
        failedOptimizer = true;
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
        return;
    }

    setParameters(theta_mode);
    updateModelWithFullData(observation);
    if (!is_decomposed_succesfully) {
        failedOptimizer = true;
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
    }
}

}  // namespace gpr
