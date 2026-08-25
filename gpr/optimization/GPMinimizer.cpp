// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "GPMinimizer.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "../auxiliary/AdditionalFunctionality.h"
#include "../ml/GaussianProcessRegression.h"
#ifdef USE_RGMIN
#include "RgminStep.h"
#endif
#include "LBFGS.h"

namespace gpr {
namespace optim {

MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config)
{
    const int d = static_cast<int>(x_init.size());
    MinimizationResult result;
    result.x_final = x_init;

    // Accumulated training data
    std::vector<Eigen::VectorXd> train_R;
    std::vector<double> train_E;
    std::vector<Eigen::VectorXd> train_G;

    // Step 1: Initial oracle evaluations
    auto [e_init, g_init] = oracle(x_init);
    train_R.push_back(x_init);
    train_E.push_back(e_init);
    train_G.push_back(g_init);
    result.energy_trajectory.push_back(e_init);
    result.oracle_calls = 1;
    result.e_final = e_init;
    result.g_final = g_init;
    double best_observed_energy = e_init;
    Eigen::VectorXd best_observed_x = x_init;
    Eigen::VectorXd best_observed_g = g_init;

    // Perturb initial point for GP diversity
    std::mt19937 rng(config.seed);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    for (int k = 0; k < config.n_initial_perturb; ++k) {
        Eigen::VectorXd x_p = x_init;
        for (int i = 0; i < d; ++i) {
            x_p(i) += dist(rng) * config.perturb_scale;
        }
        auto [e_p, g_p] = oracle(x_p);
        if (std::isfinite(e_p)) {
            train_R.push_back(x_p);
            train_E.push_back(e_p);
            train_G.push_back(g_p);
            result.oracle_calls++;
            if (e_p < best_observed_energy) {
                best_observed_energy = e_p;
                result.x_final = x_p;
                result.e_final = e_p;
                result.g_final = g_p;
                best_observed_x = x_p;
                best_observed_g = g_p;
            }
        }
    }

    Eigen::VectorXd x_curr = x_init;
#ifdef USE_RGMIN
    RgminStep gp_stepper;
#endif

    // Step 2: Main outer loop
    for (int outer = 0; outer < config.max_iter; ++outer) {
        if (config.max_oracle_calls > 0 &&
            result.oracle_calls >= config.max_oracle_calls) {
            break;
        }

        // Build observation from accumulated data
        // Observation format: R(n_obs, d), E(n_obs, 1), G(n_obs, d)
        int n_obs = static_cast<int>(train_R.size());
        Observation obs;
        obs.R.resize(n_obs, d);
        obs.E.resize(n_obs, 1);
        obs.G.resize(n_obs, d);
        for (int i = 0; i < n_obs; ++i) {
            obs.R.row(i) = train_R[i].transpose();
            obs.E(i, 0) = train_E[i];
            obs.G.row(i) = train_G[i].transpose();
        }

        // Train GP
        GaussianProcessRegression gp;
        InputParameters params;
        params.gp_sigma2.value = 1e-8;
        params.jitter_sigma2.value = config.jitter_sigma2;
        params.sigma2.value = 1e-8;
        params.magnSigma2.value = 0.0;
        params.constSigma2.value = 0.0;
        params.prior_mu.value = 0;
        params.prior_nu.value = 20;
        params.prior_s2.value = 1;
        params.optimization_alg.value = "SCG_opt";
        params.max_iter.value = config.gp_train_iter;
        params.tolerance_func.value = 1e-4;
        params.tolerance_sol.value = 1e-4;
        params.report_level.value = config.verbose ? 1 : 0;

        gp.initialize(params, atoms_config);
        gp.setHyperparameters(obs, atoms_config);
        gp.optimize(obs);

        // Step on GP surface: predict at current position
        Observation query;
        query.R.resize(1, d);
        query.R.row(0) = x_curr.transpose();
        gp.calculatePotentialDispatched(query);

        Eigen::VectorXd g_pred = query.G.row(0).transpose();
        double g_norm = g_pred.norm();
        if (!g_pred.allFinite() || !std::isfinite(g_norm)) {
            x_curr = best_observed_x;
            g_pred = best_observed_g;
            g_norm = g_pred.norm();
            if (!g_pred.allFinite() || !std::isfinite(g_norm)) {
                break;
            }
        }

        // Check convergence
        if (g_norm < config.conv_tol) {
            result.converged = true;
            break;
        }

        Eigen::VectorXd x_new = x_curr;
#ifdef USE_RGMIN
        if (!gp_stepper.step(x_new, g_pred, config.max_move, 1.0)) {
            break;
        }
#else
        Eigen::VectorXd step = -g_pred;
        double step_norm = step.norm();
        if (!step.allFinite() || !std::isfinite(step_norm)) {
            break;
        }
        if (step_norm > config.max_move) {
            step *= config.max_move / step_norm;
        }
        x_new = x_curr + step;
#endif

        // Check if within trust region (distance to nearest training point)
        double min_dist = std::numeric_limits<double>::infinity();
        for (const auto& x_t: train_R) {
            double d_t = (x_new - x_t).norm();
            min_dist = std::min(min_dist, d_t);
        }

        result.total_iterations = outer + 1;

        const double trusted_inner_radius = 0.95 * config.trust_radius;
        if (min_dist < trusted_inner_radius) {
            x_curr = x_new;
            Observation accepted_query;
            accepted_query.R.resize(1, d);
            accepted_query.R.row(0) = x_curr.transpose();
            gp.calculatePotentialDispatched(accepted_query);
            if (std::isfinite(accepted_query.E(0, 0)) &&
                accepted_query.E(0, 0) < result.e_final) {
                result.x_final = x_curr;
                result.e_final = accepted_query.E(0, 0);
                result.g_final = accepted_query.G.row(0).transpose();
            }
            continue;
        }

        auto [e_new, g_new] = oracle(x_new);
        train_R.push_back(x_new);
        train_E.push_back(e_new);
        train_G.push_back(g_new);
        result.oracle_calls++;
        result.energy_trajectory.push_back(e_new);

        if (e_new <= best_observed_energy) {
            best_observed_energy = e_new;
            x_curr = x_new;
            result.x_final = x_new;
            result.e_final = e_new;
            result.g_final = g_new;
            best_observed_x = x_new;
            best_observed_g = g_new;
        }
    }

    return result;
}

}  // namespace optim
}  // namespace gpr
