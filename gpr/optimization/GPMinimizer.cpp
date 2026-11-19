// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "GPMinimizer.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "../../managers/io/GpState.h"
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
                               const MinimizationConfig& config,
                               const Observation* seed,
                               const io::TrainedGpState* gp_state)
{
    const int d = static_cast<int>(x_init.size());
    MinimizationResult result;
    result.x_final = x_init;

    // Accumulated training data. Seed rows are prior data.
    std::vector<Eigen::VectorXd> train_R;
    std::vector<double> train_E;
    std::vector<Eigen::VectorXd> train_G;
    std::vector<char> from_seed;
    const auto remember = [&](const Eigen::VectorXd& x, double energy,
                              const Eigen::VectorXd& gradient, bool seeded) {
        train_R.push_back(x);
        train_E.push_back(energy);
        train_G.push_back(gradient);
        from_seed.push_back(seeded ? 1 : 0);
    };
    const auto seed_row = [&](const Eigen::VectorXd& x) -> int {
        for (int i = 0; i < static_cast<int>(train_R.size()); ++i) {
            if (from_seed[static_cast<std::size_t>(i)] == 0) continue;
            if (train_R[static_cast<std::size_t>(i)].size() == x.size() &&
                train_R[static_cast<std::size_t>(i)] == x)
                return i;
        }
        return -1;
    };
    if (seed != nullptr) {
        for (Eigen::Index row = 0; row < seed->R.rows(); ++row) {
            if (seed->G.rows() != seed->R.rows() ||
                seed->G.cols() != seed->R.cols())
                break;
            const Eigen::VectorXd positions = seed->R.row(row).transpose();
            const Eigen::VectorXd gradient = seed->G.row(row).transpose();
            double energy = 0.0;
            if (seed->E.rows() == seed->R.rows() && seed->E.cols() >= 1)
                energy = seed->E(row, 0);
            else if (seed->E.cols() == seed->R.rows() && seed->E.rows() >= 1)
                energy = seed->E(0, row);
            else
                break;
            if (!positions.allFinite() || !gradient.allFinite() ||
                !std::isfinite(energy) || positions.size() != x_init.size())
                continue;
            remember(positions, energy, gradient, true);
            ++result.prior_observations;
        }
    }

    // Every attempted evaluation counts toward max_oracle_calls, finite or
    // not, and no evaluation is started once the budget is spent.
    const auto budget_allows = [&]() {
        return config.max_oracle_calls <= 0 ||
               result.oracle_calls < config.max_oracle_calls;
    };
    const auto measure = [&](const Eigen::VectorXd& x) {
        ++result.oracle_calls;
        return oracle(x);
    };

    // Step 1: Initial oracle evaluation, unless the seed already holds it.
    double e_init = 0.0;
    Eigen::VectorXd g_init;
    const int seeded_start = seed_row(x_init);
    if (seeded_start >= 0) {
        e_init = train_E[static_cast<std::size_t>(seeded_start)];
        g_init = train_G[static_cast<std::size_t>(seeded_start)];
    } else {
        auto measured = measure(x_init);
        e_init = measured.first;
        g_init = measured.second;
        remember(x_init, e_init, g_init, false);
    }
    result.energy_trajectory.push_back(e_init);
    result.e_final = e_init;
    result.g_final = g_init;
    double best_observed_energy = e_init;
    Eigen::VectorXd best_observed_x = x_init;
    Eigen::VectorXd best_observed_g = g_init;

    // Perturb initial point for GP diversity
    std::mt19937 rng(config.seed);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    for (int k = 0; k < config.n_initial_perturb; ++k) {
        if (!budget_allows()) break;
        Eigen::VectorXd x_p = x_init;
        for (int i = 0; i < d; ++i) {
            x_p(i) += dist(rng) * config.perturb_scale;
        }
        auto [e_p, g_p] = measure(x_p);
        if (std::isfinite(e_p)) {
            remember(x_p, e_p, g_p, false);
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
        if (!budget_allows())
            break;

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
        const bool warm_kernel =
            outer == 0 && gp_state != nullptr && gp_state->has_pair_kernel &&
            gpr::io::applyTrainedGpState(gp, *gp_state, atoms_config, false);
        if (warm_kernel) {
            gp.updateModelWithFullData(obs);
        } else {
            gp.setHyperparameters(obs, atoms_config);
            gp.optimize(obs);
        }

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

        // The surrogate gradient only proposes a stop. Convergence, x_final,
        // e_final and g_final are the oracle's values at x_curr; a measured
        // gradient above the tolerance becomes the step direction.
        if (g_norm < config.conv_tol) {
            const auto held = std::find_if(
                train_R.begin(), train_R.end(), [&](const Eigen::VectorXd& x) {
                    return (x.array() == x_curr.array()).all();
                });
            double e_true = 0.0;
            Eigen::VectorXd g_true;
            if (held != train_R.end()) {
                const auto row = std::distance(train_R.begin(), held);
                e_true = train_E[static_cast<std::size_t>(row)];
                g_true = train_G[static_cast<std::size_t>(row)];
            } else {
                if (!budget_allows()) break;
                auto measured = measure(x_curr);
                e_true = measured.first;
                g_true = measured.second;
                if (!std::isfinite(e_true) || !g_true.allFinite()) break;
                remember(x_curr, e_true, g_true, false);
                result.energy_trajectory.push_back(e_true);
                if (e_true <= best_observed_energy) {
                    best_observed_energy = e_true;
                    best_observed_x = x_curr;
                    best_observed_g = g_true;
                }
            }
            if (g_true.norm() < config.conv_tol) {
            result.converged = true;
                result.x_final = x_curr;
                result.e_final = e_true;
                result.g_final = g_true;
            break;
            }
            g_pred = g_true;
            g_norm = g_true.norm();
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
            continue;
        }

        const int seeded_step = seed_row(x_new);
        double e_new = 0.0;
        Eigen::VectorXd g_new;
        if (seeded_step >= 0) {
            e_new = train_E[static_cast<std::size_t>(seeded_step)];
            g_new = train_G[static_cast<std::size_t>(seeded_step)];
        } else {
            if (!budget_allows()) break;
            auto measured = measure(x_new);
            e_new = measured.first;
            g_new = measured.second;
            remember(x_new, e_new, g_new, false);
        }
        result.energy_trajectory.push_back(e_new);

        if (e_new <= best_observed_energy) {
            best_observed_energy = e_new;
            x_curr = x_new;
            best_observed_x = x_new;
            best_observed_g = g_new;
        }
    }

    if (!result.converged) {
        result.x_final = best_observed_x;
        result.e_final = best_observed_energy;
        result.g_final = best_observed_g;
    }

    return result;
}

}  // namespace optim
}  // namespace gpr
