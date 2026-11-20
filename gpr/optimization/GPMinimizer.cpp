// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "GPMinimizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>

#include "../auxiliary/AdditionalFunctionality.h"
#include "../ml/GaussianProcessRegression.h"
#ifdef USE_RGMIN
#include "RgminStep.h"
#endif
#include "LBFGS.h"

namespace gpr {
namespace optim {
namespace {

double energyVarianceAt(GaussianProcessRegression& gp, const Eigen::VectorXd& x)
{
    Observation query;
    query.R.resize(1, x.size());
    query.R.row(0) = x.transpose();
    gp.calculateVarianceDispatched(query);
    if (query.E.size() == 0 || !query.E.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::abs(query.E(0, 0));
}

void retainRows(const policy::TrainingPolicy& policy,
                std::vector<Eigen::VectorXd>& positions,
                std::vector<double>& energies,
                std::vector<Eigen::VectorXd>& gradients)
{
    const int n = static_cast<int>(positions.size());
    if (n == 0) return;
    const std::vector<int> keep =
        policy::consensusRetainTrainingRows(policy, positions);
    if (policy::indexListIsIdentity(keep, n)) {
        return;
    }
    const std::vector<int> accepted =
        policy::canonicalizeRetainedIndices(keep, n);
    if (policy::indexListIsIdentity(accepted, n)) {
        return;
    }
    std::vector<Eigen::VectorXd> next_positions;
    std::vector<double> next_energies;
    std::vector<Eigen::VectorXd> next_gradients;
    next_positions.reserve(accepted.size());
    next_energies.reserve(accepted.size());
    next_gradients.reserve(accepted.size());
    for (const int index: accepted) {
        const std::size_t row = static_cast<std::size_t>(index);
        next_positions.push_back(positions[row]);
        next_energies.push_back(energies[row]);
        next_gradients.push_back(gradients[row]);
    }
    positions.swap(next_positions);
    energies.swap(next_energies);
    gradients.swap(next_gradients);
}

}  // namespace

MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config,
                               const policy::TrainingPolicy* policy)
{
    const int d = static_cast<int>(x_init.size());
    MinimizationResult result;
    result.x_final = x_init;

    // Accumulated training data
    std::vector<Eigen::VectorXd> train_R;
    std::vector<double> train_E;
    std::vector<Eigen::VectorXd> train_G;
    int hyperparameter_refits = 0;
    Eigen::VectorXd frozen_theta;
    std::unique_ptr<GaussianProcessRegression> policy_gp;
    GaussianProcessRegression* active_gp = nullptr;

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
    const auto allow_call =
        [&](policy::OracleRole role, const Eigen::VectorXd& x, double variance,
            double distance, bool within_trust, bool surrogate_stop) {
            if (!budget_allows()) return false;
            if (policy == nullptr) return true;
            policy::SearchState state;
            state.kind = policy::SearchKind::Minimize;
            state.role = role;
            state.iteration = result.total_iterations;
            state.oracle_calls = result.oracle_calls;
            state.training_size = static_cast<int>(train_R.size());
            state.hyperparameter_refits = hyperparameter_refits;
            state.posterior_variance = variance;
            state.trust_radius = config.trust_radius;
            state.distance_to_training = distance;
            state.within_trust = within_trust;
            state.surrogate_proposes_stop = surrogate_stop;
            state.engine_would_call_oracle = true;
            state.positions = x.data();
            state.n_coords = d;
            state.gp = active_gp;
            return policy::consensusShouldCallOracle(*policy, state);
        };
    const auto admit = [&](const Eigen::VectorXd& x, double energy,
                           const Eigen::VectorXd& gradient, bool engine_would) {
        if (!engine_would) return false;
        bool add = true;
        if (policy != nullptr) {
            policy::CandidatePoint candidate;
            candidate.positions = x;
            candidate.energy = energy;
            candidate.gradient = gradient;
            const std::vector<int> indices =
                policy::consensusSelectTrainingPoints(*policy, {candidate},
                                                      train_R);
            add = policy::admitsFirstCandidate(indices);
        }
        if (add) {
            train_R.push_back(x);
            train_E.push_back(energy);
            train_G.push_back(gradient);
        }
        return true;
    };

    // Step 1: Initial oracle evaluations
    bool initial_admitted = false;
    if (allow_call(policy::OracleRole::InitialDesign, x_init,
                   std::numeric_limits<double>::quiet_NaN(),
                   std::numeric_limits<double>::infinity(), false, false)) {
        auto [e_init, g_init] = measure(x_init);
        initial_admitted = admit(x_init, e_init, g_init, true);
        result.energy_trajectory.push_back(e_init);
        result.e_final = e_init;
        result.g_final = g_init;
    }
    double best_observed_energy = result.e_final;
    Eigen::VectorXd best_observed_x = result.x_final;
    Eigen::VectorXd best_observed_g = result.g_final;
    if (result.oracle_calls == 0) return result;

    // Perturb initial point for GP diversity
    std::mt19937 rng(config.seed);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    for (int k = 0; k < config.n_initial_perturb; ++k) {
        if (!budget_allows()) break;
        Eigen::VectorXd x_p = x_init;
        for (int i = 0; i < d; ++i) {
            x_p(i) += dist(rng) * config.perturb_scale;
        }
        if (!allow_call(policy::OracleRole::InitialDesign, x_p,
                        std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity(), false,
                        false)) {
            continue;
        }
        auto [e_p, g_p] = measure(x_p);
        if (std::isfinite(e_p)) {
            initial_admitted = admit(x_p, e_p, g_p, true) || initial_admitted;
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
    if (policy != nullptr && initial_admitted) {
        retainRows(*policy, train_R, train_E, train_G);
    }

    Eigen::VectorXd x_curr = x_init;
#ifdef USE_RGMIN
    RgminStep gp_stepper;
#endif

    // Step 2: Main outer loop
    for (int outer = 0; outer < config.max_iter; ++outer) {
        if (!budget_allows())
            break;
        if (train_R.empty()) break;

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

        GaussianProcessRegression local_gp;
        GaussianProcessRegression* gp_ptr = &local_gp;
        if (policy == nullptr) {
            local_gp.initialize(params, atoms_config);
            local_gp.setHssvdBackend(config.use_hssvd_solver);
            local_gp.setHyperparameters(obs, atoms_config);
            local_gp.optimize(obs);
            ++hyperparameter_refits;
            active_gp = &local_gp;
        } else {
            const bool created_now = (policy_gp == nullptr);
            if (created_now) {
                policy_gp = std::make_unique<GaussianProcessRegression>();
                policy_gp->initialize(params, atoms_config);
                policy_gp->setHssvdBackend(config.use_hssvd_solver);
                policy_gp->setHyperparameters(obs, atoms_config);
            }
            policy::SearchState state;
            state.kind = policy::SearchKind::Minimize;
            state.iteration = outer;
            state.oracle_calls = result.oracle_calls;
            state.training_size = n_obs;
            state.hyperparameter_refits = hyperparameter_refits;
            state.engine_would_retrain = true;
            state.engine_would_rebuild_factor = true;
            state.gp = policy_gp.get();
            const bool retrain =
                policy::consensusShouldRetrainHyperparameters(*policy, state);
            if (retrain) {
                if (!created_now) {
                    policy_gp = std::make_unique<GaussianProcessRegression>();
                    policy_gp->initialize(params, atoms_config);
                    policy_gp->setHssvdBackend(config.use_hssvd_solver);
                    policy_gp->setHyperparameters(obs, atoms_config);
                }
                policy_gp->optimize(obs);
                ++hyperparameter_refits;
                frozen_theta = policy_gp->packInlaHyperparameters();
            } else {
                const bool rebuild =
                    policy::consensusShouldRebuildFactor(*policy, state);
                if (!rebuild &&
                    policy_gp->trainingFactorAppendable(obs.R.rows())) {
                    policy_gp->updateModelWithFullData(obs);
                } else {
                    if (rebuild) policy_gp->invalidateTrainingFactorCache();
                    const Eigen::VectorXd current_theta =
                        policy_gp->packInlaHyperparameters();
                    if (frozen_theta.size() > 0 &&
                        frozen_theta.size() == current_theta.size()) {
                        policy_gp->setParameters(frozen_theta);
                    } else {
                        frozen_theta = current_theta;
                    }
                    policy_gp->updateModelWithFullData(obs);
                }
            }
            gp_ptr = policy_gp.get();
            active_gp = gp_ptr;
        }
        GaussianProcessRegression& gp = *gp_ptr;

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
        bool outer_admitted = false;
        const auto flush_outer_retain = [&]() {
            if (policy != nullptr && outer_admitted) {
                retainRows(*policy, train_R, train_E, train_G);
                outer_admitted = false;
            }
        };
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
                const double variance =
                    policy == nullptr ? std::numeric_limits<double>::quiet_NaN()
                                      : energyVarianceAt(gp, x_curr);
                if (!allow_call(policy::OracleRole::ConvergenceCheck, x_curr,
                                variance,
                                std::numeric_limits<double>::quiet_NaN(), false,
                                true)) {
                    break;
                }
                auto measured = measure(x_curr);
                e_true = measured.first;
                g_true = measured.second;
                if (!std::isfinite(e_true) || !g_true.allFinite()) break;
                outer_admitted =
                    admit(x_curr, e_true, g_true, true) || outer_admitted;
                result.energy_trajectory.push_back(e_true);
                if (e_true <= best_observed_energy) {
                    best_observed_energy = e_true;
                    best_observed_x = x_curr;
                    best_observed_g = g_true;
                }
            }
            if (g_true.norm() < config.conv_tol) {
                flush_outer_retain();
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
            flush_outer_retain();
            break;
        }
#else
        Eigen::VectorXd step = -g_pred;
        double step_norm = step.norm();
        if (!step.allFinite() || !std::isfinite(step_norm)) {
            flush_outer_retain();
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
            flush_outer_retain();
            continue;
        }

        if (!budget_allows()) {
            flush_outer_retain();
            break;
        }
        const double variance = policy == nullptr
                                    ? std::numeric_limits<double>::quiet_NaN()
                                    : energyVarianceAt(gp, x_new);
        if (policy != nullptr &&
            !allow_call(policy::OracleRole::TrustExit, x_new, variance,
                        min_dist, false, false)) {
            flush_outer_retain();
            continue;
        }

        auto [e_new, g_new] = measure(x_new);
        outer_admitted = admit(x_new, e_new, g_new, true) || outer_admitted;
        flush_outer_retain();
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

MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config)
{
    return gp_minimize(std::move(oracle), x_init, atoms_config, config,
                       nullptr);
}

}  // namespace optim
}  // namespace gpr
