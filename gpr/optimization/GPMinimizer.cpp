// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "GPMinimizer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

#include "../auxiliary/AdditionalFunctionality.h"
#include "../ml/GaussianProcessRegression.h"
#include "../neb/Session.h"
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

double maxAtomDisplacement(const Eigen::VectorXd& delta)
{
    const Eigen::Index d = delta.size();
    const Eigen::Index n_atoms = d / 3;
    double max_disp = 0.0;
    for (Eigen::Index a = 0; a < n_atoms; ++a) {
        max_disp = std::max(max_disp, delta.segment<3>(3 * a).norm());
    }
    if (3 * n_atoms < d) {
        max_disp = std::max(max_disp, delta.tail(d - 3 * n_atoms).norm());
    }
    return max_disp;
}

void clipAtomMaxMove(Eigen::VectorXd& delta, double max_move)
{
    if (!(max_move > 0.0) || !std::isfinite(max_move)) return;
    const double max_disp = maxAtomDisplacement(delta);
    if (max_disp > max_move) {
        delta *= (max_move / max_disp);
    }
}

double minTrainingAtomDistance(const Observation& obs, const Eigen::VectorXd& x)
{
    double min_dist = std::numeric_limits<double>::infinity();
    for (Eigen::Index r = 0; r < obs.R.rows(); ++r) {
        const double d_t = maxAtomDisplacement(x - obs.R.row(r).transpose());
        min_dist = std::min(min_dist, d_t);
    }
    return min_dist;
}

Eigen::Index findExactTrainingRow(const Observation& obs,
                                  const Eigen::VectorXd& x)
{
    for (Eigen::Index r = 0; r < obs.R.rows(); ++r) {
        if ((obs.R.row(r).transpose().array() == x.array()).all()) {
            return r;
        }
    }
    return -1;
}

std::vector<Eigen::VectorXd> trainingPositions(const Observation& obs)
{
    std::vector<Eigen::VectorXd> rows;
    rows.reserve(static_cast<std::size_t>(obs.R.rows()));
    for (Eigen::Index r = 0; r < obs.R.rows(); ++r) {
        rows.emplace_back(obs.R.row(r).transpose());
    }
    return rows;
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

    neb::ActiveLearningSession session;
    neb::ActiveLearningSession::PolicyScope policy_scope(
        &session, policy, policy::SearchKind::Minimize);
    session.gp_setup = [&](InputParameters& params, AtomsConfiguration& ac) {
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
        params.fps_history.value = config.fps_history;
        ac = atoms_config;
    };
    session.initialise();
    session.gp.setHssvdBackend(config.use_hssvd_solver);
    session.gp.setObjectiveStationaritySkipAuto(true);
    session.gp.setOptimizationSubsetHistory(config.fps_history);

    int hyperparameter_refits = 0;
    bool has_fitted_gp = false;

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
            state.training_size =
                static_cast<int>(session.training_obs.R.rows());
            state.hyperparameter_refits = hyperparameter_refits;
            state.posterior_variance = variance;
            state.trust_radius = config.trust_radius;
            state.distance_to_training = distance;
            state.within_trust = within_trust;
            state.surrogate_proposes_stop = surrogate_stop;
            state.engine_would_call_oracle = true;
            state.positions = x.data();
            state.n_coords = d;
            state.gp = has_fitted_gp ? &session.gp : nullptr;
            return policy::consensusShouldCallOracle(*policy, state);
        };
    bool pending_retain = false;
    const auto admit = [&](const Eigen::VectorXd& x, double energy,
                           const Eigen::VectorXd& gradient, bool engine_would) {
        if (!engine_would) return;
        bool add = true;
        if (policy != nullptr) {
            policy::CandidatePoint candidate;
            candidate.positions = x;
            candidate.energy = energy;
            candidate.gradient = gradient;
            const std::vector<Eigen::VectorXd> current_rows =
                trainingPositions(session.training_obs);
            const std::vector<int> indices =
                policy::consensusSelectTrainingPoints(*policy, {candidate},
                                                      current_rows);
            add = policy::admitsFirstCandidate(indices);
        }
        if (add) {
            session.appendObservation(x, energy, gradient);
        }
        if (config.max_training_points > 0 &&
            session.training_obs.R.rows() > config.max_training_points) {
            policy::SizeCapPolicy cap(config.max_training_points);
            session.retainTrainingRowsForPolicy(cap);
        }
        pending_retain = true;
    };
    // retain_training_rows runs once after the initial design and once per
    // outer step, after that step's admission.
    const auto retain_admitted = [&]() {
        if (policy != nullptr && pending_retain) {
            session.retainTrainingRowsForPolicy(*policy);
        }
        pending_retain = false;
    };

    // Step 1: Initial oracle evaluations
    if (allow_call(policy::OracleRole::InitialDesign, x_init,
                   std::numeric_limits<double>::quiet_NaN(),
                   std::numeric_limits<double>::infinity(), false, false)) {
        auto [e_init, g_init] = measure(x_init);
        if (std::isfinite(e_init) && g_init.allFinite()) {
            admit(x_init, e_init, g_init, true);
        }
        result.energy_trajectory.push_back(e_init);
        result.e_final = e_init;
        result.g_final = g_init;
    }
    double best_observed_energy = result.e_final;
    Eigen::VectorXd best_observed_x = result.x_final;
    Eigen::VectorXd best_observed_g = result.g_final;
    if (result.oracle_calls == 0) return result;

    // Optional initial perturbations for GP diversity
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
        if (std::isfinite(e_p) && g_p.allFinite()) {
            admit(x_p, e_p, g_p, true);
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
    retain_admitted();

    if (best_observed_g.size() == d && best_observed_g.allFinite() &&
        best_observed_g.norm() < config.conv_tol) {
        result.converged = true;
        result.x_final = best_observed_x;
        result.e_final = best_observed_energy;
        result.g_final = best_observed_g;
        return result;
    }

    Eigen::VectorXd x_curr = best_observed_x;
#ifdef USE_RGMIN
    RgminStep gp_stepper;
#endif

    // Step 2: Main outer loop
    for (int outer = 0; outer < config.max_iter; ++outer) {
        if (!budget_allows()) break;
        if (session.training_obs.R.rows() == 0) break;

        session.publishPolicyProgress(
            outer, result.oracle_calls, hyperparameter_refits,
            static_cast<int>(session.training_obs.R.rows()));
        if (session.hyperparametersNeedRefit()) {
            if (session.refitGPIfTrainingChanged(!has_fitted_gp)) {
                ++hyperparameter_refits;
            }
            has_fitted_gp = true;
        }

        const double trusted_inner_radius = 0.95 * config.trust_radius;
        const int max_inner_steps = 200;
        Eigen::VectorXd x_inner = x_curr;
        bool surrogate_converged = false;
        bool left_trust_region = false;
        bool inner_stopped = false;
        bool retried_overshoot = false;
        double exit_min_dist = 0.0;

        for (int inner = 0; inner < max_inner_steps; ++inner) {
            Observation query;
            query.R.resize(1, d);
            query.R.row(0) = x_inner.transpose();
            session.gp.calculatePotentialDispatched(query);
            const double e_curr = query.E(0, 0);
            Eigen::VectorXd g_pred = query.G.row(0).transpose();
            double g_norm = g_pred.norm();
            if (!g_pred.allFinite() || !std::isfinite(g_norm)) {
                if (inner == 0) {
                    x_inner = best_observed_x;
                    g_pred = best_observed_g;
                    g_norm = g_pred.norm();
                }
                if (!g_pred.allFinite() || !std::isfinite(g_norm)) {
                    inner_stopped = true;
                    break;
                }
            }

            // The surrogate gradient only proposes a stop. Convergence,
            // x_final, e_final and g_final are the oracle's values; a measured
            // gradient above the tolerance becomes the step direction.
            if (g_norm < config.conv_tol) {
                const Eigen::Index held_row =
                    findExactTrainingRow(session.training_obs, x_inner);
                if (held_row >= 0) {
                    const double e_true = session.training_obs.E(held_row, 0);
                    const Eigen::VectorXd g_true =
                        session.training_obs.G.row(held_row).transpose();
                    if (g_true.norm() < config.conv_tol) {
                        result.converged = true;
                        result.x_final = x_inner;
                        result.e_final = e_true;
                        result.g_final = g_true;
                        inner_stopped = true;
                        break;
                    }
                    g_pred = g_true;
                    g_norm = g_true.norm();
                } else {
                    surrogate_converged = true;
                    break;
                }
            }

            Eigen::VectorXd x_trial = x_inner;
#ifdef USE_RGMIN
            if (!gp_stepper.step(x_trial, g_pred, 0.0, 1.0)) {
                inner_stopped = true;
                break;
            }
            Eigen::VectorXd step = x_trial - x_inner;
            if (!step.allFinite()) {
                inner_stopped = true;
                break;
            }
            clipAtomMaxMove(step, config.max_move);
            Eigen::VectorXd x_next = x_inner + step;
#else
            Eigen::VectorXd step = -g_pred;
            if (!step.allFinite()) {
                inner_stopped = true;
                break;
            }
            clipAtomMaxMove(step, config.max_move);
            Eigen::VectorXd x_next = x_inner + step;
#endif
            result.total_iterations = outer + 1;

            const double min_dist =
                minTrainingAtomDistance(session.training_obs, x_next);
            if (min_dist >= trusted_inner_radius) {
#ifdef USE_RGMIN
                if (!retried_overshoot && std::isfinite(e_curr) &&
                    g_pred.dot(step) < 0.0) {
                    Observation probe;
                    probe.R.resize(1, d);
                    probe.R.row(0) = x_next.transpose();
                    session.gp.calculatePotentialDispatched(probe);
                    const double e_next = probe.E(0, 0);
                    const Eigen::VectorXd g_next = probe.G.row(0).transpose();
                    if (std::isfinite(e_next) && g_next.allFinite() &&
                        e_next > e_curr && g_next.dot(step) > 0.0) {
                        Eigen::VectorXd discard = x_next;
                        (void)gp_stepper.step(discard, g_next, 0.0, 1.0);
                        retried_overshoot = true;
                        continue;
                    }
                }
#endif
                x_inner = x_next;
                left_trust_region = true;
                exit_min_dist = min_dist;
                break;
            }

            x_inner = x_next;
            if (step.norm() <= 1e-14) {
                break;
            }
        }

        if (result.converged || inner_stopped) {
            break;
        }

        if (surrogate_converged) {
            const double min_dist =
                minTrainingAtomDistance(session.training_obs, x_inner);
            const double variance =
                policy == nullptr ? std::numeric_limits<double>::quiet_NaN()
                                  : energyVarianceAt(session.gp, x_inner);
            if (!allow_call(policy::OracleRole::ConvergenceCheck, x_inner,
                            variance, min_dist, true, true)) {
                break;
            }
            auto [e_true, g_true] = measure(x_inner);
            if (!std::isfinite(e_true) || !g_true.allFinite()) break;
            admit(x_inner, e_true, g_true, true);
            retain_admitted();
            result.energy_trajectory.push_back(e_true);
            if (e_true <= best_observed_energy) {
                best_observed_energy = e_true;
                x_curr = x_inner;
                best_observed_x = x_inner;
                best_observed_g = g_true;
            } else {
#ifdef USE_RGMIN
                Eigen::VectorXd discard = x_inner;
                (void)gp_stepper.step(discard, g_true, 0.0, 1.0);
#endif
                x_curr = best_observed_x;
            }
            if (g_true.norm() < config.conv_tol) {
                result.converged = true;
                result.x_final = x_inner;
                result.e_final = e_true;
                result.g_final = g_true;
                break;
            }
            continue;
        }

        if (!left_trust_region) {
            x_curr = x_inner;
            continue;
        }

        if (!budget_allows()) break;
        const double variance = policy == nullptr
                                    ? std::numeric_limits<double>::quiet_NaN()
                                    : energyVarianceAt(session.gp, x_inner);
        if (policy != nullptr &&
            !allow_call(policy::OracleRole::TrustExit, x_inner, variance,
                        exit_min_dist, false, false)) {
            x_curr = x_inner;
            continue;
        }

        auto [e_new, g_new] = measure(x_inner);
        if (!std::isfinite(e_new) || !g_new.allFinite()) break;
        admit(x_inner, e_new, g_new, true);
        retain_admitted();
        result.energy_trajectory.push_back(e_new);

        if (e_new <= best_observed_energy) {
            best_observed_energy = e_new;
            x_curr = x_inner;
            best_observed_x = x_inner;
            best_observed_g = g_new;
        } else {
#ifdef USE_RGMIN
            Eigen::VectorXd discard = x_inner;
            (void)gp_stepper.step(discard, g_new, 0.0, 1.0);
#endif
            x_curr = best_observed_x;
        }

        if (g_new.norm() < config.conv_tol) {
            result.converged = true;
            result.x_final = x_inner;
            result.e_final = e_new;
            result.g_final = g_new;
            break;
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
