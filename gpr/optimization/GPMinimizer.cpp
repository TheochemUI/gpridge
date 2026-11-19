// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "GPMinimizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "../auxiliary/AdditionalFunctionality.h"
#include "../auxiliary/MinImage.h"
#include "../auxiliary/ProblemSetUp.h"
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
                std::vector<Eigen::VectorXd>& gradients,
                std::vector<Eigen::VectorXd>& full_gradients)
{
    const std::vector<int> keep = policy.retain_training_rows(positions);
    if (policy::indexListIsIdentity(keep, static_cast<int>(positions.size()))) {
        return;
    }
    std::vector<Eigen::VectorXd> next_positions;
    std::vector<double> next_energies;
    std::vector<Eigen::VectorXd> next_gradients;
    std::vector<Eigen::VectorXd> next_full_gradients;
    next_positions.reserve(keep.size());
    next_energies.reserve(keep.size());
    next_gradients.reserve(keep.size());
    next_full_gradients.reserve(keep.size());
    for (const int index: keep) {
        if (index < 0 || index >= static_cast<int>(positions.size())) continue;
        const std::size_t row = static_cast<std::size_t>(index);
        next_positions.push_back(positions[row]);
        next_energies.push_back(energies[row]);
        next_gradients.push_back(gradients[row]);
        next_full_gradients.push_back(full_gradients[row]);
    }
    positions.swap(next_positions);
    energies.swap(next_energies);
    gradients.swap(next_gradients);
    full_gradients.swap(next_full_gradients);
}

}  // namespace

MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config,
                               const policy::TrainingPolicy* policy)
{
    const Eigen::Index n_total = atoms_config.is_frozen.size();
    std::vector<int> moving_cols;
    if (n_total > 0 && x_init.size() == 3 * n_total) {
        moving_cols.reserve(static_cast<std::size_t>(x_init.size()));
        for (Eigen::Index a = 0; a < n_total; ++a) {
            if (*(atoms_config.is_frozen.data() + a) == MOVING_ATOM) {
                const int base = static_cast<int>(3 * a);
                moving_cols.push_back(base);
                moving_cols.push_back(base + 1);
                moving_cols.push_back(base + 2);
            }
        }
    }
    const bool has_frozen =
        n_total > 0 && x_init.size() == 3 * n_total &&
        static_cast<Eigen::Index>(moving_cols.size()) < x_init.size();

    MinimizationResult result;
    result.x_final = x_init;

    const auto budget_allows = [&]() {
        return config.max_oracle_calls <= 0 ||
               result.oracle_calls < config.max_oracle_calls;
    };

    if (has_frozen && moving_cols.empty()) {
        bool allow = budget_allows();
        if (allow && policy != nullptr) {
            policy::SearchState state;
            state.kind = policy::SearchKind::Minimize;
            state.role = policy::OracleRole::InitialDesign;
            state.iteration = 0;
            state.oracle_calls = 0;
            state.training_size = 0;
            state.hyperparameter_refits = 0;
            state.posterior_variance = std::numeric_limits<double>::quiet_NaN();
            state.trust_radius = config.trust_radius;
            state.distance_to_training =
                std::numeric_limits<double>::infinity();
            state.within_trust = false;
            state.surrogate_proposes_stop = false;
            state.engine_would_call_oracle = true;
            state.positions = x_init.data();
            state.n_coords = static_cast<int>(x_init.size());
            state.gp = nullptr;
            allow = policy->should_call_oracle(state);
        }
        if (allow) {
            ++result.oracle_calls;
            auto [e0, g0] = oracle(x_init);
            (void)g0;
            result.e_final = e0;
            result.energy_trajectory.push_back(e0);
            result.g_final = Eigen::VectorXd::Zero(x_init.size());
            result.converged = std::isfinite(e0);
        }
        return result;
    }

    const int d = has_frozen ? static_cast<int>(moving_cols.size())
                             : static_cast<int>(x_init.size());

    const auto pack = [&](const Eigen::VectorXd& v_full) -> Eigen::VectorXd {
        if (!has_frozen) return v_full;
        Eigen::VectorXd out(d);
        for (int j = 0; j < d; ++j)
            out(j) = v_full(moving_cols[j]);
        return out;
    };

    const auto unpack = [&](const Eigen::VectorXd& v_mov) -> Eigen::VectorXd {
        if (!has_frozen) return v_mov;
        Eigen::VectorXd full = x_init;
        for (int j = 0; j < d; ++j)
            full(moving_cols[j]) = v_mov(j);
        return full;
    };

    const auto mask_grad =
        [&](const Eigen::VectorXd& g_full) -> Eigen::VectorXd {
        if (!has_frozen) return g_full;
        Eigen::VectorXd out = Eigen::VectorXd::Zero(x_init.size());
        for (int j = 0; j < d; ++j)
            out(moving_cols[j]) = g_full(moving_cols[j]);
        return out;
    };

    AtomsConfiguration gp_atoms = atoms_config;
    if (has_frozen) {
        if (gp_atoms.positions.size() != x_init.size()) {
            gp_atoms.positions =
                Eigen::Map<const FieldMatrixd>(x_init.data(), 1, x_init.size());
        }
        if (gp_atoms.type.size() != n_total) {
            gp_atoms.type.resize(1, n_total);
            gp_atoms.type.setZero();
        }
        if (gp_atoms.pairtype.rows() == 0) {
            const int n_types =
                std::max(1, static_cast<int>(gp_atoms.type.maxCoeff()) + 1);
            gp_atoms.pairtype.resize(n_types, n_types);
            gp_atoms.pairtype.setConstant(EMPTY);
            gp_atoms.n_pt = 0;
        }
        if (gp_atoms.atoms_froz_active.type.size() == 0 &&
            gp_atoms.atoms_froz_inactive.type.size() == 0) {
            const Index_t n_mov = static_cast<Index_t>(d / 3);
            const Index_t n_fro = static_cast<Index_t>(n_total) - n_mov;
            gp_atoms.atoms_mov.resize(n_mov);
            if (n_fro > 0) gp_atoms.atoms_froz_inactive.resize(n_fro);
            Index_t cm = 0, cf = 0;
            for (Eigen::Index a = 0; a < n_total; ++a) {
                const auto pos =
                    coord::at(gp_atoms.positions, static_cast<Index_t>(a));
                if (*(gp_atoms.is_frozen.data() + a) == MOVING_ATOM) {
                    coord::set(gp_atoms.atoms_mov.positions, 0, cm, pos);
                    gp_atoms.atoms_mov.type(0, cm) = gp_atoms.type(0, a);
                    ++cm;
                } else {
                    coord::set(gp_atoms.atoms_froz_inactive.positions, 0, cf,
                               pos);
                    gp_atoms.atoms_froz_inactive.type(0, cf) =
                        gp_atoms.type(0, a);
                    ++cf;
                }
            }
            aux::ProblemSetUp setup;
            setup.setPairtypeForMovingAtoms(gp_atoms.atoms_mov.type,
                                            gp_atoms.n_pt, gp_atoms.pairtype);
            Coord r0(1, d);
            r0.row(0) = pack(x_init).transpose();
            setup.activateFrozenAtoms(r0, 4.0, gp_atoms);
            gp_atoms.seedNearestNeighbourFromActive();
        }
    }

    const geometry::PairBox box(gp_atoms.cell);
    const auto coord_distance = [&](const Eigen::VectorXd& a,
                                    const Eigen::VectorXd& b) -> double {
        if (!box.periodic() || (a.size() % 3 != 0)) return (a - b).norm();
        double sum2 = 0.0;
        for (Eigen::Index m = 0, n_pts = a.size() / 3; m < n_pts; ++m) {
            sum2 += box.dist2(a.segment<3>(3 * m), b.segment<3>(3 * m));
        }
        return std::sqrt(sum2);
    };

    // Accumulated training data (in moving coordinates of dimension d)
    std::vector<Eigen::VectorXd> train_R;
    std::vector<double> train_E;
    std::vector<Eigen::VectorXd> train_G;
    std::vector<Eigen::VectorXd> train_G_full;
    int hyperparameter_refits = 0;
    Eigen::VectorXd frozen_theta;
    GaussianProcessRegression* active_gp = nullptr;

    // Every attempted evaluation counts toward max_oracle_calls, finite or
    // not, and no evaluation is started once the budget is spent.
    const auto measure = [&](const Eigen::VectorXd& x_mov)
        -> std::tuple<double, Eigen::VectorXd, Eigen::VectorXd> {
        ++result.oracle_calls;
        auto [e, g_raw] = oracle(unpack(x_mov));
        return {e, pack(g_raw), mask_grad(g_raw)};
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
            return policy->should_call_oracle(state);
        };
    const auto admit = [&](const Eigen::VectorXd& x, double energy,
                           const Eigen::VectorXd& gradient,
                           const Eigen::VectorXd& full_gradient,
                           bool engine_would) {
        if (!engine_would) return;
        bool add = true;
        if (policy != nullptr) {
            policy::CandidatePoint candidate;
            candidate.positions = x;
            candidate.energy = energy;
            candidate.gradient = gradient;
            const std::vector<int> indices =
                policy->select_training_points({candidate}, train_R);
            add = policy::admitsFirstCandidate(indices);
        }
        if (add) {
            train_R.push_back(x);
            train_E.push_back(energy);
            train_G.push_back(gradient);
            train_G_full.push_back(full_gradient);
        }
        if (policy != nullptr) {
            retainRows(*policy, train_R, train_E, train_G, train_G_full);
        }
    };

    const Eigen::VectorXd x0_mov = pack(x_init);

    // Step 1: Initial oracle evaluations
    double best_observed_energy = result.e_final;
    Eigen::VectorXd best_observed_x = x0_mov;
    Eigen::VectorXd best_observed_g = Eigen::VectorXd::Zero(d);
    Eigen::VectorXd best_observed_g_full = Eigen::VectorXd::Zero(x_init.size());
    if (allow_call(policy::OracleRole::InitialDesign, x0_mov,
                   std::numeric_limits<double>::quiet_NaN(),
                   std::numeric_limits<double>::infinity(), false, false)) {
        auto [e_init, g_init, g_init_full] = measure(x0_mov);
        admit(x0_mov, e_init, g_init, g_init_full, true);
        result.energy_trajectory.push_back(e_init);
        result.e_final = e_init;
        result.g_final = g_init_full;
        best_observed_energy = e_init;
        best_observed_g = g_init;
        best_observed_g_full = g_init_full;
    }
    if (result.oracle_calls == 0) return result;

    // Perturb initial point for GP diversity (moving coordinates only)
    std::mt19937 rng(config.seed);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    for (int k = 0; k < config.n_initial_perturb; ++k) {
        if (!budget_allows()) break;
        Eigen::VectorXd x_p = x0_mov;
        for (int i = 0; i < d; ++i) {
            x_p(i) += dist(rng) * config.perturb_scale;
        }
        if (!allow_call(policy::OracleRole::InitialDesign, x_p,
                        std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity(), false,
                        false)) {
            continue;
        }
        auto [e_p, g_p, g_p_full] = measure(x_p);
        if (std::isfinite(e_p) && g_p.allFinite()) {
            admit(x_p, e_p, g_p, g_p_full, true);
            if (e_p < best_observed_energy) {
                best_observed_energy = e_p;
                result.x_final = unpack(x_p);
                result.e_final = e_p;
                result.g_final = g_p_full;
                best_observed_x = x_p;
                best_observed_g = g_p;
                best_observed_g_full = g_p_full;
            }
        }
    }

    Eigen::VectorXd x_curr = x0_mov;
#ifdef USE_RGMIN
    RgminStep gp_stepper;
#endif

    // Step 2: Main outer loop
    for (int outer = 0; outer < config.max_iter; ++outer) {
        if (!budget_allows())
            break;
        if (train_R.empty()) break;

        if (has_frozen) {
            Coord r_curr(1, d);
            r_curr.row(0) = x_curr.transpose();
            aux::ProblemSetUp setup;
            setup.activateFrozenAtoms(r_curr, 4.0, gp_atoms);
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
        active_gp = &gp;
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

        gp.initialize(params, gp_atoms);
        gp.setHyperparameters(obs, gp_atoms);
        if (policy == nullptr) {
            gp.optimize(obs);
            ++hyperparameter_refits;
        } else {
            policy::SearchState state;
            state.kind = policy::SearchKind::Minimize;
            state.iteration = outer;
            state.oracle_calls = result.oracle_calls;
            state.training_size = n_obs;
            state.hyperparameter_refits = hyperparameter_refits;
            state.engine_would_retrain = true;
            state.engine_would_rebuild_factor = true;
            state.gp = &gp;
            const bool retrain = policy->should_retrain_hyperparameters(state);
            if (retrain) {
                gp.optimize(obs);
                ++hyperparameter_refits;
                frozen_theta = gp.packInlaHyperparameters();
            } else {
                const Eigen::VectorXd seeded = gp.packInlaHyperparameters();
                if (frozen_theta.size() > 0 &&
                    frozen_theta.size() == seeded.size()) {
                    gp.setParameters(frozen_theta);
                } else {
                    frozen_theta = seeded;
                }
                gp.updateModelWithFullData(obs);
            }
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
            Eigen::VectorXd g_true_full;
            if (held != train_R.end()) {
                const auto row = static_cast<std::size_t>(
                    std::distance(train_R.begin(), held));
                e_true = train_E[row];
                g_true = train_G[row];
                g_true_full = train_G_full[row];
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
                auto [em, gm, gm_full] = measure(x_curr);
                e_true = em;
                g_true = gm;
                g_true_full = gm_full;
                if (!std::isfinite(e_true) || !g_true.allFinite()) break;
                admit(x_curr, e_true, g_true, g_true_full, true);
                result.energy_trajectory.push_back(e_true);
                if (e_true <= best_observed_energy) {
                    best_observed_energy = e_true;
                    best_observed_x = x_curr;
                    best_observed_g = g_true;
                    best_observed_g_full = g_true_full;
                }
            }
            if (g_true.norm() < config.conv_tol) {
                result.converged = true;
                result.x_final = unpack(x_curr);
                result.e_final = e_true;
                result.g_final = g_true_full;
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
            double d_t = coord_distance(x_new, x_t);
            min_dist = std::min(min_dist, d_t);
        }

        result.total_iterations = outer + 1;

        const double trusted_inner_radius = 0.95 * config.trust_radius;
        if (min_dist < trusted_inner_radius) {
            x_curr = x_new;
            continue;
        }

        if (!budget_allows()) break;
        const double variance = policy == nullptr
                                    ? std::numeric_limits<double>::quiet_NaN()
                                    : energyVarianceAt(gp, x_new);
        if (policy != nullptr &&
            !allow_call(policy::OracleRole::TrustExit, x_new, variance,
                        min_dist, false, false)) {
            continue;
        }

        auto [e_new, g_new, g_new_full] = measure(x_new);
        if (!std::isfinite(e_new) || !g_new.allFinite()) continue;
        admit(x_new, e_new, g_new, g_new_full, true);
        result.energy_trajectory.push_back(e_new);

        if (e_new <= best_observed_energy) {
            best_observed_energy = e_new;
            x_curr = x_new;
            best_observed_x = x_new;
            best_observed_g = g_new;
            best_observed_g_full = g_new_full;
        }
    }

    if (!result.converged) {
        result.x_final = unpack(best_observed_x);
        result.e_final = best_observed_energy;
        result.g_final = best_observed_g_full;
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
