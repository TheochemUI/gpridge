// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "GPMinimizer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>

#include "../../managers/io/GpState.h"
#include "../auxiliary/AdditionalFunctionality.h"
#include "../ml/GaussianProcessRegression.h"
#include "../neb/Session.h"
#include "LBFGS.h"
#include "RgminStep.h"
#include "TrustRegionSegment.h"

namespace gpr {
namespace optim {
namespace {

using detail::maxAtomDisplacement;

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

void clipAtomMaxMove(Eigen::VectorXd& delta, double max_move)
{
    if (!(max_move > 0.0) || !std::isfinite(max_move) || delta.size() == 0)
        return;
    const double max_disp = maxAtomDisplacement(delta);
    if (std::isfinite(max_disp)) {
        if (max_disp > max_move) delta *= (max_move / max_disp);
        return;
    }
    const double peak = delta.cwiseAbs().maxCoeff();
    if (std::isfinite(peak) && peak > max_move) delta *= (max_move / peak);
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

class RecentAnchoredSizeCapPolicy final : public policy::TrainingPolicy {
public:
    explicit RecentAnchoredSizeCapPolicy(int max_size,
                                         Eigen::VectorXd anchor_pos)
        : max_size_(max_size), anchor_pos_(std::move(anchor_pos))
    {
    }

    [[nodiscard]] std::vector<int> retain_training_rows(
        const std::vector<Eigen::VectorXd>& current_positions) const override
    {
        const int n = static_cast<int>(current_positions.size());
        if (max_size_ <= 0 || n <= max_size_) {
            std::vector<int> all(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                all[static_cast<std::size_t>(i)] = i;
            }
            return all;
        }
        std::vector<int> selected;
        selected.reserve(static_cast<std::size_t>(max_size_));
        std::vector<bool> chosen(static_cast<std::size_t>(n), false);
        const auto pick = [&](int idx) {
            if (idx < 0 || idx >= n || chosen[static_cast<std::size_t>(idx)] ||
                static_cast<int>(selected.size()) >= max_size_) {
                return;
            }
            chosen[static_cast<std::size_t>(idx)] = true;
            selected.push_back(idx);
        };
        pick(n - 1);
        if (anchor_pos_.size() > 0) {
            for (int i = n - 1; i >= 0; --i) {
                if (neb::detail::positionsCoincide(
                        current_positions[static_cast<std::size_t>(i)],
                        anchor_pos_)) {
                    pick(i);
                    break;
                }
            }
        }
        if (max_size_ >= 2 && static_cast<int>(selected.size()) < 2) {
            pick(n - 2);
        }

        std::vector<double> min_dist_sq(
            static_cast<std::size_t>(n),
            std::numeric_limits<double>::infinity());
        for (int s: selected) {
            for (int i = 0; i < n; ++i) {
                const double d2 =
                    (current_positions[static_cast<std::size_t>(i)] -
                     current_positions[static_cast<std::size_t>(s)])
                        .squaredNorm();
                min_dist_sq[static_cast<std::size_t>(i)] =
                    std::min(min_dist_sq[static_cast<std::size_t>(i)], d2);
            }
        }
        while (static_cast<int>(selected.size()) < max_size_) {
            int next = -1;
            double best = -1.0;
            for (int i = 0; i < n; ++i) {
                if (chosen[static_cast<std::size_t>(i)]) continue;
                const double d2 = min_dist_sq[static_cast<std::size_t>(i)];
                if (d2 > best) {
                    best = d2;
                    next = i;
                }
            }
            if (next < 0) break;
            pick(next);
            for (int i = 0; i < n; ++i) {
                const double d2 =
                    (current_positions[static_cast<std::size_t>(i)] -
                     current_positions[static_cast<std::size_t>(next)])
                        .squaredNorm();
                min_dist_sq[static_cast<std::size_t>(i)] =
                    std::min(min_dist_sq[static_cast<std::size_t>(i)], d2);
            }
        }
        std::sort(selected.begin(), selected.end());
        return selected;
    }

private:
    int max_size_ = 0;
    Eigen::VectorXd anchor_pos_;
};

std::vector<Eigen::VectorXd> trainingPositions(const Observation& obs)
{
    std::vector<Eigen::VectorXd> rows;
    rows.reserve(static_cast<std::size_t>(obs.R.rows()));
    for (Eigen::Index r = 0; r < obs.R.rows(); ++r) {
        rows.emplace_back(obs.R.row(r).transpose());
    }
    return rows;
}

void refuseStaleMinimizationConfig(const MinimizationConfig& config)
{
    struct Prefix {
        std::uint32_t abi_version;
        std::uint32_t reserved;
        std::uint32_t config_bytes;
        std::uint32_t result_bytes;
    };
    static_assert(std::is_standard_layout_v<MinimizationConfig>);
    static_assert(sizeof(Prefix) == 16);
    static_assert(offsetof(MinimizationConfig, abi_version) == 0);
    static_assert(offsetof(MinimizationConfig, reserved) == 4);
    static_assert(offsetof(MinimizationConfig, config_bytes) == 8);
    static_assert(offsetof(MinimizationConfig, result_bytes) == 12);
    static_assert(offsetof(MinimizationConfig, trust_radius) == 16);
    Prefix prefix{};
    std::memcpy(&prefix, &config, sizeof(prefix));
    const auto expected = compiledMinimizationLayout();
    if (prefix.abi_version == expected.version &&
        prefix.config_bytes == expected.config_bytes &&
        prefix.result_bytes == expected.result_bytes)
        return;
    throw std::runtime_error(
        "MinimizationConfig layout mismatch: caller reported version " +
        std::to_string(prefix.abi_version) + " (" +
        std::to_string(prefix.config_bytes) + " config bytes, " +
        std::to_string(prefix.result_bytes) +
        " result bytes) but this libgpridge has version " +
        std::to_string(expected.version) + " (" +
        std::to_string(expected.config_bytes) + " config bytes, " +
        std::to_string(expected.result_bytes) + " result bytes)");
}

}  // namespace

MinimizationLayoutStamp libraryMinimizationLayout()
{
    return compiledMinimizationLayout();
}

MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config,
                               const policy::TrainingPolicy* policy,
                               const Observation* seed,
                               const io::TrainedGpState* gp_state)
{
    refuseStaleMinimizationConfig(config);
    if (config.max_inner_steps < 1) {
        throw std::invalid_argument(
            "MinimizationConfig::max_inner_steps must be >= 1");
    }
    // Direct BFGS maintains positive definiteness for positive-curvature
    // secants. SR1 and Bofill deliberately retain indefinite curvature, so
    // they cannot safely initialise a minimization Newton solve.
    if (config.secant.seed_curvature &&
        config.secant.method != SecantHessianMethod::BFGS)
        throw std::invalid_argument(
            "minimization secant curvature seed requires the BFGS method");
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

    bool warm_kernel_pending = false;
    if (seed != nullptr || gp_state != nullptr) {
        io::TrainedGpState warm;
        if (gp_state != nullptr) warm = *gp_state;
        if (seed != nullptr && seed->R.rows() > 0)
            warm.observations = io::observationState(*seed).observations;
        if (warm.observations.R.rows() > 0 || warm.has_pair_kernel) {
            result.prior_observations = io::seedSession(
                session, warm, /*require_identity=*/true, x_init.size());
            warm_kernel_pending = warm.has_pair_kernel;
        }
    }

    int hyperparameter_refits = 0;
    bool has_fitted_gp = false;
    bool has_conditioned_gp = false;
    Eigen::Index seeded_row_count = 0;
    SecantHessian secant(config.secant.method);
    std::size_t checked_secant_pairs = 0;
    std::size_t prior_secant_pairs = 0;
    SecantNewtonFactor newton_factor;
    std::size_t newton_factor_pairs = 0;
    // A secant Newton step moves no atom farther than one trusted step.
    double seed_bound = std::numeric_limits<double>::infinity();
    if (config.max_move > 0.0 && std::isfinite(config.max_move))
        seed_bound = config.max_move;
    if (config.trust_radius > 0.0 && std::isfinite(config.trust_radius))
        seed_bound = std::min(seed_bound, config.trust_radius);

    // Every attempted evaluation counts toward max_oracle_calls, finite or
    // not, and no evaluation is started once the budget is spent.
    const auto budget_allows = [&]() {
        return config.max_oracle_calls <= 0 ||
               result.oracle_calls < config.max_oracle_calls;
    };
    const auto measure = [&](const Eigen::VectorXd& x) {
        ++result.oracle_calls;
        auto measured = oracle(x);
        // A non-finite energy is still an observation. The secant then drops
        // its reference energy instead of keeping the previous geometry's.
        if (config.secant.enabled() && measured.second.size() == x.size() &&
            measured.second.allFinite()) {
            const bool had_reference =
                secant.referencePosition().size() == x.size();
            const bool moved =
                had_reference &&
                !(secant.referencePosition().array() == x.array()).all();
            const bool updated =
                secant.observe(x, measured.second, measured.first);
            if (moved && !updated) ++result.secant_update_failures;
            result.secant_pairs = static_cast<int>(secant.pairs());
        }
        return measured;
    };
    const auto allow_call = [&](policy::OracleRole role,
                                const Eigen::VectorXd& x, double variance,
                                double distance, bool within_trust,
                                bool surrogate_stop) {
        if (!budget_allows()) return false;
        if (policy == nullptr) return true;
        policy::SearchState state;
        state.kind = policy::SearchKind::Minimize;
        state.role = role;
        state.iteration = result.total_iterations;
        state.oracle_calls = result.oracle_calls;
        state.training_size = static_cast<int>(session.training_obs.R.rows());
        state.hyperparameter_refits = hyperparameter_refits;
        state.posterior_variance = variance;
        state.trust_radius = config.trust_radius;
        state.distance_to_training = distance;
        state.within_trust = within_trust;
        state.surrogate_proposes_stop = surrogate_stop;
        state.engine_would_call_oracle = true;
        state.positions = x.data();
        state.n_coords = d;
        state.gp = has_conditioned_gp ? &session.gp : nullptr;
        return policy::consensusShouldCallOracle(*policy, state);
    };
    double best_observed_energy = std::numeric_limits<double>::infinity();
    Eigen::VectorXd best_observed_x = x_init;
    Eigen::VectorXd best_observed_g = Eigen::VectorXd::Zero(d);
    bool has_best_observed = false;
    result.e_final = std::numeric_limits<double>::quiet_NaN();
    result.g_final =
        Eigen::VectorXd::Constant(d, std::numeric_limits<double>::quiet_NaN());

    // Exact, unmerged oracle evaluations. ActiveLearningSession merges
    // near-coincident rows (within 1e-6) by averaging targets, so convergence
    // checks and returned results must never read from session.training_obs.
    struct RawOracleObservation {
        Eigen::VectorXd x;
        double energy = 0.0;
        Eigen::VectorXd gradient;
    };
    std::vector<RawOracleObservation> raw_oracle_obs;
    const auto find_exact_raw_observation =
        [&](const Eigen::VectorXd& x) -> const RawOracleObservation* {
        for (auto it = raw_oracle_obs.rbegin(); it != raw_oracle_obs.rend();
             ++it) {
            if (it->x.size() == x.size() &&
                (it->x.array() == x.array()).all()) {
                return &(*it);
            }
        }
        return nullptr;
    };

    bool pending_retain = false;
    const auto admit = [&](const Eigen::VectorXd& x, double energy,
                           const Eigen::VectorXd& gradient, bool engine_would) {
        if (!engine_would) return false;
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
            const Eigen::VectorXd anchor =
                has_best_observed ? best_observed_x : x;
            RecentAnchoredSizeCapPolicy cap(config.max_training_points, anchor);
            session.retainTrainingRowsForPolicy(cap);
        }
        pending_retain = true;
        return add &&
               neb::detail::findPositionRow(session.training_obs, x) >= 0;
    };
    // retain_training_rows runs once after the initial design and once per
    // outer step, after that step's admission.
    const auto retain_admitted = [&]() {
        if (policy != nullptr && pending_retain) {
            session.retainTrainingRowsForPolicy(*policy);
        }
        pending_retain = false;
    };

    const auto record_initial_observation =
        [&](const Eigen::VectorXd& x, double energy,
            const Eigen::VectorXd& gradient) {
            if (!std::isfinite(energy) || gradient.size() != d ||
                !gradient.allFinite()) {
                return false;
            }
            raw_oracle_obs.push_back({x, energy, gradient});
            result.energy_trajectory.push_back(energy);
            if (!has_best_observed || energy < best_observed_energy) {
                best_observed_energy = energy;
                best_observed_x = x;
                best_observed_g = gradient;
                has_best_observed = true;
                result.x_final = x;
                result.e_final = energy;
                result.g_final = gradient;
            }
            return admit(x, energy, gradient, true);
        };

    for (Eigen::Index row = 0; row < session.training_obs.R.rows(); ++row) {
        const Eigen::VectorXd seeded_x =
            session.training_obs.R.row(row).transpose();
        const double seeded_energy = session.training_obs.E(row, 0);
        const Eigen::VectorXd seeded_gradient =
            session.training_obs.G.row(row).transpose();
        if (seeded_x.size() != d)
            throw std::runtime_error(
                "gp-state.npz coordinates do not match this search (" +
                std::to_string(seeded_x.size()) + " columns, this search has " +
                std::to_string(d) + ")");
        if (!seeded_x.allFinite() || !std::isfinite(seeded_energy) ||
            seeded_gradient.size() != d || !seeded_gradient.allFinite())
            throw std::runtime_error("gp-state.npz seed row " +
                                     std::to_string(row) + " is non-finite");
        raw_oracle_obs.push_back({seeded_x, seeded_energy, seeded_gradient});
    }

    // Step 1: Initial oracle evaluations. A seed row at x_init is prior
    // data and is not an oracle call, so it is not an energy_trajectory
    // entry. The returned energy and gradient still come from that row.
    if (const RawOracleObservation* seeded =
            find_exact_raw_observation(x_init)) {
        best_observed_energy = seeded->energy;
        best_observed_x = seeded->x;
        best_observed_g = seeded->gradient;
        has_best_observed = true;
        result.x_final = seeded->x;
        result.e_final = seeded->energy;
        result.g_final = seeded->gradient;
    } else if (allow_call(policy::OracleRole::InitialDesign, x_init,
                          std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity(), false,
                          false)) {
        auto [e_init, g_init] = measure(x_init);
        record_initial_observation(x_init, e_init, g_init);
    }
    if (!has_best_observed && result.oracle_calls == 0) return result;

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
        record_initial_observation(x_p, e_p, g_p);
    }
    retain_admitted();

    if (!has_best_observed) {
        return result;
    }

    if (best_observed_g.size() == d && best_observed_g.allFinite() &&
        best_observed_g.norm() < config.conv_tol) {
        result.converged = true;
        result.x_final = best_observed_x;
        result.e_final = best_observed_energy;
        result.g_final = best_observed_g;
        return result;
    }

    if (session.training_obs.R.rows() == 0) {
        return result;
    }

    Eigen::VectorXd x_curr = best_observed_x;
    RgminStep gp_stepper;

    // Step 2: Main outer loop
    for (int outer = 0; outer < config.max_iter; ++outer) {
        if (!budget_allows()) break;
        if (session.training_obs.R.rows() == 0) break;

        if (warm_kernel_pending) {
            session.applySeededModel();
            if (session.gp.hasBeenOptimized()) {
                session.noteExternalHyperparameterFit();
                seeded_row_count = session.training_obs.R.rows();
                has_fitted_gp = true;
                has_conditioned_gp = true;
                gp_stepper.forget();
            }
            warm_kernel_pending = false;
        }

        session.publishPolicyProgress(
            result.total_iterations, result.oracle_calls, hyperparameter_refits,
            static_cast<int>(session.training_obs.R.rows()));
        // The GP is conditioned on the residual of the latest secant
        // quadratic, which moves with every accepted pair.
        bool secant_prior_moved = false;
        if (config.secant.quadratic_prior_mean && secant.available() &&
            prior_secant_pairs != secant.pairs()) {
            // referenceEnergy() throws when the accepted geometry had a
            // non-finite oracle energy. Refuse that pair here, with the
            // reason, instead of aborting inside the accessor.
            if (!secant.hasReferenceEnergy())
                throw std::runtime_error(
                    "secant quadratic prior mean requires a finite oracle "
                    "energy at the reference geometry");
            session.gp.setSecantQuadraticPrior(
                secant.referencePosition(), secant.referenceGradient(),
                secant.hessian(), secant.referenceEnergy());
            prior_secant_pairs = secant.pairs();
            secant_prior_moved = true;
        }
        if (!session.hyperparametersNeedRefit() && secant_prior_moved) {
            session.conditionGPOnTrainingData();
            has_conditioned_gp = true;
            gp_stepper.forget();
        }
        if (session.hyperparametersNeedRefit()) {
            session.gp.setOptimizationSubsetHistory(config.fps_history);
            const Eigen::Index current_rows = session.training_obs.R.rows();
            const bool reinit_seeds =
                !has_fitted_gp ||
                (seeded_row_count < 3 && current_rows > seeded_row_count);
            if (session.refitGP(reinit_seeds)) {
                ++hyperparameter_refits;
                has_fitted_gp = true;
                if (reinit_seeds) {
                    seeded_row_count = std::min<Eigen::Index>(
                        3, std::max(seeded_row_count, current_rows));
                }
            }
            has_conditioned_gp = true;
            gp_stepper.forget();
        }

        // Compare the posterior Hessian action with the latest true-gradient
        // secant. A disagreement buys exactly one forward force probe along
        // that visited direction; the next outer conditions the posterior on
        // the resulting row.
        if (config.secant.consistency_check && secant.available() &&
            secant.pairs() > checked_secant_pairs) {
            const Eigen::VectorXd direction =
                secant.lastDirection().normalized();
            Coord at_reference(1, d);
            at_reference.row(0) = secant.referencePosition().transpose();
            Eigen::VectorXd posterior_action;
            if (!session.gp.calculateMeanHessianVectorDispatched(
                    at_reference, direction, posterior_action)) {
                throw std::runtime_error(
                    "secant consistency requested but GP Hessian action "
                    "is unavailable");
            }
            const SecantConsistency consistency = secant.consistency(
                posterior_action, config.secant.consistency_relative_tolerance);
            if (!consistency.available)
                throw std::runtime_error(
                    "secant consistency requested but comparison is invalid");
            result.last_secant_relative_error = consistency.relative_error;
            checked_secant_pairs = secant.pairs();
            if (!consistency.trusted &&
                result.finite_difference_hvp_calls == 0 && budget_allows()) {
                if (!(config.secant.finite_difference_step > 0.0) ||
                    !std::isfinite(config.secant.finite_difference_step))
                    throw std::invalid_argument(
                        "secant finite-difference step must be positive");
                const Eigen::VectorXd probe =
                    secant.referencePosition() +
                    config.secant.finite_difference_step *
                        consistency.direction;
                const double variance = energyVarianceAt(session.gp, probe);
                const double probe_distance =
                    minTrainingAtomDistance(session.training_obs, probe);
                const bool probe_within_trust =
                    config.trust_radius > 0.0 &&
                    std::isfinite(config.trust_radius) &&
                    probe_distance < config.trust_radius;
                if (allow_call(policy::OracleRole::TrustExit, probe, variance,
                               probe_distance, probe_within_trust, false)) {
                    auto [probe_energy, probe_gradient] = measure(probe);
                    if (!std::isfinite(probe_energy) ||
                        probe_gradient.size() != d ||
                        !probe_gradient.allFinite())
                        break;
                    raw_oracle_obs.push_back(
                        {probe, probe_energy, probe_gradient});
                    admit(probe, probe_energy, probe_gradient, true);
                    retain_admitted();
                    result.energy_trajectory.push_back(probe_energy);
                    ++result.finite_difference_hvp_calls;
                    gp_stepper.forget();
                    if (probe_energy <= best_observed_energy) {
                        best_observed_energy = probe_energy;
                        best_observed_x = probe;
                        best_observed_g = probe_gradient;
                        x_curr = probe;
                    } else {
                        x_curr = best_observed_x;
                    }
                    if (probe_gradient.norm() < config.conv_tol) {
                        result.converged = true;
                        result.x_final = probe;
                        result.e_final = probe_energy;
                        result.g_final = probe_gradient;
                        break;
                    }
                    continue;
                }
            }
        }

        const double trust_boundary_tol =
            1e-9 * std::max(1.0, config.trust_radius);
        const int max_inner_steps = config.max_inner_steps;
        Eigen::VectorXd x_inner = x_curr;
        bool surrogate_converged = false;
        bool left_trust_region = false;
        bool inner_stopped = false;
        bool retried_overshoot = false;
        bool have_cached_query = false;
        double cached_e = std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXd cached_g;
        double exit_min_dist = 0.0;

        for (int inner = 0; inner < max_inner_steps; ++inner) {
            double e_curr = std::numeric_limits<double>::quiet_NaN();
            Eigen::VectorXd g_pred;
            if (have_cached_query) {
                e_curr = cached_e;
                g_pred = std::move(cached_g);
                have_cached_query = false;
            } else {
                Observation query;
                query.R.resize(1, d);
                query.R.row(0) = x_inner.transpose();
                session.gp.calculatePotentialDispatched(query);
                if (query.E.rows() < 1 || query.E.cols() < 1 ||
                    query.G.rows() < 1 || query.G.cols() != d) {
                    inner_stopped = true;
                    break;
                }
                e_curr = query.E(0, 0);
                g_pred = query.G.row(0).transpose();
            }
            double g_norm = g_pred.stableNorm();
            if (!std::isfinite(e_curr) || !g_pred.allFinite() ||
                !std::isfinite(g_norm)) {
                inner_stopped = true;
                break;
            }

            // The gradient the step is taken from belongs to the surrogate
            // unless a held exact evaluation replaces it below. The stepper
            // drops its curvature history when this changes between steps.
            RgminStep::Objective step_objective =
                RgminStep::Objective::Surrogate;

            // The surrogate gradient only proposes a stop. Convergence,
            // x_final, e_final and g_final must come from an actual oracle
            // evaluation at that exact point; a measured gradient above the
            // tolerance becomes the step direction.
            if (g_norm < config.conv_tol) {
                if (const RawOracleObservation* held =
                        find_exact_raw_observation(x_inner)) {
                    if (held->gradient.norm() < config.conv_tol) {
                        result.converged = true;
                        result.x_final = held->x;
                        result.e_final = held->energy;
                        result.g_final = held->gradient;
                        inner_stopped = true;
                        break;
                    }
                    gp_stepper.forget();
                    step_objective = RgminStep::Objective::Exact;
                    e_curr = held->energy;
                    g_pred = held->gradient;
                    g_norm = g_pred.stableNorm();
                } else {
                    surrogate_converged = true;
                    break;
                }
            }

            Eigen::VectorXd x_trial = x_inner;
            bool secant_step = false;
            if (config.secant.seed_curvature && secant.available()) {
                if (newton_factor_pairs != secant.pairs()) {
                    newton_factor = secantNewtonFactor(secant);
                    newton_factor_pairs = secant.pairs();
                }
                SecantSeedStatus status = newton_factor.status;
                Eigen::VectorXd seed_step;
                if (status == SecantSeedStatus::Seeded) {
                    seed_step = newton_factor.factor.solve(-g_pred);
                    const double reach = maxAtomDisplacement(seed_step);
                    if (!seed_step.allFinite() || !std::isfinite(reach))
                        status = SecantSeedStatus::NoResolvedCurvature;
                    else if (reach > seed_bound)
                        seed_step *= seed_bound / reach;
                }
                if (status == SecantSeedStatus::Seeded) {
                    x_trial += seed_step;
                    secant_step = true;
                    ++result.secant_curvature_seed_steps;
                } else {
                    if (config.verbose &&
                        (result.secant_curvature_seed_refusals == 0 ||
                         status != result.last_secant_seed_status))
                        std::cout << "[secant-seed] minimization keeps the "
                                     "surrogate step: "
                                  << secantSeedStatusName(status) << "\n";
                    ++result.secant_curvature_seed_refusals;
                }
                result.last_secant_seed_status = status;
            }

            // An empty curvature memory makes the step steepest descent.
            // Clipping an unscaled -g to max_move lands on the default
            // trust radius, so the first inner step leaves the region and
            // spends the oracle call max_inner_steps was meant to withhold.
            // The same cap the rgmin stepper uses on an empty memory keeps
            // that step inside.
            double empty_scale = 1.0;
            const double g_atom_max = maxAtomDisplacement(g_pred);
            const double probe_cap =
                session.training_obs.R.rows() == 1
                    ? (0.5 * config.max_move)
                    : (0.25 * std::min(config.max_move, config.trust_radius));
            if (probe_cap > 0.0 && std::isfinite(probe_cap)) {
                double cap_norm = g_atom_max;
                if (!std::isfinite(cap_norm) && g_pred.size() > 0)
                    cap_norm = g_pred.cwiseAbs().maxCoeff();
                if (std::isfinite(cap_norm) && cap_norm > probe_cap)
                    empty_scale = probe_cap / cap_norm;
            }
            if (!secant_step && !gp_stepper.step(x_trial, g_pred, 0.0,
                                                 empty_scale, step_objective)) {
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
            ++result.total_iterations;

            const bool trust_active =
                config.trust_radius > 0.0 && std::isfinite(config.trust_radius);
            bool crossed_trust_boundary = false;
            if (trust_active) {
                // The step is trusted only while every point of it lies in
                // some training row's ball. The end point alone is not enough:
                // a step can leave one ball, cross the gap and end inside
                // another. The first uncovered point is where it exits.
                const double covered = detail::trustCoveredFraction(
                    session.training_obs.R, x_inner, x_next,
                    config.trust_radius);
                const double raw_min_dist =
                    minTrainingAtomDistance(session.training_obs, x_next);
                const bool leaves_union = covered < 1.0;
                crossed_trust_boundary =
                    leaves_union ||
                    raw_min_dist >= config.trust_radius - trust_boundary_tol;
                if (leaves_union) {
                    x_next = x_inner + covered * (x_next - x_inner);
                    step = x_next - x_inner;
                }
            }

            if (crossed_trust_boundary) {
                if (!retried_overshoot && std::isfinite(e_curr) &&
                    g_pred.dot(step) < 0.0) {
                    Observation probe;
                    probe.R.resize(1, d);
                    probe.R.row(0) = x_next.transpose();
                    session.gp.calculatePotentialDispatched(probe);
                    double e_next = std::numeric_limits<double>::quiet_NaN();
                    Eigen::VectorXd g_next;
                    if (probe.E.rows() >= 1 && probe.E.cols() >= 1 &&
                        probe.G.rows() >= 1 && probe.G.cols() == d) {
                        e_next = probe.E(0, 0);
                        g_next = probe.G.row(0).transpose();
                    }
                    if (std::isfinite(e_next) && g_next.allFinite() &&
                        g_next.size() == d && e_next > e_curr &&
                        g_next.dot(step) > 0.0) {
                        const double dg0 = -g_pred.dot(step);
                        const double dg1 = g_next.dot(step);
                        const double denom = dg0 + dg1;
                        if (std::isfinite(dg0) && std::isfinite(dg1) &&
                            std::isfinite(denom) && denom > 0.0) {
                            const double alpha =
                                std::clamp(dg0 / denom, 0.1, 0.5);
                            const Eigen::VectorXd retracted =
                                x_inner + alpha * step;
                            if (std::isfinite(alpha) && retracted.allFinite()) {
                                gp_stepper.forget();
                                x_inner = retracted;
                                retried_overshoot = true;
                                continue;
                            }
                        }
                    }
                }
                x_inner = x_next;
                left_trust_region = true;
                exit_min_dist =
                    minTrainingAtomDistance(session.training_obs, x_inner);
                break;
            }

            if (!secant_step &&
                step_objective == RgminStep::Objective::Surrogate &&
                std::isfinite(e_curr) && g_pred.dot(step) < 0.0) {
                Observation probe;
                probe.R.resize(1, d);
                probe.R.row(0) = x_next.transpose();
                session.gp.calculatePotentialDispatched(probe);
                double e_next = std::numeric_limits<double>::quiet_NaN();
                Eigen::VectorXd g_next;
                if (probe.E.rows() >= 1 && probe.E.cols() >= 1 &&
                    probe.G.rows() >= 1 && probe.G.cols() == d) {
                    e_next = probe.E(0, 0);
                    g_next = probe.G.row(0).transpose();
                }
                const double uphill_tol =
                    1e-12 * std::max(1.0, std::abs(e_curr));
                const double g_next_norm = g_next.stableNorm();
                const double aligned = g_next.dot(step);
                const bool landed_on_nonconvex_plateau =
                    std::isfinite(e_next) && g_next.allFinite() &&
                    g_next.size() == step.size() &&
                    std::isfinite(g_next_norm) && std::isfinite(aligned) &&
                    e_next > e_curr + uphill_tol &&
                    (g_next_norm < config.conv_tol || aligned <= 0.0);
                if (landed_on_nonconvex_plateau) {
                    // An interior surrogate descent step that lands at strictly
                    // higher predicted energy with a vanishing or non-returning
                    // gradient has jumped past the kernel correlation basin
                    // onto the flat prior mean plateau (not a convex surrogate
                    // well overshoot, where g_next.dot(step) > 0 lets L-BFGS
                    // recover). Clear L-BFGS curvature and halve back along the
                    // descent direction until predicted energy no longer
                    // increases.
                    gp_stepper.forget();
                    for (int bt = 0; bt < 32 && step.norm() > 1e-14; ++bt) {
                        step *= 0.5;
                        x_next = x_inner + step;
                        probe.R.row(0) = x_next.transpose();
                        session.gp.calculatePotentialDispatched(probe);
                        e_next = std::numeric_limits<double>::quiet_NaN();
                        g_next.resize(0);
                        if (probe.E.rows() >= 1 && probe.E.cols() >= 1 &&
                            probe.G.rows() >= 1 && probe.G.cols() == d) {
                            e_next = probe.E(0, 0);
                            g_next = probe.G.row(0).transpose();
                        }
                        if (!std::isfinite(e_next) || !g_next.allFinite() ||
                            e_next <= e_curr + uphill_tol) {
                            break;
                        }
                    }
                }
                if (std::isfinite(e_next) && g_next.allFinite()) {
                    have_cached_query = true;
                    cached_e = e_next;
                    cached_g = std::move(g_next);
                }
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
            if (find_exact_raw_observation(x_inner) != nullptr) {
                break;
            }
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
            if (!std::isfinite(e_true) || g_true.size() != d ||
                !g_true.allFinite()) {
                break;
            }
            raw_oracle_obs.push_back({x_inner, e_true, g_true});
            admit(x_inner, e_true, g_true, true);
            retain_admitted();
            result.energy_trajectory.push_back(e_true);
            if (e_true <= best_observed_energy) {
                best_observed_energy = e_true;
                x_curr = x_inner;
                best_observed_x = x_inner;
                best_observed_g = g_true;
            } else {
                gp_stepper.forget();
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
            if (neb::detail::positionsCoincide(x_inner, x_curr)) {
                break;
            }
            x_curr = x_inner;
            continue;
        }

        if (const RawOracleObservation* held =
                find_exact_raw_observation(x_inner)) {
            // A measured row that retention or the size cap removed is
            // admitted again from its record. It is not a new oracle result,
            // so the trajectory and the best observation do not change.
            if (neb::detail::findPositionRow(session.training_obs, x_inner) >=
                0) {
                break;
            }
            const RawOracleObservation record = *held;
            admit(record.x, record.energy, record.gradient, true);
            retain_admitted();
            if (neb::detail::findPositionRow(session.training_obs, x_inner) <
                0) {
                break;
            }
            if (record.energy <= best_observed_energy) {
                x_curr = x_inner;
            } else {
                gp_stepper.forget();
                x_curr = best_observed_x;
            }
            continue;
        }
        if (!budget_allows()) break;
        const double variance = policy == nullptr
                                    ? std::numeric_limits<double>::quiet_NaN()
                                    : energyVarianceAt(session.gp, x_inner);
        if (!allow_call(policy::OracleRole::TrustExit, x_inner, variance,
                        exit_min_dist, false, false)) {
            break;
        }

        auto [e_new, g_new] = measure(x_inner);
        if (!std::isfinite(e_new) || g_new.size() != d || !g_new.allFinite()) {
            break;
        }
        raw_oracle_obs.push_back({x_inner, e_new, g_new});
        admit(x_inner, e_new, g_new, true);
        retain_admitted();
        result.energy_trajectory.push_back(e_new);

        if (e_new <= best_observed_energy) {
            best_observed_energy = e_new;
            x_curr = x_inner;
            best_observed_x = x_inner;
            best_observed_g = g_new;
        } else {
            gp_stepper.forget();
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
