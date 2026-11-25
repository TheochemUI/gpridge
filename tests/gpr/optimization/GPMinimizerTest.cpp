// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/optimization/GPMinimizer.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

// Simple 1D harmonic oracle: E = 0.5*(x-2)^2
auto harmonic_oracle =
    [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
    double E = 0.0;
    Eigen::VectorXd G(x.size());
    for (int i = 0; i < x.size(); ++i) {
        E += 0.5 * (x(i) - 2.0) * (x(i) - 2.0);
        G(i) = x(i) - 2.0;
    }
    return {E, G};
};

TEST(GPMinimizerTest, ConstructConfig)
{
    gpr::optim::MinimizationConfig config;
    EXPECT_EQ(config.max_iter, 500);
    EXPECT_NEAR(config.trust_radius, 0.1, 1e-15);
    EXPECT_NEAR(config.conv_tol, 5e-3, 1e-15);
}

TEST(GPMinimizerTest, HarmonicMinimization)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    // Minimal atoms config for 2 atoms
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 8;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.conv_tol = 0.1;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(harmonic_oracle, x_init, atoms_config, config);

    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(result.e_final));
    // Energy should decrease from initial
    double e_init = 0.0;
    for (int i = 0; i < 6; ++i)
        e_init += 0.5 * (x_init(i) - 2.0) * (x_init(i) - 2.0);
    EXPECT_LT(result.e_final, e_init)
        << "Energy should decrease during minimization";
}

TEST(GPMinimizerTest, TrajectoryTracked)
{
    // The coordinates are two atoms of an inverse-distance kernel, so the
    // start and the minimum keep them apart: a coincident pair has no
    // finite feature on any backend.
    const auto separated_oracle =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        Eigen::VectorXd centre(6);
        centre << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
        const Eigen::VectorXd d = x - centre;
        return {0.5 * d.squaredNorm(), d};
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 6;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 1;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(separated_oracle, x_init, atoms_config, config);

    EXPECT_FALSE(result.energy_trajectory.empty());
    EXPECT_GE(result.oracle_calls,
              static_cast<int>(result.energy_trajectory.size()))
        << "Oracle calls should be >= trajectory entries";
}

TEST(GPMinimizerTest, InsideTrustStepDoesNotForceOracleEvaluation)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 3.0, 0.0, 0.0;

    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    int oracle_calls = 0;
    auto counting_oracle =
        [&oracle_calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++oracle_calls;
        return harmonic_oracle(x);
    };

    gpr::optim::MinimizationConfig config;
    config.max_iter = 1;
    config.max_oracle_calls = 10;
    config.gp_train_iter = 5;
    config.n_initial_perturb = 0;
    config.trust_radius = 100.0;
    config.conv_tol = -1.0;
    config.verbose = false;

    auto result =
        gpr::optim::gp_minimize(counting_oracle, x_init, atoms_config, config);

    EXPECT_EQ(oracle_calls, 1);
    EXPECT_EQ(result.oracle_calls, 1);
}

gpr::AtomsConfiguration pairConfiguration()
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;
    return atoms_config;
}

std::pair<double, Eigen::VectorXd> ljPair(const Eigen::VectorXd& x)
{
    const std::vector<double> coords(x.data(), x.data() + x.size());
    const auto [energy, gradient] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    return {energy, Eigen::Map<const Eigen::VectorXd>(gradient.data(),
                                                      gradient.size())};
}

void expectOracleResult(const gpr::optim::MinimizationResult& result,
                        const std::function<std::pair<double, Eigen::VectorXd>(
                            const Eigen::VectorXd&)>& oracle,
                        double conv_tol)
{
    const auto [energy, gradient] = oracle(result.x_final);
    EXPECT_EQ(result.e_final, energy);
    ASSERT_EQ(result.g_final.size(), gradient.size());
    EXPECT_TRUE((result.g_final.array() == gradient.array()).all());
    if (result.converged) EXPECT_LT(gradient.norm(), conv_tol);
}

TEST(GPMinimizerTest, BowlConvergenceIsConfirmedByTheOracle)
{
    // A well in absolute coordinates has no pair-distance feature, so the
    // surrogate gradient vanishes where the true gradient is the position.
    const auto bowl =
        [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        return {0.5 * x.squaredNorm(), x};
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_oracle_calls = 30;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(bowl, x_init, pairConfiguration(), config);

    expectOracleResult(result, bowl, config.conv_tol);
    EXPECT_LE(result.oracle_calls, config.max_oracle_calls);
}

TEST(GPMinimizerTest, LennardJonesPairReportsTheOracleEnergy)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.conv_tol = 1.0e-3;
    config.max_oracle_calls = 40;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(ljPair, x_init, pairConfiguration(), config);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_GE(result.e_final, -1.0);
}

TEST(GPMinimizerTest, OracleBudgetBoundsEveryCall)
{
    int calls = 0;
    const auto counted = [&calls](const Eigen::VectorXd& x) {
        ++calls;
        return ljPair(x);
    };
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    gpr::optim::MinimizationConfig config;
    config.max_oracle_calls = 2;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(counted, x_init, pairConfiguration(), config);

    EXPECT_LE(calls, config.max_oracle_calls);
    EXPECT_EQ(result.oracle_calls, calls);
}

TEST(GPMinimizerTest, SixCoordinateQuadraticConvergesWithinThreeOracleCalls)
{
    Eigen::VectorXd target(6);
    target << -0.03, 0.0, 0.0, 1.03, 0.0, 0.0;
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    const auto quadratic =
        [&target](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        const Eigen::VectorXd d = x - target;
        return {0.5 * d.squaredNorm(), d};
    };
    gpr::optim::MinimizationConfig config;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(quadratic, x_init, pairConfiguration(), config);

    expectOracleResult(result, quadratic, config.conv_tol);
    EXPECT_TRUE(result.converged);
    EXPECT_LE(result.oracle_calls, 3);
}

TEST(GPMinimizerTest, LjClusterRetrainsAtMostPostDesignOracleCalls)
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 3);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;

    Eigen::VectorXd x_init(9);
    x_init << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.05, 0.0;

    struct CountingPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int retrains = 0;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            const bool answer =
                DefaultTrainingPolicy::should_retrain_hyperparameters(state);
            if (answer) ++retrains;
            return answer;
        }
    } counter;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;

    const auto result =
        gpr::optim::gp_minimize(ljPair, x_init, atoms_config, config, &counter);

    const int design_calls = 1 + config.n_initial_perturb;
    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_TRUE(result.converged);
    EXPECT_LE(counter.retrains, result.oracle_calls - design_calls);
}

TEST(GPMinimizerTest, MaxTrainingPointsAndFpsHistoryAreHonoured)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct InspectingPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int max_seen_training_size = 0;
        mutable int seen_fps_history = -1;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            max_seen_training_size =
                std::max(max_seen_training_size, state.training_size);
            if (state.gp != nullptr) {
                seen_fps_history = state.gp->getOptimizationSubsetHistory();
            }
            return DefaultTrainingPolicy::should_retrain_hyperparameters(state);
        }
    } inspector;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 3;
    config.max_training_points = 2;
    config.fps_history = 2;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &inspector);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_GT(inspector.max_seen_training_size, 0);
    EXPECT_LE(inspector.max_seen_training_size, config.max_training_points);
    EXPECT_EQ(inspector.seen_fps_history, config.fps_history);
}

TEST(GPMinimizerTest, NeverRetrainPolicyLeavesHyperparameterRefitsAtZero)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct NeverRetrainPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int retrain_queries = 0;
        mutable int max_seen_refits = 0;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            ++retrain_queries;
            max_seen_refits =
                std::max(max_seen_refits, state.hyperparameter_refits);
            return false;
        }
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            max_seen_refits =
                std::max(max_seen_refits, state.hyperparameter_refits);
            return DefaultTrainingPolicy::should_call_oracle(state);
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.max_oracle_calls = 6;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &policy);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_GE(policy.retrain_queries, 2);
    EXPECT_EQ(policy.max_seen_refits, 0);
}

TEST(GPMinimizerTest, NearCoincidentTrainingRowUsesSessionCoincidenceLookup)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    const auto cancelling_pair =
        [&calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        Eigen::VectorXd g = Eigen::VectorXd::Zero(6);
        g(3) = (calls == 1) ? 1.0 : -1.0;
        const double energy = (calls == 1) ? 1.0 : 0.5;
        (void)x;
        return {energy, g};
    };

    struct RoleRecorder : gpr::policy::DefaultTrainingPolicy {
        mutable int convergence_checks = 0;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::ConvergenceCheck) {
                ++convergence_checks;
            }
            return true;
        }
    } recorder;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 1;
    config.perturb_scale = 1.0e-7;
    config.max_iter = 1;

    const auto result = gpr::optim::gp_minimize(
        cancelling_pair, x_init, pairConfiguration(), config, &recorder);

    EXPECT_TRUE(result.converged);
    EXPECT_EQ(recorder.convergence_checks, 0);
    EXPECT_EQ(result.oracle_calls, 2);
}

TEST(GPMinimizerTest,
     SurrogateOvershootAndRejectedOracleResetStepperAndConvergeQuickly)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    for (double tol: {1.0e-2, 5.0e-3, 1.0e-3}) {
        gpr::optim::MinimizationConfig config;
        config.conv_tol = tol;
        config.verbose = false;
        const auto result = gpr::optim::gp_minimize(
            ljPair, x_init, pairConfiguration(), config);
        expectOracleResult(result, ljPair, config.conv_tol);
        EXPECT_TRUE(result.converged);
        EXPECT_LE(result.oracle_calls, 6);
        EXPECT_GT(result.total_iterations, result.oracle_calls);
    }

    // Exercise both the surrogate overshoot branch (large trust_radius with
    // multi-point curvature) and the rejected-energy oracle rollback branch
    // (aggressive initial trust step into the repulsive wall).
    gpr::optim::MinimizationConfig aggressive;
    aggressive.verbose = false;
    aggressive.trust_radius = 0.22;
    aggressive.max_move = 0.22;
    aggressive.conv_tol = 5.0e-3;
    const auto aggressive_res = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), aggressive);
    expectOracleResult(aggressive_res, ljPair, aggressive.conv_tol);
    EXPECT_TRUE(aggressive_res.converged);
}

TEST(GPMinimizerTest, NonFiniteSurrogatePosteriorStopsExplicitlyWithoutStep)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.jitter_sigma2 = std::numeric_limits<double>::quiet_NaN();
    config.max_oracle_calls = 10;

    const auto result =
        gpr::optim::gp_minimize(ljPair, x_init, pairConfiguration(), config);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_FALSE(result.converged);
    EXPECT_EQ(result.oracle_calls, 1);
    EXPECT_EQ(result.total_iterations, 0);
}

TEST(GPMinimizerTest, TrustRegionCrossingTruncatesToBoundaryAndClipsPerAtom)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct ExitInspector : gpr::policy::DefaultTrainingPolicy {
        mutable int exit_calls = 0;
        mutable double first_exit_dist = -1.0;
        mutable Eigen::VectorXd first_exit_pos;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::TrustExit &&
                exit_calls == 0) {
                ++exit_calls;
                first_exit_dist = state.distance_to_training;
                first_exit_pos = Eigen::Map<const Eigen::VectorXd>(
                    state.positions, state.n_coords);
            }
            return true;
        }
    } inspector;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.trust_radius = 0.015;
    config.max_move = 0.25;
    config.max_iter = 1;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &inspector);

    EXPECT_EQ(inspector.exit_calls, 1);
    EXPECT_NEAR(inspector.first_exit_dist, config.trust_radius, 1.0e-6);
    ASSERT_EQ(inspector.first_exit_pos.size(), 6);
    const Eigen::VectorXd delta = inspector.first_exit_pos - x_init;
    const double atom_disp =
        std::max(delta.segment<3>(0).norm(), delta.segment<3>(3).norm());
    EXPECT_NEAR(atom_disp, config.trust_radius, 1.0e-6);
    EXPECT_LE(atom_disp, config.trust_radius + 1.0e-12);
    (void)result;
}

TEST(GPMinimizerTest, PerAtomMoveAndTrustBoundaryDoNotShrinkWithSqrtNAtoms)
{
    const auto make_replicated_config = [](int n_atoms) {
        gpr::AtomsConfiguration atoms_config;
        atoms_config.atoms_mov.type.resize(1, n_atoms);
        atoms_config.atoms_mov.type.setConstant(0);
        atoms_config.pairtype.resize(1, 1);
        atoms_config.pairtype(0, 0) = 0;
        atoms_config.n_pt = 1;
        return atoms_config;
    };

    const auto run_for_pairs = [&](int n_pairs) {
        const int n_atoms = 2 * n_pairs;
        Eigen::VectorXd x_init = Eigen::VectorXd::Zero(3 * n_atoms);
        for (int p = 0; p < n_pairs; ++p) {
            x_init(6 * p + 0) = 50.0 * static_cast<double>(p);
            x_init(6 * p + 3) = 50.0 * static_cast<double>(p) + 1.4;
        }
        const auto oracle = [n_pairs](const Eigen::VectorXd& x)
            -> std::pair<double, Eigen::VectorXd> {
            double total_e = 0.0;
            Eigen::VectorXd total_g = Eigen::VectorXd::Zero(x.size());
            for (int p = 0; p < n_pairs; ++p) {
                const auto [e_p, g_p] = ljPair(x.segment<6>(6 * p));
                total_e += e_p;
                total_g.segment<6>(6 * p) = g_p;
            }
            return {total_e, total_g};
        };

        struct FirstStepRecorder : gpr::policy::DefaultTrainingPolicy {
            mutable Eigen::VectorXd exit_pos;
            bool should_call_oracle(
                const gpr::policy::SearchState& state) const override
            {
                if (state.role == gpr::policy::OracleRole::TrustExit &&
                    exit_pos.size() == 0) {
                    exit_pos = Eigen::Map<const Eigen::VectorXd>(
                        state.positions, state.n_coords);
                }
                return true;
            }
        } rec;

        gpr::optim::MinimizationConfig config;
        config.verbose = false;
        config.trust_radius = 0.015;
        config.max_move = 0.08;
        config.max_iter = 1;

        (void)gpr::optim::gp_minimize(
            oracle, x_init, make_replicated_config(n_atoms), config, &rec);
        EXPECT_EQ(rec.exit_pos.size(), x_init.size());
        if (rec.exit_pos.size() != x_init.size()) return -1.0;
        const Eigen::VectorXd delta = rec.exit_pos - x_init;
        double max_atom = 0.0;
        for (int a = 0; a < n_atoms; ++a) {
            max_atom = std::max(max_atom, delta.segment<3>(3 * a).norm());
        }
        return max_atom;
    };

    const double disp_one_pair = run_for_pairs(1);
    const double disp_four_pairs = run_for_pairs(4);
    EXPECT_NEAR(disp_one_pair, 0.015, 1.0e-6);
    EXPECT_NEAR(disp_four_pairs, 0.015, 1.0e-6);
}

TEST(GPMinimizerTest, PolicyRejectingTrustExitDoesNotCommitUnsupportedPoint)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    struct RejectExitPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int exit_queries = 0;
        mutable double max_seen_distance = 0.0;
        bool should_call_oracle(
            const gpr::policy::SearchState& state) const override
        {
            if (state.role == gpr::policy::OracleRole::TrustExit) {
                ++exit_queries;
                max_seen_distance =
                    std::max(max_seen_distance, state.distance_to_training);
                return false;
            }
            return true;
        }
    } policy;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.trust_radius = 0.015;
    config.max_move = 0.1;
    config.max_iter = 5;

    const auto result = gpr::optim::gp_minimize(
        ljPair, x_init, pairConfiguration(), config, &policy);

    EXPECT_EQ(policy.exit_queries, 1);
    EXPECT_LE(policy.max_seen_distance, config.trust_radius + 1.0e-9);
    EXPECT_EQ(result.oracle_calls, 1);
    EXPECT_FALSE(result.converged);
    EXPECT_DOUBLE_EQ((result.x_final - x_init).norm(), 0.0);
}

TEST(GPMinimizerTest, InvalidInitialOracleDoesNotPoisonBestObservation)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;

    int calls = 0;
    const auto nan_first_oracle =
        [&calls](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls;
        if (calls == 1) {
            return {std::numeric_limits<double>::quiet_NaN(),
                    Eigen::VectorXd::Constant(
                        x.size(), std::numeric_limits<double>::quiet_NaN())};
        }
        return ljPair(x);
    };

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.n_initial_perturb = 2;
    config.perturb_scale = 0.05;

    const auto result = gpr::optim::gp_minimize(nan_first_oracle, x_init,
                                                pairConfiguration(), config);

    EXPECT_TRUE(result.converged);
    EXPECT_TRUE(std::isfinite(result.e_final));
    EXPECT_TRUE(result.g_final.allFinite());
    EXPECT_LT(result.g_final.norm(), config.conv_tol);
    for (double e: result.energy_trajectory) {
        EXPECT_TRUE(std::isfinite(e));
    }

    // Also verify an unadmitted initial observation is not kept as best.
    struct SkipFirstAdmitPolicy : gpr::policy::DefaultTrainingPolicy {
        mutable int seen = 0;
        std::vector<int> select_training_points(
            const std::vector<gpr::policy::CandidatePoint>& candidates,
            const std::vector<Eigen::VectorXd>&) const override
        {
            ++seen;
            if (seen == 1 || candidates.empty()) return {};
            return {0};
        }
    } skip_first;

    int calls_unadmitted = 0;
    const auto unadmitted_first_oracle =
        [&calls_unadmitted](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        ++calls_unadmitted;
        if (calls_unadmitted == 1) {
            Eigen::VectorXd g = Eigen::VectorXd::Zero(x.size());
            g(3) = 1.0;
            return {-1000.0, g};
        }
        return ljPair(x);
    };

    const auto res_unadmitted =
        gpr::optim::gp_minimize(unadmitted_first_oracle, x_init,
                                pairConfiguration(), config, &skip_first);
    EXPECT_TRUE(res_unadmitted.converged);
    EXPECT_GT(res_unadmitted.e_final, -10.0);
}

TEST(GPMinimizerTest, MaxTrainingPointsRetainsNewestObservation)
{
    Eigen::VectorXd x_init(6);
    x_init << 0.0, 0.0, 0.0, 1.45, 0.0, 0.0;

    Eigen::VectorXd last_oracle_x;
    const auto tracking_oracle =
        [&last_oracle_x](
            const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
        last_oracle_x = x;
        return ljPair(x);
    };

    struct NewestRetentionCheckPolicy : gpr::policy::DefaultTrainingPolicy {
        const Eigen::VectorXd* latest_x = nullptr;
        mutable int checks = 0;
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& current_positions)
            const override
        {
            if (latest_x != nullptr && latest_x->size() > 0 &&
                !current_positions.empty()) {
                ++checks;
                bool found = false;
                for (const auto& row: current_positions) {
                    if ((row - *latest_x).norm() <= 1.0e-6) {
                        found = true;
                        break;
                    }
                }
                EXPECT_TRUE(found);
            }
            return DefaultTrainingPolicy::retain_training_rows(
                current_positions);
        }
    } policy;
    policy.latest_x = &last_oracle_x;

    gpr::optim::MinimizationConfig config;
    config.verbose = false;
    config.max_training_points = 3;
    config.conv_tol = 1.0e-3;

    const auto result = gpr::optim::gp_minimize(
        tracking_oracle, x_init, pairConfiguration(), config, &policy);

    expectOracleResult(result, ljPair, config.conv_tol);
    EXPECT_TRUE(result.converged);
    EXPECT_GE(policy.checks, 4);
}

}  // namespace
