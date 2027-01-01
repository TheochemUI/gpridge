// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "gpr/optimization/GPMinimizer.h"
#include "gpr/policy/TrainingPolicy.h"
#include "gpr/potentials/AnalyticalPotentials.h"

namespace {

gpr::AtomsConfiguration two_atoms()
{
    gpr::AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 2);
    atoms_config.atoms_mov.type.setConstant(0);
    atoms_config.pairtype.resize(1, 1);
    atoms_config.pairtype(0, 0) = 0;
    atoms_config.n_pt = 1;
    return atoms_config;
}

gpr::optim::MinimizationConfig short_run()
{
    gpr::optim::MinimizationConfig config;
    config.max_iter = 2;
    config.max_oracle_calls = 8;
    config.gp_train_iter = 4;
    config.n_initial_perturb = 1;
    config.trust_radius = 1e-4;
    config.max_move = 0.05;
    config.conv_tol = 1e-8;
    config.verbose = false;
    config.seed = 42;
    return config;
}

gpr::optim::MinimizationConfig lj_run()
{
    gpr::optim::MinimizationConfig config;
    config.max_iter = 3;
    config.max_oracle_calls = 12;
    config.gp_train_iter = 8;
    config.n_initial_perturb = 2;
    config.trust_radius = 0.25;
    config.max_move = 0.2;
    config.conv_tol = 1e-6;
    config.verbose = false;
    config.seed = 7;
    return config;
}

std::pair<double, Eigen::VectorXd> lj_oracle(const Eigen::VectorXd& x)
{
    const std::vector<double> coords(x.data(), x.data() + x.size());
    const auto [energy, gradient] =
        gpr::potentials::lj_energy_gradient(coords, 1.0, 1.0);
    return {energy, Eigen::Map<const Eigen::VectorXd>(gradient.data(),
                                                      gradient.size())};
}

Eigen::VectorXd lj_start()
{
    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, 1.4, 0.0, 0.0;
    return x;
}

auto separated_oracle =
    [](const Eigen::VectorXd& x) -> std::pair<double, Eigen::VectorXd> {
    Eigen::VectorXd centre(6);
    centre << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    const Eigen::VectorXd d = x - centre;
    return {0.5 * d.squaredNorm(), d};
};

Eigen::VectorXd start_at()
{
    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    return x;
}

void expect_same_bits(const gpr::optim::MinimizationResult& left,
                      const gpr::optim::MinimizationResult& right)
{
    EXPECT_EQ(left.converged, right.converged);
    EXPECT_EQ(left.oracle_calls, right.oracle_calls);
    EXPECT_EQ(left.total_iterations, right.total_iterations);
    ASSERT_EQ(left.x_final.size(), right.x_final.size());
    ASSERT_EQ(left.g_final.size(), right.g_final.size());
    EXPECT_EQ(0, std::memcmp(&left.e_final, &right.e_final, sizeof(double)));
    EXPECT_EQ(0, std::memcmp(left.x_final.data(), right.x_final.data(),
                             sizeof(double) * left.x_final.size()));
    EXPECT_EQ(0, std::memcmp(left.g_final.data(), right.g_final.data(),
                             sizeof(double) * left.g_final.size()));
    ASSERT_EQ(left.energy_trajectory.size(), right.energy_trajectory.size());
    if (!left.energy_trajectory.empty()) {
        EXPECT_EQ(0,
                  std::memcmp(left.energy_trajectory.data(),
                              right.energy_trajectory.data(),
                              sizeof(double) * left.energy_trajectory.size()));
    }
}

bool same_bits(const gpr::optim::MinimizationResult& left,
               const gpr::optim::MinimizationResult& right)
{
    if (left.converged != right.converged) return false;
    if (left.oracle_calls != right.oracle_calls) return false;
    if (left.total_iterations != right.total_iterations) return false;
    if (left.x_final.size() != right.x_final.size()) return false;
    if (left.g_final.size() != right.g_final.size()) return false;
    if (std::memcmp(&left.e_final, &right.e_final, sizeof(double)) != 0)
        return false;
    if (std::memcmp(left.x_final.data(), right.x_final.data(),
                    sizeof(double) * left.x_final.size()) != 0)
        return false;
    if (std::memcmp(left.g_final.data(), right.g_final.data(),
                    sizeof(double) * left.g_final.size()) != 0)
        return false;
    if (left.energy_trajectory.size() != right.energy_trajectory.size())
        return false;
    if (left.energy_trajectory.empty()) return true;
    return std::memcmp(left.energy_trajectory.data(),
                       right.energy_trajectory.data(),
                       sizeof(double) * left.energy_trajectory.size()) == 0;
}

gpr::policy::SearchState would_call(double variance, int oracle_calls)
{
    gpr::policy::SearchState state;
    state.engine_would_call_oracle = true;
    state.engine_would_retrain = true;
    state.posterior_variance = variance;
    state.oracle_calls = oracle_calls;
    return state;
}

TEST(TrainingPolicyTest, FarthestPointKeepsTheFirstRowAndBreaksTiesByIndex)
{
    std::vector<Eigen::VectorXd> rows(4, Eigen::VectorXd::Zero(1));
    rows[0] << 0.0;
    rows[1] << 0.2;
    rows[2] << 1.0;
    rows[3] << 1.0;
    const std::vector<int> kept = gpr::policy::farthestPointIndices(rows, 2);
    ASSERT_EQ(kept.size(), 2u);
    EXPECT_EQ(kept[0], 0);
    EXPECT_EQ(kept[1], 2);
}

TEST(TrainingPolicyTest, DistanceDedupDropsAStrictlyCloserCandidate)
{
    gpr::policy::DistanceDedupPolicy policy(0.5);
    gpr::policy::CandidatePoint near;
    near.positions = Eigen::VectorXd::Zero(1);
    near.positions << 0.25;
    gpr::policy::CandidatePoint far;
    far.positions = Eigen::VectorXd::Zero(1);
    far.positions << 0.5;
    std::vector<Eigen::VectorXd> current{Eigen::VectorXd::Zero(1)};
    const std::vector<int> kept =
        policy.select_training_points({near, far}, current);
    ASSERT_EQ(kept.size(), 1u);
    EXPECT_EQ(kept[0], 1);
}

TEST(TrainingPolicyTest, VarianceThresholdDefersWhenThePosteriorIsMissing)
{
    gpr::policy::VarianceThresholdPolicy policy(1.0);
    EXPECT_TRUE(policy.should_call_oracle(
        would_call(std::numeric_limits<double>::quiet_NaN(), 0)));
    EXPECT_FALSE(policy.should_call_oracle(would_call(1.0, 1)));
    EXPECT_TRUE(policy.should_call_oracle(would_call(1.0 + 1e-12, 1)));
    gpr::policy::SearchState declined = would_call(10.0, 1);
    declined.engine_would_call_oracle = false;
    EXPECT_FALSE(policy.should_call_oracle(declined));
}

TEST(TrainingPolicyTest, FreezeStopsAtTheNamedOracleCount)
{
    gpr::policy::FreezeHyperparametersPolicy policy(2);
    EXPECT_TRUE(policy.should_retrain_hyperparameters(would_call(0.0, 1)));
    EXPECT_FALSE(policy.should_retrain_hyperparameters(would_call(0.0, 2)));
    gpr::policy::SearchState declined = would_call(0.0, 0);
    declined.engine_would_retrain = false;
    EXPECT_FALSE(policy.should_retrain_hyperparameters(declined));
}

TEST(TrainingPolicyTest, DefaultPolicyMatchesTheNullPointer)
{
    const auto atoms = two_atoms();
    const auto config = short_run();
    const auto x = start_at();
    const auto bare =
        gpr::optim::gp_minimize(separated_oracle, x, atoms, config, nullptr);
    const auto four_argument =
        gpr::optim::gp_minimize(separated_oracle, x, atoms, config);
    gpr::policy::DefaultTrainingPolicy defaults;
    const auto explicit_default =
        gpr::optim::gp_minimize(separated_oracle, x, atoms, config, &defaults);
    const auto repeated =
        gpr::optim::gp_minimize(separated_oracle, x, atoms, config, nullptr);
    expect_same_bits(bare, four_argument);
    expect_same_bits(bare, explicit_default);
    expect_same_bits(bare, repeated);
    EXPECT_GT(bare.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(bare.e_final));
}

TEST(TrainingPolicyTest, RecipesChangeTheSearch)
{
    // A quadratic well in absolute coordinates has no pair-distance
    // feature, so freezing theta leaves the search bitwise identical.
    // The Lennard-Jones pair is the feature the kernel uses.
    const auto atoms = two_atoms();
    const auto config = lj_run();
    const auto x = lj_start();
    const auto bare =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, nullptr);

    gpr::policy::SizeCapPolicy cap(1);
    const auto capped =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &cap);
    EXPECT_TRUE(std::isfinite(capped.e_final));
    EXPECT_FALSE(same_bits(bare, capped));

    gpr::policy::DistanceDedupPolicy dedup(10.0);
    const auto deduped =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &dedup);
    EXPECT_TRUE(std::isfinite(deduped.e_final));
    EXPECT_FALSE(same_bits(bare, deduped));

    gpr::policy::VarianceThresholdPolicy gate(1.0e6);
    const auto gated =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &gate);
    EXPECT_LT(gated.oracle_calls, bare.oracle_calls);

    struct CountingFreeze : gpr::policy::FreezeHyperparametersPolicy {
        CountingFreeze() : FreezeHyperparametersPolicy(0) { }
        mutable int asked = 0;
        mutable int allowed = 0;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            ++asked;
            const bool answer =
                FreezeHyperparametersPolicy::should_retrain_hyperparameters(
                    state);
            if (answer) ++allowed;
            return answer;
        }
    } frozen;
    const auto held =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &frozen);
    EXPECT_GT(frozen.asked, 0);
    EXPECT_EQ(frozen.allowed, 0);
    EXPECT_TRUE(std::isfinite(held.e_final));
    EXPECT_FALSE(same_bits(bare, held));
}

TEST(TrainingPolicyTest,
     MinimizerRetainRowsDeduplicatesRepeatedIndicesDeterministically)
{
    const std::vector<int> canonical =
        gpr::policy::canonicalizeRetainedIndices({2, 0, 2, -1, 99, 0, 1, 1}, 3);
    const std::vector<int> expected_order{2, 0, 1};
    EXPECT_EQ(canonical, expected_order);
    const std::vector<int> identity_after_dedup =
        gpr::policy::canonicalizeRetainedIndices({0, 0, 1, 2, 2}, 3);
    EXPECT_TRUE(gpr::policy::indexListIsIdentity(identity_after_dedup, 3));

    struct DuplicateIndexPolicy : gpr::policy::TrainingPolicy {
        mutable std::vector<int> observed_training_sizes;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            observed_training_sizes.push_back(state.training_size);
            return state.engine_would_retrain;
        }
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& rows) const override
        {
            if (rows.size() <= 1) return {0, 0, -2, 50};
            return {1, 0, 1, 0, -5, 999, 1};
        }
    };

    struct CleanIndexPolicy : gpr::policy::TrainingPolicy {
        mutable std::vector<int> observed_training_sizes;
        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            observed_training_sizes.push_back(state.training_size);
            return state.engine_would_retrain;
        }
        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& rows) const override
        {
            if (rows.size() <= 1) return {0};
            return {1, 0};
        }
    };

    const auto atoms = two_atoms();
    auto config = lj_run();
    config.jitter_sigma2 = 1e-12;
    const auto x = lj_start();

    DuplicateIndexPolicy dup_policy;
    CleanIndexPolicy clean_policy;
    const auto dup_result =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &dup_policy);
    const auto clean_result =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &clean_policy);

    const std::vector<int> expected_sizes{2, 2, 2};
    EXPECT_EQ(dup_policy.observed_training_sizes, expected_sizes);
    EXPECT_EQ(clean_policy.observed_training_sizes, expected_sizes);
    expect_same_bits(dup_result, clean_result);
}

TEST(TrainingPolicyTest, MinimizerCallsRetainOncePerOuterStep)
{
    struct DropOneNonIdempotentPolicy : gpr::policy::TrainingPolicy {
        mutable int retain_calls = 0;
        mutable std::vector<int> outer_sizes;

        bool should_retrain_hyperparameters(
            const gpr::policy::SearchState& state) const override
        {
            outer_sizes.push_back(state.training_size);
            return state.engine_would_retrain;
        }

        std::vector<int> retain_training_rows(
            const std::vector<Eigen::VectorXd>& rows) const override
        {
            ++retain_calls;
            const int n = static_cast<int>(rows.size());
            const int keep_n = n > 2 ? n - 1 : n;
            std::vector<int> keep(static_cast<std::size_t>(keep_n));
            for (int i = 0; i < keep_n; ++i)
                keep[static_cast<std::size_t>(i)] = i;
            return keep;
        }
    };

    const auto atoms = two_atoms();
    auto config = short_run();
    config.max_iter = 3;
    config.max_oracle_calls = 12;
    config.n_initial_perturb = 2;
    config.trust_radius = 1e-4;
    config.conv_tol = 1e-12;
    const auto x = lj_start();

    DropOneNonIdempotentPolicy policy;
    const auto res =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &policy);
    EXPECT_TRUE(std::isfinite(res.e_final));
    // 1 retain call after initial design (3 -> 2), plus 1 call after each of
    // the 3 outer steps (3 -> 2 each time) = 4 exact calls.
    EXPECT_EQ(policy.retain_calls, 4);
    const std::vector<int> expected_outer_sizes{2, 2, 2};
    EXPECT_EQ(policy.outer_sizes, expected_outer_sizes);
}

TEST(TrainingPolicyTest, DppDiversityPolicyRejectsDuplicatesAndMaximizesSpread)
{
    std::vector<Eigen::VectorXd> rows(5, Eigen::VectorXd::Zero(1));
    rows[0] << 0.0;
    rows[1] << 0.0;   // exact duplicate of row 0
    rows[2] << 0.01;  // near-duplicate of row 0
    rows[3] << 2.0;
    rows[4] << 5.0;

    gpr::policy::DppDiversityPolicy policy(3, 1.0, 1e-12);
    EXPECT_EQ(policy.max_size(), 3);
    EXPECT_DOUBLE_EQ(policy.length_scale(), 1.0);
    EXPECT_DOUBLE_EQ(policy.min_gain(), 1e-12);
    const std::vector<int> kept = policy.retain_training_rows(rows);
    const std::vector<int> expected{0, 3, 4};
    EXPECT_EQ(kept, expected);

    // Invalid parameters throw.
    EXPECT_THROW(gpr::policy::DppDiversityPolicy(0), std::invalid_argument);
    EXPECT_THROW(gpr::policy::DppDiversityPolicy(2, 0.0),
                 std::invalid_argument);
    EXPECT_THROW(gpr::policy::DppDiversityPolicy(2, 1.0, -1e-6),
                 std::invalid_argument);

    // Integrates cleanly with gp_minimize.
    const auto atoms = two_atoms();
    const auto config = lj_run();
    const auto x = lj_start();
    gpr::policy::DppDiversityPolicy min_policy(2, 1.0);
    const auto res =
        gpr::optim::gp_minimize(lj_oracle, x, atoms, config, &min_policy);
    EXPECT_TRUE(std::isfinite(res.e_final));
}

}  // namespace
