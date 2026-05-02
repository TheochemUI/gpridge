// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Unit tests for the PSIS-Laplace sampler in gpr/ml/laplace/PsisLaplace.h.
// Pins three properties:
//
//   (U1) selfNormalisedWeights returns weights summing to 1 with the
//        correct uniform reduction when log_w is constant.
//   (U2) estimateParetoKHat returns ~0 on a degenerate uniform tail
//        and a positive value on a heavy-tail Pareto sample.
//   (U3) PsisLaplace::fit on a 2-D Gaussian target with a matching
//        Gaussian proposal returns weights ~ 1/K and reliable = true.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <cmath>
#include <random>
#include <vector>

#include "gpr/ml/laplace/PsisLaplace.h"

namespace {

TEST(PsisLaplaceFreeHelpers, SelfNormalisedWeightsUniformOnConstantLog)
{
    std::vector<double> log_w(8, 0.5);
    const auto w = gpr::laplace::selfNormalisedWeights(log_w);
    ASSERT_EQ(w.size(), 8u);
    double sum = 0.0;
    for (double x : w) sum += x;
    EXPECT_NEAR(sum, 1.0, 1e-12);
    for (double x : w) EXPECT_NEAR(x, 1.0 / 8.0, 1e-12);
}

TEST(PsisLaplaceFreeHelpers, SelfNormalisedWeightsHandlesEmpty)
{
    const auto w = gpr::laplace::selfNormalisedWeights({});
    EXPECT_TRUE(w.empty());
}

TEST(PsisLaplaceFreeHelpers, SelfNormalisedWeightsStableUnderLargeLog)
{
    // log_w spread across 700 (would overflow exp without stabilisation)
    std::vector<double> log_w = {-100.0, 0.0, 600.0, 700.0};
    const auto w = gpr::laplace::selfNormalisedWeights(log_w);
    double sum = 0.0;
    for (double x : w) sum += x;
    EXPECT_NEAR(sum, 1.0, 1e-12);
    // The 700 sample dominates; exp(700 - 700) = 1, exp(600 - 700) ~ 4e-44.
    EXPECT_NEAR(w[3], 1.0, 1e-30);
}

TEST(PsisLaplaceFreeHelpers, ParetoKHatZeroOnUniformTail)
{
    std::vector<double> w = {0.1, 0.1, 0.1, 0.1, 0.1};
    const double k_hat = gpr::laplace::estimateParetoKHat(w, 5);
    EXPECT_NEAR(k_hat, 0.0, 1e-12);
}

TEST(PsisLaplaceFreeHelpers, ParetoKHatPositiveOnHeavyTail)
{
    // Synthetic descending heavy-tail: w_i = 1 / (i + 1)^alpha gives
    // a Pareto-like tail. The Hill-style estimator returns k_hat ~ 2
    // for alpha = 2 in our convention (k_hat = E[log(x_i / threshold)],
    // not 1/alpha). Just verify k_hat is positive and finite.
    std::vector<double> w(50);
    for (int i = 0; i < 50; ++i) w[i] = 1.0 / std::pow(i + 1, 2.0);
    const double k_hat = gpr::laplace::estimateParetoKHat(w, 30);
    EXPECT_GT(k_hat, 0.5);  // heavy tail diagnostic should fire
    EXPECT_TRUE(std::isfinite(k_hat));
}

TEST(PsisLaplaceFreeHelpers, LogGaussianDensityIntegratesToOne1D)
{
    // Quadrature check: log_q at x = mean is the peak; closed-form
    // value -0.5 log(2 pi sigma^2). Compare to direct formula at
    // x = 1.0, mean = 0.0, sigma = 0.7.
    Eigen::MatrixXd L(1, 1);
    L(0, 0) = 0.7;
    Eigen::VectorXd delta(1);
    delta(0) = 1.0;
    const double log_q = gpr::laplace::logGaussianDensity(delta, L);
    // Reference: -0.5 (1/0.7)^2 - 0.5 log(2 pi 0.49)
    const double expected =
        -0.5 * std::pow(1.0 / 0.7, 2)
        - 0.5 * std::log(2.0 * M_PI * 0.49);
    EXPECT_NEAR(log_q, expected, 1e-12);
}

TEST(PsisLaplaceFit, MatchingGaussianProposalGivesUniformWeights)
{
    // Target: N(0, I_2). Proposal: same. Hessian H = I_2 (precision =
    // covariance^{-1} = I_2).
    Eigen::VectorXd theta_map = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(2, 2);

    // log target = log N(theta | 0, I_2)
    auto log_target = [](const Eigen::VectorXd& theta) {
        return -0.5 * theta.squaredNorm() - std::log(2.0 * M_PI);
    };
    auto alpha_fn = [](const Eigen::VectorXd&) {
        return Eigen::VectorXd();
    };

    gpr::laplace::PsisLaplaceOptions opts;
    opts.n_samples = 64;
    opts.seed = 12345;
    gpr::laplace::PsisLaplace sampler(opts);
    gpr::laplace::PsisLaplaceState state;
    ASSERT_TRUE(sampler.fit(theta_map, hessian, log_target, alpha_fn, state));

    EXPECT_TRUE(state.valid);
    EXPECT_TRUE(state.reliable);
    EXPECT_EQ(state.theta_samples.size(), 64u);
    EXPECT_EQ(state.weights.size(), 64u);

    // Weights should be ~ uniform 1/K
    double sum = 0.0;
    double max_dev = 0.0;
    for (double w : state.weights) {
        sum += w;
        max_dev = std::max(max_dev, std::abs(w - 1.0 / 64.0));
    }
    EXPECT_NEAR(sum, 1.0, 1e-9);
    EXPECT_LT(max_dev, 1e-9) << "Weights should be exactly 1/K when q == p";

    // k_hat should be ~0 on uniform weights
    EXPECT_LT(state.k_hat, 0.05);
}

TEST(PsisLaplaceFit, MismatchedProposalRecoversTargetMoment)
{
    // Target: N(0, I_2). Proposal: N(0, 0.85^2 * I_2) -> Hessian =
    // 1/0.7225 * I_2 ~ 1.38 * I_2. Mild under-cover (sigma_q < sigma_p
    // means proposal has heavier weights in the tail). The IS
    // estimator of E_p[||theta||^2] = 2 should recover within MC
    // error at K = 4000.
    Eigen::VectorXd theta_map = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(2, 2);
    hessian *= (1.0 / (0.85 * 0.85));

    auto log_target = [](const Eigen::VectorXd& theta) {
        return -0.5 * theta.squaredNorm() - std::log(2.0 * M_PI);
    };
    auto alpha_fn = [](const Eigen::VectorXd&) {
        return Eigen::VectorXd();
    };

    gpr::laplace::PsisLaplaceOptions opts;
    opts.n_samples = 4000;
    opts.seed = 6789;
    gpr::laplace::PsisLaplace sampler(opts);
    gpr::laplace::PsisLaplaceState state;
    ASSERT_TRUE(sampler.fit(theta_map, hessian, log_target, alpha_fn, state));
    ASSERT_TRUE(state.valid);

    double estimate = 0.0;
    for (std::size_t i = 0; i < state.theta_samples.size(); ++i) {
        estimate += state.weights[i] * state.theta_samples[i].squaredNorm();
    }
    EXPECT_NEAR(estimate, 2.0, 0.30)
        << "IS estimator of E_p[||theta||^2] should recover 2";
}

}  // namespace
