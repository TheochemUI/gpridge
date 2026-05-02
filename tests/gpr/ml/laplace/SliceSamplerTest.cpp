// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Unit tests for gpr::laplace::SliceSampler. Covers:
//   - convergence to a known univariate Gaussian target (sample mean
//     and variance match analytic values within MC error)
//   - acceptance and stuck-step accounting
//   - alpha cache plumbing
//   - failure on initial point with non-finite log-target

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <numeric>

#include "../../../../gpr/ml/laplace/SliceSampler.h"

namespace gpr {
namespace tests {

namespace {

double standardNormalLogPdf(const Eigen::VectorXd& x)
{
    // log N(x | 0, I_p) = -0.5 (p log(2 pi) + ||x||^2). Constant term
    // is irrelevant for slice sampling but kept for clarity.
    const double p = static_cast<double>(x.size());
    return -0.5 * (p * std::log(2.0 * M_PI) + x.squaredNorm());
}

double sampleMean(const std::vector<Eigen::VectorXd>& samples,
                  Eigen::Index dim)
{
    double s = 0.0;
    for (const auto& x : samples) s += x(dim);
    return s / static_cast<double>(samples.size());
}

double sampleVar(const std::vector<Eigen::VectorXd>& samples,
                 Eigen::Index dim)
{
    const double m = sampleMean(samples, dim);
    double s = 0.0;
    for (const auto& x : samples) {
        const double d = x(dim) - m;
        s += d * d;
    }
    return s / static_cast<double>(samples.size() - 1);
}

}  // namespace

TEST(SliceSamplerTest, ConvergesToStandardNormal_1D)
{
    // Target: N(0, 1). Asymptotic: sample mean ~ 0, variance ~ 1.
    // With M = 1000 (after burn-in 100), MC std error on the mean is
    // ~1/sqrt(1000) ~ 0.03; tolerance 0.15 absorbs slow mixing
    // through the random-direction Gibbs scheme.
    gpr::laplace::SliceSamplerOptions opts;
    opts.n_samples = 1000;
    opts.n_burnin = 100;
    opts.initial_width = 1.0;
    opts.seed = 12345;

    gpr::laplace::SliceSampler sampler(opts);
    Eigen::VectorXd theta_init(1);
    theta_init << 0.0;
    gpr::laplace::SliceSamplerState state;

    const bool ok = sampler.sample(theta_init, &standardNormalLogPdf,
                                   nullptr, state);
    ASSERT_TRUE(ok);
    ASSERT_TRUE(state.valid);
    ASSERT_EQ(static_cast<int>(state.theta_samples.size()), 1000);

    const double m = sampleMean(state.theta_samples, 0);
    const double v = sampleVar(state.theta_samples, 0);
    EXPECT_NEAR(m, 0.0, 0.15);
    EXPECT_NEAR(v, 1.0, 0.15);

    // The sampler should make some progress -- at least 30% of steps
    // should accept (otherwise the chain is stuck and the moment
    // estimates are coincidentally correct).
    EXPECT_GT(state.n_accepted, state.n_steps / 3);
}

TEST(SliceSamplerTest, ConvergesToStandardNormal_4D)
{
    // 4-D target: each coordinate independent N(0, 1). Random-
    // direction Gibbs decorrelates well in low dim. Tolerance per
    // coordinate is the same as the 1-D case since random-direction
    // scaling does not amplify variance error.
    gpr::laplace::SliceSamplerOptions opts;
    opts.n_samples = 2000;
    opts.n_burnin = 200;
    opts.initial_width = 1.0;
    opts.seed = 67890;

    gpr::laplace::SliceSampler sampler(opts);
    Eigen::VectorXd theta_init = Eigen::VectorXd::Zero(4);
    gpr::laplace::SliceSamplerState state;
    ASSERT_TRUE(sampler.sample(theta_init, &standardNormalLogPdf,
                               nullptr, state));
    ASSERT_EQ(static_cast<int>(state.theta_samples.size()), 2000);

    for (Eigen::Index dim = 0; dim < 4; ++dim) {
        EXPECT_NEAR(sampleMean(state.theta_samples, dim), 0.0, 0.2)
            << "dim " << dim;
        EXPECT_NEAR(sampleVar(state.theta_samples, dim), 1.0, 0.2)
            << "dim " << dim;
    }
}

TEST(SliceSamplerTest, AlphaCachePopulatedWhenFnGiven)
{
    gpr::laplace::SliceSamplerOptions opts;
    opts.n_samples = 50;
    opts.n_burnin = 5;
    opts.seed = 1;

    gpr::laplace::SliceSampler sampler(opts);
    Eigen::VectorXd theta_init = Eigen::VectorXd::Zero(2);

    int alpha_calls = 0;
    auto alpha_fn = [&alpha_calls](const Eigen::VectorXd& theta) {
        ++alpha_calls;
        // Trivial alpha: just return theta back (purely as a cache
        // plumbing test; in production this would be K(theta)^-1 y).
        return theta;
    };

    gpr::laplace::SliceSamplerState state;
    ASSERT_TRUE(sampler.sample(theta_init, &standardNormalLogPdf,
                               alpha_fn, state));
    EXPECT_EQ(static_cast<int>(state.alpha_cache.size()), 50);
    EXPECT_EQ(alpha_calls, 50);
    // Every cached alpha should equal the theta sample at that index
    // (per the test's alpha_fn lambda).
    for (size_t i = 0; i < state.alpha_cache.size(); ++i) {
        EXPECT_TRUE(state.theta_samples[i].isApprox(
            state.alpha_cache[i]));
    }
}

TEST(SliceSamplerTest, RejectsInitialNonFiniteLogTarget)
{
    gpr::laplace::SliceSamplerOptions opts;
    opts.n_samples = 10;
    opts.n_burnin = 0;

    gpr::laplace::SliceSampler sampler(opts);
    Eigen::VectorXd theta_init = Eigen::VectorXd::Zero(1);

    // Always-invalid target.
    auto bad_target = [](const Eigen::VectorXd&) {
        return std::numeric_limits<double>::quiet_NaN();
    };

    gpr::laplace::SliceSamplerState state;
    EXPECT_FALSE(sampler.sample(theta_init, bad_target, nullptr, state));
    EXPECT_FALSE(state.valid);
    EXPECT_TRUE(state.theta_samples.empty());
}

TEST(SliceSamplerTest, EmptyThetaInitFails)
{
    gpr::laplace::SliceSamplerOptions opts;
    gpr::laplace::SliceSampler sampler(opts);
    Eigen::VectorXd theta_init;  // size 0

    gpr::laplace::SliceSamplerState state;
    EXPECT_FALSE(sampler.sample(theta_init, &standardNormalLogPdf,
                                nullptr, state));
}

}  // namespace tests
}  // namespace gpr
