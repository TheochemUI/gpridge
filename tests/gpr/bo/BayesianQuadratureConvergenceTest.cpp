// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"

namespace {

gpr::bo::BayesianQuadratureModel trainedPolynomial(int count)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.kernel = gpr::bo::BayesianQuadratureKernel::SquaredExponential;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Marginalized;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(count, 1);
    Eigen::VectorXd values(count);
    for (int i = 0; i < count; ++i) {
        const double x = static_cast<double>(i) / (count - 1);
        points(i, 0) = x;
        values[i] = 6.0 * x * (1.0 - x) * (0.5 - x) + 1.5 * x * (1.0 - x);
    }
    model.train(points, values, Eigen::VectorXd::Zero(count));
    return model;
}

}  // namespace

TEST(BayesianQuadrature, ReachesThePafiFiveNineAndSeventeenPlaneTargets)
{
    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 1.0);
    constexpr double exact_integral = 0.25;
    for (const int count: {5, 9, 17}) {
        const auto model = trainedPolynomial(count);
        const auto result = model.integrate(lower, upper);
        const double mean_tolerance =
            count == 17 ? 1e-6 : (count == 9 ? 6e-3 : 1.2e-2);
        EXPECT_NEAR(result.mean, exact_integral, mean_tolerance);
        EXPECT_GE(result.variance, 0.0);
        EXPECT_LE(std::abs(result.mean - exact_integral),
                  2.5 * std::sqrt(result.variance))
            << "plane count " << count;
    }
}

TEST(BayesianQuadrature, CumulativeIntegralsReturnAJointPosterior)
{
    const auto model = trainedPolynomial(9);
    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    Eigen::MatrixXd uppers(4, 1);
    uppers << 0.2, 0.5, 0.8, 1.0;
    const auto cumulative = model.integrateCumulative(lower, uppers);
    ASSERT_EQ(cumulative.mean.size(), 4);
    ASSERT_EQ(cumulative.covariance.rows(), 4);
    ASSERT_EQ(cumulative.covariance.cols(), 4);
    EXPECT_TRUE(cumulative.covariance.isApprox(
        cumulative.covariance.transpose(),
        64.0 * std::numeric_limits<double>::epsilon()));
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigenvalues(
        cumulative.covariance);
    ASSERT_EQ(eigenvalues.info(), Eigen::Success);
    EXPECT_GE(eigenvalues.eigenvalues().minCoeff(),
              -256.0 * std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(cumulative.mean[3], 0.25, 6e-3);
    for (Eigen::Index row = 0; row < uppers.rows(); ++row) {
        const auto marginal =
            model.integrate(lower, Eigen::VectorXd(uppers.row(row)));
        EXPECT_NEAR(cumulative.mean[row], marginal.mean,
                    64.0 * std::numeric_limits<double>::epsilon());
        EXPECT_NEAR(cumulative.covariance(row, row), marginal.variance,
                    64.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, marginal.variance));
    }
}

TEST(BayesianQuadrature, SeededCumulativeSamplesAreBitwiseDeterministic)
{
    const auto model = trainedPolynomial(9);
    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    Eigen::MatrixXd uppers(3, 1);
    uppers << 0.25, 0.75, 1.0;
    constexpr std::uint64_t seed = 0x5a17c3d9ULL;
    const Eigen::MatrixXd first =
        model.sampleCumulative(lower, uppers, 32, seed);
    const Eigen::MatrixXd second =
        model.sampleCumulative(lower, uppers, 32, seed);
    ASSERT_EQ(first.size(), second.size());
    EXPECT_EQ(
        std::memcmp(first.data(), second.data(),
                    static_cast<std::size_t>(first.size()) * sizeof(double)),
        0);
}

TEST(BayesianQuadrature, NoisyCumulativeMarginalsMatchScalarIntegrals)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.3;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(5, 1);
    points << 0.0, 0.25, 0.5, 0.75, 1.0;
    Eigen::VectorXd values(5);
    values << 0.0, 2.0, -1.0, 3.0, 0.0;
    Eigen::VectorXd noise(5);
    noise << 0.0, 2e-3, 5e-3, 3e-3, 0.0;
    model.train(points, values, noise);

    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    Eigen::MatrixXd uppers(3, 1);
    uppers << 0.25, 0.75, 1.0;
    const auto cumulative = model.integrateCumulative(lower, uppers);
    for (Eigen::Index row = 0; row < uppers.rows(); ++row) {
        const auto marginal =
            model.integrate(lower, Eigen::VectorXd(uppers.row(row)));
        EXPECT_NEAR(cumulative.mean[row], marginal.mean,
                    64.0 * std::numeric_limits<double>::epsilon());
        EXPECT_NEAR(cumulative.covariance(row, row), marginal.variance,
                    64.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, marginal.variance));
    }
}

TEST(BayesianQuadrature, ExplicitCandidateNoiseOverridesInterpolation)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.3;
    config.interpolate_candidate_noise = true;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(3, 1);
    points << 0.0, 0.5, 1.0;
    Eigen::VectorXd values(3);
    values << 0.0, 1.0, 0.0;
    Eigen::VectorXd noise(3);
    noise << 1e-6, 1e-4, 1e-2;
    model.train(points, values, noise);
    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 1.0);
    Eigen::MatrixXd candidates(1, 1);
    candidates << 0.25;
    const Eigen::VectorXd automatic =
        model.candidateVarianceReduction(lower, upper, candidates, nullptr);
    Eigen::VectorXd explicit_noise = Eigen::VectorXd::Constant(1, 1e-5);
    const Eigen::VectorXd explicit_result = model.candidateVarianceReduction(
        lower, upper, candidates, &explicit_noise);
    EXPECT_NEAR(automatic[0], explicit_result[0],
                64.0 * std::numeric_limits<double>::epsilon() *
                    std::max(automatic[0], explicit_result[0]));

    explicit_noise[0] = 1.0;
    const Eigen::VectorXd overridden = model.candidateVarianceReduction(
        lower, upper, candidates, &explicit_noise);
    EXPECT_LT(overridden[0], automatic[0]);
}

TEST(BayesianQuadrature, BatchSelectionUsesSuccessiveSchurUpdates)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.18;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(3, 1);
    points << 0.0, 0.5, 1.0;
    model.train(points, Eigen::VectorXd::Zero(3),
                Eigen::VectorXd::Constant(3, 1e-4));

    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 1.0);
    Eigen::MatrixXd candidates(3, 1);
    candidates << 0.200, 0.201, 0.202;
    const Eigen::VectorXd candidate_noise =
        Eigen::VectorXd::Constant(candidates.rows(), 1e-4);
    const Eigen::VectorXd singleton = model.candidateVarianceReduction(
        lower, upper, candidates, &candidate_noise);
    const auto batch = model.selectBatchCandidates(lower, upper, candidates,
                                                   &candidate_noise, 2);

    ASSERT_EQ(batch.indices.size(), 2U);
    EXPECT_NE(batch.indices[0], batch.indices[1]);
    EXPECT_NEAR(batch.reductions[0], singleton[batch.indices[0]], 1e-14);
    EXPECT_LT(batch.reductions[1], 0.99 * singleton[batch.indices[1]]);
}

TEST(BayesianQuadrature, MarginalLikelihoodDoesNotUseLengthscalePrior)
{
    Eigen::MatrixXd points(7, 1);
    points << 0.0, 0.08, 0.19, 0.37, 0.61, 0.82, 1.0;
    const Eigen::VectorXd values = (6.0 * points.array()).sin().matrix();
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(7, 1e-5);

    gpr::bo::BayesianQuadratureConfig left_config;
    left_config.dimension = 1;
    left_config.hyper_mode =
        gpr::bo::BayesianQuadratureHyperMode::MarginalLikelihood;
    left_config.ls_prior_mu = -4.0;
    gpr::bo::BayesianQuadratureModel left(left_config);
    left.train(points, values, noise);

    gpr::bo::BayesianQuadratureConfig right_config = left_config;
    right_config.ls_prior_mu = 4.0;
    gpr::bo::BayesianQuadratureModel right(right_config);
    right.train(points, values, noise);

    EXPECT_DOUBLE_EQ(left.lengthscales()[0], right.lengthscales()[0]);
}

TEST(BayesianQuadrature, PlugInModesUseConfiguredFuncminOptimization)
{
    Eigen::MatrixXd points(7, 1);
    points << 0.0, 0.08, 0.19, 0.37, 0.61, 0.82, 1.0;
    const Eigen::VectorXd values = (6.0 * points.array()).sin().matrix();
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(7, 1e-5);

    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode =
        gpr::bo::BayesianQuadratureHyperMode::MarginalLikelihood;
    config.max_iter = 80;
    config.tol_func = 1e-8;
    config.tol_sol = 1e-8;
    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    const auto report = model.fitHyperparameters(config.hyper_mode);
    EXPECT_GT(report.optimizer_iterations, 0);
    ASSERT_EQ(model.lengthscales().size(), 1);
    EXPECT_GT(model.lengthscales()[0], 0.0);
    EXPECT_TRUE(std::isfinite(report.objective));
}

TEST(BayesianQuadrature, MarginalLikelihoodCanOptimizeExtraNoise)
{
    Eigen::MatrixXd points(9, 1);
    Eigen::VectorXd values(9);
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        const double x = static_cast<double>(row) / (points.rows() - 1);
        points(row, 0) = x;
        values[row] = std::sin(4.0 * x) + (row % 2 == 0 ? 0.08 : -0.08);
    }

    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode =
        gpr::bo::BayesianQuadratureHyperMode::MarginalLikelihood;
    config.optimize_extra_sigma2 = true;
    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, Eigen::VectorXd::Zero(points.rows()));
    EXPECT_GT(model.extraNoiseVariance(), 0.0);
}
