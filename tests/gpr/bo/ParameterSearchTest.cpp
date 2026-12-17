// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/bo/ExpectedImprovement.h"
#include "gpr/bo/ParameterSearch.h"
#include "gpr/bo/ScalarGaussianProcess.h"
#include "gpr/bo/StationaryKernel.h"
#include "gpr/neb/GPNEB.h"
#include "tests/support/TersoffPotential.h"

namespace {

gpr::bo::ParameterSearchConfig quadraticConfig(
    gpr::bo::ParameterAcquisition acquisition)
{
    gpr::bo::ParameterSearchConfig config;
    config.initial_evaluations = 8;
    config.acquisition_evaluations = 18;
    config.candidate_count = 128;
    config.length_scale = 0.25;
    config.stop_loss = 1e-8;
    config.acquisition = acquisition;
    return config;
}

double quadratic(const Eigen::VectorXd& theta)
{
    const double dx = theta[0] - 0.3;
    const double dy = theta[1] - 0.7;
    return dx * dx + dy * dy;
}

}  // namespace

TEST(ExpectedImprovement, MatchesTheMaximizerAtEqualMean)
{
    const double score = gpr::bo::expectedImprovementScore(0.0, 0.0, 1.0);
    EXPECT_NEAR(score, 1.0 / std::sqrt(2.0 * M_PI), 1e-12);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::expectedImprovementScore(0.2, -0.4, 0.5),
                     gpr::bo::expectedImprovementScore(0.2, -0.4, 0.5));
    EXPECT_DOUBLE_EQ(gpr::bo::expectedImprovementForMinimum(1.0, 0.25, 0.5),
                     gpr::bo::expectedImprovementScore(-1.0, -0.25, 0.5));
    EXPECT_DOUBLE_EQ(gpr::bo::expectedImprovementScore(0.0, 0.0, 0.0), 0.0);
}

TEST(ScalarGaussianProcess, InterpolatesNoiselessObservations)
{
    Eigen::MatrixXd inputs(2, 1);
    inputs << 0.0, 1.0;
    Eigen::VectorXd outputs(2);
    outputs << 0.0, 1.0;
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 1.0)),
        gpr::bo::SquaredExponential(1.0)));
    process.setNoiseVariance(1e-12);
    process.setObservations(inputs, outputs);
    ASSERT_TRUE(process.fit());

    double mean = 0.0;
    double deviation = 0.0;
    Eigen::VectorXd query(1);
    query << 0.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, 0.0, 1e-6);
    EXPECT_LT(deviation, 1e-4);
    query << 1.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, 1.0, 1e-6);
}

TEST(StationaryKernel, SplitsLengthScalesFromTheRadialShape)
{
    Eigen::VectorXd left(2);
    Eigen::VectorXd right(2);
    left << 0.0, 0.0;
    right << 3.0, 4.0;
    const gpr::bo::ScaledEuclideanDistance isotropic(
        Eigen::VectorXd::Constant(1, 1.0));
    Eigen::VectorXd scales(2);
    scales << 1.0, 2.0;
    const gpr::bo::ScaledEuclideanDistance anisotropic(scales);
    EXPECT_DOUBLE_EQ(isotropic.squared(left, right), 25.0);
    EXPECT_DOUBLE_EQ(anisotropic.squared(left, right), 13.0);

    const gpr::bo::SquaredExponential squared_exponential(2.0);
    EXPECT_DOUBLE_EQ(squared_exponential(0.0), 2.0);
    const gpr::bo::Matern52 matern(2.0);
    EXPECT_DOUBLE_EQ(matern(0.0), 2.0);
    const double squared_exponential_value = squared_exponential(1.0);
    const double matern_value = matern(1.0);
    EXPECT_NEAR(squared_exponential_value, 2.0 * std::exp(-0.5), 1e-12);
    EXPECT_NEAR(matern_value, 1.0479882176636406, 1e-12);
    EXPECT_GT(std::abs(squared_exponential_value - matern_value), 1e-3);

    const auto kernel =
        gpr::bo::stationaryKernel(anisotropic, squared_exponential);
    EXPECT_DOUBLE_EQ(kernel.covariance(left, right),
                     2.0 * std::exp(-0.5 * 13.0));
}

struct FirstCoordinateDistance {
    template <typename Left, typename Right>
    double squared(const Left& left, const Right& right) const
    {
        const double delta = left.coeff(0) - right.coeff(0);
        return delta * delta;
    }
};

TEST(ScalarGaussianProcess, UsesTheDistanceTheKernelSupplies)
{
    Eigen::MatrixXd inputs(2, 2);
    inputs << 0.0, 5.0, 1.0, -7.0;
    Eigen::VectorXd outputs(2);
    outputs << 0.0, 1.0;
    const auto kernel = gpr::bo::stationaryKernel(
        FirstCoordinateDistance{}, gpr::bo::SquaredExponential(1.0));
    gpr::bo::ScalarGaussianProcess process(kernel);
    process.setNoiseVariance(1e-12);
    process.setObservations(inputs, outputs);
    ASSERT_TRUE(process.fit());

    double mean = 0.0;
    double deviation = 0.0;
    Eigen::VectorXd query(2);
    query << 0.0, 40.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, 0.0, 1e-6);
    EXPECT_LT(deviation, 1e-4);
    query << 1.0, 40.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, 1.0, 1e-6);
}

TEST(ScalarGaussianProcess, HasAZeroPriorMeanByDefault)
{
    Eigen::MatrixXd inputs(3, 1);
    inputs << 0.0, 0.5, 1.0;
    Eigen::VectorXd outputs = Eigen::VectorXd::Constant(3, 4.25);
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.2)),
        gpr::bo::SquaredExponential(1.0)));
    process.setObservationNoiseVariances(Eigen::VectorXd::Zero(3));
    process.setObservations(inputs, outputs);
    ASSERT_TRUE(process.fit());

    double mean = 1.0;
    double deviation = 0.0;
    Eigen::VectorXd query(1);
    query << 10.0;
    process.predict(query, mean, deviation);
    EXPECT_EQ(process.priorMean(), 0.0);
    EXPECT_NEAR(mean, 0.0, 32.0 * std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(deviation, 1.0, 32.0 * std::numeric_limits<double>::epsilon());
}

TEST(ScalarGaussianProcess, ProfilesAConstantMeanWhenEnabled)
{
    Eigen::MatrixXd inputs(3, 1);
    inputs << 0.0, 0.5, 1.0;
    Eigen::VectorXd outputs = Eigen::VectorXd::Constant(3, 4.25);
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.2)),
        gpr::bo::SquaredExponential(1.0)));
    process.setObservationNoiseVariances(Eigen::VectorXd::Zero(3));
    process.setUsePriorMean(true);
    process.setObservations(inputs, outputs);
    ASSERT_TRUE(process.fit());

    Eigen::MatrixXd queries(2, 1);
    queries << 0.25, 0.75;
    Eigen::VectorXd means;
    Eigen::VectorXd deviations;
    process.predict(queries, means, deviations);
    EXPECT_DOUBLE_EQ(process.priorMean(), 4.25);
    EXPECT_NEAR(means[0], 4.25, 32.0 * std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(means[1], 4.25, 32.0 * std::numeric_limits<double>::epsilon());
}

TEST(ScalarGaussianProcess, ConditionsExactEndpointsBesideNoisyInteriorPoints)
{
    Eigen::MatrixXd inputs(6, 1);
    inputs << 0.0, 1e-8, 0.25, 0.5, 0.75, 1.0;
    Eigen::VectorXd outputs(6);
    for (Eigen::Index i = 0; i < inputs.rows(); ++i) {
        outputs[i] = std::sin(inputs(i, 0));
    }
    Eigen::VectorXd noise(6);
    noise << 0.0, 0.0, 2e-4, 5e-4, 3e-4, 0.0;
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.35)),
        gpr::bo::Matern52(1.0)));
    process.setObservationNoiseVariances(noise);
    process.setObservations(inputs, outputs);
    ASSERT_TRUE(process.fit());
    EXPECT_TRUE(std::isfinite(process.conditionNumber()));
    EXPECT_GE(process.effectiveNugget(), 0.0);

    double mean = 0.0;
    double deviation = 0.0;
    Eigen::VectorXd query(1);
    query << 0.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, outputs[0], 2e-7);
    query << 1e-8;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, outputs[1], 2e-7);
    query << 1.0;
    process.predict(query, mean, deviation);
    EXPECT_NEAR(mean, outputs[5], 2e-7);
}

TEST(ScalarGaussianProcess, AddsNoNuggetWhenConditioningDoesNotRequireIt)
{
    Eigen::MatrixXd inputs(3, 1);
    inputs << 0.0, 0.5, 1.0;
    Eigen::VectorXd outputs(3);
    outputs << -1.0, 0.5, 2.0;
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.1)),
        gpr::bo::SquaredExponential(1.0)));
    process.setObservationNoiseVariances(Eigen::VectorXd::Zero(3));
    process.setObservations(inputs, outputs);
    ASSERT_TRUE(process.fit());
    EXPECT_DOUBLE_EQ(process.effectiveNugget(), 0.0);
}

TEST(ScalarGaussianProcess, ScoresReducedObservationNoiseWithOneFactor)
{
    Eigen::MatrixXd inputs(4, 1);
    inputs << 0.1, 0.2, 0.4, 0.8;
    Eigen::VectorXd outputs(4);
    outputs << 1.0, -1.0, 0.5, 0.4;
    Eigen::VectorXd noise(4);
    noise << 0.01, 0.5, 0.02, 0.0;
    const Eigen::VectorXd reductions = noise / 4.0;
    const Eigen::VectorXd query = Eigen::VectorXd::Zero(1);
    const auto kernel = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.4)),
        gpr::bo::SquaredExponential(1.3));
    for (const bool affine: {false, true}) {
        gpr::bo::ScalarGaussianProcess process(kernel);
        if (affine) {
            process.setMeanBasis([](const auto& point) {
                Eigen::Vector2d basis;
                basis << 1.0, point[0];
                return basis;
            });
        }
        ASSERT_TRUE(process.fit(inputs, outputs, noise));
        ASSERT_DOUBLE_EQ(process.effectiveNugget(), 0.0);
        double mean, deviation;
        process.predict(query, mean, deviation);
        const auto gains =
            process.varianceReductionFromNoise(query, reductions);
        ASSERT_EQ(gains.size(), noise.size());
        EXPECT_DOUBLE_EQ(gains[3], 0.0);
        for (Eigen::Index i = 0; i < gains.size(); ++i) {
            auto modified = process;
            Eigen::VectorXd adjusted = noise;
            adjusted[i] -= reductions[i];
            ASSERT_TRUE(modified.fit(inputs, outputs, adjusted));
            ASSERT_DOUBLE_EQ(modified.effectiveNugget(), 0.0);
            double new_deviation;
            modified.predict(query, mean, new_deviation);
            EXPECT_NEAR(gains[i],
                        deviation * deviation - new_deviation * new_deviation,
                        2e-14);
        }
        Eigen::VectorXd invalid = noise;
        invalid[0] *= 2.0;
        EXPECT_THROW((void)process.varianceReductionFromNoise(query, invalid),
                     std::invalid_argument);
    }
}

TEST(ScalarGaussianProcess, AddsEachRowNoiseToItsDiagonalEntry)
{
    Eigen::MatrixXd inputs(4, 1);
    inputs << 0.0, 0.3, 0.6, 1.0;
    Eigen::VectorXd outputs(4);
    outputs << 0.2, -0.4, 0.9, 0.1;
    Eigen::VectorXd noise(4);
    noise << 1e-4, 0.5, 0.02, 0.0;
    const double length = 0.4;
    const double signal = 1.3;
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, length)),
        gpr::bo::SquaredExponential(signal)));
    ASSERT_TRUE(process.fit(inputs, outputs, noise));
    ASSERT_DOUBLE_EQ(process.effectiveNugget(), 0.0);
    EXPECT_EQ(process.observationNoiseVariances().size(), 4);
    EXPECT_DOUBLE_EQ(process.noiseVariance(), 0.0);

    auto covariance = [&](double left, double right) {
        const double scaled = (left - right) / length;
        return signal * std::exp(-0.5 * scaled * scaled);
    };
    Eigen::MatrixXd dense(4, 4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            dense(i, j) = covariance(inputs(i, 0), inputs(j, 0));
        }
        dense(i, i) += noise[i];
    }
    const Eigen::LDLT<Eigen::MatrixXd> solver(dense);
    Eigen::MatrixXd queries(3, 1);
    queries << 0.3, 0.45, 1.0;
    Eigen::VectorXd means;
    Eigen::VectorXd latent;
    process.predict(queries, means, latent);
    for (int q = 0; q < 3; ++q) {
        Eigen::VectorXd cross(4);
        for (int i = 0; i < 4; ++i) {
            cross[i] = covariance(inputs(i, 0), queries(q, 0));
        }
        const double mean = cross.dot(solver.solve(outputs));
        const double variance = signal - cross.dot(solver.solve(cross));
        EXPECT_NEAR(means[q], mean, 1e-10) << "query " << q;
        EXPECT_NEAR(latent[q] * latent[q], variance, 1e-10) << "query " << q;
    }
    // The row observed without noise is interpolated; the row with
    // variance 0.5 keeps most of its prior uncertainty.
    EXPECT_NEAR(means[2], outputs[3], 1e-8);
    EXPECT_LT(latent[2], 1e-4);
    EXPECT_GT(latent[0], 0.1);

    Eigen::VectorXd observed_means;
    Eigen::VectorXd observed;
    process.predictObservation(queries, Eigen::VectorXd::Constant(1, 0.25),
                               observed_means, observed);
    Eigen::VectorXd per_query(3);
    per_query << 0.0, 0.25, 1.0;
    Eigen::VectorXd per_query_deviation;
    Eigen::VectorXd per_query_means;
    process.predictObservation(queries, per_query, per_query_means,
                               per_query_deviation);
    for (int q = 0; q < 3; ++q) {
        EXPECT_DOUBLE_EQ(observed_means[q], means[q]);
        EXPECT_NEAR(observed[q] * observed[q], latent[q] * latent[q] + 0.25,
                    1e-12);
        EXPECT_NEAR(per_query_deviation[q] * per_query_deviation[q],
                    latent[q] * latent[q] + per_query[q], 1e-12);
    }
    EXPECT_THROW(
        process.predictObservation(queries, Eigen::VectorXd::Constant(2, 0.1),
                                   observed_means, observed),
        std::invalid_argument);
    EXPECT_THROW(
        process.predictObservation(queries, Eigen::VectorXd::Constant(1, -0.1),
                                   observed_means, observed),
        std::invalid_argument);
    EXPECT_THROW(process.fit(inputs, outputs, Eigen::VectorXd::Zero(3)),
                 std::invalid_argument);
}

TEST(ScalarGaussianProcess, KeepsTheSharedNoiseVarianceForm)
{
    Eigen::MatrixXd inputs(3, 1);
    inputs << 0.0, 0.5, 1.0;
    Eigen::VectorXd outputs(3);
    outputs << -1.0, 0.5, 2.0;
    const auto kernel = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.3)),
        gpr::bo::Matern52(1.0));
    gpr::bo::ScalarGaussianProcess shared(kernel);
    ASSERT_TRUE(shared.fit(inputs, outputs, 0.04));
    EXPECT_DOUBLE_EQ(shared.noiseVariance(), 0.04);
    EXPECT_EQ(shared.observationNoiseVariances().size(), 0);
    gpr::bo::ScalarGaussianProcess rows(kernel);
    ASSERT_TRUE(rows.fit(inputs, outputs, Eigen::VectorXd::Constant(3, 0.04)));

    Eigen::MatrixXd queries(2, 1);
    queries << 0.2, 0.5;
    Eigen::VectorXd shared_mean;
    Eigen::VectorXd shared_deviation;
    Eigen::VectorXd rows_mean;
    Eigen::VectorXd rows_deviation;
    shared.predict(queries, shared_mean, shared_deviation);
    rows.predict(queries, rows_mean, rows_deviation);
    for (int q = 0; q < 2; ++q) {
        EXPECT_NEAR(shared_mean[q], rows_mean[q], 1e-13);
        EXPECT_NEAR(shared_deviation[q], rows_deviation[q], 1e-13);
    }
    // A noisy row leaves latent uncertainty at its own location.
    EXPECT_GT(shared_deviation[1], 0.05);
    EXPECT_LT(shared_deviation[1], 0.2);
}

Eigen::VectorXd affineBasis(const Eigen::Ref<const Eigen::VectorXd>& point)
{
    Eigen::VectorXd values(2);
    values << 1.0, point[0];
    return values;
}

TEST(ScalarGaussianProcess, RecoversALinearTrendWithAnAffineBasis)
{
    Eigen::MatrixXd inputs(5, 1);
    inputs << 0.0, 0.2, 0.45, 0.7, 1.0;
    Eigen::VectorXd outputs(5);
    for (int i = 0; i < 5; ++i) {
        outputs[i] = 2.0 - 3.0 * inputs(i, 0);
    }
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.3)),
        gpr::bo::SquaredExponential(1.0)));
    EXPECT_FALSE(process.hasMeanBasis());
    process.setMeanBasis(affineBasis);
    EXPECT_TRUE(process.hasMeanBasis());
    ASSERT_TRUE(
        process.fit(inputs, outputs, Eigen::VectorXd::Constant(5, 1e-6)));
    ASSERT_EQ(process.meanCoefficients().size(), 2);
    EXPECT_NEAR(process.meanCoefficients()[0], 2.0, 1e-8);
    EXPECT_NEAR(process.meanCoefficients()[1], -3.0, 1e-8);
    EXPECT_EQ(process.meanCoefficientCovariance().rows(), 2);
    EXPECT_DOUBLE_EQ(process.priorMean(), 0.0);

    // Far from the data the zero-mean GP returns to zero; the trend
    // extrapolates the line and its uncertainty grows with the distance.
    Eigen::MatrixXd queries(2, 1);
    queries << 5.0, 9.0;
    Eigen::VectorXd means;
    Eigen::VectorXd deviations;
    process.predict(queries, means, deviations);
    EXPECT_NEAR(means[0], 2.0 - 3.0 * 5.0, 1e-6);
    EXPECT_NEAR(means[1], 2.0 - 3.0 * 9.0, 1e-6);
    EXPECT_GT(deviations[0], 1.0);
    EXPECT_GT(deviations[1], deviations[0]);
}

TEST(ScalarGaussianProcess, MatchesTheGeneralizedLeastSquaresFormulas)
{
    Eigen::MatrixXd inputs(6, 1);
    inputs << 0.0, 0.15, 0.4, 0.55, 0.8, 1.0;
    Eigen::VectorXd outputs(6);
    outputs << 0.9, 0.2, -0.3, 0.4, 1.1, 0.7;
    Eigen::VectorXd noise(6);
    noise << 0.05, 0.02, 0.08, 0.05, 0.03, 0.06;
    const double length = 0.25;
    const double signal = 0.8;
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, length)),
        gpr::bo::SquaredExponential(signal)));
    process.setMeanBasis(affineBasis);
    ASSERT_TRUE(process.fit(inputs, outputs, noise));
    ASSERT_DOUBLE_EQ(process.effectiveNugget(), 0.0);

    auto covariance = [&](double left, double right) {
        const double scaled = (left - right) / length;
        return signal * std::exp(-0.5 * scaled * scaled);
    };
    Eigen::MatrixXd dense(6, 6);
    Eigen::MatrixXd basis(6, 2);
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            dense(i, j) = covariance(inputs(i, 0), inputs(j, 0));
        }
        dense(i, i) += noise[i];
        basis(i, 0) = 1.0;
        basis(i, 1) = inputs(i, 0);
    }
    const Eigen::LDLT<Eigen::MatrixXd> solver(dense);
    const Eigen::MatrixXd information = basis.transpose() * solver.solve(basis);
    const Eigen::VectorXd beta =
        information.ldlt().solve(basis.transpose() * solver.solve(outputs));
    EXPECT_NEAR(process.meanCoefficients()[0], beta[0], 1e-10);
    EXPECT_NEAR(process.meanCoefficients()[1], beta[1], 1e-10);
    EXPECT_TRUE(process.meanCoefficientCovariance().isApprox(
        information.inverse(), 1e-9));

    Eigen::MatrixXd queries(3, 1);
    queries << 0.3, 1.4, -0.5;
    Eigen::VectorXd means;
    Eigen::VectorXd deviations;
    process.predict(queries, means, deviations);
    for (int q = 0; q < 3; ++q) {
        Eigen::VectorXd cross(6);
        for (int i = 0; i < 6; ++i) {
            cross[i] = covariance(inputs(i, 0), queries(q, 0));
        }
        Eigen::VectorXd query_basis(2);
        query_basis << 1.0, queries(q, 0);
        const double mean = query_basis.dot(beta) +
                            cross.dot(solver.solve(outputs - basis * beta));
        const Eigen::VectorXd mismatch =
            query_basis - basis.transpose() * solver.solve(cross);
        const double variance =
            signal - cross.dot(solver.solve(cross)) +
            mismatch.dot(information.ldlt().solve(mismatch));
        EXPECT_NEAR(means[q], mean, 1e-10) << "query " << q;
        EXPECT_NEAR(deviations[q] * deviations[q], variance, 1e-10)
            << "query " << q;
    }
}

struct AffinePriorKernel {
    double length;
    double signal;
    double prior_variance;

    template <typename Left, typename Right>
    double covariance(const Left& left, const Right& right) const
    {
        const double scaled = (left.coeff(0) - right.coeff(0)) / length;
        return signal * std::exp(-0.5 * scaled * scaled) +
               prior_variance * (1.0 + left.coeff(0) * right.coeff(0));
    }
};

TEST(ScalarGaussianProcess, IsTheVaguePriorLimitOfAGaussianPriorOnBeta)
{
    // Rasmussen and Williams (2006), section 2.7: a prior beta ~ N(0, b I)
    // adds b phi(x)^T phi(x') to the kernel, and b -> infinity gives the
    // generalized least squares form.
    Eigen::MatrixXd inputs(6, 1);
    inputs << 0.0, 0.15, 0.4, 0.55, 0.8, 1.0;
    Eigen::VectorXd outputs(6);
    outputs << 0.9, 0.2, -0.3, 0.4, 1.1, 0.7;
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(6, 0.05);
    gpr::bo::ScalarGaussianProcess profiled(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.25)),
        gpr::bo::SquaredExponential(0.8)));
    profiled.setMeanBasis(affineBasis);
    ASSERT_TRUE(profiled.fit(inputs, outputs, noise));
    gpr::bo::ScalarGaussianProcess<AffinePriorKernel> vague(
        AffinePriorKernel{0.25, 0.8, 1e4});
    ASSERT_TRUE(vague.fit(inputs, outputs, noise));
    ASSERT_DOUBLE_EQ(vague.effectiveNugget(), 0.0);

    Eigen::MatrixXd queries(3, 1);
    queries << 0.3, 1.4, -0.5;
    Eigen::VectorXd profiled_mean;
    Eigen::VectorXd profiled_deviation;
    Eigen::VectorXd vague_mean;
    Eigen::VectorXd vague_deviation;
    profiled.predict(queries, profiled_mean, profiled_deviation);
    vague.predict(queries, vague_mean, vague_deviation);
    for (int q = 0; q < 3; ++q) {
        EXPECT_NEAR(profiled_mean[q], vague_mean[q], 1e-2) << "query " << q;
        EXPECT_NEAR(profiled_deviation[q], vague_deviation[q], 1e-2)
            << "query " << q;
    }
}

TEST(ScalarGaussianProcess, RejectsABasisWhoseLengthChanges)
{
    Eigen::MatrixXd inputs(3, 1);
    inputs << 0.0, 0.5, 1.0;
    Eigen::VectorXd outputs(3);
    outputs << 1.0, 2.0, 3.0;
    gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 0.3)),
        gpr::bo::SquaredExponential(1.0)));
    process.setMeanBasis(
        [](const Eigen::Ref<const Eigen::VectorXd>& point) -> Eigen::VectorXd {
            return Eigen::VectorXd::Ones(point[0] > 0.75 ? 2 : 1);
        });
    EXPECT_THROW(process.fit(inputs, outputs, 1e-6), std::invalid_argument);
    process.setMeanBasis(
        [](const Eigen::Ref<const Eigen::VectorXd>&) -> Eigen::VectorXd {
            return Eigen::VectorXd();
        });
    EXPECT_THROW(process.fit(inputs, outputs, 1e-6), std::invalid_argument);
    process.setMeanBasis(gpr::bo::MeanBasis{});
    EXPECT_TRUE(process.fit(inputs, outputs, 1e-6));
    EXPECT_EQ(process.meanCoefficients().size(), 0);
}

struct DoubledSquareDistance {
    double squared(const Eigen::VectorXd& left,
                   const Eigen::VectorXd& right) const
    {
        return 2.0 * (left - right).squaredNorm();
    }
};

TEST(StationaryKernel, AcceptsADoubledSquareDistance)
{
    Eigen::VectorXd left(2);
    Eigen::VectorXd right(2);
    left << 0.0, 0.0;
    right << 1.0, 0.0;
    const gpr::bo::ScaledEuclideanDistance euclidean(
        Eigen::VectorXd::Constant(1, 1.0));
    const DoubledSquareDistance doubled;
    EXPECT_DOUBLE_EQ(euclidean.squared(left, right), 1.0);
    EXPECT_DOUBLE_EQ(doubled.squared(left, right), 2.0);
    const auto ordinary =
        gpr::bo::stationaryKernel(euclidean, gpr::bo::SquaredExponential(1.0));
    const auto kernel =
        gpr::bo::stationaryKernel(doubled, gpr::bo::SquaredExponential(1.0));
    EXPECT_NEAR(ordinary.covariance(left, right), std::exp(-0.5), 1e-12);
    EXPECT_NEAR(kernel.covariance(left, right), std::exp(-1.0), 1e-12);
    EXPECT_GT(std::abs(kernel.covariance(left, right) -
                       ordinary.covariance(left, right)),
              1e-3);
}

TEST(ParameterSearch, RecoversAQuadraticWithExpectedImprovement)
{
    const std::vector<gpr::bo::ParameterBound> bounds = {
        {0.0, 1.0, false},
        {0.0, 1.0, false},
    };
    const gpr::bo::ParameterSearchResult result = gpr::bo::minimize(
        quadratic, bounds,
        quadraticConfig(gpr::bo::ParameterAcquisition::ExpectedImprovement));
    EXPECT_NEAR(result.parameters[0], 0.3, 0.02);
    EXPECT_NEAR(result.parameters[1], 0.7, 0.02);
    EXPECT_LT(result.loss, 1e-3);
}

TEST(ParameterSearch, RecoversAQuadraticWithLowerConfidenceBound)
{
    const std::vector<gpr::bo::ParameterBound> bounds = {
        {0.0, 1.0, false},
        {0.0, 1.0, false},
    };
    const gpr::bo::ParameterSearchResult result = gpr::bo::minimize(
        quadratic, bounds,
        quadraticConfig(gpr::bo::ParameterAcquisition::LowerConfidenceBound));
    EXPECT_NEAR(result.parameters[0], 0.3, 0.05);
    EXPECT_NEAR(result.parameters[1], 0.7, 0.05);
}

TEST(ParameterSearch, RecoversMunetohSiliconOxygenPairScales)
{
    using gpr::potentials::munetohTersoffParameters;
    using gpr::potentials::TersoffAtoms;
    using gpr::potentials::TersoffElement;
    using gpr::potentials::tersoffEnergy;
    using gpr::potentials::tersoffForces;

    const auto reference = munetohTersoffParameters();
    std::vector<TersoffAtoms> geometries;
    for (double distance: {1.45, 1.60, 1.75, 1.90}) {
        TersoffAtoms atoms;
        atoms.elements = {TersoffElement::Silicon, TersoffElement::Oxygen};
        atoms.positions = {0.0, 0.0, 0.0, distance, 0.0, 0.0};
        geometries.push_back(atoms);
    }
    std::vector<double> reference_energy;
    std::vector<std::vector<double>> reference_forces;
    for (const TersoffAtoms& atoms: geometries) {
        reference_energy.push_back(tersoffEnergy(reference, atoms));
        reference_forces.push_back(tersoffForces(reference, atoms));
    }

    auto loss = [&](const Eigen::VectorXd& theta) {
        auto parameters = reference;
        parameters.silicon_oxygen.A = theta[0];
        parameters.silicon_oxygen.lambda1 = theta[1];
        double total = 0.0;
        for (std::size_t i = 0; i < geometries.size(); ++i) {
            const double energy = tersoffEnergy(parameters, geometries[i]);
            const double energy_error = energy - reference_energy[i];
            total += energy_error * energy_error;
            const std::vector<double> forces =
                tersoffForces(parameters, geometries[i]);
            for (std::size_t c = 0; c < forces.size(); ++c) {
                const double force_error = forces[c] - reference_forces[i][c];
                total += force_error * force_error;
            }
        }
        return total;
    };

    gpr::bo::ParameterSearchConfig config;
    config.initial_evaluations = 8;
    config.acquisition_evaluations = 24;
    config.candidate_count = 160;
    config.length_scale = 0.30;
    config.stop_loss = 1e-6;
    const std::vector<gpr::bo::ParameterBound> bounds = {
        {400.0, 8000.0, true},
        {1.5, 6.0, false},
    };
    const gpr::bo::ParameterSearchResult result =
        gpr::bo::minimize(loss, bounds, config);
    EXPECT_NEAR(result.parameters[0], reference.silicon_oxygen.A,
                0.01 * reference.silicon_oxygen.A);
    EXPECT_NEAR(result.parameters[1], reference.silicon_oxygen.lambda1,
                0.01 * reference.silicon_oxygen.lambda1);
}

TEST(ParameterSearch, NelderMeadKeepsTheStartWhenEvaluationGrowsItsStorage)
{
    // The polish starts from the best point of the vector that evaluate
    // appends to, and the first append reallocates that vector.
    std::vector<Eigen::VectorXd> points;
    points.reserve(1);
    Eigen::VectorXd start(3);
    start << 0.2, 0.5, 0.9;
    points.push_back(start);
    ASSERT_EQ(points.capacity(), 1U);
    auto evaluate = [&](const Eigen::VectorXd& point) {
        points.push_back(point);
        return point.squaredNorm();
    };
    gpr::bo::detail::nelderMead(evaluate, points.front(), start.squaredNorm(),
                                3, -1.0);
    ASSERT_EQ(points.size(), 4U);
    for (int dim = 0; dim < 3; ++dim) {
        Eigen::VectorXd expected = start;
        expected[dim] += start[dim] <= 0.5 ? 0.1 : -0.1;
        EXPECT_TRUE(
            points[static_cast<std::size_t>(dim) + 1].isApprox(expected, 1e-12))
            << "vertex " << dim << " is "
            << points[static_cast<std::size_t>(dim) + 1].transpose();
    }
}

TEST(ScaledEuclideanDistance, ComparesCategoricalCoordinatesForEquality)
{
    Eigen::VectorXd scales(2);
    scales << 0.5, 2.0;
    const gpr::bo::ScaledEuclideanDistance distance(scales, {false, true});
    Eigen::VectorXd left(2);
    Eigen::VectorXd right(2);
    left << 0.0, 0.25;
    right << 1.0, 0.75;
    // (1 / 0.5)^2 on the ordered axis and (1 / 2)^2 for unequal labels.
    EXPECT_DOUBLE_EQ(distance.squared(left, right), 4.0 + 0.25);
    right[1] = 0.25;
    EXPECT_DOUBLE_EQ(distance.squared(left, right), 4.0);
    EXPECT_EQ(distance.categorical().size(), 2U);
    EXPECT_EQ(distance.lengthScales().size(), 2);
    EXPECT_TRUE(gpr::bo::ScaledEuclideanDistance(scales).categorical().empty());
    EXPECT_THROW(gpr::bo::ScaledEuclideanDistance(scales, {true}),
                 std::invalid_argument);
}

TEST(ParameterBound, MapsIntegerAndAllowedValueAxes)
{
    gpr::bo::ParameterBound integer{2.5, 9.5, false, true};
    EXPECT_TRUE(gpr::bo::isDiscrete(integer));
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(0.0, integer), 3.0);
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(1.0, integer), 9.0);
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(0.5, integer), 6.0);
    for (double value = 3.0; value <= 9.0; value += 1.0) {
        const double unit = gpr::bo::parameterToUnit(value, integer);
        EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(unit, integer), value);
        EXPECT_DOUBLE_EQ(gpr::bo::snapUnit(unit, integer), unit);
    }
    EXPECT_DOUBLE_EQ(gpr::bo::snapUnit(0.52, integer),
                     gpr::bo::parameterToUnit(6.0, integer));

    gpr::bo::ParameterBound logarithmic{1.0, 1024.0, true, true};
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(0.5, logarithmic), 32.0);
    EXPECT_DOUBLE_EQ(
        gpr::bo::unitToParameter(gpr::bo::parameterToUnit(100.0, logarithmic),
                                 logarithmic),
        100.0);

    gpr::bo::ParameterBound divisors;
    divisors.allowed_values = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0};
    EXPECT_TRUE(gpr::bo::isDiscrete(divisors));
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(0.0, divisors), 1.0);
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(1.0, divisors), 32.0);
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(0.49, divisors), 4.0);
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(0.51, divisors), 8.0);
    for (std::size_t i = 0; i < divisors.allowed_values.size(); ++i) {
        const double unit =
            gpr::bo::parameterToUnit(divisors.allowed_values[i], divisors);
        EXPECT_DOUBLE_EQ(unit, static_cast<double>(i) / 5.0);
        EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(unit, divisors),
                         divisors.allowed_values[i]);
    }
    // A value off the list takes the coordinate of the nearest entry.
    EXPECT_DOUBLE_EQ(gpr::bo::parameterToUnit(7.0, divisors), 3.0 / 5.0);
    gpr::bo::ParameterBound single;
    single.allowed_values = {12.0};
    EXPECT_DOUBLE_EQ(gpr::bo::parameterToUnit(12.0, single), 0.5);
    EXPECT_DOUBLE_EQ(gpr::bo::unitToParameter(0.9, single), 12.0);

    const gpr::bo::ParameterBound continuous{0.0, 2.0, false};
    EXPECT_FALSE(gpr::bo::isDiscrete(continuous));
    EXPECT_DOUBLE_EQ(gpr::bo::snapUnit(1.5, continuous), 1.0);
    EXPECT_DOUBLE_EQ(gpr::bo::snapUnit(0.3, continuous), 0.3);
    EXPECT_DOUBLE_EQ(gpr::bo::parameterToUnit(-1.0, continuous), 0.0);
    EXPECT_DOUBLE_EQ(gpr::bo::parameterToUnit(5.0, continuous), 1.0);

    EXPECT_EQ(gpr::bo::detail::latticeNeighbours(0.3, continuous).size(), 0U);
    EXPECT_EQ(gpr::bo::detail::latticeNeighbours(0.0, divisors).size(), 1U);
    EXPECT_EQ(gpr::bo::detail::latticeNeighbours(0.4, divisors).size(), 2U);
    EXPECT_EQ(gpr::bo::detail::latticeNeighbours(0.0, integer).size(), 1U);
    EXPECT_EQ(gpr::bo::detail::latticeNeighbours(0.5, integer).size(), 2U);
    gpr::bo::ParameterBound labels = divisors;
    labels.categorical = true;
    EXPECT_EQ(gpr::bo::detail::latticeNeighbours(0.0, labels).size(), 5U);
}

TEST(ParameterBound, RejectsMalformedAxes)
{
    gpr::bo::ParameterBound bound;
    bound.allowed_values = {1.0, 2.0, 1.0};
    EXPECT_THROW(gpr::bo::validateBound(bound), std::invalid_argument);
    bound.allowed_values = {1.0, std::numeric_limits<double>::infinity()};
    EXPECT_THROW(gpr::bo::validateBound(bound), std::invalid_argument);
    bound.allowed_values = {};
    bound.categorical = true;
    EXPECT_THROW(gpr::bo::validateBound(bound), std::invalid_argument);
    bound.categorical = false;
    bound.lower = 2.2;
    bound.upper = 2.8;
    bound.integer = true;
    EXPECT_THROW(gpr::bo::validateBound(bound), std::invalid_argument);
    bound.integer = false;
    EXPECT_NO_THROW(gpr::bo::validateBound(bound));
    bound.logarithmic = true;
    bound.lower = 0.0;
    EXPECT_THROW(gpr::bo::validateBound(bound), std::invalid_argument);
    bound.logarithmic = false;
    bound.upper = -1.0;
    EXPECT_THROW(gpr::bo::validateBound(bound), std::invalid_argument);
}

TEST(ParameterSearch, MinimizesOnAnIntegerAndADivisorAxisWithoutRepeats)
{
    gpr::bo::ParameterBound walkers{1.0, 20.0, false, true};
    gpr::bo::ParameterBound cores;
    cores.allowed_values = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0};
    std::vector<std::pair<double, double>> visited;
    auto loss = [&](const Eigen::VectorXd& theta) {
        visited.emplace_back(theta[0], theta[1]);
        const double dn = theta[0] - 7.0;
        const double dc = std::log2(theta[1]) - 3.0;
        return 0.05 * dn * dn + dc * dc;
    };
    gpr::bo::ParameterSearchConfig config;
    config.initial_evaluations = 8;
    config.acquisition_evaluations = 60;
    config.candidate_count = 128;
    config.length_scale = 0.3;
    config.stop_loss = 1e-12;
    const gpr::bo::ParameterSearchResult result =
        gpr::bo::minimize(loss, {walkers, cores}, config);
    EXPECT_DOUBLE_EQ(result.parameters[0], 7.0);
    EXPECT_DOUBLE_EQ(result.parameters[1], 8.0);
    EXPECT_DOUBLE_EQ(result.loss, 0.0);
    EXPECT_EQ(result.evaluations, static_cast<int>(visited.size()));
    EXPECT_LE(result.evaluations, 68);
    for (std::size_t i = 0; i < visited.size(); ++i) {
        EXPECT_DOUBLE_EQ(visited[i].first, std::round(visited[i].first));
        EXPECT_GE(visited[i].first, 1.0);
        EXPECT_LE(visited[i].first, 20.0);
        const double exponent = std::log2(visited[i].second);
        EXPECT_DOUBLE_EQ(exponent, std::round(exponent));
        for (std::size_t j = 0; j < i; ++j) {
            EXPECT_FALSE(visited[i] == visited[j])
                << "rows " << j << " and " << i << " repeat ("
                << visited[i].first << ", " << visited[i].second << ")";
        }
    }
}

TEST(ParameterSearch, StopsWhenASmallLatticeIsExhausted)
{
    gpr::bo::ParameterBound axis{1.0, 5.0, false, true};
    std::vector<double> visited;
    auto loss = [&](const Eigen::VectorXd& theta) {
        visited.push_back(theta[0]);
        return (theta[0] - 4.0) * (theta[0] - 4.0) + 1.0;
    };
    gpr::bo::ParameterSearchConfig config;
    config.initial_evaluations = 3;
    config.acquisition_evaluations = 20;
    config.acquisition = gpr::bo::ParameterAcquisition::LowerConfidenceBound;
    const gpr::bo::ParameterSearchResult result =
        gpr::bo::minimize(loss, {axis}, config);
    EXPECT_EQ(visited.size(), 5U);
    EXPECT_EQ(result.evaluations, 5);
    EXPECT_DOUBLE_EQ(result.parameters[0], 4.0);
    EXPECT_DOUBLE_EQ(result.loss, 1.0);
    std::sort(visited.begin(), visited.end());
    for (int i = 0; i < 5; ++i) {
        EXPECT_DOUBLE_EQ(visited[static_cast<std::size_t>(i)], i + 1.0);
    }
}

TEST(ParameterSearch, FindsTheBestLabelOfACategoricalAxis)
{
    gpr::bo::ParameterBound label;
    label.allowed_values = {0.0, 1.0, 2.0, 3.0};
    label.categorical = true;
    const gpr::bo::ParameterBound mix{0.0, 1.0, false};
    const double offsets[] = {3.0, 0.5, 2.0, 1.0};
    auto loss = [&](const Eigen::VectorXd& theta) {
        const double dx = theta[1] - 0.3;
        return offsets[static_cast<int>(theta[0])] + dx * dx;
    };
    gpr::bo::ParameterSearchConfig config;
    config.initial_evaluations = 8;
    config.acquisition_evaluations = 30;
    config.candidate_count = 128;
    config.length_scale = 0.3;
    const gpr::bo::ParameterSearchResult result =
        gpr::bo::minimize(loss, {label, mix}, config);
    EXPECT_DOUBLE_EQ(result.parameters[0], 1.0);
    EXPECT_NEAR(result.parameters[1], 0.3, 0.05);
    EXPECT_LT(result.loss, 0.5 + 2.5e-3);
}

namespace {

std::vector<gpr::bo::ParameterBound> unitSquare()
{
    return {{0.0, 1.0, false}, {0.0, 1.0, false}};
}

}  // namespace

TEST(ParameterSearchBatch, StartsWithDistinctSpaceFillingPoints)
{
    gpr::bo::ParameterBound walkers{1.0, 4.0, false, true};
    gpr::bo::ParameterSearch search({walkers, {0.0, 1.0, false}});
    EXPECT_EQ(search.dimension(), 2);
    EXPECT_EQ(search.observationCount(), 0);
    EXPECT_EQ(search.bounds().size(), 2U);
    EXPECT_EQ(search.config().candidate_count, 256);
    const std::vector<Eigen::VectorXd> first = search.propose(6);
    ASSERT_EQ(first.size(), 6U);
    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_DOUBLE_EQ(first[i][0], std::round(first[i][0]));
        EXPECT_GE(first[i][1], 0.0);
        EXPECT_LE(first[i][1], 1.0);
        for (std::size_t j = 0; j < i; ++j) {
            EXPECT_GT((first[i] - first[j]).norm(), 1e-9);
        }
    }
    // The sequence continues: a second call does not repeat the first.
    const std::vector<Eigen::VectorXd> second = search.propose(2);
    ASSERT_EQ(second.size(), 2U);
    for (const Eigen::VectorXd& point: first) {
        EXPECT_GT((point - second[0]).norm(), 1e-9);
    }
    EXPECT_THROW((void)search.propose(0), std::invalid_argument);
    EXPECT_THROW((void)search.best(), std::logic_error);
    EXPECT_THROW((void)search.hyperparameters(), std::logic_error);
}

TEST(ParameterSearchBatch, ProposesDistinctUnevaluatedLatticePoints)
{
    gpr::bo::ParameterBound axis{1.0, 9.0, false, true};
    gpr::bo::ParameterSearch search({axis});
    auto loss = [](double value) { return (value - 6.0) * (value - 6.0); };
    for (double value: {1.0, 5.0, 9.0}) {
        search.observe(Eigen::VectorXd::Constant(1, value), loss(value));
    }
    EXPECT_EQ(search.observationCount(), 3);
    gpr::bo::ParameterSearch copy = search;
    const std::vector<Eigen::VectorXd> single = copy.propose(1);
    const std::vector<Eigen::VectorXd> batch = search.propose(3);
    ASSERT_EQ(single.size(), 1U);
    ASSERT_EQ(batch.size(), 3U);
    // The first point of a batch is the sequential choice.
    EXPECT_DOUBLE_EQ(batch[0][0], single[0][0]);
    std::vector<double> values;
    for (const Eigen::VectorXd& point: batch) {
        EXPECT_DOUBLE_EQ(point[0], std::round(point[0]));
        EXPECT_NE(point[0], 1.0);
        EXPECT_NE(point[0], 5.0);
        EXPECT_NE(point[0], 9.0);
        values.push_back(point[0]);
    }
    std::sort(values.begin(), values.end());
    EXPECT_TRUE(std::adjacent_find(values.begin(), values.end()) ==
                values.end());

    // Six lattice points are left, so a batch of ten holds six.
    const std::vector<Eigen::VectorXd> rest = search.propose(10);
    EXPECT_EQ(rest.size(), 6U);
    for (double value = 1.0; value <= 9.0; value += 1.0) {
        if (value != 1.0 && value != 5.0 && value != 9.0) {
            search.observe(Eigen::VectorXd::Constant(1, value), loss(value));
        }
    }
    EXPECT_TRUE(search.propose(4).empty());
    const gpr::bo::ParameterSearchResult best = search.best();
    EXPECT_DOUBLE_EQ(best.parameters[0], 6.0);
    EXPECT_DOUBLE_EQ(best.loss, 0.0);
    EXPECT_EQ(best.evaluations, 9);
}

TEST(ParameterSearchBatch, HoldsDistinctPointsOnAContinuousAxis)
{
    // One continuous axis with a single minimum between two observations.
    // The first pick lies in that gap. The constant liar then treats it
    // as observed at the incumbent value, so no later pick repeats it.
    gpr::bo::ParameterSearchConfig config;
    config.length_scale = 0.2;
    config.candidate_count = 64;
    gpr::bo::ParameterSearch search({{0.0, 1.0, false}}, config);
    for (double value: {0.0, 0.2, 0.4, 0.8, 1.0}) {
        search.observe(Eigen::VectorXd::Constant(1, value),
                       (value - 0.6) * (value - 0.6));
    }
    const std::vector<Eigen::VectorXd> batch = search.propose(4);
    ASSERT_EQ(batch.size(), 4U);
    EXPECT_GT(batch[0][0], 0.4);
    EXPECT_LT(batch[0][0], 0.8);
    for (std::size_t i = 0; i < batch.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            EXPECT_GT(std::abs(batch[i][0] - batch[j][0]), 1e-6);
        }
    }
}

TEST(ParameterSearchBatch, MinimizesAQuadraticInBatchesOfFour)
{
    for (bool fit: {false, true}) {
        gpr::bo::ParameterSearchConfig config;
        config.candidate_count = 128;
        config.length_scale = 0.25;
        config.fit_hyperparameters = fit;
        config.fit_starts = 2;
        gpr::bo::ParameterSearch search(unitSquare(), config);
        for (const Eigen::VectorXd& point: search.propose(8)) {
            search.observe(point, quadratic(point));
        }
        for (int round = 0; round < 6; ++round) {
            const std::vector<Eigen::VectorXd> batch = search.propose(4);
            ASSERT_EQ(batch.size(), 4U) << "round " << round;
            for (const Eigen::VectorXd& point: batch) {
                search.observe(point, quadratic(point));
            }
        }
        EXPECT_EQ(search.observationCount(), 32);
        const gpr::bo::ParameterSearchResult best = search.best();
        EXPECT_LT(best.loss, 1e-2) << "fit " << fit;
        EXPECT_NEAR(best.parameters[0], 0.3, 0.1) << "fit " << fit;
        EXPECT_NEAR(best.parameters[1], 0.7, 0.1) << "fit " << fit;
        EXPECT_EQ(best.evaluations, 32);

        // The surrogate reproduces a loss it was given, in loss units.
        Eigen::MatrixXd query(1, 2);
        query.row(0) = best.parameters.transpose();
        Eigen::VectorXd mean;
        Eigen::VectorXd deviation;
        search.predict(query, mean, deviation);
        EXPECT_NEAR(mean[0], best.loss, 1e-3) << "fit " << fit;
        EXPECT_LT(deviation[0], 1e-2) << "fit " << fit;
        const gpr::bo::ScalarHyperparameters& hyper = search.hyperparameters();
        ASSERT_EQ(hyper.length_scales.size(), 2);
        if (!fit) {
            EXPECT_DOUBLE_EQ(hyper.length_scales[0], 0.25);
            EXPECT_DOUBLE_EQ(hyper.signal_variance, 1.0);
        } else {
            EXPECT_GE(hyper.length_scales[0], 0.05 - 1e-12);
            EXPECT_LE(hyper.length_scales[0], 5.0 + 1e-12);
        }
        EXPECT_THROW(
            search.predict(Eigen::MatrixXd::Zero(1, 3), mean, deviation),
            std::invalid_argument);
    }
}

TEST(ParameterSearchBatch, TakesANoiseVarianceForEveryRowOrForNone)
{
    gpr::bo::ParameterSearch search(unitSquare());
    Eigen::VectorXd point(2);
    point << 0.2, 0.4;
    search.observe(point, 1.0, 0.01);
    point << 0.6, 0.1;
    EXPECT_THROW(search.observe(point, 2.0), std::invalid_argument);
    search.observe(point, 2.0, 0.04);
    point << 0.9, 0.9;
    search.observe(gpr::bo::ParameterObservation{point, 0.5, 0.02});
    EXPECT_EQ(search.observationCount(), 3);
    const std::vector<Eigen::VectorXd> batch = search.propose(3);
    EXPECT_EQ(batch.size(), 3U);

    EXPECT_THROW(search.observe(point, 1.0, -0.5), std::invalid_argument);
    EXPECT_THROW(search.observe(Eigen::VectorXd::Zero(3), 1.0, 0.1),
                 std::invalid_argument);
    EXPECT_THROW(
        search.observe(point, std::numeric_limits<double>::quiet_NaN(), 0.1),
        std::invalid_argument);
    EXPECT_THROW(search.observe(gpr::bo::ParameterObservation{
                     point, 1.0, std::numeric_limits<double>::infinity()}),
                 std::invalid_argument);
    EXPECT_THROW(search.observe(gpr::bo::ParameterObservation{
                     point, 1.0, std::numeric_limits<double>::quiet_NaN()}),
                 std::invalid_argument);

    gpr::bo::ParameterSearch shared(unitSquare());
    point << 0.2, 0.4;
    shared.observe(point, 1.0);
    EXPECT_THROW(shared.observe(point, 1.0, 0.1), std::invalid_argument);

    // Equal losses keep the unit scale and still give a proposal.
    point << 0.7, 0.3;
    shared.observe(point, 1.0);
    EXPECT_EQ(shared.propose(2).size(), 2U);

    EXPECT_THROW(gpr::bo::ParameterSearch({}), std::invalid_argument);
    gpr::bo::ParameterSearchConfig invalid;
    invalid.candidate_count = 0;
    EXPECT_THROW(gpr::bo::ParameterSearch(unitSquare(), invalid),
                 std::invalid_argument);
    gpr::bo::ParameterBound empty{1.0, 1.0, false};
    EXPECT_THROW(gpr::bo::ParameterSearch({empty}), std::invalid_argument);
}

TEST(ParameterSearchBatch, FillsABatchWithTheLowerConfidenceBound)
{
    gpr::bo::ParameterSearchConfig config;
    config.acquisition = gpr::bo::ParameterAcquisition::LowerConfidenceBound;
    config.candidate_count = 64;
    gpr::bo::ParameterSearch search(unitSquare(), config);
    for (const Eigen::VectorXd& point: search.propose(6)) {
        search.observe(point, quadratic(point));
    }
    const std::vector<Eigen::VectorXd> batch = search.propose(3);
    ASSERT_EQ(batch.size(), 3U);
    EXPECT_GT((batch[0] - batch[1]).norm(), 1e-6);
    EXPECT_GT((batch[1] - batch[2]).norm(), 1e-6);
}

TEST(ExpectedImprovement, MultipliesByTheProbabilityOfFeasibility)
{
    EXPECT_NEAR(gpr::bo::probabilityOfFeasibility(0.0, 1.0), 0.5, 1e-15);
    EXPECT_NEAR(gpr::bo::probabilityOfFeasibility(-1.0, 1.0),
                0.8413447460685429, 1e-12);
    EXPECT_NEAR(gpr::bo::probabilityOfFeasibility(1.0, 2.0, 3.0),
                0.8413447460685429, 1e-12);
    EXPECT_DOUBLE_EQ(gpr::bo::probabilityOfFeasibility(-0.1, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(gpr::bo::probabilityOfFeasibility(0.0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(gpr::bo::probabilityOfFeasibility(0.1, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(gpr::bo::probabilityOfFeasibility(0.0, -1.0), 0.0);
    EXPECT_DOUBLE_EQ(gpr::bo::probabilityOfFeasibility(
                         std::numeric_limits<double>::quiet_NaN(), 1.0),
                     0.0);
    EXPECT_DOUBLE_EQ(gpr::bo::constrainedExpectedImprovementForMinimum(
                         0.2, 0.5, 0.3, -1.0, 1.0),
                     gpr::bo::expectedImprovementForMinimum(0.2, 0.5, 0.3) *
                         gpr::bo::probabilityOfFeasibility(-1.0, 1.0));
}

TEST(ParameterSearchConstraint, StaysOnTheFeasibleSideOfAMargin)
{
    // The loss falls towards x = 0, and x is feasible from 0.43 upwards.
    gpr::bo::ParameterSearchConfig config;
    config.candidate_count = 128;
    gpr::bo::ParameterSearch search({{0.0, 1.0, false}}, config);
    Eigen::VectorXd ones;
    Eigen::MatrixXd probe(2, 1);
    probe << 0.1, 0.9;
    auto record = [&](const Eigen::VectorXd& point) {
        gpr::bo::ParameterObservation observation;
        observation.parameters = point;
        observation.loss = point[0];
        observation.constraint = 0.43 - point[0];
        search.observe(observation);
    };
    for (const Eigen::VectorXd& point: search.propose(6))
        record(point);
    for (int round = 0; round < 6; ++round) {
        const std::vector<Eigen::VectorXd> batch = search.propose(3);
        ASSERT_EQ(batch.size(), 3U);
        for (const Eigen::VectorXd& point: batch)
            record(point);
    }
    const gpr::bo::ParameterSearchResult best = search.best();
    EXPECT_GE(best.parameters[0], 0.43);
    EXPECT_LT(best.parameters[0], 0.47);
    EXPECT_DOUBLE_EQ(best.loss, best.parameters[0]);
    Eigen::VectorXd probability;
    search.predictFeasibility(probe, probability);
    EXPECT_LT(probability[0], 0.05);
    EXPECT_GT(probability[1], 0.95);
}

TEST(ParameterSearchConstraint, LearnsFromLabelsAndFailedRuns)
{
    gpr::bo::ParameterSearch search(unitSquare());
    const double missing = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd point(2);
    gpr::bo::ParameterObservation failed;
    point << 0.1, 0.1;
    failed.parameters = point;
    failed.loss = missing;
    EXPECT_THROW(search.observe(failed), std::invalid_argument);
    failed.constraint = -1.0;
    EXPECT_THROW(search.observe(failed), std::invalid_argument);
    failed.constraint = std::numeric_limits<double>::infinity();
    EXPECT_THROW(search.observe(failed), std::invalid_argument);
    failed.constraint = 1.0;
    search.observe(failed);
    point << 0.2, 0.15;
    failed.parameters = point;
    search.observe(failed);
    EXPECT_EQ(search.observationCount(), 2);

    // Only failed runs: no incumbent and no loss model, and the proposal
    // follows the probability of feasibility.
    EXPECT_THROW((void)search.best(), std::logic_error);
    Eigen::VectorXd mean;
    Eigen::VectorXd deviation;
    Eigen::MatrixXd probe(2, 2);
    probe << 0.12, 0.1, 0.9, 0.9;
    EXPECT_THROW(search.predict(probe, mean, deviation), std::logic_error);
    EXPECT_THROW((void)search.hyperparameters(), std::logic_error);
    Eigen::VectorXd probability;
    search.predictFeasibility(probe, probability);
    EXPECT_LT(probability[0], 0.2);
    EXPECT_NEAR(probability[1], 0.5, 0.05);
    const std::vector<Eigen::VectorXd> batch = search.propose(2);
    ASSERT_EQ(batch.size(), 2U);
    EXPECT_GT((batch[0] - point).norm(), 0.2);

    gpr::bo::ParameterObservation good;
    point << 0.8, 0.7;
    good.parameters = point;
    good.loss = 2.0;
    good.constraint = -1.0;
    search.observe(good);
    point << 0.6, 0.9;
    good.parameters = point;
    good.loss = 1.5;
    search.observe(good);
    const gpr::bo::ParameterSearchResult best = search.best();
    EXPECT_DOUBLE_EQ(best.loss, 1.5);
    EXPECT_DOUBLE_EQ(best.parameters[0], 0.6);
    EXPECT_EQ(best.evaluations, 4);
    search.predict(probe, mean, deviation);
    EXPECT_EQ(mean.size(), 2);
    EXPECT_EQ(search.propose(3).size(), 3U);

    // An infeasible row with a smaller loss is not the incumbent.
    gpr::bo::ParameterObservation infeasible;
    point << 0.3, 0.3;
    infeasible.parameters = point;
    infeasible.loss = 0.1;
    infeasible.constraint = 1.0;
    search.observe(infeasible);
    EXPECT_DOUBLE_EQ(search.best().loss, 1.5);

    gpr::bo::ParameterSearch unconstrained(unitSquare());
    unconstrained.observe(point, 1.0);
    unconstrained.predictFeasibility(probe, probability);
    EXPECT_DOUBLE_EQ(probability[0], 1.0);
    EXPECT_DOUBLE_EQ(probability[1], 1.0);

    gpr::bo::ParameterSearchConfig bound;
    bound.acquisition = gpr::bo::ParameterAcquisition::LowerConfidenceBound;
    gpr::bo::ParameterSearch confidence(unitSquare(), bound);
    EXPECT_THROW(confidence.observe(good), std::invalid_argument);
    gpr::bo::ParameterSearchConfig invalid;
    invalid.constraint_noise_variance = -1.0;
    EXPECT_THROW(gpr::bo::ParameterSearch(unitSquare(), invalid),
                 std::invalid_argument);
}

namespace {

/// Eleven grid points with five replicates each, whose residuals average
/// to zero, and one run at 0.2 that came out 0.4 below the truth: four
/// standard deviations of its noise.
void observeNoisyParabola(gpr::bo::ParameterSearch& search)
{
    const double residuals[] = {-0.1, -0.05, 0.0, 0.05, 0.1};
    for (int cell = 0; cell <= 10; ++cell) {
        const double x = 0.1 * cell;
        for (double residual: residuals) {
            search.observe(Eigen::VectorXd::Constant(1, x),
                           (x - 0.7) * (x - 0.7) + residual, 0.01);
        }
    }
    search.observe(Eigen::VectorXd::Constant(1, 0.2), 0.25 - 0.4, 0.01);
}

}  // namespace

TEST(ParameterSearchNoise, ALuckyRunDoesNotCaptureTheSearch)
{
    gpr::bo::ParameterSearchConfig config;
    config.length_scale = 0.3;
    config.candidate_count = 128;
    gpr::bo::ParameterSearch naive({{0.0, 1.0, false}}, config);
    observeNoisyParabola(naive);
    // The smallest observed loss is the lucky run.
    const gpr::bo::ParameterSearchResult captured = naive.best();
    EXPECT_NEAR(captured.parameters[0], 0.2, 1e-12);
    EXPECT_DOUBLE_EQ(captured.loss, 0.25 - 0.4);

    config.noisy_objective = true;
    gpr::bo::ParameterSearch search({{0.0, 1.0, false}}, config);
    observeNoisyParabola(search);
    const gpr::bo::ParameterSearchResult best = search.best();
    EXPECT_NEAR(best.parameters[0], 0.7, 0.1 + 1e-9);
    EXPECT_GT(best.loss, -0.05);
    EXPECT_LT(best.loss, 0.05);
    EXPECT_EQ(best.evaluations, 56);

    // Five honest replicates outweigh the lucky one in the posterior mean.
    Eigen::MatrixXd probe(1, 1);
    probe << 0.2;
    Eigen::VectorXd mean;
    Eigen::VectorXd deviation;
    search.predict(probe, mean, deviation);
    EXPECT_GT(mean[0], 0.1);

    // The next runs go to the neighbourhood of the true minimum.
    const std::vector<Eigen::VectorXd> batch = search.propose(3);
    ASSERT_EQ(batch.size(), 3U);
    EXPECT_GT(batch[0][0], 0.5);
    EXPECT_LT(batch[0][0], 0.9);
    for (const Eigen::VectorXd& point: batch) {
        EXPECT_GT(std::abs(point[0] - 0.2), 0.1);
    }
}

TEST(ParameterSearchNoise, MayProposeAReplicateOfAnEvaluatedLatticePoint)
{
    gpr::bo::ParameterBound axis{1.0, 3.0, false, true};
    gpr::bo::ParameterSearchConfig config;
    config.noisy_objective = true;
    gpr::bo::ParameterSearch search({axis}, config);
    for (double value: {1.0, 2.0, 3.0}) {
        search.observe(Eigen::VectorXd::Constant(1, value),
                       (value - 2.0) * (value - 2.0), 0.25);
    }
    // Every lattice point is evaluated; a noisy search still proposes.
    const std::vector<Eigen::VectorXd> batch = search.propose(2);
    ASSERT_EQ(batch.size(), 2U);
    EXPECT_NE(batch[0][0], batch[1][0]);
    config.noisy_objective = false;
    gpr::bo::ParameterSearch exact({axis}, config);
    for (double value: {1.0, 2.0, 3.0}) {
        exact.observe(Eigen::VectorXd::Constant(1, value),
                      (value - 2.0) * (value - 2.0), 0.25);
    }
    EXPECT_TRUE(exact.propose(2).empty());
}
