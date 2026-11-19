// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

#include "gpr/bo/BayesianQuadrature.h"
#include "gpr/bo/StationaryKernel.h"
#include "gpr/linalg/Backend.h"

namespace {

enum class PafiFamily { AnharmonicWidening, CoupledQuadratic };

double pafiForce(PafiFamily family, double x, double temperature)
{
    if (family == PafiFamily::AnharmonicWidening) {
        const double potential =
            6.0 * x * (1.0 - x) * (0.5 - x) + 1.5 * x * (1.0 - x);
        return potential + temperature / (1.0 + 2.0 * x);
    }
    return 0.4 + 0.8 * x - 0.5 * x * x + temperature * (x - 0.5);
}

double pafiIntegral(PafiFamily family, double temperature)
{
    if (family == PafiFamily::AnharmonicWidening) {
        return 0.25 + 0.5 * temperature * std::log(3.0);
    }
    return 0.4 + 0.4 - 1.0 / 6.0;
}

}  // namespace

TEST(BayesianQuadratureCalibration,
     ExactCloseEndpointsRemainConditionedBesideNoisyPlanes)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.35;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(6, 1);
    points << 0.0, 1e-8, 0.25, 0.5, 0.75, 1.0;
    Eigen::VectorXd values(6);
    for (Eigen::Index i = 0; i < points.rows(); ++i) {
        values[i] = std::sin(points(i, 0));
    }
    Eigen::VectorXd noise(6);
    noise << 0.0, 0.0, 2e-4, 5e-4, 3e-4, 0.0;
    model.train(points, values, noise);

    const auto report = model.integrateReport(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_TRUE(std::isfinite(report.condition_number));
    EXPECT_GE(report.effective_nugget, 0.0);
    const auto calibration = model.calibrateLoo(0.9);
    ASSERT_EQ(calibration.z_scores.size(), points.rows());
    for (const double score: calibration.z_scores) {
        EXPECT_TRUE(std::isfinite(score));
    }
}

TEST(BayesianQuadratureCalibration,
     MarginalizedModeProfilesAmplitudeFromTheUnitCovariance)
{
    constexpr double lengthscale = 0.4;
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.lengthscale = lengthscale;
    config.quad_nodes = 1;
    config.jitter_sigma2 = 0.0;
    config.tp_hyperprior_a = 2.0;
    config.tp_hyperprior_b = 0.05;

    Eigen::MatrixXd points(4, 1);
    points << 0.0, 0.2, 0.65, 1.0;
    Eigen::VectorXd values(4);
    values << 0.3, 1.1, -0.2, 0.7;
    const Eigen::VectorXd noise = Eigen::VectorXd::Zero(4);

    Eigen::MatrixXd unit(points.rows(), points.rows());
    const gpr::bo::SquaredExponential radial;
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        for (Eigen::Index column = 0; column < points.rows(); ++column) {
            const double scaled =
                (points(row, 0) - points(column, 0)) / lengthscale;
            unit(row, column) = radial(scaled * scaled);
        }
    }
    Eigen::MatrixXd factor;
    ASSERT_TRUE(gpr::linalg::cholesky(unit, factor));
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(points.rows());
    const Eigen::VectorXd precision_ones = gpr::linalg::back_solve(
        factor, gpr::linalg::forward_solve(factor, ones));
    const Eigen::VectorXd precision_values = gpr::linalg::back_solve(
        factor, gpr::linalg::forward_solve(factor, values));
    const double mean = ones.dot(precision_values) / ones.dot(precision_ones);
    const Eigen::VectorXd residual = values.array() - mean;
    const Eigen::VectorXd precision_residual = gpr::linalg::back_solve(
        factor, gpr::linalg::forward_solve(factor, residual));
    const double unit_quadratic = residual.dot(precision_residual);
    const double expected =
        (2.0 * config.tp_hyperprior_b + unit_quadratic) /
        (2.0 * config.tp_hyperprior_a + points.rows() - 1.0);

    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    EXPECT_NEAR(model.signalVariance(), expected,
                64.0 * std::numeric_limits<double>::epsilon() *
                    std::max(1.0, expected));
}

TEST(BayesianQuadratureCalibration,
     PafiFamiliesAreCalibratedAtFiveNineAndSeventeenPlanes)
{
    constexpr int replicates = 8;
    for (const PafiFamily family:
         {PafiFamily::AnharmonicWidening, PafiFamily::CoupledQuadratic}) {
        for (const double temperature: {0.010, 0.005}) {
            for (const int observations: {5, 9, 17}) {
                int covered = 0;
                double loo_covered = 0.0;
                double sum_z = 0.0;
                for (int replicate = 0; replicate < replicates; ++replicate) {
                    std::mt19937_64 generator(static_cast<std::uint64_t>(
                        0x5d713ULL + 101 * replicate + 17 * observations +
                        (family == PafiFamily::CoupledQuadratic ? 1009 : 0) +
                        (temperature < 0.007 ? 2003 : 0)));
                    std::normal_distribution<double> normal;
                    Eigen::MatrixXd points(observations, 1);
                    Eigen::VectorXd values(observations);
                    Eigen::VectorXd noise(observations);
                    for (int i = 0; i < observations; ++i) {
                        const double x =
                            static_cast<double>(i) / (observations - 1);
                        points(i, 0) = x;
                        noise[i] =
                            (i == 0 || i == observations - 1)
                                ? 0.0
                                : temperature *
                                      (family == PafiFamily::CoupledQuadratic
                                           ? 1e-3
                                           : 1e-6) *
                                      (1.0 + x);
                        values[i] = pafiForce(family, x, temperature) +
                                    std::sqrt(noise[i]) * normal(generator);
                    }
                    gpr::bo::BayesianQuadratureConfig config;
                    config.dimension = 1;
                    gpr::bo::BayesianQuadratureModel model(config);
                    model.train(points, values, noise);
                    const auto integral =
                        model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                        Eigen::VectorXd::Constant(1, 1.0));
                    const double error =
                        integral.mean - pafiIntegral(family, temperature);
                    const double z = error / std::sqrt(integral.variance);
                    sum_z += z;
                    if (std::abs(z) <= 2.5) {
                        ++covered;
                    }
                    if (family == PafiFamily::CoupledQuadratic) {
                        loo_covered +=
                            model.calibrateLoo(0.9).empirical_coverage *
                            observations;
                    }
                }
                EXPECT_GE(covered, replicates - 1)
                    << "family " << static_cast<int>(family) << ", kT "
                    << temperature << ", planes " << observations;
                EXPECT_LE(std::abs(sum_z / replicates), 2.0)
                    << "family " << static_cast<int>(family) << ", kT "
                    << temperature << ", planes " << observations;
                if (family == PafiFamily::CoupledQuadratic) {
                    EXPECT_GE(loo_covered / (replicates * observations), 0.8)
                        << "kT " << temperature << ", planes " << observations;
                }
            }
        }
    }
}

TEST(BayesianQuadratureCalibration,
     ZeroMeanPlugInMlReproducesSparsePlaneOverconfidence)
{
    double maximum_z = 0.0;
    for (const int observations: {5, 9}) {
        Eigen::MatrixXd points(observations, 1);
        Eigen::VectorXd values(observations);
        Eigen::VectorXd noise = Eigen::VectorXd::Zero(observations);
        for (int i = 0; i < observations; ++i) {
            const double x = static_cast<double>(i) / (observations - 1);
            points(i, 0) = x;
            constexpr double center = 0.125;
            constexpr double width = 0.02;
            const double scaled = (x - center) / width;
            values[i] = std::exp(-scaled * scaled);
        }
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 1;
        config.use_prior_mean = false;
        config.hyper_mode =
            gpr::bo::BayesianQuadratureHyperMode::MarginalLikelihood;
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(points, values, noise);
        const auto integral =
            model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                            Eigen::VectorXd::Constant(1, 1.0));
        constexpr double center = 0.125;
        constexpr double width = 0.02;
        const double exact =
            0.5 * std::sqrt(std::acos(-1.0)) * width *
            (std::erf((1.0 - center) / width) + std::erf(center / width));
        maximum_z = std::max(maximum_z, std::abs(integral.mean - exact) /
                                            std::sqrt(integral.variance));
    }
    EXPECT_GT(maximum_z, 5.0);
}

TEST(BayesianQuadratureCalibration,
     HeldOutHarmonicLimitHasMeasuredCredibleIntervalCoverage)
{
    constexpr int observations = 9;
    constexpr int replicates = 64;
    constexpr double exact_integral = 0.4;
    int covered = 0;
    double squared_error = 0.0;
    double reported_variance = 0.0;
    for (int replicate = 0; replicate < replicates; ++replicate) {
        std::mt19937_64 generator(
            static_cast<std::uint64_t>(0x91d4a7ULL + replicate));
        std::normal_distribution<double> normal;
        Eigen::MatrixXd points(observations, 1);
        Eigen::VectorXd values(observations);
        Eigen::VectorXd noise(observations);
        for (int i = 0; i < observations; ++i) {
            const double x = static_cast<double>(i) / (observations - 1);
            points(i, 0) = x;
            noise[i] =
                (i == 0 || i == observations - 1) ? 0.0 : 2e-4 * (1.0 + x);
            values[i] =
                2.0 * (x - 0.3) + std::sqrt(noise[i]) * normal(generator);
        }

        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 1;
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(points, values, noise);
        const auto result = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                            Eigen::VectorXd::Constant(1, 1.0));
        const double error = result.mean - exact_integral;
        squared_error += error * error;
        reported_variance += result.variance;
        if (std::abs(error) <= 1.96 * std::sqrt(result.variance)) {
            ++covered;
        }
    }

    const double empirical_coverage = static_cast<double>(covered) / replicates;
    const double rms_error = std::sqrt(squared_error / replicates);
    const double rms_reported = std::sqrt(reported_variance / replicates);
    EXPECT_GE(empirical_coverage, 0.88);
    EXPECT_LE(empirical_coverage, 1.0);
    EXPECT_LE(rms_error, 1.5 * rms_reported);
}

TEST(BayesianQuadratureCalibration,
     StudentTLeaveOneOutInflatesOnlyLatentUncertainty)
{
    Eigen::MatrixXd points(2, 1);
    points << 0.0, 1.0;
    Eigen::VectorXd values(2);
    values << 1.0, -0.25;
    Eigen::VectorXd noise(2);
    noise << 0.2, 0.05;

    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::TpMarginal;
    config.lengthscale = 0.4;
    config.use_prior_mean = false;
    config.jitter_sigma2 = 0.0;

    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);

    const double signal = model.signalVariance();
    const double lengthscale = model.lengthscales()[0];
    const double correlation = std::exp(-0.5 / (lengthscale * lengthscale));
    Eigen::Matrix2d covariance;
    covariance << signal + noise[0], signal * correlation, signal * correlation,
        signal + noise[1];
    const Eigen::Matrix2d precision = covariance.inverse();
    const Eigen::Vector2d alpha = precision * values;
    constexpr double tp_scale = 1.5;

    const auto report = model.calibrateLoo(0.9);
    ASSERT_EQ(report.z_scores.size(), 2U);
    for (int observation = 0; observation < 2; ++observation) {
        const double loo_mean =
            values[observation] -
            alpha[observation] / precision(observation, observation);
        const double observed_variance =
            1.0 / precision(observation, observation);
        const double predictive_variance =
            noise[observation] +
            tp_scale * std::max(0.0, observed_variance - noise[observation]);
        const double expected =
            (values[observation] - loo_mean) / std::sqrt(predictive_variance);
        EXPECT_NEAR(report.z_scores[static_cast<std::size_t>(observation)],
                    expected,
                    64.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(expected)));
    }
}
