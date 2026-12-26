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

TEST(BayesianQuadratureCalibration, IndependentTailsRetainTheirLogDensity)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.use_prior_mean = false;
    config.magn_sigma2 = 1.0;
    config.jitter_sigma2 = 0.0;
    config.lengthscale = 0.01;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(4, 1);
    points << 0.0, 1.0, 2.0, 3.0;
    Eigen::VectorXd values(4);
    values << 100.0, 8.19, 1e-18, 0.0;
    model.train(points, values, Eigen::VectorXd::Zero(4));

    // The sites are 100 length scales apart. Each held-out prediction
    // is a unit normal, including the one a hundred sigmas away.
    const double mass = 1.0 - std::numeric_limits<double>::epsilon();
    const auto report = model.calibrateLoo(mass);
    EXPECT_NEAR(report.mean_log_predictive_density,
                -0.5 * (std::log(2.0 * std::acos(-1.0)) +
                        values.squaredNorm() / values.size()), 1e-11);
    ASSERT_GT(std::erfc(8.19 / std::sqrt(2.0)), 1.0 - mass);
    EXPECT_EQ(report.empirical_coverage, 0.75);
    EXPECT_EQ(model.calibrateLoo(1e-20).empirical_coverage, 0.25);
}

TEST(BayesianQuadratureCalibration, AverageOfExtremeLogDensitiesStillFits)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.use_prior_mean = false;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.01;
    config.jitter_sigma2 = 0.0;
    Eigen::MatrixXd points(4, 1);
    points << 0.0, 0.0, 1.0, 2.0;
    Eigen::VectorXd values(4);
    values << 0.0, 3e149, 0.0, 0.0;
    Eigen::VectorXd noise(4);
    noise << 1e-10, 1e-10, 1.0, 1.0;
    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    const auto report = model.calibrateLoo(0.95);
    ASSERT_EQ(report.z_scores.size(), 4U);
    // The two coincident residuals dominate. Each squared residual over
    // two exceeds the double range, but the mean over all four fits.
    const double rms = 0.5 * std::hypot(report.z_scores[0], report.z_scores[1]);
    ASSERT_GT(rms, std::sqrt(std::numeric_limits<double>::max()));
    ASSERT_TRUE(std::isfinite(0.5 * rms * rms));
    EXPECT_NEAR(report.rms_standardized_residual / rms, 1.0, 1e-14);
    EXPECT_NEAR(report.mean_log_predictive_density / rms / rms, -0.5, 1e-14);
}

TEST(BayesianQuadratureCalibration, CoincidentTailsRetainTheirLogDensity)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.use_prior_mean = false;
    config.magn_sigma2 = 1.0;
    config.jitter_sigma2 = 0.0;
    config.lengthscale = 0.01;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(4, 1);
    points << 0.0, 0.0, 1.0, 2.0;
    Eigen::VectorXd values(4);
    values << 100.0, 0.0, 0.0, 0.0;
    model.train(points, values, Eigen::VectorXd::Ones(4));

    // Conditioning on the other reading at zero halves the latent
    // variance and gives half its value as the mean.
    const double pi = std::acos(-1.0);
    const double paired = -std::log(3.0 * pi) -
                          (100.0 * 100.0 + 50.0 * 50.0) / 3.0;
    const double isolated = -std::log(4.0 * pi);
    EXPECT_NEAR(model.calibrateLoo(0.95).mean_log_predictive_density,
                (paired + isolated) / 4.0, 1e-11);
}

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
     StudentTIntegralMatchesTheConjugateClosedForm)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::TpMarginal;
    config.lengthscale = 0.37;
    config.use_prior_mean = false;
    config.jitter_sigma2 = 0.0;
    config.tp_hyperprior_a = 2.5;
    config.tp_hyperprior_b = 0.07;

    Eigen::MatrixXd points(4, 1);
    points << 0.0, 0.23, 0.68, 1.0;
    Eigen::VectorXd values(4);
    values << 0.4, 1.2, -0.3, 0.8;
    Eigen::VectorXd noise(4);
    noise << 0.01, 0.03, 0.02, 0.04;
    const double average = values.mean();
    const double sample_variance =
        (values.array() - average).square().sum() / (values.size() - 1.0);

    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    const double lengthscale = model.lengthscales()[0];
    Eigen::MatrixXd unit(points.rows(), points.rows());
    const gpr::bo::SquaredExponential radial;
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        for (Eigen::Index column = 0; column < points.rows(); ++column) {
            const double scaled =
                (points(row, 0) - points(column, 0)) / lengthscale;
            unit(row, column) = radial(scaled * scaled);
        }
        unit(row, row) += noise[row] / sample_variance;
    }
    const Eigen::LDLT<Eigen::MatrixXd> solve(unit);
    ASSERT_EQ(solve.info(), Eigen::Success);
    const Eigen::VectorXd alpha = solve.solve(values);
    const double quadratic = values.dot(alpha);
    const double posterior_alpha = config.tp_hyperprior_a + 0.5 * points.rows();
    const double posterior_beta = config.tp_hyperprior_b + 0.5 * quadratic;
    Eigen::VectorXd kernel_mean(points.rows());
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        kernel_mean[row] = gpr::bo::kernelMean1D(radial, points(row, 0), 0.0,
                                                 1.0, lengthscale);
    }
    const double prior =
        gpr::bo::kernelDoubleIntegral1D(radial, 0.0, 1.0, lengthscale);
    const double expected_mean = kernel_mean.dot(alpha);
    const double expected_variance =
        posterior_beta / (posterior_alpha - 1.0) *
        (prior - kernel_mean.dot(solve.solve(kernel_mean)));

    const auto actual = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                        Eigen::VectorXd::Constant(1, 1.0));
    const double tolerance = 256.0 * std::numeric_limits<double>::epsilon();
    EXPECT_NEAR(actual.mean, expected_mean,
                tolerance * std::max(1.0, std::abs(expected_mean)));
    EXPECT_NEAR(actual.variance, expected_variance,
                tolerance * std::max(1.0, std::abs(expected_variance)));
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
     StudentTLeaveOneOutUsesTheConjugatePredictiveVariance)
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
    config.tp_hyperprior_b = 0.05;

    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);

    const double lengthscale = model.lengthscales()[0];
    const double correlation = std::exp(-0.5 / (lengthscale * lengthscale));
    const double average = values.mean();
    const double sample_variance = (values.array() - average).square().sum();
    Eigen::Matrix2d unit_covariance;
    unit_covariance << 1.0 + noise[0] / sample_variance, correlation,
        correlation, 1.0 + noise[1] / sample_variance;
    const Eigen::Matrix2d precision = unit_covariance.inverse();
    const Eigen::Vector2d alpha = precision * values;
    const double quadratic = values.dot(alpha);
    const double degrees = 2.0 * config.tp_hyperprior_a + values.size() - 1.0;

    const auto report = model.calibrateLoo(0.9);
    ASSERT_EQ(report.z_scores.size(), 2U);
    for (int observation = 0; observation < 2; ++observation) {
        const double loo_mean =
            values[observation] -
            alpha[observation] / precision(observation, observation);
        const double predictive_variance =
            (2.0 * config.tp_hyperprior_b + quadratic -
             alpha[observation] * alpha[observation] /
                 precision(observation, observation)) /
            ((degrees - 2.0) * precision(observation, observation));
        const double expected =
            (values[observation] - loo_mean) / std::sqrt(predictive_variance);
        EXPECT_NEAR(report.z_scores[static_cast<std::size_t>(observation)],
                    expected,
                    64.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(expected)));
    }
}

TEST(BayesianQuadratureCalibration,
     ProfiledMeanLeaveOneOutMatchesBruteForceRefits)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.3;
    config.lengthscale = 0.32;
    config.extra_sigma2 = 0.015;
    config.jitter_sigma2 = 0.0;
    config.use_prior_mean = true;
    Eigen::MatrixXd points(5, 1);
    points << 0.0, 0.17, 0.46, 0.79, 1.0;
    Eigen::VectorXd values(5);
    values << 0.2, 1.1, -0.4, 0.8, 0.35;
    Eigen::VectorXd noise(5);
    noise << 0.01, 0.03, 0.02, 0.04, 0.015;

    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    const auto report = model.calibrateLoo(0.9);
    ASSERT_EQ(report.z_scores.size(), 5U);
    for (Eigen::Index held_out = 0; held_out < points.rows(); ++held_out) {
        Eigen::MatrixXd training_points(points.rows() - 1, 1);
        Eigen::VectorXd training_values(values.size() - 1);
        Eigen::VectorXd training_noise(noise.size() - 1);
        Eigen::Index target = 0;
        for (Eigen::Index row = 0; row < points.rows(); ++row) {
            if (row == held_out) continue;
            training_points.row(target) = points.row(row);
            training_values[target] = values[row];
            training_noise[target] = noise[row];
            ++target;
        }
        gpr::bo::BayesianQuadratureModel refit(config);
        refit.train(training_points, training_values, training_noise);
        Eigen::MatrixXd query(1, 1);
        query.row(0) = points.row(held_out);
        Eigen::VectorXd mean;
        Eigen::VectorXd latent_variance;
        refit.predict(query, mean, &latent_variance);
        const double predictive_variance =
            latent_variance[0] + noise[held_out] + config.extra_sigma2;
        const double expected =
            (values[held_out] - mean[0]) / std::sqrt(predictive_variance);
        EXPECT_NEAR(report.z_scores[static_cast<std::size_t>(held_out)],
                    expected,
                    256.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(expected)));
    }
}

void expectCoincidentScoresMatchRefit(
    const gpr::bo::BayesianQuadratureConfig& config, bool separated_match)
{
    Eigen::MatrixXd points(4, 1);
    points << 0.2, 0.2, 0.55, 0.8;
    Eigen::VectorXd values(4);
    values << 1.0, 3.0, -0.4, 0.5;
    Eigen::VectorXd noise(4);
    noise << 0.04, 0.01, 0.02, 0.03;
    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    const auto report = model.calibrateLoo(0.9);
    ASSERT_EQ(report.z_scores.size(), 4U);
    for (Eigen::Index held_out = 0; held_out < points.rows(); ++held_out) {
        Eigen::MatrixXd training_points(points.rows() - 1, 1);
        Eigen::VectorXd training_values(values.size() - 1);
        Eigen::VectorXd training_noise(noise.size() - 1);
        Eigen::Index target = 0;
        for (Eigen::Index row = 0; row < points.rows(); ++row) {
            if (row == held_out) continue;
            training_points.row(target) = points.row(row);
            training_values[target] = values[row];
            training_noise[target] = noise[row];
            ++target;
        }
        gpr::bo::BayesianQuadratureModel refit(config);
        refit.train(training_points, training_values, training_noise);
        Eigen::MatrixXd query(1, 1);
        query.row(0) = points.row(held_out);
        Eigen::VectorXd mean;
        Eigen::VectorXd latent_variance;
        refit.predict(query, mean, &latent_variance);
        const double predictive_variance =
            latent_variance[0] + noise[held_out] + config.extra_sigma2;
        const double expected =
            (values[held_out] - mean[0]) / std::sqrt(predictive_variance);
        const bool coincident = held_out < 2;
        if (!coincident && !separated_match) continue;
        EXPECT_NEAR(report.z_scores[static_cast<std::size_t>(held_out)],
                    expected,
                    256.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(expected)))
            << "held " << held_out << " score "
            << report.z_scores[static_cast<std::size_t>(held_out)] << " refit "
            << expected;
    }
}

TEST(BayesianQuadratureCalibration,
     CoincidentLeaveOneOutMatchesBruteForceRefits)
{
    const double extras[] = {0.0, 1e-4, 0.015};
    const double jitters[] = {0.0, 1e-4};
    const gpr::bo::BayesianQuadratureBasis bases[] = {
        gpr::bo::BayesianQuadratureBasis::None,
        gpr::bo::BayesianQuadratureBasis::Constant,
        gpr::bo::BayesianQuadratureBasis::Affine};
    for (const double extra: extras) {
        for (const double jitter: jitters) {
            for (const gpr::bo::BayesianQuadratureBasis basis: bases) {
                gpr::bo::BayesianQuadratureConfig config;
                config.dimension = 1;
                config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
                config.magn_sigma2 = 1.0;
                config.lengthscale = 0.5;
                config.extra_sigma2 = extra;
                config.jitter_sigma2 = jitter;
                config.basis = basis;
                config.use_prior_mean = false;
                expectCoincidentScoresMatchRefit(config, jitter == 0.0);
            }
        }
    }
}

TEST(BayesianQuadratureCalibration,
     CoincidentStudentTLeaveOneOutMatchesBruteForceRefits)
{
    const double extras[] = {0.0, 0.015};
    const double jitters[] = {0.0, 1e-4};
    const gpr::bo::BayesianQuadratureHyperMode modes[] = {
        gpr::bo::BayesianQuadratureHyperMode::TpMarginal,
        gpr::bo::BayesianQuadratureHyperMode::Marginalized};
    for (const gpr::bo::BayesianQuadratureHyperMode mode: modes) {
        for (const double extra: extras) {
            for (const double jitter: jitters) {
                gpr::bo::BayesianQuadratureConfig config;
                config.dimension = 1;
                config.hyper_mode = mode;
                config.extra_sigma2 = extra;
                config.jitter_sigma2 = jitter;
                config.basis = gpr::bo::BayesianQuadratureBasis::None;
                config.use_prior_mean = false;
                config.tp_hyperprior_b = 0.05;
                if (mode == gpr::bo::BayesianQuadratureHyperMode::TpMarginal) {
                    config.lengthscale = 0.5;
                    config.magn_sigma2 = 1.0;
                }
                expectCoincidentScoresMatchRefit(config, false);
            }
        }
    }
}

TEST(BayesianQuadratureCalibration,
     CoincidentLeaveOneOutPreservesBoundsNearMergeOptimizedExtraAndPins)
{
    Eigen::MatrixXd points(4, 1);
    points << 0.2, 0.2, 0.55, 0.8;
    Eigen::VectorXd values(4);
    values << 1.0, 3.0, -0.4, 0.5;
    Eigen::VectorXd noise(4);
    noise << 0.04, 0.01, 0.02, 0.03;

    const auto checkRefit =
        [](const gpr::bo::BayesianQuadratureModel& model,
           const gpr::bo::BayesianQuadratureConfig& refit_config,
           const Eigen::MatrixXd& design, const Eigen::VectorXd& targets,
           const Eigen::VectorXd& variances, const Eigen::VectorXd* lower,
           const Eigen::VectorXd* upper, const char* label) {
            const auto report = model.calibrateLoo(0.9);
            ASSERT_EQ(report.z_scores.size(), 4U) << label;
            for (Eigen::Index held_out = 0; held_out < 2; ++held_out) {
                Eigen::MatrixXd training_points(design.rows() - 1, 1);
                Eigen::VectorXd training_values(targets.size() - 1);
                Eigen::VectorXd training_noise(variances.size() - 1);
                Eigen::Index target = 0;
                for (Eigen::Index row = 0; row < design.rows(); ++row) {
                    if (row == held_out) continue;
                    training_points.row(target) = design.row(row);
                    training_values[target] = targets[row];
                    training_noise[target] = variances[row];
                    ++target;
                }
                gpr::bo::BayesianQuadratureModel refit(refit_config);
                if (lower != nullptr && upper != nullptr) {
                    refit.train(training_points, training_values,
                                training_noise, *lower, *upper);
                } else {
                    refit.train(training_points, training_values,
                                training_noise);
                }
                Eigen::MatrixXd query(1, 1);
                query.row(0) = design.row(held_out);
                Eigen::VectorXd mean;
                Eigen::VectorXd latent_variance;
                refit.predict(query, mean, &latent_variance);
                const double predictive_variance = latent_variance[0] +
                                                   variances[held_out] +
                                                   refit.extraNoiseVariance();
                const double expected = (targets[held_out] - mean[0]) /
                                        std::sqrt(predictive_variance);
                EXPECT_NEAR(report.z_scores[static_cast<std::size_t>(held_out)],
                            expected,
                            256.0 * std::numeric_limits<double>::epsilon() *
                                std::max(1.0, std::abs(expected)))
                    << label << " held " << held_out;
            }
        };

    {
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 1;
        config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Marginalized;
        config.basis = gpr::bo::BayesianQuadratureBasis::None;
        config.use_prior_mean = false;
        config.tp_hyperprior_b = 0.05;
        const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
        const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 2.0);
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(points, values, noise, lower, upper);
        checkRefit(model, config, points, values, noise, &lower, &upper,
                   "bounded");
    }

    {
        Eigen::MatrixXd near_points(4, 1);
        near_points << 0.2, 0.2 + 1e-8, 0.55, 0.8;
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 1;
        config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Marginalized;
        config.basis = gpr::bo::BayesianQuadratureBasis::None;
        config.use_prior_mean = false;
        config.tp_hyperprior_b = 0.05;
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(near_points, values, noise);
        checkRefit(model, config, near_points, values, noise, nullptr, nullptr,
                   "near-coincident");
    }

    {
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 1;
        config.hyper_mode =
            gpr::bo::BayesianQuadratureHyperMode::MarginalLikelihood;
        config.optimize_extra_sigma2 = true;
        config.basis = gpr::bo::BayesianQuadratureBasis::None;
        config.use_prior_mean = false;
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(points, values, noise);
        checkRefit(model, config, points, values, noise, nullptr, nullptr,
                   "optimize-extra");
    }

    {
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 1;
        config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Marginalized;
        config.basis = gpr::bo::BayesianQuadratureBasis::None;
        config.use_prior_mean = false;
        config.tp_hyperprior_b = 0.05;
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(points, values, noise);
        model.setLengthscales(Eigen::VectorXd::Constant(1, 0.5));
        gpr::bo::BayesianQuadratureConfig fixed_config = config;
        fixed_config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
        fixed_config.lengthscale = model.lengthscales()[0];
        fixed_config.magn_sigma2 = model.signalVariance();
        checkRefit(model, fixed_config, points, values, noise, nullptr, nullptr,
                   "pinned-lengthscales");
    }

    {
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 1;
        config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
        config.magn_sigma2 = 1.0;
        config.lengthscale = 0.5;
        config.basis = gpr::bo::BayesianQuadratureBasis::None;
        config.use_prior_mean = false;
        Eigen::VectorXd extreme_values(4);
        extreme_values << 0.0, 1e150, 0.0, 0.0;
        Eigen::VectorXd tiny_noise(4);
        tiny_noise << 1e-10, 1e-10, 1.0, 1.0;
        gpr::bo::BayesianQuadratureModel model(config);
        model.train(points, extreme_values, tiny_noise);
        const auto report = model.calibrateLoo(0.9);
        ASSERT_EQ(report.z_scores.size(), 4U);
        for (const double score: report.z_scores) {
            EXPECT_TRUE(std::isfinite(score));
        }
        EXPECT_TRUE(std::isfinite(report.mean_log_predictive_density));
    }
}
