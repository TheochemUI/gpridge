// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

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

namespace {

// Three observations share 0.46 and two share 0.79, each with its own noise,
// beside two lone ones.
Eigen::MatrixXd clusteredPoints()
{
    Eigen::MatrixXd points(7, 1);
    points << 0.0, 0.46, 0.17, 0.46, 0.79, 0.46, 0.79;
    return points;
}

Eigen::VectorXd clusteredValues()
{
    Eigen::VectorXd values(7);
    values << 0.2, -0.4, 1.1, -0.1, 0.8, -0.7, 0.65;
    return values;
}

Eigen::VectorXd clusteredNoise()
{
    Eigen::VectorXd noise(7);
    noise << 0.01, 0.02, 0.03, 0.05, 0.04, 0.01, 0.025;
    return noise;
}

template <typename Dense>
Dense withoutRow(const Dense& matrix, Eigen::Index skip)
{
    Dense result(matrix.rows() - 1, matrix.cols());
    Eigen::Index target = 0;
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        if (row != skip) result.row(target++) = matrix.row(row);
    }
    return result;
}

}  // namespace

TEST(BayesianQuadratureCalibration,
     CoincidentLeaveOneOutMatchesRefitsWithoutThatObservation)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.3;
    config.lengthscale = 0.32;
    config.extra_sigma2 = 0.015;
    config.jitter_sigma2 = 0.0;
    config.use_prior_mean = true;
    const Eigen::MatrixXd points = clusteredPoints();
    const Eigen::VectorXd values = clusteredValues();
    const Eigen::VectorXd noise = clusteredNoise();

    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    const auto report = model.calibrateLoo(0.9);
    ASSERT_EQ(report.z_scores.size(), 7U);
    for (Eigen::Index held_out = 0; held_out < points.rows(); ++held_out) {
        SCOPED_TRACE(held_out);
        gpr::bo::BayesianQuadratureModel refit(config);
        refit.train(withoutRow(points, held_out), withoutRow(values, held_out),
                    withoutRow(noise, held_out));
        Eigen::MatrixXd query(1, 1);
        query.row(0) = points.row(held_out);
        Eigen::VectorXd mean;
        Eigen::VectorXd latent_variance;
        refit.predict(query, mean, &latent_variance);
        const double expected = (values[held_out] - mean[0]) /
                                std::sqrt(latent_variance[0] + noise[held_out] +
                                          config.extra_sigma2);
        EXPECT_NEAR(report.z_scores[static_cast<std::size_t>(held_out)],
                    expected,
                    256.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(expected)));
    }
}

TEST(BayesianQuadratureCalibration,
     StudentTCoincidentLeaveOneOutConditionsOnTheOtherMembers)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Marginalized;
    config.lengthscale = 0.32;
    config.extra_sigma2 = 0.015;
    config.jitter_sigma2 = 0.0;
    config.use_prior_mean = true;
    config.tp_hyperprior_a = 2.0;
    config.tp_hyperprior_b = 0.05;
    const Eigen::MatrixXd points = clusteredPoints();
    const Eigen::VectorXd values = clusteredValues();
    const Eigen::VectorXd noise = clusteredNoise();
    const Eigen::VectorXd variances = noise.array() + config.extra_sigma2;

    gpr::bo::BayesianQuadratureModel model(config);
    model.train(points, values, noise);
    const auto report = model.calibrateLoo(0.9);
    ASSERT_EQ(report.z_scores.size(), 7U);

    // The fit pools each location's observations by precision, scales every
    // variance by the sample variance of the pooled values and counts
    // locations, not observations, in the amplitude posterior.
    struct Pooled {
        std::vector<double> locations;
        std::vector<double> values;
        std::vector<double> variances;
    };
    const auto pool = [](const Eigen::MatrixXd& at, const Eigen::VectorXd& y,
                         const Eigen::VectorXd& variance) {
        Pooled pooled;
        std::vector<double> weights;
        for (Eigen::Index row = 0; row < at.rows(); ++row) {
            std::size_t slot = 0;
            while (slot < pooled.locations.size() &&
                   pooled.locations[slot] != at(row, 0)) {
                ++slot;
            }
            if (slot == pooled.locations.size()) {
                pooled.locations.push_back(at(row, 0));
                pooled.values.push_back(0.0);
                weights.push_back(0.0);
            }
            pooled.values[slot] += y[row] / variance[row];
            weights[slot] += 1.0 / variance[row];
        }
        for (std::size_t slot = 0; slot < weights.size(); ++slot) {
            pooled.values[slot] /= weights[slot];
            pooled.variances.push_back(1.0 / weights[slot]);
        }
        return pooled;
    };
    const Pooled all = pool(points, values, variances);
    double average = 0.0;
    for (const double value: all.values)
        average += value;
    average /= static_cast<double>(all.values.size());
    double sample_variance = 0.0;
    for (const double value: all.values) {
        sample_variance += (value - average) * (value - average);
    }
    sample_variance /= static_cast<double>(all.values.size() - 1);

    const gpr::bo::SquaredExponential radial;
    const auto correlation = [&](double left, double right) {
        const double scaled = (left - right) / config.lengthscale;
        return radial(scaled * scaled);
    };
    for (Eigen::Index held_out = 0; held_out < points.rows(); ++held_out) {
        SCOPED_TRACE(held_out);
        const Eigen::MatrixXd rest_points = withoutRow(points, held_out);
        const Eigen::VectorXd rest_values = withoutRow(values, held_out);
        const Eigen::VectorXd rest_variances = withoutRow(variances, held_out);
        const Eigen::Index count = rest_points.rows();

        // Gaussian conditional of the held-out value on every other
        // observation, coincident ones included, with the constant mean
        // profiled out.
        Eigen::MatrixXd unit(count, count);
        Eigen::VectorXd cross(count);
        for (Eigen::Index row = 0; row < count; ++row) {
            for (Eigen::Index column = 0; column < count; ++column) {
                unit(row, column) =
                    correlation(rest_points(row, 0), rest_points(column, 0));
            }
            unit(row, row) += rest_variances[row] / sample_variance;
            cross[row] = correlation(rest_points(row, 0), points(held_out, 0));
        }
        const Eigen::LDLT<Eigen::MatrixXd> solve(unit);
        ASSERT_EQ(solve.info(), Eigen::Success);
        const Eigen::VectorXd ones = Eigen::VectorXd::Ones(count);
        const Eigen::VectorXd solved_ones = solve.solve(ones);
        const Eigen::VectorXd solved_cross = solve.solve(cross);
        const double gram = ones.dot(solved_ones);
        const double coefficient = solved_ones.dot(rest_values) / gram;
        const double mean =
            coefficient +
            solved_cross.dot((rest_values.array() - coefficient).matrix());
        const double basis_residual = 1.0 - ones.dot(solved_cross);
        const double unit_variance =
            1.0 + variances[held_out] / sample_variance -
            cross.dot(solved_cross) + basis_residual * basis_residual / gram;

        // Amplitude posterior of the other observations, one row per
        // location.
        const Pooled rows = pool(rest_points, rest_values, rest_variances);
        const Eigen::Index locations =
            static_cast<Eigen::Index>(rows.locations.size());
        Eigen::MatrixXd row_unit(locations, locations);
        Eigen::VectorXd row_values(locations);
        for (Eigen::Index row = 0; row < locations; ++row) {
            for (Eigen::Index column = 0; column < locations; ++column) {
                row_unit(row, column) = correlation(
                    rows.locations[static_cast<std::size_t>(row)],
                    rows.locations[static_cast<std::size_t>(column)]);
            }
            row_unit(row, row) +=
                rows.variances[static_cast<std::size_t>(row)] / sample_variance;
            row_values[row] = rows.values[static_cast<std::size_t>(row)];
        }
        const Eigen::LDLT<Eigen::MatrixXd> row_solve(row_unit);
        ASSERT_EQ(row_solve.info(), Eigen::Success);
        const Eigen::VectorXd row_ones = Eigen::VectorXd::Ones(locations);
        const Eigen::VectorXd row_solved_ones = row_solve.solve(row_ones);
        const double row_coefficient =
            row_solved_ones.dot(row_values) / row_ones.dot(row_solved_ones);
        const Eigen::VectorXd row_residual =
            (row_values.array() - row_coefficient).matrix();
        const double quadratic =
            row_residual.dot(row_solve.solve(row_residual));
        const double degrees =
            2.0 * config.tp_hyperprior_a + static_cast<double>(locations - 1);

        const double predictive_variance =
            (2.0 * config.tp_hyperprior_b + quadratic) / (degrees - 2.0) *
            unit_variance;
        const double expected =
            (values[held_out] - mean) / std::sqrt(predictive_variance);
        EXPECT_NEAR(report.z_scores[static_cast<std::size_t>(held_out)],
                    expected,
                    256.0 * std::numeric_limits<double>::epsilon() *
                        std::max(1.0, std::abs(expected)));
    }
}
