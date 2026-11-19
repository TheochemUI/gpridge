// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>

#include "gpr/bo/BayesianQuadrature.h"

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
     PafiFamiliesAreCalibratedAtFiveNineAndSeventeenPlanes)
{
    constexpr int replicates = 8;
    for (const PafiFamily family:
         {PafiFamily::AnharmonicWidening, PafiFamily::CoupledQuadratic}) {
        for (const double temperature: {0.010, 0.005}) {
            for (const int observations: {5, 9, 17}) {
                int covered = 0;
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
                        noise[i] = (i == 0 || i == observations - 1)
                                       ? 0.0
                                       : temperature * 1e-5 * (1.0 + x);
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
                    if (std::abs(error) <= 2.5 * std::sqrt(integral.variance)) {
                        ++covered;
                    }
                }
                EXPECT_GE(covered, 7)
                    << "family " << static_cast<int>(family) << ", kT "
                    << temperature << ", planes " << observations;
            }
        }
    }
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
