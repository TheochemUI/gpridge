// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"

namespace {

constexpr Eigen::Index kDimensions = 3;

std::shared_ptr<const gpr::geometry::AffineCoordinateChart> identityChart()
{
    return std::make_shared<gpr::geometry::AffineCoordinateChart>(
        Eigen::VectorXd::Zero(kDimensions), Eigen::MatrixXd(0, kDimensions));
}

double unitSample(std::mt19937_64& random)
{
    return std::generate_canonical<double, std::numeric_limits<double>::digits>(
        random);
}

double signedUnitSample(std::mt19937_64& random)
{
    return 2.0 * unitSample(random) - 1.0;
}

gpr::AtomsConfiguration diatomicConfiguration()
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.type.resize(1, 2);
    configuration.atoms_mov.type.setZero();
    configuration.atoms_froz_active.type.resize(1, 0);
    configuration.atoms_froz_active.positions.resize(1, 0);
    configuration.pairtype.resize(1, 1);
    configuration.pairtype(0, 0) = 0;
    configuration.n_pt = 1;
    return configuration;
}

Eigen::MatrixXd diatomicPositions(std::mt19937_64& random)
{
    Eigen::MatrixXd positions(1, 6);
    Eigen::Vector3d origin;
    Eigen::Vector3d direction;
    for (Eigen::Index coordinate = 0; coordinate < 3; ++coordinate) {
        origin(coordinate) = signedUnitSample(random);
        direction(coordinate) =
            coordinate == 0 ? 1.0 : signedUnitSample(random);
    }
    direction.normalize();
    const Eigen::Vector3d displaced =
        origin + std::exp(signedUnitSample(random)) * direction;
    positions << origin.transpose(), displaced.transpose();
    return positions;
}

double gammaBound(Eigen::Index operations)
{
    const double unit_roundoff = std::numeric_limits<double>::epsilon() / 2.0;
    const double product = static_cast<double>(operations) * unit_roundoff;
    return product / (1.0 - product);
}

double derivativeStep(double coordinate_scale)
{
    return std::cbrt(std::numeric_limits<double>::epsilon()) *
           std::max(1.0, coordinate_scale);
}

double derivativeTolerance(double fine, double coarse)
{
    // A centred quotient has O(h^2 + u/h) error. With h = cbrt(eps),
    // both terms are O(eps^(2/3)). The fine/coarse difference measures the
    // truncation term; sqrt(eps) is a conservative roundoff envelope because
    // eps^(2/3) < sqrt(eps) for binary64.
    const double truncation = std::abs(fine - coarse);
    const double scale = std::max({1.0, std::abs(fine), std::abs(coarse)});
    return truncation +
           std::sqrt(std::numeric_limits<double>::epsilon()) * scale;
}

template <class Kernel>
double entry(const Kernel& kernel, const Eigen::MatrixXd& left,
             const Eigen::MatrixXd& right, Eigen::Index left_channel,
             Eigen::Index right_channel)
{
    return kernel.covarianceBlock(left, right, left_channel, right_channel)(0,
                                                                            0);
}

template <class Kernel>
void checkSpatialDerivatives(const Kernel& kernel, const Eigen::MatrixXd& left,
                             const Eigen::MatrixXd& right,
                             Eigen::Index left_channel,
                             Eigen::Index right_channel)
{
    const double right_step = derivativeStep(std::abs(right(0, right_channel)));
    const auto right_derivative = [&](double step) {
        Eigen::MatrixXd plus = right;
        Eigen::MatrixXd minus = right;
        plus(0, right_channel) += step;
        minus(0, right_channel) -= step;
        return (entry(kernel, left, plus, -1, -1) -
                entry(kernel, left, minus, -1, -1)) /
               (2.0 * step);
    };
    const double right_fine = right_derivative(right_step);
    const double right_coarse = right_derivative(2.0 * right_step);
    EXPECT_NEAR(entry(kernel, left, right, -1, right_channel), right_fine,
                derivativeTolerance(right_fine, right_coarse));

    const double left_step = derivativeStep(std::abs(left(0, left_channel)));
    const auto left_derivative = [&](double step) {
        Eigen::MatrixXd plus = left;
        Eigen::MatrixXd minus = left;
        plus(0, left_channel) += step;
        minus(0, left_channel) -= step;
        return (entry(kernel, plus, right, -1, -1) -
                entry(kernel, minus, right, -1, -1)) /
               (2.0 * step);
    };
    const double left_fine = left_derivative(left_step);
    const double left_coarse = left_derivative(2.0 * left_step);
    EXPECT_NEAR(entry(kernel, left, right, left_channel, -1), left_fine,
                derivativeTolerance(left_fine, left_coarse));

    const auto mixed_derivative = [&](double step) {
        Eigen::MatrixXd plus = right;
        Eigen::MatrixXd minus = right;
        plus(0, right_channel) += step;
        minus(0, right_channel) -= step;
        return (entry(kernel, left, plus, left_channel, -1) -
                entry(kernel, left, minus, left_channel, -1)) /
               (2.0 * step);
    };
    const double mixed_fine = mixed_derivative(right_step);
    const double mixed_coarse = mixed_derivative(2.0 * right_step);
    EXPECT_NEAR(entry(kernel, left, right, left_channel, right_channel),
                mixed_fine, derivativeTolerance(mixed_fine, mixed_coarse));
}

template <class Kernel>
void checkSymmetry(const Kernel& kernel, const Eigen::MatrixXd& left,
                   const Eigen::MatrixXd& right, Eigen::Index left_channel,
                   Eigen::Index right_channel)
{
    const double forward =
        entry(kernel, left, right, left_channel, right_channel);
    const double reverse =
        entry(kernel, right, left, right_channel, left_channel);
    const double tolerance =
        gammaBound(left.cols()) *
        std::max({1.0, std::abs(forward), std::abs(reverse)});
    EXPECT_NEAR(forward, reverse, tolerance);
}

}  // namespace

TEST(KernelPropertyTest, RandomSpatialDerivativesMatchFiniteDifferences)
{
    // One trial per binary64 significand bit. The engine's default seed is
    // fixed by the C++ standard, so a failing sample is reproducible.
    std::mt19937_64 random;
    for (int trial = 0; trial < std::numeric_limits<double>::digits; ++trial) {
        Eigen::MatrixXd left(1, kDimensions);
        Eigen::MatrixXd right(1, kDimensions);
        for (Eigen::Index coordinate = 0; coordinate < kDimensions;
             ++coordinate) {
            left(0, coordinate) = signedUnitSample(random);
            right(0, coordinate) = signedUnitSample(random);
        }
        const double magnitude = std::exp(signedUnitSample(random));
        const double length = std::exp(signedUnitSample(random));
        const Eigen::Index left_channel = trial % kDimensions;
        const Eigen::Index right_channel = (trial / kDimensions) % kDimensions;

        const gpr::ManifoldEnergyForceKernel squared_exponential(
            identityChart(), magnitude, length);
        const gpr::Matern52 matern(identityChart(), magnitude, length);
        checkSpatialDerivatives(squared_exponential, left, right, left_channel,
                                right_channel);
        checkSpatialDerivatives(matern, left, right, left_channel,
                                right_channel);
        checkSymmetry(squared_exponential, left, right, left_channel,
                      right_channel);
        checkSymmetry(matern, left, right, left_channel, right_channel);
    }
}

TEST(KernelPropertyTest, RandomInverseDistanceDerivativesMatchFiniteDifferences)
{
    std::mt19937_64 random;
    const gpr::AtomsConfiguration configuration = diatomicConfiguration();
    for (int trial = 0; trial < std::numeric_limits<double>::digits; ++trial) {
        const Eigen::MatrixXd left = diatomicPositions(random);
        const Eigen::MatrixXd right = diatomicPositions(random);
        const double magnitude = std::exp(signedUnitSample(random));
        const double length = std::exp(signedUnitSample(random));
        const Eigen::Index left_channel = trial % left.cols();
        const Eigen::Index right_channel = (trial / left.cols()) % right.cols();

        gpr::SexpatCF primitive;
        primitive.setMagnSigma2(magnitude);
        primitive.getLengthScaleRef().resize(1, 1);
        primitive.setLengthScale(length);
        primitive.setConfInfo(configuration);
        const gpr::Sexpat kernel(primitive);
        checkSpatialDerivatives(kernel, left, right, left_channel,
                                right_channel);
        checkSymmetry(kernel, left, right, left_channel, right_channel);
    }
}

TEST(KernelPropertyTest, RandomLogLengthDerivativesMatchFiniteDifferences)
{
    std::mt19937_64 random;
    const double step = std::cbrt(std::numeric_limits<double>::epsilon());
    for (int trial = 0; trial < std::numeric_limits<double>::digits; ++trial) {
        Eigen::MatrixXd left(1, kDimensions);
        Eigen::MatrixXd right(1, kDimensions);
        for (Eigen::Index coordinate = 0; coordinate < kDimensions;
             ++coordinate) {
            left(0, coordinate) = signedUnitSample(random);
            right(0, coordinate) = signedUnitSample(random);
        }
        const double magnitude = std::exp(signedUnitSample(random));
        const double length = std::exp(signedUnitSample(random));
        const Eigen::Index left_channel = trial % (kDimensions + 1) - 1;
        const Eigen::Index right_channel =
            (trial / (kDimensions + 1)) % (kDimensions + 1) - 1;

        const auto valueAt = [&](double log_shift,
                                 gpr::ManifoldEnergyForceKernel::Derivative d) {
            gpr::ManifoldEnergyForceKernel kernel(identityChart(), magnitude,
                                                  length * std::exp(log_shift));
            kernel.setDerivative(d);
            return entry(kernel, left, right, left_channel, right_channel);
        };
        const auto firstDifference = [&](double h) {
            return (valueAt(h,
                            gpr::ManifoldEnergyForceKernel::Derivative::Value) -
                    valueAt(
                        -h,
                        gpr::ManifoldEnergyForceKernel::Derivative::Value)) /
                   (2.0 * h);
        };
        const double first_fine = firstDifference(step);
        const double first_coarse = firstDifference(2.0 * step);
        EXPECT_NEAR(
            valueAt(0.0,
                    gpr::ManifoldEnergyForceKernel::Derivative::LogLengthScale),
            first_fine, derivativeTolerance(first_fine, first_coarse));

        const auto secondDifference = [&](double h) {
            return (valueAt(h, gpr::ManifoldEnergyForceKernel::Derivative::
                                   LogLengthScale) -
                    valueAt(-h, gpr::ManifoldEnergyForceKernel::Derivative::
                                    LogLengthScale)) /
                   (2.0 * h);
        };
        const double second_fine = secondDifference(step);
        const double second_coarse = secondDifference(2.0 * step);
        EXPECT_NEAR(
            valueAt(
                0.0,
                gpr::ManifoldEnergyForceKernel::Derivative::LogLengthScale2),
            second_fine, derivativeTolerance(second_fine, second_coarse));
    }
}
