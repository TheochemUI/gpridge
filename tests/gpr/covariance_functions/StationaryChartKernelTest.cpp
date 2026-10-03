// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gpr/auxiliary/InternalCoordinates.h"
#include "gpr/bo/StationaryKernel.h"
#include "gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "gpr/covariance_functions/StationaryChartKernel.h"

namespace {

std::shared_ptr<const gpr::geometry::InternalCoordinateChart> diatomicChart()
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    Eigen::VectorXd anchor(6);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    auto internals = std::make_shared<InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1)});
    return std::make_shared<InternalCoordinateChart>(internals, anchor);
}

Eigen::MatrixXd bondRows()
{
    Eigen::MatrixXd positions(2, 6);
    positions.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    positions.row(1) << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    return positions;
}

template <typename Expected, typename Actual>
void expectSameBlocks(const Expected& expected_kernel,
                      const Actual& actual_kernel,
                      const Eigen::MatrixXd& positions, double tolerance)
{
    const Eigen::Index dimensions = positions.cols();
    for (Eigen::Index left_channel = -1; left_channel < dimensions;
         ++left_channel) {
        for (Eigen::Index right_channel = -1; right_channel < dimensions;
             ++right_channel) {
            const Eigen::MatrixXd expected = expected_kernel.covarianceBlock(
                positions, positions, left_channel, right_channel);
            const Eigen::MatrixXd actual = actual_kernel.covarianceBlock(
                positions, positions, left_channel, right_channel);
            ASSERT_EQ(actual.rows(), expected.rows());
            ASSERT_EQ(actual.cols(), expected.cols());
            for (Eigen::Index row = 0; row < actual.rows(); ++row) {
                for (Eigen::Index col = 0; col < actual.cols(); ++col) {
                    ASSERT_NEAR(actual(row, col), expected(row, col), tolerance)
                        << "channels " << left_channel << ", " << right_channel;
                }
            }
        }
    }
}

}  // namespace

TEST(StationaryChartKernel, MatchesSquaredExponentialValueMode)
{
    const auto chart = diatomicChart();
    constexpr double variance = 1.7;
    constexpr double length_scale = 0.5;
    const gpr::ManifoldEnergyForceKernel manifold(chart, variance,
                                                  length_scale);
    const gpr::StationaryChartKernel chart_kernel(
        chart, length_scale, gpr::bo::SquaredExponential(variance));
    expectSameBlocks(manifold, chart_kernel, bondRows(), 1e-12);
}

TEST(StationaryChartKernel, SumOfVariancesMatchesOneSquaredExponential)
{
    const auto chart = diatomicChart();
    constexpr double length_scale = 0.5;
    const gpr::StationaryChartKernel separate(
        chart, length_scale,
        gpr::bo::sumRadial(gpr::bo::SquaredExponential(1.1),
                           gpr::bo::SquaredExponential(0.6)));
    const gpr::StationaryChartKernel combined(chart, length_scale,
                                              gpr::bo::SquaredExponential(1.7));
    expectSameBlocks(combined, separate, bondRows(), 1e-12);
}

TEST(StationaryChartKernel, ProductGradientUsesTheRadialDerivative)
{
    const auto chart = diatomicChart();
    constexpr double length_scale = 0.5;
    const gpr::bo::SquaredExponential left_radial(1.3);
    const gpr::bo::SquaredExponential right_radial(0.7);
    const auto product_radial =
        gpr::bo::productRadial(left_radial, right_radial);
    const gpr::StationaryChartKernel product(chart, length_scale,
                                             product_radial);
    const gpr::StationaryChartKernel left_kernel(chart, length_scale,
                                                 left_radial);
    const gpr::StationaryChartKernel right_kernel(chart, length_scale,
                                                  right_radial);
    const Eigen::MatrixXd positions = bondRows();

    const Eigen::MatrixXd energy =
        product.covarianceBlock(positions, positions, -1, -1);
    const Eigen::MatrixXd left_energy =
        left_kernel.covarianceBlock(positions, positions, -1, -1);
    const Eigen::MatrixXd right_energy =
        right_kernel.covarianceBlock(positions, positions, -1, -1);
    ASSERT_EQ(energy.rows(), 2);
    for (Eigen::Index row = 0; row < energy.rows(); ++row) {
        for (Eigen::Index col = 0; col < energy.cols(); ++col) {
            EXPECT_NEAR(energy(row, col),
                        left_energy(row, col) * right_energy(row, col), 1e-12);
        }
    }

    const Eigen::VectorXd left_position = positions.row(0).transpose();
    const Eigen::VectorXd right_position = positions.row(1).transpose();
    const Eigen::VectorXd delta =
        chart->coordinates(left_position) - chart->coordinates(right_position);
    const Eigen::MatrixXd right_jacobian = chart->jacobian(right_position);
    Eigen::Index channel = 0;
    double projection = 0.0;
    for (Eigen::Index candidate = 0; candidate < right_jacobian.cols();
         ++candidate) {
        const double value = std::abs(right_jacobian.col(candidate).dot(delta));
        if (value > projection) {
            projection = value;
            channel = candidate;
        }
    }
    ASSERT_GT(projection, 1e-8);

    const double inverse_length_squared = 1.0 / (length_scale * length_scale);
    const double squared_distance =
        inverse_length_squared * delta.squaredNorm();
    const double value = product_radial(squared_distance);
    const double slope = product_radial.derivative(squared_distance);
    const double right_delta = right_jacobian.col(channel).dot(delta);
    const double expected = -2.0 * inverse_length_squared * right_delta * slope;
    const Eigen::MatrixXd gradient =
        product.covarianceBlock(positions, positions, -1, channel);
    EXPECT_NEAR(gradient(0, 1), expected, 1e-12);
    const double squared_exponential_ratio =
        inverse_length_squared * right_delta * value;
    EXPECT_GT(std::abs(expected - squared_exponential_ratio), 1e-3);

    const Eigen::MatrixXd left_gradient =
        left_kernel.covarianceBlock(positions, positions, -1, channel);
    const Eigen::MatrixXd right_gradient =
        right_kernel.covarianceBlock(positions, positions, -1, channel);
    const double entrywise = left_gradient(0, 1) * right_gradient(0, 1);
    EXPECT_GT(std::abs(gradient(0, 1) - entrywise), 1e-3);
}

TEST(StationaryChartKernel, EvaluatesMaternInValueMode)
{
    const auto chart = diatomicChart();
    constexpr double length_scale = 0.5;
    const gpr::StationaryChartKernel matern(chart, length_scale,
                                            gpr::bo::Matern52(2.0));
    const gpr::StationaryChartKernel squared(chart, length_scale,
                                             gpr::bo::SquaredExponential(2.0));
    const Eigen::MatrixXd positions = bondRows();
    const Eigen::MatrixXd matern_gradient =
        matern.covarianceBlock(positions, positions, 0, 3);
    EXPECT_TRUE(matern_gradient.allFinite());
    const Eigen::MatrixXd squared_energy =
        squared.covarianceBlock(positions, positions, -1, -1);
    const Eigen::MatrixXd matern_energy =
        matern.covarianceBlock(positions, positions, -1, -1);
    EXPECT_GT((matern_energy - squared_energy).cwiseAbs().maxCoeff(), 1e-3);
}

TEST(StationaryChartKernel, RejectsABadLengthScaleAndChart)
{
    const auto chart = diatomicChart();
    const gpr::bo::SquaredExponential radial(1.0);
    EXPECT_THROW(gpr::StationaryChartKernel(chart, 0.0, radial),
                 std::invalid_argument);
    EXPECT_THROW(gpr::StationaryChartKernel(chart, -0.2, radial),
                 std::invalid_argument);
    EXPECT_THROW(gpr::StationaryChartKernel(
                     chart, std::numeric_limits<double>::quiet_NaN(), radial),
                 std::invalid_argument);
    std::shared_ptr<const gpr::geometry::CoordinateChart> missing;
    EXPECT_THROW(gpr::StationaryChartKernel(missing, 0.5, radial),
                 std::invalid_argument);

    Eigen::VectorXd anchor(2);
    anchor << 0.0, 1.0;
    auto dead = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchor, Eigen::MatrixXd::Identity(2, 2));
    EXPECT_FALSE(dead->valid());
    EXPECT_THROW(gpr::StationaryChartKernel(dead, 0.5, radial),
                 std::invalid_argument);

    const gpr::StationaryChartKernel kernel(chart, 0.5, radial);
    const Eigen::MatrixXd positions = bondRows();
    EXPECT_THROW(kernel.covarianceBlock(positions, positions, -2, -1),
                 std::invalid_argument);
    EXPECT_THROW(kernel.covarianceBlock(positions, positions, -1, 6),
                 std::invalid_argument);
    Eigen::MatrixXd narrow(1, 3);
    narrow.setZero();
    EXPECT_THROW(kernel.covarianceBlock(narrow, positions, -1, -1),
                 std::invalid_argument);
    Eigen::MatrixXd missing_value = positions;
    missing_value(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(kernel.covarianceBlock(missing_value, positions, -1, -1),
                 std::invalid_argument);
}

TEST(StationaryChartKernel, LeavesMeanHessianUnsupported)
{
    const gpr::StationaryChartKernel kernel(diatomicChart(), 0.5,
                                            gpr::bo::SquaredExponential(1.0));
    gpr::Coord training;
    Eigen::VectorXd weights;
    Eigen::VectorXd position;
    Eigen::VectorXd direction;
    Eigen::VectorXd action;
    EXPECT_FALSE(kernel.meanHessianVector(training, weights, position,
                                          direction, action));
}
