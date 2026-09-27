// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"

namespace {

std::shared_ptr<const gpr::geometry::AffineCoordinateChart> identityChart()
{
    Eigen::VectorXd anchor = Eigen::VectorXd::Zero(2);
    const Eigen::MatrixXd constraints(0, 2);
    return std::make_shared<gpr::geometry::AffineCoordinateChart>(anchor,
                                                                  constraints);
}

double closedForm(double radius, double signal_variance, double length)
{
    const double scaled = std::sqrt(5.0) * radius / length;
    return signal_variance * (1.0 + scaled + 5.0 * radius * radius /
                                              (3.0 * length * length)) *
           std::exp(-scaled);
}

}  // namespace

TEST(Matern52Test, ClosedFormMatchesSignalVarianceAndRadialValue)
{
    constexpr double signal_variance = 1.7;
    constexpr double length = 0.8;
    constexpr double radius = 0.5;
    const auto chart = identityChart();
    const gpr::Matern52 kernel(chart, signal_variance, length);

    Eigen::MatrixXd origin(1, 2);
    origin.setZero();
    EXPECT_DOUBLE_EQ(kernel.covarianceBlock(origin, origin, -1, -1)(0, 0),
                     signal_variance);
    EXPECT_DOUBLE_EQ(kernel.energyDiagonal(origin)(0), signal_variance);

    Eigen::MatrixXd shifted(1, 2);
    shifted << 0.3, 0.4;
    EXPECT_NEAR(kernel.covarianceBlock(origin, shifted, -1, -1)(0, 0),
                closedForm(radius, signal_variance, length), 1.0e-12);
    EXPECT_NEAR(closedForm(0.0, signal_variance, length), signal_variance,
                0.0);
}

TEST(Matern52Test, ExplicitOptionDefaultsToSquaredExponential)
{
    constexpr double signal_variance = 1.7;
    constexpr double length = 0.8;
    const auto chart = identityChart();
    Eigen::MatrixXd origin(1, 2);
    origin.setZero();
    Eigen::MatrixXd shifted(1, 2);
    shifted << 0.3, 0.4;

    EXPECT_EQ(gpr::kDefaultChartScalarKernel,
              gpr::ChartScalarKernel::SquaredExponential);
    const auto selected =
        gpr::makeChartScalarKernel(chart, signal_variance, length);
    const gpr::ManifoldEnergyForceKernel squared(chart, signal_variance,
                                                 length);
    const gpr::Matern52 matern(chart, signal_variance, length);
    EXPECT_TRUE(selected->covarianceBlock(origin, shifted, -1, -1)
                    .isApprox(squared.covarianceBlock(origin, shifted, -1, -1),
                              1.0e-13));
    EXPECT_FALSE(selected->covarianceBlock(origin, shifted, -1, -1)
                     .isApprox(matern.covarianceBlock(origin, shifted, -1, -1),
                               1.0e-8));

    const auto opted = gpr::makeChartScalarKernel(
        chart, signal_variance, length, gpr::ChartScalarKernel::Matern52);
    EXPECT_NEAR(opted->covarianceBlock(origin, shifted, -1, -1)(0, 0),
                closedForm(0.5, signal_variance, length), 1.0e-12);
}

TEST(Matern52Test, GradientChannelMatchesFiniteDifference)
{
    const gpr::Matern52 kernel(identityChart(), 2.0, 1.1);
    Eigen::MatrixXd left(1, 2);
    Eigen::MatrixXd right(1, 2);
    left << 0.2, -0.1;
    right << -0.4, 0.3;
    const double step = 1.0e-6;
    Eigen::MatrixXd right_plus = right;
    right_plus(0, 1) += step;
    Eigen::MatrixXd right_minus = right;
    right_minus(0, 1) -= step;
    const double finite =
        (kernel.covarianceBlock(left, right_plus, -1, -1)(0, 0) -
         kernel.covarianceBlock(left, right_minus, -1, -1)(0, 0)) /
        (2.0 * step);
    EXPECT_NEAR(kernel.covarianceBlock(left, right, -1, 1)(0, 0), finite,
                1.0e-8);
}
