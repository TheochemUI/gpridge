// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "gpr/bo/StationaryKernel.h"

TEST(RadialExpression, ScalesSumsAndProducts)
{
    const gpr::bo::SquaredExponential squared(2.0);
    const gpr::bo::Matern52 matern(2.0);
    const auto scaled = gpr::bo::scaledRadial(1.5, squared);
    EXPECT_DOUBLE_EQ(scaled(1.0), 1.5 * squared(1.0));
    EXPECT_DOUBLE_EQ(scaled.derivative(1.0), 1.5 * squared.derivative(1.0));
    EXPECT_DOUBLE_EQ(scaled.secondDerivative(1.0),
                     1.5 * squared.secondDerivative(1.0));
    EXPECT_DOUBLE_EQ(gpr::bo::scaledRadial(-0.5, squared)(0.0), -1.0);

    const auto sum = gpr::bo::sumRadial(squared, matern);
    EXPECT_DOUBLE_EQ(sum(1.0), squared(1.0) + matern(1.0));
    EXPECT_DOUBLE_EQ(sum.derivative(0.0),
                     squared.derivative(0.0) + matern.derivative(0.0));
    EXPECT_DOUBLE_EQ(
        sum.secondDerivative(0.0),
        squared.secondDerivative(0.0) + matern.secondDerivative(0.0));

    constexpr double q = 1.0;
    const auto product = gpr::bo::productRadial(squared, matern);
    EXPECT_DOUBLE_EQ(product(q), squared(q) * matern(q));
    EXPECT_DOUBLE_EQ(
        product.derivative(q),
        squared.derivative(q) * matern(q) + squared(q) * matern.derivative(q));
    EXPECT_DOUBLE_EQ(product.secondDerivative(q),
                     squared.secondDerivative(q) * matern(q) +
                         2.0 * squared.derivative(q) * matern.derivative(q) +
                         squared(q) * matern.secondDerivative(q));

    const auto nested =
        gpr::bo::productRadial(gpr::bo::sumRadial(squared, matern), squared);
    EXPECT_DOUBLE_EQ(nested(q), (squared(q) + matern(q)) * squared(q));
    EXPECT_DOUBLE_EQ(
        nested.derivative(q),
        (squared.derivative(q) + matern.derivative(q)) * squared(q) +
            (squared(q) + matern(q)) * squared.derivative(q));

    Eigen::VectorXd left(1);
    Eigen::VectorXd right(1);
    left << 0.0;
    right << 1.0;
    const auto kernel = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 1.0)),
        sum);
    EXPECT_DOUBLE_EQ(kernel.covariance(left, right), sum(1.0));
}

TEST(RadialExpression, RejectsANonFiniteScale)
{
    EXPECT_THROW(gpr::bo::scaledRadial(std::numeric_limits<double>::quiet_NaN(),
                                       gpr::bo::SquaredExponential(1.0)),
                 std::invalid_argument);
}
