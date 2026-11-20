// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "gpr/bo/StationaryKernel.h"

TEST(RadialDerivative, PreservesSquaredExponentialValues)
{
    const gpr::bo::SquaredExponential radial(2.0);
    EXPECT_NEAR(radial(1.0), 2.0 * std::exp(-0.5), 1e-12);
    EXPECT_DOUBLE_EQ(radial.derivative(0.0), -1.0);
    EXPECT_DOUBLE_EQ(radial.secondDerivative(0.0), 0.5);
    EXPECT_DOUBLE_EQ(radial.derivative(1.0), -0.5 * radial(1.0));
    EXPECT_DOUBLE_EQ(radial.secondDerivative(1.0), 0.25 * radial(1.0));
    EXPECT_NEAR(radial(26.0), 2.0 * std::exp(-13.0), 1e-12);
    EXPECT_NEAR(radial(13.0), 2.0 * std::exp(-0.5 * 13.0), 1e-12);
    EXPECT_GT(std::abs(radial(26.0) - radial(13.0)), 1e-3);
}

TEST(RadialDerivative, UsesRightHandMaternDerivatives)
{
    const gpr::bo::Matern52 radial(2.0);
    EXPECT_NEAR(radial(1.0), 1.0479882176636406, 1e-12);
    // The polynomial keeps the raw squared distance, so a negative
    // argument is not the value at zero.
    EXPECT_DOUBLE_EQ(radial(-1.0), 2.0 * (1.0 - 5.0 / 3.0));
    EXPECT_DOUBLE_EQ(radial(0.0), 2.0);
    EXPECT_DOUBLE_EQ(radial.derivative(0.0), -5.0 / 3.0);
    EXPECT_DOUBLE_EQ(radial.secondDerivative(0.0), 25.0 / 6.0);
    EXPECT_TRUE(std::isfinite(radial.derivative(0.0)));
    EXPECT_TRUE(std::isfinite(radial.secondDerivative(0.0)));
    EXPECT_THROW(radial.derivative(-1.0), std::invalid_argument);
    EXPECT_THROW(radial.secondDerivative(-1.0), std::invalid_argument);

    constexpr double q = 1.0;
    constexpr double step = 1e-6;
    const double slope = (radial(q + step) - radial(q - step)) / (2.0 * step);
    EXPECT_NEAR(radial.derivative(q), slope, 1e-8);
    const double curve =
        (radial.derivative(q + step) - radial.derivative(q - step)) /
        (2.0 * step);
    EXPECT_NEAR(radial.secondDerivative(q), curve, 1e-6);

    const double value = radial(q);
    EXPECT_GT(std::abs(radial.derivative(q) / value + 0.5), 1e-3);
    EXPECT_GT(std::abs(radial.secondDerivative(q) / value - 0.25), 1e-3);
}

// A squared distance that overflowed to +Inf is past every representable
// correlation: value and derivatives are exactly zero, not Inf * 0 = NaN.
TEST(RadialDerivative, OverflowedSquaredDistanceGivesExactZero)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    const gpr::bo::Matern52 matern(2.0);
    EXPECT_EQ(matern(inf), 0.0);
    EXPECT_EQ(matern.derivative(inf), 0.0);
    EXPECT_EQ(matern.secondDerivative(inf), 0.0);
    EXPECT_THROW(matern.derivative(std::nan("")), std::invalid_argument);
    const gpr::bo::SquaredExponential se(2.0);
    EXPECT_EQ(se(inf), 0.0);
    EXPECT_EQ(se.derivative(inf), 0.0);
    EXPECT_EQ(se.secondDerivative(inf), 0.0);
}
