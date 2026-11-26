// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "gpr/bo/StationaryKernel.h"

namespace {

template <class Function>
long double simpson(Function&& function, long double lower, long double upper,
                    int panels)
{
    const long double step = (upper - lower) / panels;
    long double sum = function(lower) + function(upper);
    for (int i = 1; i < panels; ++i) {
        sum += (i % 2 == 0 ? 2.0L : 4.0L) * function(lower + i * step);
    }
    return sum * step / 3.0L;
}

template <class Radial>
void checkIntegralIdentities(const Radial& radial)
{
    constexpr double x = 0.17;
    constexpr double lower = -0.4;
    constexpr double upper = 0.9;
    constexpr double lengthscale = 0.37;
    constexpr double step = 1e-6;

    const double mean_plus =
        gpr::bo::kernelMean1D(radial, x, lower, upper + step, lengthscale);
    const double mean_minus =
        gpr::bo::kernelMean1D(radial, x, lower, upper - step, lengthscale);
    const double derivative = (mean_plus - mean_minus) / (2.0 * step);
    const double q = std::pow((upper - x) / lengthscale, 2);
    EXPECT_NEAR(derivative, radial(q), 2e-9);

    const auto integrand = [&](long double value) {
        const long double scaled =
            (value - static_cast<long double>(x)) / lengthscale;
        return static_cast<long double>(
            radial(static_cast<double>(scaled * scaled)));
    };
    const long double reference = simpson(integrand, lower, upper, 20000);
    EXPECT_NEAR(gpr::bo::kernelMean1D(radial, x, lower, upper, lengthscale),
                static_cast<double>(reference), 2e-12);
}

}  // namespace

TEST(BayesianQuadratureKernel, Matern32HasSquaredDistanceDerivatives)
{
    const gpr::bo::Matern32 radial(2.0);
    EXPECT_DOUBLE_EQ(radial(0.0), 2.0);
    EXPECT_DOUBLE_EQ(radial.derivative(0.0), -3.0);
    EXPECT_TRUE(std::isinf(radial.secondDerivative(0.0)));
    constexpr double q = 0.7;
    constexpr double step = 1e-6;
    EXPECT_NEAR(radial.derivative(q),
                (radial(q + step) - radial(q - step)) / (2.0 * step), 2e-9);
    EXPECT_NEAR(radial.secondDerivative(q),
                (radial.derivative(q + step) - radial.derivative(q - step)) /
                    (2.0 * step),
                2e-8);
}

TEST(BayesianQuadratureKernel, ClosedFormsMatchNumericalIntegrals)
{
    checkIntegralIdentities(gpr::bo::SquaredExponential(1.7));
    checkIntegralIdentities(gpr::bo::Matern32(1.7));
    checkIntegralIdentities(gpr::bo::Matern52(1.7));
}

TEST(BayesianQuadratureKernel, NarrowDoubleIntegralsRetainTheirLeadingTerm)
{
    constexpr double lower = 1.0;
    constexpr double width = 1e-8;
    constexpr double lengthscale = 1.0;
    const double upper = lower + width;
    const double expected = (upper - lower) * (upper - lower);
    for (const auto value: {
             gpr::bo::kernelDoubleIntegral1D(gpr::bo::SquaredExponential(),
                                             lower, upper, lengthscale),
             gpr::bo::kernelDoubleIntegral1D(gpr::bo::Matern32(), lower, upper,
                                             lengthscale),
             gpr::bo::kernelDoubleIntegral1D(gpr::bo::Matern52(), lower, upper,
                                             lengthscale),
         }) {
        EXPECT_GT(value, 0.0);
        EXPECT_NEAR(value, expected,
                    8.0 * std::numeric_limits<double>::epsilon() * expected);
    }
}

TEST(BayesianQuadratureKernel, SquaredExponentialTailDifferenceDoesNotVanish)
{
    const double lower = 6.0;
    const double upper = lower + 1e-6;
    const double value = gpr::bo::kernelMean1D(gpr::bo::SquaredExponential(),
                                               0.0, lower, upper, 1.0);
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_GT(value, 0.0);
    const long double reference = simpson(
        [](long double point) { return std::exp(-0.5L * point * point); },
        static_cast<long double>(lower), static_cast<long double>(upper), 100);
    const double scaled_lower = lower / std::sqrt(2.0);
    const double tolerance =
        std::max((128.0 + 2.0 * scaled_lower * scaled_lower) *
                     std::numeric_limits<double>::epsilon() *
                     static_cast<double>(reference),
                 8.0 * std::numeric_limits<double>::denorm_min());
    EXPECT_NEAR(value, static_cast<double>(reference), tolerance);
}

TEST(BayesianQuadratureKernel, ErfDifferenceMatchesHighPrecisionAcrossWidths)
{
    // mpmath 1.3.0, 100 decimal digits:
    // erf(0.25 + width) - erf(0.25).  The 16-point Gauss-Legendre branch
    // has a relative remainder below 16 eps while its exponent range is
    // below log(2); 32 eps also covers the correctly-rounded libm calls.
    constexpr double near = 0.25;
    constexpr double widths[] = {1e-12, 1e-10, 1e-8, 1e-6, 1e-4,
                                 1e-2,  1e-1,  1.0,  10.0, 100.0};
    constexpr double references[] = {
        1.060014129375849239965074196191004554677e-12,
        1.060014129349613890259923969958011161518e-10,
        1.060014126726078889140054278689981589114e-8,
        1.060013864372272728808103898881636631147e-6,
        1.059987625931298952158489098755690375673e-4,
        1.057333304751221906326378760440724191945e-2,
        1.030556633940733873122317158546405993613e-1,
        6.465737380882212971514552134324654283582e-1,
        7.236736098317630670149317322351842879346e-1,
        7.236736098317630670149317322351842879346e-1,
    };
    for (std::size_t index = 0; index < std::size(widths); ++index) {
        const double actual = gpr::bo::detail::stableErfDifference(
            near, near + widths[index], widths[index]);
        EXPECT_NEAR(
            actual, references[index],
            32.0 * std::numeric_limits<double>::epsilon() * references[index])
            << "width " << widths[index];
    }
}

TEST(BayesianQuadratureKernel, LogLengthDerivativesMatchFiniteDifferences)
{
    constexpr double x = 0.2;
    constexpr double lower = -0.3;
    constexpr double upper = 0.8;
    constexpr double lengthscale = 0.47;
    constexpr double step = 1e-6;
    const auto radial = gpr::bo::Matern52(1.3);
    const double plus = gpr::bo::kernelMean1D(radial, x, lower, upper,
                                              lengthscale * std::exp(step));
    const double minus = gpr::bo::kernelMean1D(radial, x, lower, upper,
                                               lengthscale * std::exp(-step));
    EXPECT_NEAR(gpr::bo::kernelMean1DLogLengthDerivative(radial, x, lower,
                                                         upper, lengthscale),
                (plus - minus) / (2.0 * step), 2e-9);

    const double double_plus = gpr::bo::kernelDoubleIntegral1D(
        radial, lower, upper, lengthscale * std::exp(step));
    const double double_minus = gpr::bo::kernelDoubleIntegral1D(
        radial, lower, upper, lengthscale * std::exp(-step));
    EXPECT_NEAR(gpr::bo::kernelDoubleIntegral1DLogLengthDerivative(
                    radial, lower, upper, lengthscale),
                (double_plus - double_minus) / (2.0 * step), 2e-9);
}
