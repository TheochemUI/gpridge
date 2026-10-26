// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <numbers>

#include "gpr/quantum/SaddleFamilyRate.h"

namespace gpr::quantum {
namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
constexpr double duration = 1.7, hbar = .3, alpha = .8, kappa = .9;
constexpr double referenceAction = .4, saddleAction = 2.3;
gaussian::Segment quadratic(const M& k)
{
    gaussian::Segment result;
    result.L = 10 * M::Identity(3, 3);
    result.A = result.L + .5 * k;
    result.logDetL = 3 * std::log(10.);
    result.duration = duration;
    return result;
}
gaussian::TwistedTraceResult reference()
{
    const M k = (V(3) << 3, 4, 5).finished().asDiagonal();
    return gaussian::traceDeterminant({quadratic(k)}, M::Identity(3, 3));
}
SaddleFamilyPoint circle(double radius, double theta, double weight,
                         bool cartesianChart = false)
{
    V q(3);
    q << radius * std::cos(theta), radius * std::sin(theta), 0;
    const M k = 2 * alpha * q * q.transpose() -
                kappa * V::Unit(3, 2) * V::Unit(3, 2).transpose();
    V n(3), derivative(3);
    double targetDerivative = 0;
    if (cartesianChart) {
        n = V::Unit(3, 0);
        derivative = V::Zero(3);
        targetDerivative = -radius * std::sin(theta);
    } else {
        n << -std::sin(theta), std::cos(theta), 0;
        derivative << -std::cos(theta), -std::sin(theta), 0;
    }
    return {saddleAction, weight,
            phasePlaneJacobian(n, derivative, targetDerivative, q),
            gaussian::restrictedTraceDeterminant({quadratic(k)},
                                                 M::Identity(3, 3), n)};
}
double analyticCircleRate(double radius)
{
    return std::log(2 * std::numbers::pi * radius / duration) -
           .5 * std::log(2 * std::numbers::pi * hbar) +
           .5 * std::log(60 / (2 * alpha * radius * radius * kappa)) +
           (referenceAction - saddleAction) / hbar;
}
}  // namespace

TEST(SaddleFamilyRate,
     CircularAndCartesianPhaseChartsMatchTheIndependentGaussianIntegral)
{
    for (double radius: {.2, 1.3, 3.})
        for (int count: {1, 3, 8}) {
            std::vector<SaddleFamilyPoint> angular, cartesian;
            for (int i = 0; i < count; ++i) {
                angular.push_back(
                    circle(radius, 2 * std::numbers::pi * (i + .31) / count,
                           2 * std::numbers::pi / count));
                const double theta = std::numbers::pi * (i + .5) / count;
                cartesian.push_back(
                    circle(radius, theta, std::numbers::pi / count, true));
                cartesian.push_back(
                    circle(radius, -theta, std::numbers::pi / count, true));
            }
            const double expected = analyticCircleRate(radius);
            EXPECT_NEAR(logImFSaddleFamilyRate(referenceAction, reference(),
                                               angular, hbar),
                        expected, 2e-10);
            EXPECT_NEAR(logImFSaddleFamilyRate(referenceAction, reference(),
                                               cartesian, hbar),
                        expected, 2e-10);
        }
}

TEST(SaddleFamilyRate, PhaseCellCoverageAndSymmetryAreExplicit)
{
    const double radius = 1.3;
    const std::vector<SaddleFamilyPoint> cell{
        circle(radius, .2, 2 * std::numbers::pi / 8)};
    const double one =
        logImFSaddleFamilyRate(referenceAction, reference(), cell, hbar);
    EXPECT_NEAR(one, analyticCircleRate(radius) - std::log(8.), 2e-12);
    EXPECT_NEAR(
        logImFSaddleFamilyRate(referenceAction, reference(), cell, hbar, 8),
        analyticCircleRate(radius), 2e-12);
}

TEST(SaddleFamilyRate, RateRemainsLogarithmicBelowFloatingPointExponentialRange)
{
    auto first = circle(1.3, .2, 1), second = first;
    first.action = referenceAction + 10000;
    second.action = referenceAction + 20000;
    const double one =
        logImFSaddleFamilyRate(referenceAction, reference(), {first}, hbar);
    const double two = logImFSaddleFamilyRate(referenceAction, reference(),
                                              {first, second}, hbar);
    EXPECT_TRUE(std::isfinite(one));
    EXPECT_LT(one, -30000);
    EXPECT_DOUBLE_EQ(one, two);
}

TEST(SaddleFamilyRate, RefusesUnresolvedOrNonSaddleMeasuresAndSingularCharts)
{
    const auto ref = reference();
    const auto point = circle(1.3, .2, 1);
    auto bad = point;
    bad.fluctuations.inertia = {2, 0, 0};
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::domain_error);
    bad = point;
    bad.fluctuations.inertia = {0, 2, 0};
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::domain_error);
    bad = point;
    bad.fluctuations.unresolvedBorderEigenvalues = 1;
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::domain_error);
    bad = point;
    bad.fluctuations.logAbsNormalizedDet.reset();
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::domain_error);
    bad = point;
    bad.fluctuations.codimension = 2;
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::invalid_argument);
    bad = point;
    bad.fluctuations.duration *= 2;
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::invalid_argument);
    bad = point;
    bad.phaseJacobian = 0;
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::invalid_argument);
    bad = point;
    bad.quadratureWeight = -1;
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {bad}, hbar),
                 std::invalid_argument);
    auto badReference = ref;
    badReference.inertia = {2, 1, 0};
    EXPECT_THROW(
        logImFSaddleFamilyRate(referenceAction, badReference, {point}, hbar),
        std::domain_error);
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {}, hbar),
                 std::invalid_argument);
    EXPECT_THROW(logImFSaddleFamilyRate(referenceAction, ref, {point}, 0),
                 std::invalid_argument);
    const V n = V::Unit(3, 0), zero = V::Zero(3);
    EXPECT_THROW(phasePlaneJacobian(n, zero, 0, zero), std::domain_error);
    EXPECT_THROW(phasePlaneJacobian(2 * n, zero, 1, zero),
                 std::invalid_argument);
    EXPECT_THROW(phasePlaneJacobian(n, n, 1, zero), std::invalid_argument);
    EXPECT_DOUBLE_EQ(phasePlaneJacobian(n, zero, 1, V::Ones(3)), 1);
}
}  // namespace gpr::quantum
