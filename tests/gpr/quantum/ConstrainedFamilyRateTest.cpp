// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <numbers>

#include "gpr/quantum/ConstrainedFamilyRate.h"
#include "gpr/quantum/SaddleFamilyRate.h"

namespace gpr::quantum {
namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
constexpr double tau = 1.7, hbar = .3, kappa = .9;
gaussian::Segment segment(const M& k)
{
    gaussian::Segment s;
    s.L = 10 * M::Identity(3, 3);
    s.A = s.L + .5 * k;
    s.logDetL = 3 * std::log(10.);
    s.duration = tau;
    return s;
}
gaussian::TwistedTraceResult reference()
{
    const M k = (V(3) << 3, 4, 5).finished().asDiagonal();
    return gaussian::traceDeterminant({segment(k)}, M::Identity(3, 3));
}
gaussian::TwistedRestrictedResult transverse()
{
    const M k = (V(3) << 1, 1, -kappa).finished().asDiagonal();
    const M normals = M::Identity(3, 3).leftCols(2);
    return gaussian::restrictedTraceDeterminant({segment(k)}, M::Identity(3, 3),
                                                normals);
}
}  // namespace

TEST(ConstrainedFamilyRate,
     NativeMeasureNormalizationMatchesExactQuarticAcrossCrossover)
{
    constexpr double b = .8, base = 2.3, refAction = .4;
    const auto ref = reference();
    const auto fluct = transverse();
    for (double a: {-2., 0., 2.}) {
        for (bool logRadius: {false, true}) {
            constexpr int count = 2048;
            const double lo = logRadius ? -16. : 0.;
            const double hi = logRadius ? std::log(4.) : 4.;
            const double step = (hi - lo) / count;
            std::vector<ConstrainedFamilyPoint> points;
            for (int i = logRadius ? 0 : 1; i <= count; ++i) {
                const double x = lo + i * step, r = logRadius ? std::exp(x) : x;
                const double w =
                    step / 3 * (i == 0 || i == count ? 1 : (i % 2 ? 4 : 2));
                points.push_back({base + a * r * r + b * r * r * r * r,
                                  2 * std::numbers::pi * w,
                                  (logRadius ? 2. : 1.) * std::log(r), fluct});
            }
            const double radial = std::sqrt(std::numbers::pi * hbar / b) / 4 *
                                  std::exp(a * a / (4 * b * hbar)) *
                                  std::erfc(a / (2 * std::sqrt(b * hbar)));
            const double expected =
                std::log(2 * std::numbers::pi * radial / tau) -
                std::log(2 * std::numbers::pi * hbar) +
                .5 * std::log(60 / kappa) + (refAction - base) / hbar;
            EXPECT_NEAR(
                logImFConstrainedFamilyRate(refAction, ref, points, 2, hbar),
                expected, 2e-9);
        }
    }
}

TEST(ConstrainedFamilyRate, MovingPolarPlanesGiveRadiusAndRespectParameterUnits)
{
    for (double theta: {-.7, 0., 1.3})
        for (double r: {.001, 1., 100.}) {
            V n(3), m(3);
            n << -std::sin(theta), std::cos(theta), 0;
            m << std::cos(theta), std::sin(theta), 0;
            M normals(3, 2), derivative(3, 2);
            normals << n, m;
            derivative << -m, n;
            M targets = M::Zero(2, 2);
            targets(1, 0) = 1;
            const V point = r * m;
            EXPECT_NEAR(
                logConstraintFamilyJacobian(
                    normals, {M::Zero(3, 2), derivative}, targets, point),
                std::log(r), 1e-12);
            targets(1, 0) = 1e-200;
            EXPECT_NEAR(logConstraintFamilyJacobian(
                            normals, {M::Zero(3, 2), 1e200 * derivative},
                            targets, point),
                        std::log(r), 1e-12);
        }
}

TEST(ConstrainedFamilyRate, OneRetainedCoordinateMatchesPhaseOnlyContract)
{
    const M k = (V(3) << 2, 3, -kappa).finished().asDiagonal();
    const V normal = V::Unit(3, 0);
    const auto fluct = gaussian::restrictedTraceDeterminant(
        {segment(k)}, M::Identity(3, 3), normal);
    const std::vector<SaddleFamilyPoint> old{{2.3, .4, .7, fluct},
                                             {2.4, .6, .8, fluct}};
    const std::vector<ConstrainedFamilyPoint> general{
        {2.3, .4, std::log(.7), fluct}, {2.4, .6, std::log(.8), fluct}};
    EXPECT_NEAR(
        logImFConstrainedFamilyRate(.4, reference(), general, 1, hbar, 3),
        logImFSaddleFamilyRate(.4, reference(), old, hbar, 3), 1e-13);
    EXPECT_THROW(logImFSaddleFamilyRate(.4, reference(),
                                        {{2.3, 1, 1, transverse()}}, hbar),
                 std::invalid_argument);
}

TEST(ConstrainedFamilyRate,
     RejectsInconsistentDimensionsInertiaAndSingularCharts)
{
    const auto ref = reference();
    const ConstrainedFamilyPoint p{2.3, 1, 0, transverse()};
    EXPECT_THROW(logImFConstrainedFamilyRate(.4, ref, {p}, 1, hbar),
                 std::invalid_argument);
    EXPECT_THROW(logImFConstrainedFamilyRate(.4, ref, {p}, 0, hbar),
                 std::invalid_argument);
    auto bad = p;
    bad.fluctuations.inertia = {1, 0, 0};
    EXPECT_THROW(logImFConstrainedFamilyRate(.4, ref, {bad}, 2, hbar),
                 std::domain_error);
    bad = p;
    bad.fluctuations.unresolvedBorderEigenvalues = 1;
    EXPECT_THROW(logImFConstrainedFamilyRate(.4, ref, {bad}, 2, hbar),
                 std::domain_error);
    const M normals = M::Identity(3, 3).leftCols(2), zero = M::Zero(3, 2);
    EXPECT_THROW(logConstraintFamilyJacobian(normals, {zero, zero},
                                             M::Zero(2, 2), V::Zero(3)),
                 std::domain_error);
    EXPECT_THROW(logConstraintFamilyJacobian(normals, {normals, zero},
                                             M::Identity(2, 2), V::Zero(3)),
                 std::invalid_argument);
    EXPECT_THROW(logConstraintFamilyJacobian(2 * normals, {zero, zero},
                                             M::Identity(2, 2), V::Zero(3)),
                 std::invalid_argument);
}
}  // namespace gpr::quantum
