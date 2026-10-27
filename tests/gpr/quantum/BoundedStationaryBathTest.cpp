// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <numbers>

#include "gpr/quantum/CyclicSoftMode.h"
#include "gpr/quantum/HarmonicReference.h"
namespace gpr::quantum {
namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
}  // namespace
TEST(BoundedStationaryBath, CurvedReactionCannotCreateAnOversizedBath)
{
    const M h = (V(3) << -4, 1, 25).finished().asDiagonal();
    const M positive = (V(3) << 0, 1, 25).finished().asDiagonal();
    const V r = (V(3) << 1, 1.5, 0).finished();
    const M bath = boundedStationaryBathReference(h, M(r));
    const M expected = (V(3) << 0, 0, 25).finished().asDiagonal();
    EXPECT_LT((bath - expected).norm(), 2e-13);
    EXPECT_LT((bath * r).norm(), 2e-13);
    EXPECT_GE(Eigen::SelfAdjointEigenSolver<M>(bath).eigenvalues().minCoeff(),
              -2e-13);
    EXPECT_GE(Eigen::SelfAdjointEigenSolver<M>(positive - bath)
                  .eigenvalues()
                  .minCoeff(),
              -2e-13);
    const M schur = stationaryBathReference(h, M(r));
    EXPECT_LT(Eigen::SelfAdjointEigenSolver<M>(positive - schur)
                  .eigenvalues()
                  .minCoeff(),
              -1);
}
TEST(BoundedStationaryBath, FundamentalUnstableModeHasPrimitiveCrossover)
{
    const M h = (V(3) << -4, 1, 25).finished().asDiagonal();
    const V r = (V(3) << 1, 1.5, 0).finished();
    const M bath = boundedStationaryBathReference(h, M(r));
    for (std::size_t n: {8, 16, 32}) {
        const double duration = 3.2, step = duration / n;
        const auto mode =
            cyclicSoftMode(HarmonicReference(bath, step).quadratic(h, h), n);
        const double expected =
            4 * std::pow(std::sin(std::numbers::pi / n), 2) / (step * step) - 4;
        EXPECT_NEAR(mode.fundamentalCurvature, expected, 3e-12);
        EXPECT_NEAR(std::abs(mode.direction[0]), 1, 2e-14);
        EXPECT_LT((bath * mode.direction).norm(), 2e-13);
    }
}
TEST(BoundedStationaryBath, SpanAndCoordinateChangesPreserveTheBoundedOperator)
{
    const M h = (V(3) << -4, 1, 25).finished().asDiagonal();
    M span(3, 2);
    span << 1, 1, 1.5, 0, 0, 0;
    M change(2, 2);
    change << 2, .3, -.4, 1;
    const double angle = .37;
    M q = M::Identity(3, 3);
    q(0, 0) = q(2, 2) = std::cos(angle);
    q(0, 2) = -std::sin(angle);
    q(2, 0) = std::sin(angle);
    const M original = boundedStationaryBathReference(h, span);
    EXPECT_LT(
        (boundedStationaryBathReference(h, span * change) - original).norm(),
        2e-13);
    EXPECT_LT((boundedStationaryBathReference(q * h * q.transpose(), q * span) -
               q * original * q.transpose())
                  .norm(),
              2e-12);
    const M pure = (V(3) << 1, 0, 0).finished();
    const M positive = (V(3) << 0, 1, 25).finished().asDiagonal();
    EXPECT_LT((boundedStationaryBathReference(h, pure) - positive).norm(),
              2e-13);
}
TEST(BoundedStationaryBath, PhysicalWellsAreStationaryForEveryMesh)
{
    const double coupling = 1.5, omega2 = 9;
    M h = M::Zero(3, 3);
    h.topLeftCorner<2, 2>() << -4 + omega2 * coupling * coupling,
        -omega2 * coupling, -omega2 * coupling, omega2;
    h(2, 2) = 100;
    const V r = (V(3) << 1, coupling, 0).finished();
    const M bath = boundedStationaryBathReference(h, M(r));
    for (double step: {.1, .4, 1.})
        for (double sign: {-1., 1.}) {
            const V point = sign * r;
            const auto link =
                HarmonicReference(bath, step)
                    .evaluate(point, point, {0, V::Zero(3)}, {0, V::Zero(3)});
            EXPECT_LT((link.leftGradient + link.rightGradient).norm(), 2e-12);
            EXPECT_NEAR(link.action, 0, 2e-12);
        }
}
}  // namespace gpr::quantum
