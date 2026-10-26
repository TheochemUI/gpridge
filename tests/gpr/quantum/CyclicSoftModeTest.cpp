// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <cmath>
#include <numbers>

#include "gpr/quantum/CyclicSoftMode.h"
#include "gpr/quantum/HarmonicReference.h"

namespace gpr::quantum {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
M curvature()
{
    return (M(2, 2) << -4, 0, 0, 9).finished();
}
PotentialEvaluation potential(const V& q)
{
    return {-2 * q[0] * q[0] + .35 * std::pow(q[0], 4) + 4.5 * q[1] * q[1] +
                .5 * q[0] * q[0] * q[1],
            (V(2) << -4 * q[0] + 1.4 * std::pow(q[0], 3) + q[0] * q[1],
             9 * q[1] + .5 * q[0] * q[0])
                .finished()};
}
}  // namespace
TEST(CyclicSoftMode, CoupledQuarticEliminatesBothBathHarmonics)
{
    const double h = .4;
    const std::size_t n = 8;
    const HarmonicReference reference(M::Zero(2, 2), h);
    const auto link = reference.quadratic(curvature(), curvature());
    const auto result =
        cyclicQuarticReduction(link, n, (V(2) << 0, 1).finished(), 8.4);
    const double omega1 =
        4 * std::pow(std::sin(std::numbers::pi / n), 2) / (h * h);
    const double omega2 =
        4 * std::pow(std::sin(2 * std::numbers::pi / n), 2) / (h * h);
    const double a = (omega1 - 4) / 4,
                 b = 8.4 / 64 - 1. / (32 * 9) - 1. / (64 * (9 + omega2));
    EXPECT_NEAR(result.quadraticCoefficient, a, 2e-14);
    EXPECT_NEAR(result.quarticCoefficient, b, 2e-14);
    ASSERT_TRUE(result.positiveAmplitude.has_value());
    EXPECT_NEAR(*result.positiveAmplitude, std::sqrt(-a / (2 * b)), 2e-13);
    EXPECT_NEAR(*result.actionChange, -double(n) * h * a * a / (4 * b), 2e-14);
    EXPECT_NEAR(result.centroidResponse[1], -1. / 36, 2e-14);
    EXPECT_NEAR(result.secondHarmonicResponse[1], -1. / (4 * (9 + omega2)),
                2e-14);
    for (double phase: {0., .17, .77}) {
        const auto path = cyclicQuarticSeed(result, phase);
        ASSERT_EQ(path.size(), n);
        double action = 0;
        for (std::size_t j = 0; j < n; ++j)
            action +=
                reference
                    .evaluate(path[j], path[(j + 1) % n], potential(path[j]),
                              potential(path[(j + 1) % n]))
                    .action;
        EXPECT_NEAR(action, *result.actionChange, 3e-13);
        // The bath derivative vanishes for the eliminated centroid and second
        // harmonic.
        for (std::size_t j = 0; j < n; ++j) {
            const auto prev = (j + n - 1) % n, next = (j + 1) % n;
            const double residual =
                (2 * path[j][1] - path[prev][1] - path[next][1]) / (h * h) +
                potential(path[j]).gradient[1];
            EXPECT_NEAR(residual, 0, 3e-13);
        }
    }
}
TEST(CyclicSoftMode, ExactReferenceMatchesAnIndependentDenseCyclicElimination)
{
    const std::size_t n = 8;
    const double h = .4;
    const M bath = (M(2, 2) << 0, 0, 0, 9).finished();
    const auto link =
        HarmonicReference(bath, h).quadratic(curvature(), curvature());
    const V cubic = (V(2) << .3, 1).finished();
    const auto result = cyclicQuarticReduction(link, n, cubic, 8.4);
    M dense = M::Zero(2 * n, 2 * n);
    V forcing(2 * n);
    for (std::size_t j = 0; j < n; ++j) {
        const auto next = (j + 1) % n;
        dense.block<2, 2>(2 * j, 2 * j) += link.A + link.rightEndpoint();
        dense.block<2, 2>(2 * j, 2 * next) -= link.L;
        dense.block<2, 2>(2 * next, 2 * j) -= link.L.transpose();
        forcing.segment<2>(2 * j) =
            .5 * h * std::pow(std::cos(2 * std::numbers::pi * j / n), 2) *
            cubic;
    }
    const V shift = -dense.ldlt().solve(forcing);
    ASSERT_LT((dense * shift + forcing).norm(), 2e-14);
    const double coefficient = 8.4 / 64 + .5 * forcing.dot(shift) / (n * h);
    EXPECT_NEAR(result.quarticCoefficient, coefficient, 2e-14);
    for (std::size_t j = 0; j < n; ++j) {
        const V predicted =
            result.centroidResponse + std::cos(4 * std::numbers::pi * j / n) *
                                          result.secondHarmonicResponse;
        EXPECT_LT((predicted - shift.segment<2>(2 * j)).norm(), 3e-14);
    }
}
TEST(CyclicSoftMode, RotatedMassCoordinatesHaveIdenticalReducedAction)
{
    const double theta = .31;
    M rotation(2, 2);
    rotation << std::cos(theta), -std::sin(theta), std::sin(theta),
        std::cos(theta);
    const M bath = (M(2, 2) << 0, 0, 0, 9).finished();
    const V cubic = (V(2) << .3, 1).finished();
    const auto original = cyclicQuarticReduction(
        HarmonicReference(bath, .4).quadratic(curvature(), curvature()), 8,
        cubic, 8.4);
    const M rotated = rotation * curvature() * rotation.transpose();
    const auto result = cyclicQuarticReduction(
        HarmonicReference(rotation * bath * rotation.transpose(), .4)
            .quadratic(rotated, rotated),
        8, rotation * cubic, 8.4);
    EXPECT_NEAR(result.quadraticCoefficient, original.quadraticCoefficient,
                2e-14);
    EXPECT_NEAR(result.quarticCoefficient, original.quarticCoefficient, 2e-14);
    EXPECT_NEAR(
        std::abs(result.mode.direction.dot(rotation * original.mode.direction)),
        1, 2e-14);
    EXPECT_LT(
        (result.centroidResponse - rotation * original.centroidResponse).norm(),
        2e-14);
    EXPECT_LT((result.secondHarmonicResponse -
               rotation * original.secondHarmonicResponse)
                  .norm(),
              2e-14);
}
TEST(CyclicSoftMode, AboveCrossoverSuppliesNoNonzeroSeed)
{
    const auto link = HarmonicReference(M::Zero(2, 2), .3)
                          .quadratic(curvature(), curvature());
    const auto result =
        cyclicQuarticReduction(link, 8, (V(2) << 0, 1).finished(), 8.4);
    EXPECT_GT(result.quadraticCoefficient, 0);
    EXPECT_FALSE(result.positiveAmplitude);
    EXPECT_FALSE(result.actionChange);
    EXPECT_THROW(cyclicQuarticSeed(result), std::invalid_argument);
}
TEST(CyclicSoftMode, AliasingDegeneracyAndUnstableResponsesAreRefused)
{
    const auto link = HarmonicReference(M::Zero(2, 2), .4)
                          .quadratic(curvature(), curvature());
    EXPECT_THROW(cyclicSoftMode(link, 4), std::invalid_argument);
    EXPECT_THROW(cyclicQuarticReduction(link, 8, V::Zero(2), -1),
                 std::invalid_argument);
    const M degenerate = -4 * M::Identity(2, 2);
    EXPECT_THROW(cyclicSoftMode(HarmonicReference(M::Zero(2, 2), .4)
                                    .quadratic(degenerate, degenerate),
                                8),
                 std::invalid_argument);
    EXPECT_THROW(cyclicSoftMode(HarmonicReference(M::Zero(2, 2), 2)
                                    .quadratic(curvature(), curvature()),
                                8),
                 std::invalid_argument);
    EXPECT_THROW(cyclicQuarticReduction(link, 8, V::Zero(3), 8.4),
                 std::invalid_argument);
}
}  // namespace gpr::quantum
