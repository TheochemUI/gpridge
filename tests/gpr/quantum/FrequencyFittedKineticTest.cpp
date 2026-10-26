// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <numbers>

#include "gpr/quantum/FrequencyFittedKinetic.h"
#include "gpr/quantum/GaussianTwistedTrace.h"
#include "gpr/quantum/HarmonicReference.h"
namespace gpr::quantum {
namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
constexpr auto fit = ReferenceDiscretization::FrequencyFittedKinetic;
M rotated(const V& diagonal)
{
    const M rotation =
        Eigen::AngleAxisd(.37, Eigen::Vector3d(1, 2, 3).normalized())
            .toRotationMatrix();
    return M(rotation * diagonal.asDiagonal() * rotation.transpose());
}
}  // namespace
TEST(FrequencyFittedKinetic, ExactUntwistedPositiveHarmonicTraceAtEveryMesh)
{
    const V lambda = (V(3) << .2, 4, 30).finished();
    const M k = rotated(lambda);
    for (double duration: {.7, 2.3})
        for (std::size_t n: {5, 8, 16, 32}) {
            const HarmonicReference reference(k, duration / n, fit);
            const auto link = reference.quadratic(k, k);
            const auto trace = gaussian::traceDeterminant(
                std::vector<gaussian::Segment>(n, link), M::Identity(3, 3));
            double exact = 0;
            for (double value: lambda)
                exact -=
                    std::log(2 * std::sinh(.5 * duration * std::sqrt(value)));
            EXPECT_NEAR(trace.logPositiveTrace(), exact, 2e-10);
            EXPECT_EQ(trace.inertia.negative, 0);
            EXPECT_EQ(trace.inertia.zero, 0);
        }
}
TEST(FrequencyFittedKinetic, ExactUnstableHarmonicDeterminantAndInertia)
{
    const V lambda = (V(3) << -4, 3, 11).finished();
    const M k = rotated(lambda);
    for (double duration: {1.17, 2.87, 3.53})
        for (std::size_t n: {5, 8, 16, 32}) {
            const auto link =
                HarmonicReference(k, duration / n, fit).quadratic(k, k);
            const auto trace = gaussian::traceDeterminant(
                std::vector<gaussian::Segment>(n, link), M::Identity(3, 3));
            ASSERT_TRUE(trace.logAbsNormalizedDet.has_value());
            const double exact =
                2 * (std::log(std::abs(2 * std::sin(duration))) +
                     std::log(2 * std::sinh(.5 * duration * std::sqrt(3.))) +
                     std::log(2 * std::sinh(.5 * duration * std::sqrt(11.))));
            EXPECT_NEAR(*trace.logAbsNormalizedDet, exact, 3e-10);
            EXPECT_EQ(trace.inertia.negative,
                      duration < std::numbers::pi ? 1 : 3);
            EXPECT_EQ(trace.inertia.zero, 0);
        }
}
TEST(FrequencyFittedKinetic,
     PreservesEveryConstantStationaryWellAndCentroidCurvature)
{
    const M k = (M(2, 2) << -1, 0, 0, 3).finished();
    const M physical = (M(2, 2) << 2, .6, .6, 7).finished();
    for (double h: {.1, .7, 1.4}) {
        const HarmonicReference reference(k, h, fit);
        for (double sign: {-1., 1.}) {
            const V well = (V(2) << sign, .25).finished();
            const auto result = reference.evaluate(well, well, {-1, V::Zero(2)},
                                                   {-1, V::Zero(2)});
            EXPECT_NEAR(result.action, -h, 1e-14);
            EXPECT_LT(result.leftGradient.norm() + result.rightGradient.norm(),
                      1e-14);
        }
        const auto quadratic = reference.quadratic(physical, physical);
        EXPECT_LT(
            ((quadratic.A + quadratic.rightEndpoint() - 2 * quadratic.L) / h -
             physical)
                .norm(),
            2e-13);
    }
    EXPECT_THROW(HarmonicReference(k, .1), std::invalid_argument);
}
TEST(FrequencyFittedKinetic, CrossoverHasNoPrimitiveMeshShift)
{
    const double omega = 2.0579097232, duration = 2 * std::numbers::pi / omega;
    const M k = (M(2, 2) << -omega * omega, 0, 0, 7).finished();
    for (std::size_t n: {5, 8, 16, 32}) {
        const double h = duration / n;
        const auto link = HarmonicReference(k, h, fit).quadratic(k, k);
        const M first = (link.A + link.rightEndpoint() -
                         2 * std::cos(2 * std::numbers::pi / n) * link.L) /
                        h;
        EXPECT_NEAR(first(0, 0), 0, 4e-13);
        const double primitive =
            4 * std::pow(std::sin(std::numbers::pi / n), 2) / (h * h) -
            omega * omega;
        EXPECT_LT(primitive, -1e-3);
    }
}
TEST(FrequencyFittedKinetic, OptimizerRetainsTheSameMeasuredQuadraticAction)
{
    const M k = (M(2, 2) << -1, 0, 0, 3).finished(),
            physical = (M(2, 2) << 2, .6, .6, 7).finished();
    const V center = (V(2) << 1, .25).finished();
    PathPotential potential;
    potential.evaluate = [&](const V& x) {
        const V delta = x - center;
        return PotentialEvaluation{.5 * delta.dot(physical * delta),
                                   V(physical * delta)};
    };
    potential.hessian = [&](const V&) { return physical; };
    PotentialPathOptions options;
    options.duration = 1.7;
    options.hbar = .8;
    options.harmonicReferenceHessian = k;
    options.referenceDiscretization = fit;
    options.retainQuadratic = true;
    const auto result = optimizePotentialPath(
        std::vector<V>(8, center), MassMetric(V::Ones(2), V::Zero(2)),
        potential, {M::Identity(2, 2), V::Zero(2)}, {}, options);
    ASSERT_TRUE(result.converged);
    EXPECT_TRUE(result.fullStationarityQualified);
    ASSERT_EQ(result.fluctuationSegments.size(), 8);
    const auto expected = HarmonicReference(k, options.duration / 8, fit)
                              .quadratic(physical, physical);
    for (const auto& link: result.fluctuationSegments) {
        EXPECT_LT((link.A - expected.A).norm(), 1e-13);
        EXPECT_LT((link.L - expected.L).norm(), 1e-13);
        EXPECT_DOUBLE_EQ(link.logDetL, expected.logDetL);
    }
}
TEST(FrequencyFittedKinetic, ResolvesTheFreeLimitAndRejectsUnrepresentedLinks)
{
    const auto free = frequencyFittedKinetic(M::Zero(2, 2), .3);
    EXPECT_LT((free.L - M::Identity(2, 2) / .3).norm(), 1e-14);
    EXPECT_NEAR(free.logDetL, -2 * std::log(.3), 1e-14);
    EXPECT_THROW(frequencyFittedKinetic(-M::Identity(2, 2), std::numbers::pi),
                 std::domain_error);
    EXPECT_THROW(frequencyFittedKinetic(M::Identity(1, 1) * 1e8, 1),
                 std::overflow_error);
    EXPECT_THROW(frequencyFittedKinetic(M::Identity(1, 1), 0),
                 std::invalid_argument);
}
}  // namespace gpr::quantum
