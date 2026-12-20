// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Coverage of a straight step by the union of trust balls. A step that leaves
// one ball, crosses the gap to a disjoint one and ends inside it has a trusted
// end point and an untrusted path; the end point alone cannot tell.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "../../../gpr/optimization/TrustRegionSegment.h"

namespace {

using gpr::optim::detail::maxAtomDisplacement;
using gpr::optim::detail::trustCoveredFraction;

Eigen::MatrixXd rowsOf(std::initializer_list<std::initializer_list<double>> r)
{
    const Eigen::Index n = static_cast<Eigen::Index>(r.size());
    const Eigen::Index d = static_cast<Eigen::Index>(r.begin()->size());
    Eigen::MatrixXd m(n, d);
    Eigen::Index i = 0;
    for (const auto& row: r) {
        Eigen::Index j = 0;
        for (const double v: row)
            m(i, j++) = v;
        ++i;
    }
    return m;
}

Eigen::VectorXd vec(std::initializer_list<double> v)
{
    Eigen::VectorXd out(static_cast<Eigen::Index>(v.size()));
    Eigen::Index i = 0;
    for (const double x: v)
        out(i++) = x;
    return out;
}

double minDistance(const Eigen::MatrixXd& centers, const Eigen::VectorXd& x)
{
    double best = std::numeric_limits<double>::infinity();
    for (Eigen::Index r = 0; r < centers.rows(); ++r) {
        best =
            std::min(best, maxAtomDisplacement(x - centers.row(r).transpose()));
    }
    return best;
}

TEST(TrustRegionSegmentTest, EndpointInsideOneBallDoesNotCoverTheGap)
{
    const Eigen::MatrixXd centers = rowsOf({{0.0, 0.0, 0.0}, {3.0, 0.0, 0.0}});
    const Eigen::VectorXd from = vec({0.5, 0.0, 0.0});
    const Eigen::VectorXd to = vec({2.5, 0.0, 0.0});
    const double radius = 1.0;

    // Both ends are trusted, which is all the end-point test looks at.
    ASSERT_LT(minDistance(centers, from), radius);
    ASSERT_LT(minDistance(centers, to), radius);
    // The segment leaves the first ball at x = 1 and re-enters the second at
    // x = 2: the first uncovered point is s = (1 - 0.5) / 2.
    EXPECT_NEAR(trustCoveredFraction(centers, from, to, radius), 0.25, 1.0e-12);
    // The reverse direction leaves the second ball first.
    EXPECT_NEAR(trustCoveredFraction(centers, to, from, radius), 0.25, 1.0e-12);
}

TEST(TrustRegionSegmentTest, OverlappingBallsCoverTheWholeSegment)
{
    const Eigen::MatrixXd centers = rowsOf({{0.0, 0.0, 0.0}, {1.5, 0.0, 0.0}});
    EXPECT_EQ(trustCoveredFraction(centers, vec({0.5, 0.0, 0.0}),
                                   vec({2.0, 0.0, 0.0}), 1.0),
              1.0);
}

TEST(TrustRegionSegmentTest, TouchingBallsJoinAndANarrowGapDoesNot)
{
    const Eigen::VectorXd from = vec({-0.5, 0.0, 0.0});
    const Eigen::VectorXd to = vec({2.5, 0.0, 0.0});
    EXPECT_EQ(trustCoveredFraction(rowsOf({{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}}),
                                   from, to, 1.0),
              1.0);
    // A gap of 1e-4 is a gap: the first ball ends at x = 1, s = 0.5.
    EXPECT_NEAR(
        trustCoveredFraction(rowsOf({{0.0, 0.0, 0.0}, {2.0001, 0.0, 0.0}}),
                             from, to, 1.0),
        0.5, 1.0e-12);
}

TEST(TrustRegionSegmentTest, BallIsPerAtomNotOneEuclideanBallOverAllCoordinates)
{
    // Two atoms. The ball is the product of one ball per atom, so the second
    // atom leaving its ball ends the coverage even though the combined
    // displacement is shorter than the radius times sqrt(2).
    const Eigen::MatrixXd centers = rowsOf({{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}});
    const double covered =
        trustCoveredFraction(centers, Eigen::VectorXd::Zero(6),
                             vec({0.5, 0.0, 0.0, 2.0, 0.0, 0.0}), 1.0);
    EXPECT_NEAR(covered, 0.5, 1.0e-12);
}

TEST(TrustRegionSegmentTest, ShortCoordinateTailIsItsOwnGroup)
{
    const Eigen::MatrixXd centers = rowsOf({{0.0, 0.0, 0.0, 0.0}});
    const double covered = trustCoveredFraction(
        centers, Eigen::VectorXd::Zero(4), vec({0.2, 0.0, 0.0, 3.0}), 1.0);
    EXPECT_NEAR(covered, 1.0 / 3.0, 1.0e-12);
}

TEST(TrustRegionSegmentTest, ZeroStepAndAnUncoveredStartPoint)
{
    const Eigen::MatrixXd centers = rowsOf({{0.0, 0.0, 0.0}});
    const Eigen::VectorXd inside = vec({0.5, 0.0, 0.0});
    const Eigen::VectorXd outside = vec({4.0, 0.0, 0.0});
    EXPECT_EQ(trustCoveredFraction(centers, inside, inside, 1.0), 1.0);
    EXPECT_EQ(trustCoveredFraction(centers, outside, outside, 1.0), 0.0);
    EXPECT_EQ(trustCoveredFraction(centers, outside, inside, 1.0), 0.0);
}

TEST(TrustRegionSegmentTest, MatchesDenseSamplingOnRandomGeometries)
{
    // Each ball meets the line in one interval, so the union's first
    // uncovered parameter is exact. Sampling the segment at a spacing h must
    // therefore find no covered-claimed sample outside the union, and the
    // first sample outside it can lie at most one spacing past the claim.
    std::mt19937 rng(20260101);
    std::uniform_real_distribution<double> coord(-1.5, 1.5);
    const double radius = 0.6;
    const int samples = 40000;
    const double h = 1.0 / samples;
    int partial = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const Eigen::Index n_coords = (trial % 3 == 0)   ? 6
                                      : (trial % 3 == 1) ? 4
                                                         : 3;
        const Eigen::Index n_rows = 1 + trial % 4;
        Eigen::MatrixXd centers(n_rows, n_coords);
        for (Eigen::Index i = 0; i < centers.size(); ++i) {
            centers.data()[i] = coord(rng);
        }
        Eigen::VectorXd from(n_coords);
        Eigen::VectorXd to(n_coords);
        for (Eigen::Index i = 0; i < n_coords; ++i) {
            from(i) = coord(rng);
            to(i) = coord(rng);
        }
        const double covered = trustCoveredFraction(centers, from, to, radius);
        ASSERT_GE(covered, 0.0);
        ASSERT_LE(covered, 1.0);

        double first_outside = 1.0 + h;
        for (int k = 0; k <= samples; ++k) {
            const double s = k * h;
            const Eigen::VectorXd x = from + s * (to - from);
            if (minDistance(centers, x) > radius + 1.0e-12) {
                first_outside = s;
                break;
            }
        }
        if (covered >= 1.0) {
            EXPECT_GT(first_outside, 1.0) << "trial " << trial;
        } else {
            ++partial;
            EXPECT_LE(covered, first_outside + 1.0e-9) << "trial " << trial;
            EXPECT_LE(first_outside, covered + h + 1.0e-9) << "trial " << trial;
        }
    }
    EXPECT_GT(partial, 5);
}

// std::max(0, NaN) is 0 and std::min(1, NaN) is 1, so a non-finite center,
// endpoint or radius used to cover the whole segment and a NaN atom used to
// report a zero displacement. The trust set is the union of finite balls
// (docs/orgmode/howto/minimize.org): a point that is not in that union has
// covered fraction 0, and a non-finite atom displacement is not finite.
TEST(TrustRegionSegmentTest, NonFiniteGeometryIsOutsideTheTrustUnion)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::VectorXd from = vec({0.0, 0.0, 0.0});
    const Eigen::VectorXd to = vec({4.0, 0.0, 0.0});
    const Eigen::MatrixXd origin = rowsOf({{0.0, 0.0, 0.0}});

    EXPECT_EQ(trustCoveredFraction(rowsOf({{nan, 0.0, 0.0}}), from, to, 1.0),
              0.0);
    EXPECT_EQ(trustCoveredFraction(rowsOf({{inf, 0.0, 0.0}}), from, to, 1.0),
              0.0);
    // The origin ball covers s in [0, 0.25]. A NaN row must not extend it.
    EXPECT_NEAR(trustCoveredFraction(rowsOf({{0.0, 0.0, 0.0}, {nan, 0.0, 0.0}}),
                                     from, to, 1.0),
                0.25, 1.0e-12);
    EXPECT_NEAR(trustCoveredFraction(origin, from, to, 1.0), 0.25, 1.0e-12);

    Eigen::VectorXd to_nan = to;
    to_nan(1) = nan;
    EXPECT_EQ(trustCoveredFraction(origin, from, to_nan, 1.0), 0.0);
    EXPECT_EQ(trustCoveredFraction(origin, from, to, nan), 0.0);

    EXPECT_TRUE(std::isinf(maxAtomDisplacement(vec({nan, 0.0, 0.0}))));
    // The finite atom is 3; dropping the NaN atom would report 3.
    EXPECT_TRUE(
        std::isinf(maxAtomDisplacement(vec({nan, 0.0, 0.0, 3.0, 0.0, 0.0}))));
    EXPECT_EQ(maxAtomDisplacement(vec({2.0, 0.0, 0.0})), 2.0);
    EXPECT_TRUE(std::isinf(maxAtomDisplacement(vec({inf, 0.0, 0.0}))));
}

TEST(TrustRegionSegmentTest,
     InfiniteNegativeRadiusAndMismatchedDimensionsAreZero)
{
    const double inf = std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd origin = rowsOf({{0.0, 0.0, 0.0}});
    const Eigen::VectorXd inside = vec({0.5, 0.0, 0.0});
    const Eigen::VectorXd to = vec({1.5, 0.0, 0.0});

    EXPECT_EQ(trustCoveredFraction(origin, inside, inside, inf), 0.0);
    EXPECT_EQ(trustCoveredFraction(origin, inside, to, inf), 0.0);
    EXPECT_EQ(trustCoveredFraction(origin, inside, inside, -inf), 0.0);
    EXPECT_EQ(trustCoveredFraction(origin, inside, inside, -1.0), 0.0);
    EXPECT_EQ(trustCoveredFraction(origin, inside, to, -1.0), 0.0);

    // Mismatched dimensions fail closed instead of reading past the end.
    EXPECT_EQ(trustCoveredFraction(rowsOf({{0.0, 0.0}}), inside, to, 1.0), 0.0);
    EXPECT_EQ(trustCoveredFraction(origin, vec({0.0, 0.0}), to, 1.0), 0.0);
}

TEST(TrustRegionSegmentTest, ExteriorPointOneUlpOutsideLargeRadiusIsRejected)
{
    // ||u||^2 - R^2 cancels to zero one ulp outside R = 1e8, which used to
    // classify exterior stationary points as inside the trust ball.
    const double radius = 1.0e8;
    const double outside =
        std::nextafter(radius, std::numeric_limits<double>::infinity());
    const Eigen::MatrixXd origin = rowsOf({{0.0, 0.0, 0.0}});
    const Eigen::VectorXd point = vec({outside, 0.0, 0.0});
    EXPECT_EQ(trustCoveredFraction(origin, point, point, radius), 0.0);
    EXPECT_EQ(trustCoveredFraction(origin, vec({radius, 0.0, 0.0}),
                                   vec({radius, 0.0, 0.0}), radius),
              1.0);
}

}  // namespace
