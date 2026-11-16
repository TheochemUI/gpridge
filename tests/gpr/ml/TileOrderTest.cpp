// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "../../../gpr/ml/PermutationUtils.h"
#include "../../../gpr/ml/TileOrder.h"

namespace gpr {
namespace tests {
namespace {

Eigen::MatrixXd grid(int side, int dim)
{
    int count = 1;
    for (int d = 0; d < dim; ++d)
        count *= side;
    Eigen::MatrixXd points(count, dim);
    for (int i = 0; i < count; ++i) {
        int rest = i;
        for (int d = 0; d < dim; ++d) {
            points(i, d) = rest % side;
            rest /= side;
        }
    }
    return points;
}

bool isPermutation(const std::vector<Eigen::Index>& order, Eigen::Index n)
{
    std::vector<Eigen::Index> sorted = order;
    std::sort(sorted.begin(), sorted.end());
    std::vector<Eigen::Index> expected(static_cast<std::size_t>(n));
    std::iota(expected.begin(), expected.end(), Eigen::Index{0});
    return sorted == expected;
}

// Consecutive cells of a Hilbert or Peano walk over a full grid share a face.
void expectFaceAdjacentWalk(const Eigen::MatrixXd& points,
                            const std::vector<Eigen::Index>& order)
{
    ASSERT_TRUE(isPermutation(order, points.rows()));
    for (std::size_t k = 1; k < order.size(); ++k) {
        const double step =
            (points.row(order[k]) - points.row(order[k - 1])).cwiseAbs().sum();
        EXPECT_EQ(step, 1.0) << "step " << k;
    }
}

}  // namespace

TEST(TileOrderTest, NaturalIsInsertionOrder)
{
    const Eigen::MatrixXd points = grid(3, 2);
    const auto order = spaceFillingOrder(points, TileOrderCurve::Natural);
    for (std::size_t k = 0; k < order.size(); ++k)
        EXPECT_EQ(order[k], static_cast<Eigen::Index>(k));
}

TEST(TileOrderTest, HilbertWalksTheTwoAndThreeDimensionalGrids)
{
    expectFaceAdjacentWalk(grid(4, 2),
                           spaceFillingOrder(grid(4, 2), TileOrderCurve::Hilbert));
    expectFaceAdjacentWalk(grid(4, 3),
                           spaceFillingOrder(grid(4, 3), TileOrderCurve::Hilbert));
}

TEST(TileOrderTest, PeanoWalksTheTernaryGrid)
{
    expectFaceAdjacentWalk(grid(9, 2),
                           spaceFillingOrder(grid(9, 2), TileOrderCurve::Peano));
    expectFaceAdjacentWalk(grid(3, 3),
                           spaceFillingOrder(grid(3, 3), TileOrderCurve::Peano));
}

TEST(TileOrderTest, MortonInterleavesTheFirstAxisAboveTheSecond)
{
    Eigen::MatrixXd points(4, 2);
    points << 1, 1, 1, 0, 0, 1, 0, 0;
    const auto order = spaceFillingOrder(points, TileOrderCurve::Morton);
    const std::vector<Eigen::Index> expected{3, 2, 1, 0};
    EXPECT_EQ(order, expected);
}

TEST(TileOrderTest, PointsInsideOneCorrelationLengthKeepInsertionOrder)
{
    Eigen::MatrixXd points(4, 3);
    points << 0.9, 0.1, 0.5, 0.2, 0.8, 0.3, 0.0, 0.0, 0.0, 0.7, 0.4, 0.95;
    for (const TileOrderCurve curve:
         {TileOrderCurve::Hilbert, TileOrderCurve::Morton,
          TileOrderCurve::Peano}) {
        const auto order = spaceFillingOrder(points, curve);
        const std::vector<Eigen::Index> expected{0, 1, 2, 3};
        EXPECT_EQ(order, expected) << tileOrderCurveName(curve);
    }
}

TEST(TileOrderTest, OneUnitOfTheMetricSeparatesCells)
{
    Eigen::MatrixXd points(2, 1);
    points << 1.0, 0.0;
    for (const TileOrderCurve curve:
         {TileOrderCurve::Hilbert, TileOrderCurve::Morton,
          TileOrderCurve::Peano}) {
        const auto order = spaceFillingOrder(points, curve);
        const std::vector<Eigen::Index> expected{1, 0};
        EXPECT_EQ(order, expected) << tileOrderCurveName(curve);
    }
}

TEST(TileOrderTest, NonFiniteCoordinatesKeepInsertionOrder)
{
    Eigen::MatrixXd points(3, 2);
    points << 3, 1, std::nan(""), 0, 0, 0;
    const auto order = spaceFillingOrder(points, TileOrderCurve::Hilbert);
    const std::vector<Eigen::Index> expected{0, 1, 2};
    EXPECT_EQ(order, expected);
}

TEST(TileOrderTest, CurveNamesRoundTrip)
{
    for (const TileOrderCurve curve:
         {TileOrderCurve::Natural, TileOrderCurve::Hilbert,
          TileOrderCurve::Morton, TileOrderCurve::Peano}) {
        TileOrderCurve parsed = TileOrderCurve::Natural;
        ASSERT_TRUE(parseTileOrderCurve(tileOrderCurveName(curve), parsed));
        EXPECT_EQ(parsed, curve);
    }
    TileOrderCurve unchanged = TileOrderCurve::Peano;
    EXPECT_FALSE(parseTileOrderCurve("zorder", unchanged));
    EXPECT_EQ(unchanged, TileOrderCurve::Peano);
}

TEST(TileOrderTest, TiledPermutationVisitsGeometriesInTileOrder)
{
    // Three geometries, an energy channel and two gradient channels.
    Eigen::VectorXd channels(9);
    channels << 0, 0, 0, 1, 1, 1, 2, 2, 2;
    const std::vector<Eigen::Index> tiles{2, 0, 1};
    const StructuredPermutation p =
        buildObservationTiledPermutation(channels, tiles);
    const std::vector<Index_t> expected{2, 5, 8, 0, 3, 6, 1, 4, 7};
    EXPECT_EQ(p.perm, expected);
    for (std::size_t i = 0; i < p.perm.size(); ++i)
        EXPECT_EQ(p.inv_perm[p.perm[i]], static_cast<Index_t>(i));

    const StructuredPermutation natural =
        buildObservationTiledPermutation(channels);
    const std::vector<Eigen::Index> repeated{0, 0, 1};
    EXPECT_EQ(buildObservationTiledPermutation(channels, repeated).perm,
              natural.perm);
}

}  // namespace tests
}  // namespace gpr
