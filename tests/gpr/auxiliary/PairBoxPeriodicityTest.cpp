// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// PairBox periodicity: a zero row is an open axis, so a slab takes the
// minimum image along x and y only; a full cell keeps the mi_cell path bit
// for bit; the explicit mask and the zero-row form agree.

#include <gtest/gtest.h>
#include <minimage.h>

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "gpr/auxiliary/MinImage.h"

namespace {

using gpr::geometry::PairBox;

TEST(PairBoxPeriodicity, ZeroRowsAreOpenAxes)
{
    const double slab[9] = {10.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0};
    EXPECT_EQ(gpr::geometry::cellPeriodicAxes(slab),
              (std::array<bool, 3>{true, true, false}));
    const PairBox box(slab);
    EXPECT_TRUE(box.periodic());
    EXPECT_EQ(box.periodicAxes(), (std::array<bool, 3>{true, true, false}));
    const double p[3] = {0.5, 0.5, 0.0};
    const double q[3] = {9.5, 7.5, 30.0};
    double dr[3];
    box.displacement(p, q, dr);
    EXPECT_DOUBLE_EQ(dr[0], -1.0);
    EXPECT_DOUBLE_EQ(dr[1], -1.0);
    // No image along the open axis however far apart.
    EXPECT_DOUBLE_EQ(dr[2], 30.0);
}

TEST(PairBoxPeriodicity, MaskMatchesTheZeroRowForm)
{
    // A slab cell with a vacuum row: the mask drops it.
    const double cell[9] = {10.0, 0.0, 0.0, 4.0, 8.0, 0.0, 0.0, 0.0, 12.0};
    const double zeroed[9] = {10.0, 0.0, 0.0, 4.0, 8.0, 0.0, 0.0, 0.0, 0.0};
    const PairBox masked(cell, {true, true, false});
    const PairBox rows(zeroed);
    for (const auto& q: {std::array<double, 3>{9.5, 7.5, 10.0},
                         std::array<double, 3>{-13.0, 21.0, -7.5},
                         std::array<double, 3>{5.0, 4.0, 6.0}}) {
        const double p[3] = {0.25, -0.5, 0.0};
        double a[3];
        double b[3];
        masked.displacement(p, q.data(), a);
        rows.displacement(p, q.data(), b);
        EXPECT_EQ(std::memcmp(a, b, sizeof a), 0);
        EXPECT_DOUBLE_EQ(a[2], q[2]);  // along z, untouched
    }
}

TEST(PairBoxPeriodicity, FullCellIsTheMiCellPathBitForBit)
{
    const double cell[9] = {8.0, 0.0, 0.0, 3.0, 7.0, 0.0, 1.0, -2.0, 9.0};
    const PairBox box(cell);
    const PairBox masked(cell, {true, true, true});
    EXPECT_EQ(box.periodicAxes(), (std::array<bool, 3>{true, true, true}));
    mi_cell raw{};
    ASSERT_EQ(minimage_cell_from_ase(cell, nullptr, &raw), 0);
    const double p[3] = {0.1, 0.2, 0.3};
    for (const auto& q: {std::array<double, 3>{7.9, 6.5, -8.2},
                         std::array<double, 3>{-9.0, 11.0, 30.0},
                         std::array<double, 3>{4.0, 3.5, 4.5}}) {
        double a[3];
        double b[3];
        double c[3];
        box.displacement(p, q.data(), a);
        masked.displacement(p, q.data(), b);
        ASSERT_EQ(minimage_displacement_euclidean(&raw, p, q.data(), c), 0);
        EXPECT_EQ(std::memcmp(a, c, sizeof a), 0);
        EXPECT_EQ(std::memcmp(b, c, sizeof b), 0);
    }
}

TEST(PairBoxPeriodicity, ZeroCellAndWire)
{
    const double zero[9] = {};
    const PairBox open(zero);
    EXPECT_FALSE(open.periodic());
    const double wire[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0};
    const PairBox box(wire);
    EXPECT_EQ(box.periodicAxes(), (std::array<bool, 3>{false, false, true}));
    const double p[3] = {0.0, 0.0, 0.0};
    const double q[3] = {20.0, -15.0, 5.0};
    double dr[3];
    box.displacement(p, q, dr);
    EXPECT_DOUBLE_EQ(dr[0], 20.0);
    EXPECT_DOUBLE_EQ(dr[1], -15.0);
    EXPECT_DOUBLE_EQ(dr[2], -1.0);
}

TEST(PairBoxPeriodicity, DependentPeriodicRowsAreRefused)
{
    const double parallel[9] = {4.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    EXPECT_THROW(PairBox{parallel}, std::invalid_argument);
}

// h_i / 2 over the periodic rows, h_i the part of row i orthogonal to the
// other periodic rows: L / 2 for a cube, 4 sin 60 / 2 for a 120 degree
// hexagonal cell, the in-plane spacing for a slab, zero off the MIC path.
TEST(PairBoxPeriodicity, UniqueImageRadiusIsHalfTheRowSpacing)
{
    const double cube[9] = {10.862, 0.0, 0.0, 0.0,   10.862,
                            0.0,    0.0, 0.0, 10.862};
    EXPECT_NEAR(gpr::geometry::uniqueImageRadius(cube), 5.431, 1e-12);
    const double hexagonal[9] = {4.0, 0.0, 0.0, -2.0, 2.0 * std::sqrt(3.0),
                                 0.0, 0.0, 0.0, 10.0};
    EXPECT_NEAR(gpr::geometry::uniqueImageRadius(hexagonal), std::sqrt(3.0),
                1e-12);
    const double slab[9] = {4.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0};
    EXPECT_NEAR(gpr::geometry::uniqueImageRadius(slab), 2.0, 1e-12);
    const double molecule[9] = {};
    EXPECT_EQ(gpr::geometry::uniqueImageRadius(molecule), 0.0);
    const double vacuum[9] = {25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0};
    EXPECT_EQ(gpr::geometry::uniqueImageRadius(vacuum), 0.0);
}

// The orthorhombic wrap PairSplineModel used to apply itself:
// component -= round(component / edge) * edge. minimage is that wrap
// off an exact half-edge. At a negative half-edge, std::round leaves
// the positive image and minimage_displacement_euclidean keeps the negative
// one; the squared length is the same.
void roundWrap(const double edge[3], const double p[3], const double q[3],
               double dr[3])
{
    for (int axis = 0; axis < 3; ++axis) {
        double raw = q[axis] - p[axis];
        raw -= std::round(raw / edge[axis]) * edge[axis];
        dr[axis] = raw;
    }
}

double norm2(const double dr[3])
{
    return dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
}

TEST(PairBoxPeriodicity, ReadmeOrthorhombicDistance)
{
    const mi_cell box = mi_cell_ortho(10.0, 10.0, 10.0);
    const double p[3] = {0.2, 0.0, 0.0};
    const double q[3] = {9.4, 0.0, 0.0};
    double out = 0.0;
    ASSERT_EQ(minimage_dist2(&box, p, q, &out), 0);
    EXPECT_NEAR(out, 0.64, 1e-12);
    const double cell[9] = {10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0};
    const PairBox wrapped(cell);
    double dr[3];
    wrapped.displacement(p, q, dr);
    EXPECT_NEAR(norm2(dr), 0.64, 1e-14);
}

TEST(PairBoxPeriodicity, OrthorhombicRoundAgreesOffTheHalfEdge)
{
    const double edge[3] = {4.0, 5.5, 3.0};
    const double cell[9] = {edge[0], 0.0, 0.0, 0.0,    edge[1],
                            0.0,     0.0, 0.0, edge[2]};
    const PairBox box(cell);
    const double p[3] = {0.1, -1.2, 2.7};
    const std::vector<std::array<double, 3>> queries = {
        {0.2, 0.3, 0.4},
        {3.9, 5.4, 2.95},
        {-8.3, 12.1, -7.4},
        {0.1 + 3.0 * edge[0], -1.2 - 2.0 * edge[1], 2.7 + edge[2]},
        {1.5, 0.4, 0.2},
    };
    for (const auto& q: queries) {
        double old_dr[3];
        double new_dr[3];
        roundWrap(edge, p, q.data(), old_dr);
        box.displacement(p, q.data(), new_dr);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(new_dr[axis], old_dr[axis], 1e-14);
    }
}

TEST(PairBoxPeriodicity, NegativeHalfEdgeKeepsMinimageAndTheSameLength)
{
    const double edge[3] = {10.0, 11.0, 12.0};
    const double cell[9] = {edge[0], 0.0, 0.0, 0.0,    edge[1],
                            0.0,     0.0, 0.0, edge[2]};
    const PairBox box(cell);
    const double p[3] = {0.0, 0.0, 0.0};
    const double q[3] = {5.0, -5.5, 6.0};
    double old_dr[3];
    double new_dr[3];
    roundWrap(edge, p, q, old_dr);
    box.displacement(p, q, new_dr);
    EXPECT_NEAR(norm2(new_dr), norm2(old_dr), 1e-14);
    EXPECT_NEAR(new_dr[0], -5.0, 1e-14);
    EXPECT_NEAR(new_dr[1], -5.5, 1e-14);
    EXPECT_NEAR(new_dr[2], -6.0, 1e-14);
    EXPECT_NEAR(old_dr[1], 5.5, 1e-14);
}

// Independent lattice search, the wrap gpridge used before minimage on a
// general cell: the integer image of least squared length.
void enumeratedImage(const double cell[9], const double p[3], const double q[3],
                     double dr[3])
{
    const Eigen::Vector3d a(cell[0], cell[1], cell[2]);
    const Eigen::Vector3d b(cell[3], cell[4], cell[5]);
    const Eigen::Vector3d c(cell[6], cell[7], cell[8]);
    const Eigen::Vector3d raw(q[0] - p[0], q[1] - p[1], q[2] - p[2]);
    double best = std::numeric_limits<double>::infinity();
    Eigen::Vector3d chosen = raw;
    for (int x = -8; x <= 8; ++x)
        for (int y = -8; y <= 8; ++y)
            for (int z = -8; z <= 8; ++z) {
                const Eigen::Vector3d image = raw + x * a + y * b + z * c;
                const double length = image.squaredNorm();
                if (length < best) {
                    best = length;
                    chosen = image;
                }
            }
    dr[0] = chosen.x();
    dr[1] = chosen.y();
    dr[2] = chosen.z();
}

TEST(PairBoxPeriodicity, TriclinicTiltedAndSmallCellsMatchEnumeration)
{
    const std::vector<std::array<double, 9>> cells = {
        {8.0, 0.0, 0.0, 3.0, 7.0, 0.0, 1.0, -2.0, 9.0},
        {2.0, 0.0, 0.0, 0.7, 2.5, 0.0, 0.3, 0.4, 3.0},
        {1.5, 0.2, 0.0, 0.0, 1.7, 0.1, 0.3, -0.2, 1.4},
    };
    const double p[3] = {0.05, -0.2, 0.15};
    const std::vector<std::array<double, 3>> queries = {
        {1.4, 0.9, -0.7},
        {-3.2, 4.1, 2.8},
        {0.05 + 2.2, -0.2 - 1.8, 0.15 + 3.1},
    };
    for (const auto& cell: cells) {
        const PairBox box(cell.data());
        for (const auto& q: queries) {
            double enumerated[3];
            double wrapped[3];
            enumeratedImage(cell.data(), p, q.data(), enumerated);
            box.displacement(p, q.data(), wrapped);
            EXPECT_NEAR(norm2(wrapped), norm2(enumerated), 1e-14);
            for (int axis = 0; axis < 3; ++axis)
                EXPECT_NEAR(wrapped[axis], enumerated[axis], 1e-14);
        }
    }
}

// Past that radius the nearest image changes and the displacement turns:
// two atoms a hair either side of L / 2 apart along x see opposite x.
TEST(PairBoxPeriodicity, DisplacementTurnsAtTheUniqueImageRadius)
{
    const double cube[9] = {10.862, 0.0, 0.0, 0.0,   10.862,
                            0.0,    0.0, 0.0, 10.862};
    const PairBox box(cube);
    const double r = gpr::geometry::uniqueImageRadius(cube);
    const Eigen::Vector3d p(0.0, 0.0, 0.0);
    const Eigen::Vector3d below =
        box.displacement(p, Eigen::Vector3d(r - 1e-6, 0.0, 0.0));
    const Eigen::Vector3d above =
        box.displacement(p, Eigen::Vector3d(r + 1e-6, 0.0, 0.0));
    EXPECT_GT(below.x(), 0.0);
    EXPECT_LT(above.x(), 0.0);
    EXPECT_NEAR(below.norm(), above.norm(), 1e-5);
}

}  // namespace
