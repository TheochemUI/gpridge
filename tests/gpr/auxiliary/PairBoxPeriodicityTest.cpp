// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// PairBox periodicity: a zero row is an open axis, so a slab takes the
// minimum image along x and y only; a full cell keeps the mi_cell path bit
// for bit; the explicit mask and the zero-row form agree.

#include <gtest/gtest.h>
#include <minimage.h>

#include <array>
#include <cstring>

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
    ASSERT_EQ(mi_cell_from_ase(cell, nullptr, &raw), 0);
    const double p[3] = {0.1, 0.2, 0.3};
    for (const auto& q: {std::array<double, 3>{7.9, 6.5, -8.2},
                         std::array<double, 3>{-9.0, 11.0, 30.0},
                         std::array<double, 3>{4.0, 3.5, 4.5}}) {
        double a[3];
        double b[3];
        double c[3];
        box.displacement(p, q.data(), a);
        masked.displacement(p, q.data(), b);
        ASSERT_EQ(mi_displacement_euclidean(&raw, p, q.data(), c), 0);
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

}  // namespace
