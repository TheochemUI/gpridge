// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The LP64 index decision of Lp64Limits.h on synthetic descriptors. Nothing
// here allocates a distributed array or calls ScaLAPACK, so the orders that
// overflow 32-bit offsets (n = 100000 on four processes) are checked without
// 2^31 entries of memory.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>

#include "../../../gpr/linalg/Lp64Limits.h"

namespace {

using gpr::linalg::blockCyclicLocalExtent;
using gpr::linalg::exceedsLp64;
using gpr::linalg::kLp64IndexLimit;
using gpr::linalg::largestLocalEntries;

/// Descriptor fields as descinit_ stores them; the context is irrelevant.
std::array<int, 9> descriptor(int m, int n, int mb, int nb, int rsrc, int csrc,
                              int lld)
{
    return {1, 0, m, n, mb, nb, rsrc, csrc, lld};
}

/// Owned count by enumeration: block b sits on process (b + isrc) mod p.
std::int64_t ownedByEnumeration(int n, int nb, int iproc, int isrc, int p)
{
    std::int64_t count = 0;
    for (int i = 0; i < n; ++i)
        if ((i / nb + isrc) % p == iproc) ++count;
    return count;
}

TEST(Lp64LimitsTest, LocalExtentMatchesOwnerEnumeration)
{
    for (const int nb: {1, 3, 7, 64})
        for (int p = 1; p <= 5; ++p)
            for (int isrc = 0; isrc < p; ++isrc)
                for (int iproc = 0; iproc < p; ++iproc)
                    for (int n = 0; n <= 300; n += 7) {
                        SCOPED_TRACE(::testing::Message()
                                     << "n=" << n << " nb=" << nb << " p=" << p
                                     << " isrc=" << isrc << " iproc=" << iproc);
                        EXPECT_EQ(blockCyclicLocalExtent(n, nb, iproc, isrc, p),
                                  ownedByEnumeration(n, nb, iproc, isrc, p));
                    }
}

TEST(Lp64LimitsTest, LargestLocalArrayIsTheMaximumOverTheGrid)
{
    for (int nprow = 1; nprow <= 3; ++nprow)
        for (int npcol = 1; npcol <= 3; ++npcol)
            for (const int mb: {2, 5})
                for (const int nb: {3, 4})
                    for (int m = 0; m <= 41; m += 5)
                        for (int n = 1; n <= 37; n += 6) {
                            const int rsrc = nprow - 1, csrc = 0;
                            std::int64_t largest = 0;
                            for (int r = 0; r < nprow; ++r)
                                for (int c = 0; c < npcol; ++c)
                                    largest = std::max(
                                        largest,
                                        std::max<std::int64_t>(
                                            1, ownedByEnumeration(
                                                   m, mb, r, rsrc, nprow)) *
                                            ownedByEnumeration(n, nb, c, csrc,
                                                               npcol));
                            EXPECT_EQ(largestLocalEntries(m, n, mb, nb, rsrc,
                                                          csrc, nprow, npcol),
                                      largest)
                                << m << " " << n << " " << nprow << "x"
                                << npcol;
                        }
}

TEST(Lp64LimitsTest, OrdersThatFaultedInLp64ScalapackExceedTheLimit)
{
    // n = 100000, nb = 64 on 2 x 2 (one node, four ranks): every rank holds
    // 50016 x 50016 > 2^31 - 1 entries, where pdpotf2 faulted.
    const auto square = descriptor(100000, 100000, 64, 64, 0, 0, 50016);
    EXPECT_EQ(largestLocalEntries(square.data(), 2, 2),
              std::int64_t{50016} * 50016);
    EXPECT_TRUE(exceedsLp64(square.data(), 2, 2));
    // n = 150000 on eight ranks faulted the same way, on every grid shape.
    const auto wide = descriptor(150000, 150000, 64, 64, 0, 0, 75008);
    for (const auto& [rows, cols]:
         {std::array<int, 2>{2, 4}, std::array<int, 2>{4, 2},
          std::array<int, 2>{8, 1}, std::array<int, 2>{1, 8}})
        EXPECT_TRUE(exceedsLp64(wide.data(), rows, cols))
            << rows << "x" << cols;
    // Orders that ran to completion stay on the library routines.
    const auto half = descriptor(50000, 50000, 64, 64, 0, 0, 25024);
    EXPECT_FALSE(exceedsLp64(half.data(), 2, 2));
    const auto six = descriptor(100000, 100000, 64, 64, 0, 0, 50016);
    EXPECT_FALSE(exceedsLp64(six.data(), 2, 3));
}

TEST(Lp64LimitsTest, BoundaryIsTheLargestInt32Offset)
{
    // One process holds the whole matrix: 46340^2 fits, 46341^2 does not.
    const auto fits = descriptor(46340, 46340, 64, 64, 0, 0, 46340);
    const auto over = descriptor(46341, 46341, 64, 64, 0, 0, 46341);
    EXPECT_LE(largestLocalEntries(fits.data(), 1, 1), kLp64IndexLimit);
    EXPECT_FALSE(exceedsLp64(fits.data(), 1, 1));
    EXPECT_GT(largestLocalEntries(over.data(), 1, 1), kLp64IndexLimit);
    EXPECT_TRUE(exceedsLp64(over.data(), 1, 1));
    EXPECT_FALSE(exceedsLp64(kLp64IndexLimit));
    EXPECT_TRUE(exceedsLp64(kLp64IndexLimit + 1));
}

TEST(Lp64LimitsTest, PaddedLeadingDimensionCountsTowardTheArray)
{
    // 40000 x 40000 on one process fits; a leading dimension of 60000
    // makes the same columns span 2.4e9 entries.
    const auto tight = descriptor(40000, 40000, 64, 64, 0, 0, 40000);
    const auto padded = descriptor(40000, 40000, 64, 64, 0, 0, 60000);
    EXPECT_FALSE(exceedsLp64(tight.data(), 1, 1));
    EXPECT_TRUE(exceedsLp64(padded.data(), 1, 1));
}

TEST(Lp64LimitsTest, RootOnlyDescriptorCountsTheWholeMatrix)
{
    // The single-block descriptor a scatter from rank 0 builds: mb = m,
    // nb = n, every leading dimension m. Process (0, 0) holds all of it.
    const auto root = descriptor(50000, 50000, 50000, 50000, 0, 0, 50000);
    EXPECT_EQ(largestLocalEntries(root.data(), 2, 2),
              std::int64_t{50000} * 50000);
    EXPECT_TRUE(exceedsLp64(root.data(), 2, 2));
}

TEST(Lp64LimitsTest, ScopedLimitLowersAndRestores)
{
    const auto small = descriptor(64, 64, 8, 8, 0, 0, 64);
    EXPECT_FALSE(exceedsLp64(small.data(), 1, 1));
    {
        gpr::linalg::ScopedLp64IndexLimit limit(64 * 64 - 1);
        EXPECT_TRUE(exceedsLp64(small.data(), 1, 1));
        // On two process rows each rank holds 32 x 64 with leading
        // dimension 32.
        const auto halved = descriptor(64, 64, 8, 8, 0, 0, 32);
        EXPECT_FALSE(exceedsLp64(halved.data(), 2, 1));
    }
    EXPECT_EQ(gpr::linalg::lp64IndexLimit(), kLp64IndexLimit);
    EXPECT_FALSE(exceedsLp64(small.data(), 1, 1));
}

}  // namespace
