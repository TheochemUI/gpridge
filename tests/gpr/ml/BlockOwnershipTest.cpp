// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.
//
// Invariant checks for gpr::ownsBlock — the single source of truth for
// MPI round-robin block ownership used by covariance assembly.

#include <gtest/gtest.h>

#include <vector>

#include "gpr/ml/BlockOwnership.h"

namespace {

// Enumerate (block, rank, np in {1,2,4,6}, both serial_per_rank modes).
// Reduce mode: exactly one owner per block. Serial mode: all ranks own.
TEST(BlockOwnership, ExactlyOneOwnerWhenReducing)
{
    const std::vector<int> nprocs_values = {1, 2, 4, 6};
    constexpr long kMaxBlocks = 48;  // > lcm of 1,2,4,6 so every residue appears

    for (int np : nprocs_values) {
        for (long b = 0; b < kMaxBlocks; ++b) {
            int owners = 0;
            int owner_rank = -1;
            for (int r = 0; r < np; ++r) {
                const bool own =
                    gpr::ownsBlock(b, r, np, /*serial_per_rank=*/false);
                if (own) {
                    ++owners;
                    owner_rank = r;
                }
            }
            EXPECT_EQ(owners, 1)
                << "block=" << b << " np=" << np
                << " must have exactly one owner in reduce mode";
            EXPECT_EQ(owner_rank, static_cast<int>(b % np))
                << "block=" << b << " np=" << np
                << " owner must be block % nprocs";
        }
    }
}

TEST(BlockOwnership, AllRanksOwnWhenSerial)
{
    const std::vector<int> nprocs_values = {1, 2, 4, 6};
    constexpr long kMaxBlocks = 48;

    for (int np : nprocs_values) {
        for (long b = 0; b < kMaxBlocks; ++b) {
            for (int r = 0; r < np; ++r) {
                EXPECT_TRUE(
                    gpr::ownsBlock(b, r, np, /*serial_per_rank=*/true))
                    << "block=" << b << " rank=" << r << " np=" << np
                    << " must own in serial_per_rank mode";
            }
        }
    }
}

TEST(BlockOwnership, DoReduceAdapterMatchesSerialNegation)
{
    for (int np : {1, 2, 4, 6}) {
        for (long b = 0; b < 24; ++b) {
            for (int r = 0; r < np; ++r) {
                EXPECT_EQ(gpr::ownsBlockIfReduce(b, r, np, /*do_reduce=*/true),
                          gpr::ownsBlock(b, r, np, /*serial_per_rank=*/false));
                EXPECT_EQ(gpr::ownsBlockIfReduce(b, r, np, /*do_reduce=*/false),
                          gpr::ownsBlock(b, r, np, /*serial_per_rank=*/true));
            }
        }
    }
}

// Control: a synthetic always-true predicate is not a partition at np>1.
// Proves this suite would catch a silent wrong-reduction (all ranks write).
TEST(BlockOwnership, SyntheticAlwaysTrueFailsDisjointness)
{
    auto wrong_always_true = [](long /*block_idx*/, int /*rank*/,
                                int /*nprocs*/) { return true; };
    int wrong_bad_blocks = 0;
    constexpr int np = 4;
    for (long b = 0; b < 32; ++b) {
        int good_owners = 0;
        int bad_owners = 0;
        for (int r = 0; r < np; ++r) {
            if (gpr::ownsBlock(b, r, np, false)) ++good_owners;
            if (wrong_always_true(b, r, np)) ++bad_owners;
        }
        EXPECT_EQ(good_owners, 1);
        if (bad_owners != 1) ++wrong_bad_blocks;
    }
    EXPECT_GT(wrong_bad_blocks, 0)
        << "control: always-true predicate must fail disjointness at np>1";
}

}  // namespace
