// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include "gpr/ml/PermutationUtils.h"

namespace gpr {
namespace {

TEST(PermutationUtilsTest, BuildsStableDerivativeGrouping)
{
    Eigen::VectorXd ind(7);
    ind << 2, 0, 1, 2, 0, 1, 2;

    StructuredPermutation p = buildStructuredPermutation(ind);

    std::vector<Index_t> expected{1, 4, 2, 5, 0, 3, 6};
    EXPECT_EQ(p.perm, expected);
}

TEST(PermutationUtilsTest, BuildsObservationInterleavedBlocks)
{
    Eigen::VectorXd ind(6);
    ind << 0, 0, 1, 1, 2, 2;

    StructuredPermutation p = buildObservationTiledPermutation(ind);

    std::vector<Index_t> expected{0, 2, 4, 1, 3, 5};
    EXPECT_EQ(p.perm, expected);
}

TEST(PermutationUtilsTest, InvertsPermutationExactly)
{
    Eigen::VectorXd ind(6);
    ind << 1, 0, 2, 0, 1, 2;

    StructuredPermutation p = buildStructuredPermutation(ind);
    ASSERT_EQ(p.perm.size(), p.inv_perm.size());

    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i)
        EXPECT_EQ(p.inv_perm[p.perm[i]], i);
}

TEST(PermutationUtilsTest, InterleavesSparseObservationChannels)
{
    Eigen::VectorXd indices(4);
    indices << 0, 0, 2, 2;
    const detail::ObservationChannelLayout layout(indices);
    ASSERT_TRUE(layout.valid());
    EXPECT_EQ(layout.channelCount(), 2);
    EXPECT_EQ(layout.rowsPerChannel(), 2);
    EXPECT_EQ(layout.block(2).start, 2);
    EXPECT_EQ(layout.block(2).count, 2);
    EXPECT_EQ(layout.ordinal(2), 1);
    EXPECT_EQ(layout.ordinal(1), -1);

    const StructuredPermutation permutation =
        buildObservationTiledPermutation(indices);
    const std::vector<Index_t> expected{0, 2, 1, 3};
    EXPECT_EQ(permutation.perm, expected);
    const Eigen::VectorXd interleaved = permuteVector(indices, permutation);
    Eigen::VectorXd expected_channels(4);
    expected_channels << 0, 2, 0, 2;
    EXPECT_TRUE(interleaved.isApprox(expected_channels, 0.0));
    EXPECT_TRUE(
        unpermuteVector(interleaved, permutation).isApprox(indices, 0.0));
}

TEST(PermutationUtilsTest, InterleavesDerivativeOnlyObservationChannels)
{
    Eigen::VectorXd indices(4);
    indices << 2, 2, 5, 5;
    const detail::ObservationChannelLayout layout(indices);
    ASSERT_TRUE(layout.valid());
    EXPECT_EQ(layout.channelCount(), 2);
    EXPECT_EQ(layout.rowsPerChannel(), 2);
    EXPECT_EQ(layout.block(5).start, 2);
    EXPECT_EQ(layout.block(0).count, 0);

    const StructuredPermutation permutation =
        buildObservationTiledPermutation(indices);
    const std::vector<Index_t> expected{0, 2, 1, 3};
    EXPECT_EQ(permutation.perm, expected);
    Eigen::VectorXd expected_channels(4);
    expected_channels << 2, 5, 2, 5;
    EXPECT_TRUE(
        permuteVector(indices, permutation).isApprox(expected_channels, 0.0));
}

TEST(PermutationUtilsTest, UnequalChannelCountsHaveNoRectangularPermutation)
{
    Eigen::VectorXd indices(3);
    indices << 0, 0, 2;
    const detail::ObservationChannelLayout layout(indices);
    ASSERT_TRUE(layout.valid());
    EXPECT_EQ(layout.channelCount(), 2);
    EXPECT_EQ(layout.rowsPerChannel(), 0);
    EXPECT_EQ(layout.block(2).start, 2);
    EXPECT_EQ(layout.block(2).count, 1);

    const StructuredPermutation permutation =
        buildObservationTiledPermutation(indices);
    EXPECT_TRUE(permutation.perm.empty());
    EXPECT_EQ(permutation.inv_perm,
              std::vector<Index_t>(3, static_cast<Index_t>(-1)));
}

TEST(PermutationUtilsTest, CountsStoredChannelsInObservationMajorOrder)
{
    Eigen::VectorXd indices(4);
    indices << 0, 2, 0, 2;
    EXPECT_EQ(detail::storedObservationChannelCount(indices), 2);
    indices << 2, 5, 2, 5;
    EXPECT_EQ(detail::storedObservationChannelCount(indices), 2);
}

TEST(PermutationUtilsTest, EmptyObservationChannelsHaveNoStoredBlocks)
{
    const Eigen::VectorXd indices;
    const detail::ObservationChannelLayout layout(indices);
    ASSERT_TRUE(layout.valid());
    EXPECT_EQ(layout.channelCount(), 0);
    EXPECT_EQ(layout.block(0).count, 0);
    EXPECT_EQ(detail::storedObservationChannelCount(indices), 0);
    const StructuredPermutation permutation =
        buildObservationTiledPermutation(indices);
    EXPECT_TRUE(permutation.perm.empty());
    EXPECT_TRUE(permutation.inv_perm.empty());
}

TEST(PermutationUtilsTest, SymmetricMatrixRoundTripPreservesEntries)
{
    Eigen::VectorXd ind(5);
    ind << 2, 0, 1, 2, 0;
    StructuredPermutation p = buildStructuredPermutation(ind);

    EigenMatrix A(5, 5);
    A << 4.0, 1.0, 2.0, 3.0, 5.0, 1.0, 6.0, 7.0, 8.0, 9.0, 2.0, 7.0, 10.0, 11.0,
        12.0, 3.0, 8.0, 11.0, 13.0, 14.0, 5.0, 9.0, 12.0, 14.0, 15.0;

    EigenMatrix permuted = permuteSymmetricMatrix(A, p);
    EigenMatrix restored = unpermuteSymmetricMatrix(permuted, p);

    EXPECT_TRUE(A.isApprox(restored, 0.0));
}

TEST(PermutationUtilsTest, SymmetricPermutationMapsEachEntry)
{
    Eigen::VectorXd ind(7);
    ind << 2, 0, 1, 2, 0, 1, 1;
    const StructuredPermutation p = buildStructuredPermutation(ind);
    const Index_t n = static_cast<Index_t>(p.perm.size());
    ASSERT_EQ(n, 7);

    // Distinct entries and no symmetry, so a row/column swap is visible.
    EigenMatrix A(n, n);
    for (Index_t j = 0; j < n; ++j)
        for (Index_t i = 0; i < n; ++i) A(i, j) = 10.0 * i + j;

    const EigenMatrix permuted = permuteSymmetricMatrix(A, p);
    const EigenMatrix unpermuted = unpermuteSymmetricMatrix(A, p);
    for (Index_t j = 0; j < n; ++j) {
        for (Index_t i = 0; i < n; ++i) {
            EXPECT_EQ(permuted(i, j), A(p.perm[i], p.perm[j]));
            EXPECT_EQ(unpermuted(p.perm[i], p.perm[j]), A(i, j));
        }
    }
}

TEST(PermutationUtilsTest, VectorRoundTripPreservesEntries)
{
    Eigen::VectorXd ind(5);
    ind << 1, 0, 1, 2, 0;
    StructuredPermutation p = buildStructuredPermutation(ind);

    Eigen::VectorXd b(5);
    b << 4.0, 2.0, 7.0, 1.0, 3.0;

    Eigen::VectorXd permuted = permuteVector(b, p);
    Eigen::VectorXd restored = unpermuteVector(permuted, p);

    EXPECT_TRUE(b.isApprox(restored, 0.0));
}

TEST(PermutationUtilsTest, RectangularRowPermutationPreservesColumnOrder)
{
    Eigen::VectorXd ind(5);
    ind << 1, 0, 1, 2, 0;
    StructuredPermutation p = buildStructuredPermutation(ind);

    EigenMatrix A(5, 3);
    A << 10.0, 11.0, 12.0, 20.0, 21.0, 22.0, 30.0, 31.0, 32.0, 40.0, 41.0, 42.0,
        50.0, 51.0, 52.0;

    EigenMatrix permuted = permuteMatrixRows(A, p);
    EigenMatrix restored = unpermuteMatrixRows(permuted, p);

    EXPECT_TRUE(A.isApprox(restored, 0.0));
    EXPECT_DOUBLE_EQ(permuted(0, 0), 20.0);
    EXPECT_DOUBLE_EQ(permuted(1, 0), 50.0);
    EXPECT_DOUBLE_EQ(permuted(2, 0), 10.0);
}

}  // namespace
}  // namespace gpr
