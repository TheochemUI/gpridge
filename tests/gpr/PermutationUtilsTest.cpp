// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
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

TEST(PermutationUtilsTest, InvertsPermutationExactly)
{
    Eigen::VectorXd ind(6);
    ind << 1, 0, 2, 0, 1, 2;

    StructuredPermutation p = buildStructuredPermutation(ind);
    ASSERT_EQ(p.perm.size(), p.inv_perm.size());

    for (Index_t i = 0; i < static_cast<Index_t>(p.perm.size()); ++i)
        EXPECT_EQ(p.inv_perm[p.perm[i]], i);
}

TEST(PermutationUtilsTest, SymmetricMatrixRoundTripPreservesEntries)
{
    Eigen::VectorXd ind(5);
    ind << 2, 0, 1, 2, 0;
    StructuredPermutation p = buildStructuredPermutation(ind);

    EigenMatrix A(5, 5);
    A << 4.0, 1.0, 2.0, 3.0, 5.0,
         1.0, 6.0, 7.0, 8.0, 9.0,
         2.0, 7.0, 10.0, 11.0, 12.0,
         3.0, 8.0, 11.0, 13.0, 14.0,
         5.0, 9.0, 12.0, 14.0, 15.0;

    EigenMatrix permuted = permuteSymmetricMatrix(A, p);
    EigenMatrix restored = unpermuteSymmetricMatrix(permuted, p);

    EXPECT_TRUE(A.isApprox(restored, 0.0));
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

}  // namespace
}  // namespace gpr
