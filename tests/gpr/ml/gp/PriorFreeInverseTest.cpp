// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../../gpr/ml/PermutationUtils.h"
#include "../../../../gpr/ml/gp/PriorFreeInverse.h"

namespace {

gpr::StructuredPermutation swapFirstTwo(gpr::Index_t n)
{
    gpr::StructuredPermutation permutation;
    permutation.perm.resize(n);
    permutation.inv_perm.resize(n);
    for (gpr::Index_t i = 0; i < n; ++i)
        permutation.perm[i] = i;
    permutation.perm[0] = 1;
    permutation.perm[1] = 0;
    for (gpr::Index_t i = 0; i < n; ++i)
        permutation.inv_perm[permutation.perm[i]] = i;
    return permutation;
}

}  // namespace

TEST(PriorFreeInverse, DistributedBackendsKeepTheFactorSolve)
{
    // The old guard refused the replicated inverse only for CHOLMOD.
    // ScaLAPACK and SLATE then unpermuted invC while alpha stayed in
    // factor order.
    EXPECT_FALSE(gpr::priorFreeReplicatedInverse(
        /*cholmod=*/false, /*scalapack=*/true, /*slate=*/false,
        /*unregularized=*/true, /*use_hssvd_gradient=*/false));
    EXPECT_FALSE(gpr::priorFreeReplicatedInverse(
        /*cholmod=*/false, /*scalapack=*/false, /*slate=*/true,
        /*unregularized=*/true, /*use_hssvd_gradient=*/false));
    EXPECT_FALSE(gpr::priorFreeReplicatedInverse(
        /*cholmod=*/true, /*scalapack=*/false, /*slate=*/false,
        /*unregularized=*/true, /*use_hssvd_gradient=*/false));
    EXPECT_TRUE(gpr::priorFreeReplicatedInverse(
        /*cholmod=*/false, /*scalapack=*/false, /*slate=*/false,
        /*unregularized=*/true, /*use_hssvd_gradient=*/false));
    EXPECT_FALSE(gpr::priorFreeReplicatedInverse(
        /*cholmod=*/false, /*scalapack=*/false, /*slate=*/false,
        /*unregularized=*/true, /*use_hssvd_gradient=*/true));
    EXPECT_FALSE(gpr::priorFreeReplicatedInverse(
        /*cholmod=*/false, /*scalapack=*/false, /*slate=*/false,
        /*unregularized=*/false, /*use_hssvd_gradient=*/false));
}

TEST(PriorFreeInverse, UnpermutingOnlyTheInverseDisagreesWithFactorOrderAlpha)
{
    // K is SPD. A structured swap is the training permutation. The
    // quadratic form agrees when alpha and dK are in the same order, and
    // disagrees when alpha stays permuted while dK (and an unpermuted
    // inverse) stay in observation order.
    gpr::EigenMatrix K(4, 4);
    K << 4.0, 0.4, 0.2, 0.1, 0.4, 3.5, 0.3, 0.2, 0.2, 0.3, 5.0, 0.4, 0.1, 0.2,
        0.4, 2.5;
    Eigen::VectorXd y(4);
    y << 0.2, -0.4, 0.7, 0.1;
    gpr::EigenMatrix dK(4, 4);
    dK << 0.5, 0.1, 0.0, 0.2, 0.1, -0.3, 0.4, 0.0, 0.0, 0.4, 0.2, -0.1, 0.2,
        0.0, -0.1, 0.6;

    const Eigen::LLT<gpr::EigenMatrix> factor(K);
    ASSERT_EQ(factor.info(), Eigen::Success);
    const Eigen::VectorXd alpha = factor.solve(y);
    const gpr::EigenMatrix inverse =
        factor.solve(gpr::EigenMatrix::Identity(4, 4));
    const auto permutation = swapFirstTwo(4);

    const Eigen::VectorXd alpha_factor = gpr::permuteVector(alpha, permutation);
    const gpr::EigenMatrix dK_factor =
        gpr::permuteSymmetricMatrix(dK, permutation);
    const gpr::EigenMatrix inverse_factor =
        gpr::permuteSymmetricMatrix(inverse, permutation);

    const double quad_observation = alpha.dot(dK * alpha);
    const double quad_factor = alpha_factor.dot(dK_factor * alpha_factor);
    const double quad_mixed = alpha_factor.dot(dK * alpha_factor);
    EXPECT_NEAR(quad_observation, quad_factor, 1.0e-12);
    EXPECT_GT(std::fabs(quad_mixed - quad_observation), 1.0e-6);

    const double trace_observation = inverse.cwiseProduct(dK).sum();
    const double trace_factor = inverse_factor.cwiseProduct(dK_factor).sum();
    // invC unpermuted, dK left in factor order: the contraction the
    // prior-free path produced beside a still-permuted alpha.
    const gpr::EigenMatrix inverse_unpermuted =
        gpr::unpermuteSymmetricMatrix(inverse_factor, permutation);
    const double trace_mixed = inverse_unpermuted.cwiseProduct(dK_factor).sum();
    EXPECT_NEAR(trace_observation, trace_factor, 1.0e-12);
    EXPECT_NEAR((inverse_unpermuted - inverse).norm(), 0.0, 1.0e-12);
    EXPECT_GT(std::fabs(trace_mixed - trace_observation), 1.0e-6);
}

TEST(PriorFreeInverse, CompiledBackendAgreesWithThePredicate)
{
    const bool cholmod =
#ifdef GPR_LINALG_CHOLMOD
        true;
#else
        false;
#endif
    const bool scalapack =
#ifdef GPR_LINALG_SCALAPACK
        true;
#else
        false;
#endif
    const bool slate =
#ifdef GPR_LINALG_SLATE
        true;
#else
        false;
#endif
    const bool replicated = gpr::priorFreeReplicatedInverse(
        cholmod, scalapack, slate, /*unregularized=*/true,
        /*use_hssvd_gradient=*/false);
    if (cholmod || scalapack || slate)
        EXPECT_FALSE(replicated);
    else
        EXPECT_TRUE(replicated);
}

TEST(PriorFreeInverse, TraceFactorGuardRejectsNonCholeskyPriorFreeAndStale)
{
    EXPECT_TRUE(gpr::useDenseFactorForTrace(
        /*prior_free_inverse=*/false, /*use_hssvd_gradient=*/false,
        /*distributed_factor=*/false, 4, 4, 4));
    EXPECT_FALSE(gpr::useDenseFactorForTrace(
        /*prior_free_inverse=*/true, /*use_hssvd_gradient=*/false,
        /*distributed_factor=*/false, 4, 4, 4));
    EXPECT_FALSE(gpr::useDenseFactorForTrace(
        /*prior_free_inverse=*/false, /*use_hssvd_gradient=*/true,
        /*distributed_factor=*/false, 4, 4, 4));
    EXPECT_FALSE(gpr::useDenseFactorForTrace(
        /*prior_free_inverse=*/false, /*use_hssvd_gradient=*/false,
        /*distributed_factor=*/true, 4, 4, 4));
    EXPECT_FALSE(gpr::useDenseFactorForTrace(
        /*prior_free_inverse=*/false, /*use_hssvd_gradient=*/false,
        /*distributed_factor=*/false, 0, 0, 4));
    EXPECT_FALSE(gpr::useDenseFactorForTrace(
        /*prior_free_inverse=*/false, /*use_hssvd_gradient=*/false,
        /*distributed_factor=*/false, 3, 3, 4));
    EXPECT_FALSE(gpr::useDenseFactorForTrace(
        /*prior_free_inverse=*/false, /*use_hssvd_gradient=*/false,
        /*distributed_factor=*/false, 0, 0, 0));
}
