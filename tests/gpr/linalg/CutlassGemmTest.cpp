// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <climits>
#include <stdexcept>

#include "../../../gpr/linalg/CutlassGemm.h"

TEST(CutlassGemmTest, DefaultBuildReportsCutlassUnavailable)
{
#ifndef GPR_HAVE_CUTLASS
    EXPECT_FALSE(gpr::linalg::cutlass::compiled());
    EXPECT_FALSE(gpr::linalg::cutlass::available());
    EXPECT_FALSE(gpr::linalg::cutlass::availableForLocalRank(0, 1));

    const gpr::EigenMatrix A = gpr::EigenMatrix::Identity(2, 2);
    const gpr::EigenMatrix B = gpr::EigenMatrix::Identity(2, 2);
    EXPECT_THROW((void)gpr::linalg::cutlass::gemm_nn(A, B),
                 std::logic_error);
#else
    GTEST_SKIP() << "CUTLASS-enabled builds exercise the CUDA path.";
#endif
}

TEST(CutlassGemmTest, LocalRankGateRejectsInvalidOrOversubscribedRanks)
{
    EXPECT_FALSE(gpr::linalg::cutlass::availableForLocalRank(-1, 1));
    EXPECT_FALSE(gpr::linalg::cutlass::availableForLocalRank(0, 0));
    EXPECT_FALSE(gpr::linalg::cutlass::availableForLocalRank(0, INT_MAX));
}

TEST(CutlassGemmTest, GemmMatchesEigenWhenCutlassIsAvailable)
{
#ifdef GPR_HAVE_CUTLASS
    if (!gpr::linalg::cutlass::available()) {
        GTEST_SKIP() << "No CUDA device available for CUTLASS GEMM.";
    }

    gpr::EigenMatrix A(3, 4);
    gpr::EigenMatrix B(4, 2);
    A << 1.0, 2.0, -1.0, 0.5,
         0.0, -3.0, 4.0, 2.0,
         5.0, 1.0, 2.5, -2.0;
    B << 2.0, -1.0,
         0.5, 3.0,
         -4.0, 2.0,
         1.5, 0.25;

    const gpr::EigenMatrix C = gpr::linalg::cutlass::gemm_nn(A, B);
    const gpr::EigenMatrix ref = A * B;

    ASSERT_EQ(C.rows(), ref.rows());
    ASSERT_EQ(C.cols(), ref.cols());
    EXPECT_LT((C - ref).norm(), 1e-12);
#else
    GTEST_SKIP() << "CUTLASS not compiled in this build.";
#endif
}
