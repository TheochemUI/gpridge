// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <stdexcept>

#include "../../../gpr/linalg/CutlassGemm.h"

TEST(CutlassGemmTest, DefaultBuildReportsCutlassUnavailable)
{
#ifndef GPR_HAVE_CUTLASS
    EXPECT_FALSE(gpr::linalg::cutlass::compiled());
    EXPECT_FALSE(gpr::linalg::cutlass::available());

    const gpr::EigenMatrix A = gpr::EigenMatrix::Identity(2, 2);
    const gpr::EigenMatrix B = gpr::EigenMatrix::Identity(2, 2);
    EXPECT_THROW((void)gpr::linalg::cutlass::gemm_nn(A, B),
                 std::logic_error);
#else
    GTEST_SKIP() << "CUTLASS-enabled builds exercise the CUDA path.";
#endif
}
