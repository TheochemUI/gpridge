// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "gpr/linalg/CompensatedSum.h"
#include "tests/support/ScopedEnv.h"

namespace {

using gpr::linalg::ProductMode;

// A midpoint needs reconstruction and reaches the selected device provider.
constexpr double left[] = {0x1.0000000000001p0, 1.5};
constexpr double right[] = {0x1.0000000000001p0, 2.0};

void expectFailure(ProductMode mode, const char* detail)
{
    double result = -123.0;
    try {
        gpr::linalg::contractPredictionMatrix(left, 2, 1, right, &result, mode);
        FAIL() << "missing device error";
    } catch (const std::runtime_error& error) {
        const std::string reason(error.what());
        EXPECT_NE(reason.find("GPR_EMULATED_PRODUCT_LIB"), std::string::npos)
            << reason;
        EXPECT_NE(reason.find(detail), std::string::npos) << reason;
    }
    EXPECT_EQ(result, -123.0);
}

TEST(DeviceProductFailure, LoadLookupAndLaunchAreRecoverable)
{
    const char* probe = std::getenv("GPR_TEST_PRODUCT_PROBE");
    ASSERT_NE(probe, nullptr);
    {
        const std::string missing = std::string(probe) + ".missing";
        const gpr_test::ScopedEnv path("GPR_EMULATED_PRODUCT_LIB",
                                       missing.c_str());
        expectFailure(ProductMode::SchemeI, ".missing");
        expectFailure(ProductMode::SchemeII, ".missing");
    }
    {
        const gpr_test::ScopedEnv path("GPR_EMULATED_PRODUCT_LIB", probe);
        expectFailure(ProductMode::SchemeI, "-19");
        expectFailure(ProductMode::SchemeII, "scheme_ii_native_launch_v1");
    }
    const gpr_test::ScopedEnv host("GPR_EMULATED_PRODUCT_LIB", "");
    for (const auto mode: {ProductMode::SchemeI, ProductMode::SchemeII})
        EXPECT_EQ(gpr::linalg::evaluateStoredProduct(left, right, 2, mode),
                  0x1.0000000000001p2);
}

}  // namespace
