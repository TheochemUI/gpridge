// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "../../../gpr/numerics/PortableMath.h"

namespace {
// Reference values are rounded from evaluations at 200 decimal digits.
// Hexadecimal arguments preserve the exact binary64 inputs.
TEST(PortableMathTest, CovarianceExponentialsRoundExactly)
{
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(gpr::numerics::exp(-0x1.d3dfb7fa9ed1fp-1)),
        std::bit_cast<std::uint64_t>(0x1.9a9d64b69e1dep-2));
    EXPECT_EQ(
        std::bit_cast<std::uint64_t>(gpr::numerics::exp(-0x1.a7890bfd34465p-1)),
        std::bit_cast<std::uint64_t>(0x1.bfc2367ed3251p-2));
    EXPECT_EQ(gpr::numerics::exp(0.0), 1.0);
    EXPECT_EQ(gpr::numerics::exp(1.0), 0x1.5bf0a8b145769p+1);
    EXPECT_EQ(gpr::numerics::exp(-1.0), 0x1.78b56362cef38p-2);
}

TEST(PortableMathTest, PriorConstantsRoundExactly)
{
    EXPECT_EQ(gpr::numerics::lgamma(10.0), 0x1.99a8921a7f7cfp+3);
    EXPECT_EQ(gpr::numerics::lgamma(10.5), 0x1.be199a0f64394p+3);
    EXPECT_EQ(gpr::numerics::lgamma(20.0), 0x1.3ab8153363985p+5);
    EXPECT_EQ(gpr::numerics::lgamma(20.5), 0x1.46a6e9fba19d8p+5);
    EXPECT_EQ(gpr::numerics::log(1.0), 0.0);
    EXPECT_EQ(gpr::numerics::log(2.0), 0x1.62e42fefa39efp-1);
    EXPECT_EQ(gpr::numerics::log(0x1.9a9d64b69e1dfp-2), -0x1.d3dfb7fa9ed1ep-1);
    EXPECT_EQ(gpr::numerics::log(0x1.bfc2367ed3252p-2), -0x1.a7890bfd34464p-1);
}

TEST(PortableMathTest, SpecialValuesKeepTheirDomains)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::numerics::exp(-inf), 0.0);
    EXPECT_EQ(gpr::numerics::exp(inf), inf);
    EXPECT_EQ(gpr::numerics::log(0.0), -inf);
    EXPECT_EQ(gpr::numerics::log(inf), inf);
    EXPECT_TRUE(std::isnan(gpr::numerics::log(-1.0)));
    EXPECT_TRUE(std::isnan(gpr::numerics::exp(nan)));
    EXPECT_TRUE(std::isnan(gpr::numerics::log(nan)));
    EXPECT_TRUE(std::isnan(gpr::numerics::lgamma(nan)));
}
}  // namespace
