// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../../../gpr/linalg/CompensatedSum.h"
#include "../../../gpr/linalg/OzakiSchemeII.h"
#include "../../support/ExactBinary128.h"

namespace {

__float128 wideProduct(const double* left, const double* right, int length)
{
    __float128 sum = 0;
    for (int i = 0; i < length; ++i)
        sum += static_cast<__float128>(left[i]) *
               static_cast<__float128>(right[i]);
    return sum;
}

double shippedProduct(const double* left, const double* right, int length)
{
    gpr::linalg::CompensatedSum contraction;
    for (int i = 0; i < length; ++i)
        contraction.addProduct(left[i], right[i]);
    return contraction.value();
}

double absError(double value, __float128 reference)
{
    const __float128 error = static_cast<__float128>(value) - reference;
    return static_cast<double>(gpr_test::exactAbs(error));
}

void alternatingPi(int length, double* left, double* right)
{
    const double pi = std::acos(-1.0);
    const double e = std::exp(1.0);
    const int pairs = (length - 2) / 2;
    int term = 0;
    for (int pair = 0; pair < pairs; ++pair) {
        left[term] = pi * 1.0e8;
        right[term] = e;
        ++term;
        left[term] = -pi * 1.0e8;
        right[term] = e;
        ++term;
    }
    while (term < length) {
        left[term] = 0.0;
        right[term] = 0.0;
        ++term;
    }
    left[length - 2] = 1.0;
    right[length - 2] = 1.0e-12;
    left[length - 1] = 1.0;
    right[length - 1] = 1.0e-12;
}

}  // namespace

TEST(OzakiSchemeII, IntegerProductUsesModularReductionAndCrt)
{
    const double left[] = {2.0, 4.0};
    const double right[] = {3.0, 5.0};
    gpr::linalg::SchemeIIIntegers scaled{};
    ASSERT_TRUE(gpr::linalg::scaleSchemeII(left, right, 2, &scaled));
    uint32_t residues[gpr::linalg::kSchemeIIModulusCount];
    const uint32_t* moduli = gpr::linalg::schemeIIModuli();
    for (int i = 0; i < gpr::linalg::kSchemeIIModulusCount; ++i)
        residues[i] = gpr::linalg::modularProductSchemeII(scaled, moduli[i]);
    const gpr::linalg::SchemeIIWide coefficient =
        gpr::linalg::crtSchemeII(residues);
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, scaled.align_exp),
              26.0);
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(left, right, 2), 26.0);
}

TEST(OzakiSchemeII, IsNotASliceSplit)
{
    std::ifstream source("gpr/linalg/OzakiSchemeII.inl");
    ASSERT_TRUE(source.good());
    std::string text((std::istreambuf_iterator<char>(source)),
                     std::istreambuf_iterator<char>());
    EXPECT_EQ(text.find("splitSchemeI"), std::string::npos);
    EXPECT_NE(text.find("modularProductSchemeII"), std::string::npos);
    EXPECT_NE(text.find("crtSchemeII"), std::string::npos);
    std::ifstream kernel("gpr/linalg/scheme_ii_product.cu");
    ASSERT_TRUE(kernel.good());
    std::string kernel_text((std::istreambuf_iterator<char>(kernel)),
                            std::istreambuf_iterator<char>());
    EXPECT_EQ(kernel_text.find("splitSchemeI"), std::string::npos);
    EXPECT_NE(kernel_text.find("kernel_float::vec"), std::string::npos);
    EXPECT_NE(kernel_text.find("crtSchemeII"), std::string::npos);
}

TEST(OzakiSchemeII, RecordsErrorsOnBothLengths)
{
    const int lengths[] = {64, 96};
    const char* names[] = {"at_most_64", "above_64"};
    ASSERT_LE(lengths[0], 64);
    ASSERT_GT(lengths[1], 64);
    for (int branch = 0; branch < 2; ++branch) {
        const int length = lengths[branch];
        double left[96];
        double right[96];
        alternatingPi(length, left, right);
        const double shipped = shippedProduct(left, right, length);
        const double scheme_ii =
            gpr::linalg::schemeIIProductRaw(left, right, length);
        const __float128 reference = wideProduct(left, right, length);
        ASSERT_TRUE(std::isfinite(shipped));
        ASSERT_TRUE(std::isfinite(scheme_ii));
        const double shipped_error = absError(shipped, reference);
        const double scheme_error = absError(scheme_ii, reference);
        std::cout << "branch " << names[branch] << " size " << length
                  << " shipped_abs_err " << shipped_error
                  << " scheme_ii_abs_err " << scheme_error << " shipped "
                  << std::hexfloat << shipped << " scheme_ii " << scheme_ii
                  << " reference " << static_cast<double>(reference)
                  << std::defaultfloat << "\n";
        EXPECT_LE(scheme_error, shipped_error) << names[branch];
        EXPECT_EQ(scheme_error, 0.0) << names[branch];
    }
}

TEST(OzakiSchemeII, WideRangeStaysInsideTheModulus)
{
    const double unit[] = {1.0, 1e-20};
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(unit, unit, 2), 1.0);

    const double leading = std::ldexp(1.0, 70);
    const double wide_left[] = {leading, 1.0};
    const double wide_right[] = {leading, 1.0};
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(wide_left, wide_right, 2),
              0x1p+140);
}

TEST(OzakiSchemeII, RoundingIncludesStickyBitsAcrossLimbs)
{
    gpr::linalg::SchemeIIWide coefficient{};
    coefficient.limb[2] = (uint64_t(1) << 62) | (uint64_t(1) << 9);
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -190), 1.0);
    coefficient.limb[1] = 2;
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -190),
              std::nextafter(1.0, 2.0));
    coefficient.negative = true;
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -190),
              -std::nextafter(1.0, 2.0));
}

TEST(OzakiSchemeII, SubnormalRoundingHasNoDoubleRounding)
{
    gpr::linalg::SchemeIIWide coefficient{};
    coefficient.limb[0] = uint64_t(1) << 54;
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -1129), 0.0);
    coefficient.limb[0] += 1;
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -1129), 0x1p-1074);
    coefficient.negative = true;
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -1129), -0x1p-1074);
    coefficient.negative = false;
    coefficient.limb[0] = 3;
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -1075), 0x1p-1073);
    coefficient.limb[0] = (uint64_t(1) << 53) - 1;
    EXPECT_EQ(gpr::linalg::unscaleSchemeII(coefficient, -1075), 0x1p-1022);
}

TEST(OzakiSchemeII, ChunkBoundariesDoNotRoundAwayCancellationResiduals)
{
    std::vector<double> left(257, 0.0), right(257, 1.0);
    left[0] = 0x1p54;
    left[128] = 1.0;
    left[256] = -0x1p54;
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(left.data(), right.data(), 257),
              1.0);
    left[128] = 0.0;
    left[1] = 1.0;
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(left.data(), right.data(), 257),
              1.0);
    EXPECT_EQ(
        gpr::linalg::evaluateStoredProduct(left.data(), right.data(), 257,
                                           gpr::linalg::ProductMode::SchemeII),
        1.0);
}

TEST(OzakiSchemeII, CancellationAcrossExponentWindowsRetainsLowBits)
{
    const double left[] = {0x1p120, -0x1p120, 1.0, -1.0, 0x1p-60};
    const double right[] = {1.0, 1.0, 1.0, 1.0, 1.0};
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(left, right, 5), 0x1p-60);

    const double window_left[] = {1.0,       -1.0,     0x1.0000000000001p-119,
                                  -0x1p-119, 0x1p-223, 0x1p-300};
    const double window_right[] = {1.0, 1.0, 0x1.ffffffffffffep-1,
                                   1.0, 1.0, 1.0};
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(window_left, window_right, 6),
              0x1p-300);
}

TEST(OzakiSchemeII, RoundsOnlyAfterProductsOverflowOrUnderflowCancel)
{
    const double left[] = {0x1p1023, -0x1p1023, 0x1p-537, 0x1p-537};
    const double right[] = {0x1p1023, 0x1p1023, 0x1p-538, 0x1p-538};
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(left, right, 4), 0x1p-1074);
    EXPECT_EQ(gpr::linalg::schemeIIProductRaw(left + 2, right + 2, 2),
              0x1p-1074);
}
