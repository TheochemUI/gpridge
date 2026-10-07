// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <iostream>
#include <string>

#include "../../../gpr/linalg/CompensatedSum.h"
#include "../../../gpr/linalg/OzakiScheme.h"

namespace {

// Binary128 product. A 113-bit significand holds an exact binary64 product
// (106 bits) and the sum of the test lengths. This is not a slice split
// and it is not the shipped Neumaier contraction.
__float128 wideProduct(const Eigen::VectorXd& left, const Eigen::VectorXd& right)
{
    __float128 sum = 0;
    for (Eigen::Index i = 0; i < left.size(); ++i)
        sum += static_cast<__float128>(left(i)) * static_cast<__float128>(right(i));
    return sum;
}

double absError(double value, __float128 reference)
{
    const __float128 error = static_cast<__float128>(value) - reference;
    return static_cast<double>(error < 0 ? -error : error);
}

Eigen::VectorXd operand(Eigen::Index length, int stride, int exp_stride)
{
    Eigen::VectorXd values(length);
    for (Eigen::Index i = 0; i < length; ++i) {
        const int exponent = static_cast<int>((i * exp_stride) % 24) - 8;
        const double magnitude =
            1.0 + 0.125 * static_cast<double>((i * stride) % 6);
        values(i) = std::ldexp(magnitude, exponent);
        if ((i % 3) == 0) values(i) = -values(i);
    }
    return values;
}

double shippedProduct(const Eigen::VectorXd& left, const Eigen::VectorXd& right)
{
    gpr::linalg::CompensatedSum contraction;
    for (Eigen::Index i = 0; i < left.size(); ++i)
        contraction.addProduct(left(i), right(i));
    return contraction.value();
}

void report(const char* branch, Eigen::Index length, double shipped, double ozaki,
            __float128 reference)
{
    std::cout << "branch " << branch << " size " << length << " shipped_abs_err "
              << absError(shipped, reference) << " ozaki_abs_err "
              << absError(ozaki, reference) << " shipped " << std::hexfloat << shipped
              << " ozaki " << ozaki << " reference " << static_cast<double>(reference)
              << std::defaultfloat << "\n";
}

Eigen::VectorXd cancelling(Eigen::Index length, bool left_operand)
{
    Eigen::VectorXd values(length);
    for (Eigen::Index i = 0; i < length; ++i) {
        const double fraction = static_cast<double>(i + 1) * std::ldexp(1.0, -27);
        if (left_operand) {
            values(i) = std::ldexp(1.0 + fraction, 28);
        } else {
            const double sign = (i % 2) == 0 ? 1.0 : -1.0;
            values(i) = sign * (1.0 + fraction);
        }
    }
    return values;
}

}  // namespace

TEST(OzakiSchemeI, SliceSumRebuildsTheOperand)
{
    const Eigen::VectorXd values = operand(64, 2, 3);
    const gpr::linalg::SchemeISlices slices = gpr::linalg::splitSchemeI(values);
    ASSERT_FALSE(slices.slices.empty());
    Eigen::VectorXd rebuilt = Eigen::VectorXd::Zero(values.size());
    for (const Eigen::VectorXd& slice : slices.slices) rebuilt += slice;
    for (Eigen::Index i = 0; i < values.size(); ++i)
        EXPECT_EQ(rebuilt(i), values(i)) << i;
}

TEST(OzakiSchemeI, OneSliceProductIsExactInBinary64)
{
    const Eigen::VectorXd left = operand(40, 1, 2);
    const Eigen::VectorXd right = operand(40, 3, 5);
    const gpr::linalg::SchemeISlices left_slices = gpr::linalg::splitSchemeI(left);
    const gpr::linalg::SchemeISlices right_slices = gpr::linalg::splitSchemeI(right);
    ASSERT_FALSE(left_slices.slices.empty());
    ASSERT_FALSE(right_slices.slices.empty());
    const Eigen::VectorXd& a = left_slices.slices.front();
    const Eigen::VectorXd& b = right_slices.slices.front();
    double binary64 = 0.0;
    __float128 wide = 0;
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        binary64 += a(i) * b(i);
        wide += static_cast<__float128>(a(i)) * static_cast<__float128>(b(i));
    }
    EXPECT_EQ(binary64, static_cast<double>(wide));
}

TEST(OzakiSchemeI, RecordsErrorsOnBothTrainingSizeBranches)
{
    const Eigen::Index sizes[] = {64, 96};
    const char* branches[] = {"at_most_64", "above_64"};
    ASSERT_LE(sizes[0], 64);
    ASSERT_GT(sizes[1], 64);
    for (int branch = 0; branch < 2; ++branch) {
        const Eigen::Index length = sizes[branch];
        const Eigen::VectorXd left = operand(length, 2, 3);
        const Eigen::VectorXd right = operand(length, 5, 4);
        const double shipped = shippedProduct(left, right);
        const double ozaki = gpr::linalg::schemeIProduct(left, right);
        const __float128 reference = wideProduct(left, right);
        ASSERT_TRUE(std::isfinite(shipped));
        ASSERT_TRUE(std::isfinite(ozaki));
        ASSERT_TRUE(std::isfinite(static_cast<double>(reference)));
        report(branches[branch], length, shipped, ozaki, reference);

        const Eigen::VectorXd cancel_left = cancelling(length, true);
        const Eigen::VectorXd cancel_right = cancelling(length, false);
        const double cancel_shipped = shippedProduct(cancel_left, cancel_right);
        const double cancel_ozaki = gpr::linalg::schemeIProduct(cancel_left, cancel_right);
        const __float128 cancel_reference = wideProduct(cancel_left, cancel_right);
        ASSERT_TRUE(std::isfinite(cancel_shipped));
        ASSERT_TRUE(std::isfinite(cancel_ozaki));
        const std::string cancelling_branch = std::string(branches[branch]) + "_cancelling";
        report(cancelling_branch.c_str(), length, cancel_shipped, cancel_ozaki,
               cancel_reference);
    }
}

TEST(OzakiSchemeI, SliceWidthKeepsTheSliceSumExact)
{
    for (Eigen::Index length : {1, 64, 65, 96}) {
        const int width = gpr::linalg::schemeISliceBits(length);
        int log = 0;
        Eigen::Index rest = length;
        while (rest > 1) {
            rest >>= 1;
            ++log;
        }
        if (length > 1 && (length & (length - 1)) != 0) ++log;
        EXPECT_LE(2 * width + log, 52) << length;
    }
}
