// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "gpr/linalg/CanonicalTileKernels.h"
#include "gpr/linalg/TileProduct.h"

namespace {
std::uint64_t bits(double value)
{
    std::uint64_t result;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

void fill(Eigen::MatrixXd& values, std::uint64_t& state, int exponent_range)
{
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const double fraction =
            static_cast<double>(state >> 11) * 0x1p-53 - 0.5;
        const int exponent =
            static_cast<int>(state % (2 * exponent_range + 1)) - exponent_range;
        values.data()[i] = std::ldexp(fraction, exponent);
    }
}

template <bool TransposeRight, class Target, class Left, class Right>
void compare(Target&& actual, const Left& left, const Right& right,
             int updates = 1)
{
    Eigen::MatrixXd expected = actual;
    Eigen::MatrixXd isolated = actual;
    for (int iteration = 0; iteration < updates; ++iteration) {
        if constexpr (TransposeRight)
            expected.noalias() -= left * right.transpose();
        else
            expected.noalias() -= left * right;
        gpr::linalg::canonical::subtractTileProduct<TransposeRight>(
            actual, left, right);
        gpr::linalg::portable_tiles::subtractProduct<TransposeRight>(
            isolated, left, right);
        for (Eigen::Index j = 0; j < actual.cols(); ++j)
            for (Eigen::Index i = 0; i < actual.rows(); ++i) {
                ASSERT_EQ(bits(actual(i, j)), bits(expected(i, j)))
                    << "iteration=" << iteration << " row=" << i
                    << " column=" << j;
                ASSERT_EQ(bits(isolated(i, j)), bits(expected(i, j)))
                    << "isolated iteration=" << iteration << " row=" << i
                    << " column=" << j;
            }
    }
}
}  // namespace

TEST(TileProduct, FullTilesMatchEveryEigenBit)
{
    Eigen::setNbThreads(1);
    std::uint64_t state = 0x908f8e71c6ac02d3ULL;
    for (const int range: {0, 16, 200, 500}) {
        for (int trial = 0; trial < 8; ++trial) {
            Eigen::MatrixXd left(64, 64), right(64, 64), initial(64, 64);
            fill(left, state, range);
            fill(right, state, range);
            fill(initial, state, range);
            Eigen::MatrixXd actual = initial;
            compare<false>(actual, left, right, 3);
            actual = initial;
            compare<true>(actual, left, right, 3);
        }
    }
}

TEST(TileProduct, ZeroAndSubnormalTermsMatchEveryEigenBit)
{
    Eigen::MatrixXd left(64, 64), right(64, 64), initial(64, 64);
    for (const double scale: {0.0, 0x1p-1022, 0x1p-537}) {
        for (int i = 0; i < 4096; ++i) {
            left.data()[i] = (i % 3 ? 1.0 : -1.0) * scale;
            right.data()[i] = (i % 7 ? 0.75 : -0.75);
            initial.data()[i] = i % 2 ? 0.0 : -0.0;
        }
        Eigen::MatrixXd actual = initial;
        compare<false>(actual, left, right);
        actual = initial;
        compare<true>(actual, left, right);
    }
}

TEST(TileProduct, PartialTilesMatchEveryEigenBit)
{
    std::uint64_t state = 0x778a4b912de70583ULL;
    for (const int rows: {1, 7, 31, 63, 64, 65})
        for (const int cols: {1, 5, 64})
            for (const int depth: {1, 7, 64}) {
                Eigen::MatrixXd left(rows, depth), right(depth, cols),
                    actual(rows, cols);
                fill(left, state, 8);
                fill(right, state, 8);
                fill(actual, state, 8);
                compare<false>(actual, left, right);
                const Eigen::MatrixXd transposed = right.transpose();
                compare<true>(actual, left, transposed);
            }
}

TEST(TileProduct, OffsetAndStridedTilesPreserveTheirNeighbors)
{
    std::uint64_t state = 0xc038f573ee91288fULL;
    Eigen::MatrixXd a(67, 67), b(67, 67), c(67, 67);
    fill(a, state, 5);
    fill(b, state, 5);
    fill(c, state, 5);
    const Eigen::MatrixXd initial = c;
    auto left = a.block(1, 1, 64, 64);
    auto right = b.block(2, 2, 64, 64);
    auto actual = c.block(1, 1, 64, 64);
    compare<false>(actual, left, right);
    compare<true>(actual, left, right);
    for (int j = 0; j < 67; ++j)
        for (int i = 0; i < 67; ++i)
            if (i < 1 || i >= 65 || j < 1 || j >= 65) {
                ASSERT_EQ(bits(c(i, j)), bits(initial(i, j)));
            }
}
