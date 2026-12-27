// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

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

TEST(TileProduct, IsolatedFactorsAndSolvesMatchEveryEigenBit)
{
    Eigen::setNbThreads(1);
    std::uint64_t state = 0x3547c4ca67091d2fULL;
    for (const int order: {1, 7, 32, 64}) {
        alignas(64) std::array<double, 4096> factor_data{}, expected_data{};
        using Map = Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64>;
        Map factor(factor_data.data(), order, order);
        Map expected(expected_data.data(), order, order);
        Eigen::MatrixXd seed(order, order);
        fill(seed, state, 2);
        expected = seed * seed.transpose();
        expected.diagonal().array() += order;
        factor = expected;
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> llt(expected);
        ASSERT_EQ(llt.info(), Eigen::Success);
        ASSERT_TRUE(
            gpr::linalg::portable_tiles::factorLower(factor.data(), order));
        for (int i = 0; i < order * order; ++i)
            ASSERT_EQ(bits(factor.data()[i]), bits(expected.data()[i]));

        for (const int columns: {1, 5, 64}) {
            alignas(64) std::array<double, 4096> actual_data{},
                reference_data{};
            Map actual(actual_data.data(), order, columns);
            Map reference(reference_data.data(), order, columns);
            Eigen::MatrixXd initial(order, columns);
            fill(initial, state, 3);
            for (const bool lower: {false, true}) {
                actual = initial;
                reference = initial;
                if (lower)
                    expected.triangularView<Eigen::Lower>().solveInPlace(
                        reference);
                else
                    expected.triangularView<Eigen::Upper>().solveInPlace(
                        reference);
                gpr::linalg::portable_tiles::solveLeft(
                    factor.data(), actual.data(), order, columns, lower);
                for (int i = 0; i < order * columns; ++i)
                    ASSERT_EQ(bits(actual.data()[i]),
                              bits(reference.data()[i]));
            }
            Map right_actual(actual_data.data(), columns, order);
            Map right_reference(reference_data.data(), columns, order);
            right_actual = initial.transpose();
            right_reference = initial.transpose();
            expected.triangularView<Eigen::Upper>()
                .solveInPlace<Eigen::OnTheRight>(right_reference);
            gpr::linalg::portable_tiles::solveRightUpper(
                factor.data(), right_actual.data(), columns, order);
            for (int i = 0; i < order * columns; ++i)
                ASSERT_EQ(bits(right_actual.data()[i]),
                          bits(right_reference.data()[i]));
        }
    }
}

TEST(TileProduct, IsolatedGramProductsMatchEveryEigenBit)
{
    Eigen::setNbThreads(1);
    std::uint64_t state = 0xe045c9c72d5368faULL;
    using Map = Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64>;
    for (const int rows: {1, 7, 64})
        for (const int columns: {1, 5, 64})
            for (const int depth: {1, 31, 64}) {
                alignas(64) std::array<double, 4096> left_data{}, right_data{},
                    actual_data{}, expected_data{};
                Map left(left_data.data(), depth, rows);
                Map right(right_data.data(), depth, columns);
                Map actual(actual_data.data(), rows, columns);
                Map expected(expected_data.data(), rows, columns);
                Eigen::MatrixXd seed(depth, rows);
                fill(seed, state, 8);
                left = seed;
                seed.resize(depth, columns);
                fill(seed, state, 8);
                right = seed;
                seed.resize(rows, columns);
                fill(seed, state, 8);
                actual = seed;
                expected = seed;
                for (int update = 0; update < 3; ++update) {
                    expected.noalias() += left.transpose() * right;
                    gpr::linalg::portable_tiles::addTransposeProduct(
                        actual.data(), left.data(), right.data(), rows, columns,
                        depth);
                    for (int i = 0; i < rows * columns; ++i)
                        ASSERT_EQ(bits(actual.data()[i]),
                                  bits(expected.data()[i]));
                }
            }
}

TEST(TileProduct, PackedOperandsKeepEveryBitWithOffsetStridedResults)
{
    Eigen::setNbThreads(1);
    std::uint64_t state = 0x7598d2394ba60c1eULL;
    using Packed = Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64>;
    using Strided = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
    alignas(64) std::array<double, 4096> left_data{}, right_data{},
        expected_data{};
    Packed left(left_data.data(), 64, 64);
    Packed right(right_data.data(), 64, 64);
    Packed expected(expected_data.data(), 64, 64);
    Eigen::MatrixXd values(64, 64);
    fill(values, state, 20);
    left = values;
    fill(values, state, 20);
    right = values;
    for (const int stride: {64, 65, 79, 2240}) {
        for (int offset = 0; offset < 8; ++offset) {
            for (const bool transpose: {false, true}) {
                std::vector<double> storage(stride * 64 + 16, -0.125);
                Strided actual(storage.data() + offset, 64, 64,
                               Eigen::OuterStride<>(stride));
                fill(values, state, 30);
                actual = values;
                expected = values;
                for (int update = 0; update < 4; ++update) {
                    gpr::linalg::portable_tiles::subtract(
                        expected.data(), 64, left.data(), 64, right.data(), 64,
                        64, 64, 64, transpose);
                    gpr::linalg::portable_tiles::subtract(
                        actual.data(), stride, left.data(), 64, right.data(),
                        64, 64, 64, 64, transpose);
                    for (int j = 0; j < 64; ++j)
                        for (int i = 0; i < 64; ++i)
                            ASSERT_EQ(bits(actual(i, j)), bits(expected(i, j)))
                                << "stride=" << stride << " offset=" << offset
                                << " transpose=" << transpose
                                << " update=" << update << " row=" << i
                                << " column=" << j;
                }
                for (std::size_t i = 0; i < storage.size(); ++i) {
                    const auto relative =
                        static_cast<std::ptrdiff_t>(i) - offset;
                    const bool touched = relative >= 0 &&
                                         relative / stride < 64 &&
                                         relative % stride < 64;
                    if (!touched) {
                        ASSERT_EQ(bits(storage[i]), bits(-0.125));
                    }
                }
            }
        }
    }
}

TEST(TileProduct, InPlaceFactorMatchesTheZeroFilledCopy)
{
    Eigen::setNbThreads(1);
    std::uint64_t state = 0x19c3a75e4b21d80ULL;
    for (const int order: {1, 7, 33, 96}) {
        Eigen::MatrixXd spd(order, order);
        fill(spd, state, 1);
        spd = spd * spd.transpose();
        spd.diagonal().array() += order;
        Eigen::MatrixXd copied = Eigen::MatrixXd::Zero(order, order);
        copied.triangularView<Eigen::Lower>() =
            spd.triangularView<Eigen::Lower>();
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> reference(copied);
        ASSERT_EQ(reference.info(), Eigen::Success);

        Eigen::MatrixXd in_place = Eigen::MatrixXd::Zero(order, order);
        in_place.triangularView<Eigen::Lower>() =
            spd.triangularView<Eigen::Lower>();
        // Nonzero upper entries must survive: the lower factor does not read
        // them, and the old copy wrote only the lower triangle back.
        for (int j = 0; j < order; ++j)
            for (int i = 0; i < j; ++i)
                in_place(i, j) = 7.0 + i + j;
        ASSERT_TRUE(gpr::linalg::portable_tiles::factorLowerGeneral(
            in_place.data(), in_place.outerStride(), order));
        for (int j = 0; j < order; ++j) {
            for (int i = j; i < order; ++i)
                ASSERT_EQ(bits(in_place(i, j)), bits(copied(i, j)))
                    << order << " " << i << " " << j;
            for (int i = 0; i < j; ++i)
                ASSERT_EQ(bits(in_place(i, j)), bits(7.0 + i + j));
        }

        Eigen::MatrixXd strided(order + 3, order);
        strided.setConstant(-1.0);
        strided.topRows(order).triangularView<Eigen::Lower>() =
            spd.triangularView<Eigen::Lower>();
        strided.topRows(order)
            .triangularView<Eigen::StrictlyUpper>()
            .setConstant(3.0);
        ASSERT_TRUE(gpr::linalg::portable_tiles::factorLowerGeneral(
            strided.data(), strided.outerStride(), order));
        for (int j = 0; j < order; ++j)
            for (int i = j; i < order; ++i)
                ASSERT_EQ(bits(strided(i, j)), bits(copied(i, j)));
        for (int j = 0; j < order; ++j)
            for (int i = 0; i < j; ++i)
                ASSERT_EQ(bits(strided(i, j)), bits(3.0));
    }
}

TEST(TileProduct, WorkerOrderOnlyChangesTheSchedule)
{
    using namespace gpr::linalg::portable_tiles;
    const auto reverse = [](void* context, std::ptrdiff_t count,
                            void (*item)(void*, std::ptrdiff_t), void* data) {
        if (count > 1) ++*static_cast<int*>(context);
        while (count > 0)
            item(data, --count);
    };
    std::uint64_t seed = 0x213c4fe06f7425aULL;
    int calls = 0;
    for (const int n: {1, 31, 32, 33, 47, 48, 65, 129, 257}) {
        SCOPED_TRACE(n);
        Eigen::MatrixXd lower(n, n);
        fill(lower, seed, 2);
        lower = lower * lower.transpose();
        lower.diagonal().array() += n;
        const auto bytes = static_cast<std::size_t>(n) * n * sizeof(double);
        Eigen::MatrixXd scheduled = lower;
        ASSERT_TRUE(factorLowerGeneral(lower.data(), n, n));
        ASSERT_TRUE(
            factorLowerGeneral(scheduled.data(), n, n, reverse, &calls));
        ASSERT_EQ(std::memcmp(lower.data(), scheduled.data(), bytes), 0);
        Eigen::MatrixXd rhs(n, n);
        fill(rhs, seed, 3);
        scheduled = rhs;
        for (const bool forward: {true, false}) {
            solveLeftGeneral(lower.data(), n, forward, rhs.data(), n, n, n);
            solveLeftGeneral(lower.data(), n, forward, scheduled.data(), n, n,
                             n, reverse, &calls);
            ASSERT_EQ(std::memcmp(rhs.data(), scheduled.data(), bytes), 0);
        }
        Eigen::MatrixXd gram(n, n);
        assignTransposeGram(rhs.data(), n, gram.data(), n, n);
        assignTransposeGram(rhs.data(), n, scheduled.data(), n, n, reverse,
                            &calls);
        ASSERT_EQ(std::memcmp(gram.data(), scheduled.data(), bytes), 0);
    }
    EXPECT_GT(calls, 0);
}
