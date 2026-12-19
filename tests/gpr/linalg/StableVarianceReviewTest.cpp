// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Review fixes for the stable posterior variance: subnormal triple products
// round once, out-of-range products cancel, a non-PSD correlation is
// rejected, and the inverse-norm bound includes the triangular-solve error.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>

#include "../../../gpr/linalg/ExactSchur.h"
#include "../../../gpr/linalg/ExactSum.h"
#include "../../../gpr/ml/gp/StableBasis.h"

namespace {

class StableScope {
public:
    explicit StableScope(bool enabled)
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(enabled);
    }
    ~StableScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }
    StableScope(const StableScope&) = delete;
    StableScope& operator=(const StableScope&) = delete;

private:
    bool previous_;
};

TEST(StabilizePosteriorCovariance, ExtremeScaleGeometricMeanStaysFinite)
{
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(3, 3);
    covariance(0, 0) = 1.0e200;
    covariance(1, 1) = 1.0e250;
    covariance(2, 2) = 1.0e300;
    ASSERT_TRUE(gpr::stabilizePosteriorCovariance(covariance));
    EXPECT_TRUE(covariance.allFinite());
    EXPECT_DOUBLE_EQ(covariance(0, 0), 1.0e200);
    EXPECT_DOUBLE_EQ(covariance(1, 1), 1.0e250);
    EXPECT_DOUBLE_EQ(covariance(2, 2), 1.0e300);
    EXPECT_DOUBLE_EQ(covariance(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(covariance(0, 2), 0.0);
    EXPECT_DOUBLE_EQ(covariance(1, 2), 0.0);
}

TEST(ExactSum, TripleProductOverflowAtFiniteScale)
{
    // sigma2 - sigma2 * sigma2 * q is finite. Forming sigma2 * sigma2 in
    // binary64 overflows, and the exact sum rounds to this value.
    const double sigma2 = 1.0e200;
    const double q = 1.0e-200;
    gpr::linalg::ExactSum accumulated;
    accumulated.add(sigma2);
    accumulated.addTripleProduct(-sigma2, sigma2, q);
    const double latent = accumulated.value();
    EXPECT_TRUE(std::isfinite(latent));
    EXPECT_DOUBLE_EQ(latent, 0x1.2231b7a00d43cp+610);

    gpr::linalg::ExactSum moderate;
    moderate.addTripleProduct(3.0, 5.0, 7.0);
    EXPECT_DOUBLE_EQ(moderate.value(), 105.0);

    const double a = 0.1;
    const double b = 0.2;
    const double c = 0.3;
    const double ab = a * b;
    gpr::linalg::ExactSum split;
    split.addProduct(ab, c);
    split.addProduct(std::fma(a, b, -ab), c);
    gpr::linalg::ExactSum direct;
    direct.addTripleProduct(a, b, c);
    EXPECT_DOUBLE_EQ(direct.value(), split.value());
}

TEST(CholeskySchurTolerance, ALowerInverseNormDoesNotRejectAValidPivot)
{
    // Hager's estimate misses a column of this inverse and is several times
    // too small. A pivot between that lower-bound allowance and the allowance
    // of the true 1-norm is valid roundoff; rejecting it treats the lower
    // bound as an error bound.
    Eigen::MatrixXd factor = Eigen::MatrixXd::Zero(4, 4);
    factor.diagonal().setOnes();
    factor(1, 0) = 1.0;
    factor(2, 0) = 1.0;
    factor(2, 1) = -1.0;
    factor(3, 0) = 1.0;
    factor(3, 1) = 1.0;
    factor(3, 2) = 1.0;

    const Eigen::MatrixXd inverse = factor.triangularView<Eigen::Lower>().solve(
        Eigen::MatrixXd::Identity(4, 4));
    const double exact = inverse.cwiseAbs().colwise().sum().maxCoeff();
    const double estimate = gpr::linalg::estimateLowerInverseNorm1(
        4,
        [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            return factor.triangularView<Eigen::Lower>().solve(v);
        },
        [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            return factor.transpose().triangularView<Eigen::Upper>().solve(v);
        });
    ASSERT_LT(estimate * 2.0, exact);

    const double low =
        gpr::linalg::choleskySchurRelativeError(4, factor.norm(), estimate);
    const double high =
        gpr::linalg::choleskySchurRelativeError(4, factor.norm(), exact);
    ASSERT_GT(low, 0.0);
    ASSERT_LT(low, high);
    ASSERT_LT(high, 1.0);

    const double alpha = 0.5 * (low + high);
    Eigen::MatrixXd whitened(4, 1);
    whitened.setOnes();
    Eigen::VectorXd prior(1);
    prior(0) = whitened.squaredNorm() / (1.0 + alpha);
    gpr::linalg::ExactSum pivot;
    pivot.add(prior(0));
    for (Eigen::Index row = 0; row < whitened.rows(); ++row)
        pivot.addProduct(-whitened(row, 0), whitened(row, 0));
    const double value = pivot.value();
    ASSERT_LT(value, 0.0);
    ASSERT_GT(-value, low * prior(0));
    ASSERT_LT(-value, high * prior(0));

    const StableScope stable(true);
    EXPECT_NO_THROW(
        (void)gpr::linalg::borderedCholeskyDiagonal(prior, whitened, factor));
}

struct U192 {
    std::uint64_t w0 = 0, w1 = 0, w2 = 0;
};

int bitLength(U192 magnitude)
{
    if (magnitude.w2) return 192 - __builtin_clzll(magnitude.w2);
    if (magnitude.w1) return 128 - __builtin_clzll(magnitude.w1);
    if (magnitude.w0) return 64 - __builtin_clzll(magnitude.w0);
    return 0;
}

int getBit(U192 magnitude, int index)
{
    if (index < 0 || index >= 192) return 0;
    const std::uint64_t word = index < 64    ? magnitude.w0
                               : index < 128 ? magnitude.w1
                                             : magnitude.w2;
    return static_cast<int>((word >> (index & 63)) & 1u);
}

bool anyBelow(U192 magnitude, int index)
{
    if (index <= 0) return false;
    const int top = index < 192 ? index : 192;
    for (int i = 0; i < top; ++i)
        if (getBit(magnitude, i)) return true;
    return false;
}

U192 multiplySignificands(std::uint64_t a, std::uint64_t b, std::uint64_t c)
{
    __extension__ typedef unsigned __int128 U128;
    const U128 product = static_cast<U128>(a) * b;
    const U128 low = static_cast<U128>(static_cast<std::uint64_t>(product)) * c;
    const U128 high = (product >> 64) * c;
    U192 out;
    out.w0 = static_cast<std::uint64_t>(low);
    const U128 mid = (low >> 64) + static_cast<std::uint64_t>(high);
    out.w1 = static_cast<std::uint64_t>(mid);
    out.w2 = static_cast<std::uint64_t>(high >> 64) +
             static_cast<std::uint64_t>(mid >> 64);
    return out;
}

std::uint64_t roundShift(U192 magnitude, int shift)
{
    if (bitLength(magnitude) == 0) return 0;
    if (shift >= 0) {
        std::uint64_t quotient = 0;
        for (int i = bitLength(magnitude) - 1; i >= 0; --i)
            quotient = (quotient << 1) |
                       static_cast<std::uint64_t>(getBit(magnitude, i));
        return quotient << shift;
    }
    const int drop = -shift;
    if (drop >= 192) return 0;
    std::uint64_t quotient = 0;
    for (int i = bitLength(magnitude) - 1; i >= drop; --i)
        quotient =
            (quotient << 1) | static_cast<std::uint64_t>(getBit(magnitude, i));
    const bool round = getBit(magnitude, drop - 1) != 0;
    const bool sticky = anyBelow(magnitude, drop - 1);
    if (round && (sticky || (quotient & 1u))) ++quotient;
    return quotient;
}

// Exact triple product of finite doubles, rounded once to binary64, ties to
// even.
double exactTripleProduct(double a, double b, double c)
{
    auto split = [](double value, std::uint64_t& significand, int& exponent,
                    bool& negative) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        negative = (bits >> 63) != 0;
        const int field = static_cast<int>((bits >> 52) & 0x7ffu);
        const std::uint64_t fraction = bits & ((std::uint64_t{1} << 52) - 1);
        if (field == 0) {
            significand = fraction;
            exponent = -1074;
        } else {
            significand = fraction | (std::uint64_t{1} << 52);
            exponent = field - 1075;
        }
    };
    std::uint64_t sa, sb, sc;
    int ea, eb, ec;
    bool na, nb, nc;
    split(a, sa, ea, na);
    split(b, sb, eb, nb);
    split(c, sc, ec, nc);
    const bool negative = na ^ nb ^ nc;
    if (sa == 0 || sb == 0 || sc == 0) return negative ? -0.0 : 0.0;
    const U192 magnitude = multiplySignificands(sa, sb, sc);
    const int exponent = ea + eb + ec;
    const int width = bitLength(magnitude);
    int unbiased = width - 1 + exponent;
    if (unbiased >= 1024)
        return negative ? -std::numeric_limits<double>::infinity()
                        : std::numeric_limits<double>::infinity();
    if (unbiased < -1022) {
        const std::uint64_t quantum = roundShift(magnitude, exponent + 1074);
        const double rounded = std::ldexp(static_cast<double>(quantum), -1074);
        return negative ? -rounded : rounded;
    }
    const int excess = width - 53;
    std::uint64_t mantissa = 0;
    if (excess > 0) {
        for (int i = width - 1; i >= excess; --i)
            mantissa = (mantissa << 1) |
                       static_cast<std::uint64_t>(getBit(magnitude, i));
        const bool round = getBit(magnitude, excess - 1) != 0;
        const bool sticky = anyBelow(magnitude, excess - 1);
        if (round && (sticky || (mantissa & 1u))) ++mantissa;
        if (mantissa == (std::uint64_t{1} << 53)) {
            mantissa >>= 1;
            ++unbiased;
            if (unbiased >= 1024)
                return negative ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::infinity();
        }
    } else {
        mantissa = magnitude.w0 << -excess;
    }
    const double rounded =
        std::ldexp(static_cast<double>(mantissa), unbiased - 52);
    return negative ? -rounded : rounded;
}

TEST(ExactTripleSum, OppositelySignedLowProductsBreakRoundingTie)
{
    gpr::linalg::ExactTripleSum left, right;
    left.add(1.0);
    left.add(0x1p-53);
    left.addTripleProduct(0x1p-716, 0x1p-716, 0x1p-717);
    right.addTripleProduct(0x1p-716, 0x1p-716, -0x1p-718);
    left.merge(right);
    EXPECT_EQ(left.value(), 0x1.0000000000001p0);
}

TEST(BorderedCholeskyActionVariance, SignedLowProductsInPositivePrior)
{
    const StableScope scope(true);
    Eigen::Matrix4d prior = Eigen::Matrix4d::Zero();
    prior.diagonal() << 1.0, 0x1p-53, 0x1p-717, 0x1p-717;
    prior(2, 3) = prior(3, 2) = -0x1p-718;
    const Eigen::Vector4d weights(1.0, 1.0, 0x1p-716, 0x1p-716);
    EXPECT_EQ(gpr::linalg::borderedCholeskyActionVariance(
                  prior, weights, Eigen::VectorXd::Zero(1)),
              0x1.0000000000001p0);
}

TEST(ExactSum, SubnormalTripleProductsRoundToTheRationalValue)
{
    const double a = -0x1.6b3fef5be883dp-177;
    const double b = 0x1.86a8dee9756dep-267;
    const double c = 0x1.1da7b8026d716p-580;
    const double known = -0x0.9aa265c3cc27bp-1022;
    ASSERT_EQ(exactTripleProduct(a, b, c), known);
    gpr::linalg::ExactSum direct;
    direct.addTripleProduct(a, b, c);
    EXPECT_EQ(direct.value(), known);

    // 2^-1075 is the tie between 0 and the minimum subnormal. A triple
    // product entirely below the accumulator origin is a sticky bit and
    // has to break the tie upward.
    gpr::linalg::ExactSum sticky;
    sticky.addTripleProduct(std::ldexp(1.0, -500), std::ldexp(1.0, -500),
                            std::ldexp(1.0, -75));
    sticky.addTripleProduct(std::ldexp(1.0, -1074), std::ldexp(1.0, -1074),
                            std::ldexp(1.0, -1074));
    EXPECT_EQ(sticky.value(), std::ldexp(1.0, -1074));

    std::mt19937_64 rng(7);
    std::uniform_int_distribution<int> exponent_dist(-700, -80);
    std::uniform_int_distribution<int> target_dist(-1150, -990);
    std::uniform_int_distribution<std::uint64_t> fraction_dist(
        0, (std::uint64_t{1} << 52) - 1);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    int subnormals = 0;
    int mismatches = 0;
    for (int sample = 0; sample < 1500; ++sample) {
        const int first = exponent_dist(rng);
        const int second = exponent_dist(rng);
        const int third = target_dist(rng) - first - second;
        if (third < -1022 || third > 1023) continue;
        auto draw = [&](int exponent) {
            const std::uint64_t significand =
                (std::uint64_t{1} << 52) | fraction_dist(rng);
            double value =
                std::ldexp(static_cast<double>(significand), exponent - 52);
            if (sign_dist(rng)) value = -value;
            return value;
        };
        const double left = draw(first);
        const double middle = draw(second);
        const double right = draw(third);
        const double expected = exactTripleProduct(left, middle, right);
        gpr::linalg::ExactSum sum;
        sum.addTripleProduct(left, middle, right);
        const double got = sum.value();
        if (std::isfinite(expected) && expected != 0.0 &&
            std::fpclassify(expected) == FP_SUBNORMAL)
            ++subnormals;
        if (std::memcmp(&expected, &got, sizeof(expected)) != 0) ++mismatches;
    }
    EXPECT_GT(subnormals, 0);
    EXPECT_EQ(mismatches, 0);
}

TEST(ExactSum, OutOfRangeTripleProductsCancel)
{
    const double big = std::numeric_limits<double>::max();
    gpr::linalg::ExactSum sum;
    sum.addTripleProduct(big, big, big);
    sum.addTripleProduct(-big, big, big);
    EXPECT_FALSE(std::isnan(sum.value()));
    EXPECT_EQ(sum.value(), 0.0);
}

TEST(StabilizePosteriorCovariance, NonPsdAndOverflowingRatioAreRejected)
{
    Eigen::MatrixXd indefinite(2, 2);
    indefinite << 1.0, 2.0, 2.0, 1.0;
    EXPECT_FALSE(gpr::stabilizePosteriorCovariance(indefinite));

    Eigen::MatrixXd overflow(2, 2);
    overflow << 1.0e-200, 1.0e200, 1.0e200, 1.0e-200;
    EXPECT_FALSE(gpr::stabilizePosteriorCovariance(overflow));

    // One ulp above a perfect correlation is rounding, not a bad input.
    Eigen::MatrixXd rounded(2, 2);
    const double adjacent = std::nextafter(1.0, 2.0);
    rounded << 1.0, adjacent, adjacent, 1.0;
    EXPECT_TRUE(gpr::stabilizePosteriorCovariance(rounded));
    EXPECT_DOUBLE_EQ(rounded(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(rounded(1, 1), 1.0);
}

TEST(InverseNorm, ResidualCorrectionCertifiesTheDenseBound)
{
    Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(4, 4);
    lower.diagonal().setOnes();
    lower(1, 0) = 0.3;
    lower(2, 0) = -0.7;
    lower(2, 1) = 1.5;
    lower(3, 0) = 0.2;
    lower(3, 1) = -1.1;
    lower(3, 2) = 0.4;
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(4, 4);
    const Eigen::MatrixXd inverse =
        lower.triangularView<Eigen::Lower>().solve(identity);
    ASSERT_TRUE(inverse.allFinite());
    const double computed = inverse.cwiseAbs().colwise().sum().maxCoeff();
    const Eigen::MatrixXd residual = identity - lower * inverse;
    ASSERT_TRUE(residual.allFinite());
    const double residual_norm = residual.cwiseAbs().colwise().sum().maxCoeff();
    const double factor_norm = lower.cwiseAbs().colwise().sum().maxCoeff();
    const double certified = gpr::linalg::upperInverseNorm1FromResidual(
        computed, residual_norm, factor_norm, lower.rows());
    const double dense = gpr::linalg::upperInverseNorm1(lower);
    const double bare =
        gpr::linalg::upperInverseNorm1FromComputed(computed, lower.rows());
    EXPECT_DOUBLE_EQ(certified, dense);
    EXPECT_GT(certified, bare);
    EXPECT_TRUE(std::isfinite(certified));
}

// A unit-diagonal correlation with one oversized off-diagonal is indefinite
// by more than the unit-scale backward error. The previous allowance grew
// with that entry and accepted this matrix; the unit-scale bound rejects it.
TEST(StabilizePosteriorCovariance, LargeEntryDoesNotWidenTheAllowance)
{
    constexpr int n = 32;
    const double eps = std::numeric_limits<double>::epsilon();
    const double unit_allowance = static_cast<double>(n) * std::sqrt(eps);
    const double entry =
        1.0 + unit_allowance + 0.5 * unit_allowance * unit_allowance;
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Identity(n, n);
    covariance(0, 1) = entry;
    covariance(1, 0) = entry;
    const double smallest = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(
                                covariance, Eigen::EigenvaluesOnly)
                                .eigenvalues()
                                .minCoeff();
    const double widened =
        unit_allowance * std::max(1.0, covariance.cwiseAbs().maxCoeff());
    ASSERT_LT(smallest, -unit_allowance);
    ASSERT_GE(smallest, -widened);
    EXPECT_FALSE(gpr::stabilizePosteriorCovariance(covariance));
}

}  // namespace
