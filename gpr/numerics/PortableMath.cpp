// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "PortableMath.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

#include "thirdparty/fdlibm_erf_coefficients.h"

extern "C" {
double gpr_core_exp(double);
double gpr_core_log(double);
double gpr_core_lgamma(double);
}

namespace gpr::numerics {
double exp(double x) noexcept
{
    return gpr_core_exp(x);
}
double log(double x) noexcept
{
    return gpr_core_log(x);
}
double lgamma(double x) noexcept
{
    return gpr_core_lgamma(x);
}

namespace {
// Evaluate pairs of coefficients in increasing degree with separate products
// and sums. The order is part of the quadrature reference arithmetic.
template <std::size_t N>
double pairedPolynomial(const std::array<double, N>& coefficients, double x)
{
    const double x2 = x * x;
    const double x4 = x2 * x2;
    const std::array powers{1.0, x2, x4, x4 * x2, x4 * x4};
    double result = coefficients[0] + x * coefficients[1];
    for (std::size_t index = 2; index < N; index += 2) {
        double pair = coefficients[index];
        if (index + 1 < N) {
            pair += x * coefficients[index + 1];
        }
        result += powers[index / 2] * pair;
    }
    return result;
}

double nearZeroRatio(double x)
{
    const double square = x * x;
    return pairedPolynomial(fdlibm::kNearZeroNumerator, square) /
           pairedPolynomial(fdlibm::kNearZeroDenominator, square);
}

double nearOneRatio(double magnitude)
{
    const double offset = magnitude - 1.0;
    return pairedPolynomial(fdlibm::kNearOneNumerator, offset) /
           pairedPolynomial(fdlibm::kNearOneDenominator, offset);
}

// The scalar reference selects the two tail approximants by the high word
// near 20/7. Each function retains its own cutoff.
double positiveErfcTail(double x, std::uint32_t breakpoint)
{
    const double inverse_square = 1.0 / (x * x);
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const double correction =
        (bits >> 32) < breakpoint
            ? pairedPolynomial(fdlibm::kNearTailNumerator, inverse_square) /
                  pairedPolynomial(fdlibm::kNearTailDenominator, inverse_square)
            : pairedPolynomial(fdlibm::kFarTailNumerator, inverse_square) /
                  pairedPolynomial(fdlibm::kFarTailDenominator, inverse_square);
    // Split the exponent at a truncated input so the tail avoids rounding
    // the whole square before evaluating the two exponential factors.
    const double high = std::bit_cast<double>(bits & 0xffffffff00000000ULL);
    const double value =
        exp(-high * high - 0.5625) * exp((high - x) * (high + x) + correction);
    return value / x;
}
}  // namespace

double erf(double x) noexcept
{
    const double magnitude = std::abs(x);
    if (std::isnan(x) || x == 0.0) return x;
    if (magnitude < 0.84375) {
        if (magnitude < 0x1p-28) {
            return magnitude < 0x1p-1015
                       ? 0.0625 * (16.0 * x +
                                   (16.0 * fdlibm::kNearZeroCorrection) * x)
                       : x + fdlibm::kNearZeroCorrection * x;
        }
        return x + x * nearZeroRatio(x);
    }
    const bool negative = std::signbit(x);
    if (magnitude < 1.25) {
        const double ratio = nearOneRatio(magnitude);
        return negative ? -fdlibm::kErfOneAnchor - ratio
                        : fdlibm::kErfOneAnchor + ratio;
    }
    if (magnitude >= 6.0) return negative ? -1.0 : 1.0;
    const double tail = positiveErfcTail(magnitude, 0x4006db6eU);
    return negative ? tail - 1.0 : 1.0 - tail;
}

double erfc(double x) noexcept
{
    const double magnitude = std::abs(x);
    if (std::isnan(x)) return x;
    if (magnitude < 0.84375) {
        if (magnitude < 0x1p-56) return 1.0 - x;
        const double scaled = x * nearZeroRatio(x);
        return x < 0.25 ? 1.0 - (x + scaled) : 0.5 - (scaled + (x - 0.5));
    }
    const bool negative = std::signbit(x);
    if (magnitude < 1.25) {
        const double ratio = nearOneRatio(magnitude);
        return negative ? 1.0 + (fdlibm::kErfOneAnchor + ratio)
                        : (1.0 - fdlibm::kErfOneAnchor) - ratio;
    }
    if (magnitude >= 28.0 || (negative && magnitude >= 6.0)) {
        return negative ? 2.0 : 0.0;
    }
    const double tail = positiveErfcTail(magnitude, 0x4006db6dU);
    return negative ? 2.0 - tail : tail;
}
}  // namespace gpr::numerics
