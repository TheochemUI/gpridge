// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace gpr::linalg {

inline double twoSumResidual(double a, double b, double rounded)
{
    return std::abs(a) >= std::abs(b) ? (a - rounded) + b
                                     : (b - rounded) + a;
}

// The bounded operands keep products, FMA residuals, and all partial sums
// normal or zero for an int-sized dot. Other inputs use the exact backend.
// The certificate encloses the exact sum within one binary64 rounding cell.
inline bool tryCertifiedProduct(const double* left, const double* right,
                                int length, double& result)
{
    if (length < 0 || std::fegetround() != FE_TONEAREST) return false;
    double sum = 0.0;
    double correction = 0.0;
    double absolute_residuals = 0.0;
    const auto add = [&](double value) {
        const double next = sum + value;
        const double residual = twoSumResidual(sum, value, next);
        correction += residual;
        absolute_residuals += std::abs(residual);
        sum = next;
    };
    for (int i = 0; i < length; ++i) {
        const double a = left[i], b = right[i];
        uint64_t bits_a, bits_b;
        std::memcpy(&bits_a, &a, sizeof(a));
        std::memcpy(&bits_b, &b, sizeof(b));
        bits_a &= UINT64_C(0x7fffffffffffffff);
        bits_b &= UINT64_C(0x7fffffffffffffff);
        if (bits_a >= UINT64_C(0x7ff0000000000000) ||
            bits_b >= UINT64_C(0x7ff0000000000000))
            return false;
        if (bits_a == 0 || bits_b == 0) continue;
        if (std::abs(a) < 0x1p-400 || std::abs(a) > 0x1p400 ||
            std::abs(b) < 0x1p-400 || std::abs(b) > 0x1p400)
            return false;
        const double product = a * b;
        add(product);
        add(std::fma(a, b, -product));
    }
    if (absolute_residuals == 0.0) {
        result = sum;
        return true;
    }

    // For m <= 2n additions and u = 2^-53, the error in correction is
    // bounded by gamma_(m-1)/(1-gamma_(m-1)) times absolute_residuals.
    // With n <= INT_MAX this factor is strictly below 4nu = n*2^-51.
    const double infinity = std::numeric_limits<double>::infinity();
    const double bound = std::nextafter(
        (static_cast<double>(length) * 0x1p-51) * absolute_residuals,
        infinity);
    const double rounded = sum + correction;
    const double residual = twoSumResidual(sum, correction, rounded);
    const double previous = std::nextafter(rounded, -infinity);
    const double following = std::nextafter(rounded, infinity);
    if (!std::isfinite(previous) || !std::isfinite(following)) return false;
    const double lower_radius = (rounded - previous) * 0.5;
    const double upper_radius = (following - rounded) * 0.5;
    const double lower = std::nextafter(residual - bound, -infinity);
    const double upper = std::nextafter(residual + bound, infinity);
    if (lower > -lower_radius && upper < upper_radius) {
        result = rounded;
        return true;
    }
    return false;
}

}  // namespace gpr::linalg
