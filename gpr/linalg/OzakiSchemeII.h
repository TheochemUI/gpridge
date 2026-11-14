// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// Ozaki Scheme II for the predict contraction: scale each term to an integer
// significand, multiply modulo pairwise-coprime moduli, reconstruct one
// integer with the Chinese Remainder Theorem, then unscale by the power of two.
// This is not a significand slice split and not a cast to a wider floating
// type.
//
// Each exponent window is reconstructed exactly. Window and chunk totals
// stay in an integer accumulator until the final binary64 rounding.

#if defined(__CUDACC_RTC__)
#ifndef UINT32_MAX
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int64_t = long long;
#endif
#else
#include <cstdint>
#endif

#if defined(__CUDACC_RTC__)
#define SCHEME_II_HD __device__
#elif defined(__CUDACC__)
#define SCHEME_II_HD inline __host__ __device__
#else
#define SCHEME_II_HD inline
#endif

namespace gpr::linalg {

inline constexpr int kSchemeIIModulusCount = 8;

// 128 terms of 106-bit significand products, shifted by this many bits,
// stay strictly inside the 238-bit product of schemeIIModulus().
inline constexpr int kSchemeIIMaxShift = 120;

// Pairwise-coprime moduli. Returned by value so device code does not load a
// function-local static.
SCHEME_II_HD constexpr uint32_t schemeIIModulus(int index)
{
    switch (index) {
        case 0:
            return 998244353u;
        case 1:
            return 985661441u;
        case 2:
            return 975175681u;
        case 3:
            return 469762049u;
        case 4:
            return 167772161u;
        case 5:
            return 1004535809u;
        case 6:
            return 2013265921u;
        case 7:
            return 1811939329u;
        default:
            return 0u;
    }
}

#if !defined(__CUDACC_RTC__)
inline const uint32_t* schemeIIModuli()
{
    static const uint32_t moduli[kSchemeIIModulusCount] = {
        schemeIIModulus(0), schemeIIModulus(1), schemeIIModulus(2),
        schemeIIModulus(3), schemeIIModulus(4), schemeIIModulus(5),
        schemeIIModulus(6), schemeIIModulus(7)};
    return moduli;
}
#endif

struct SchemeIIIntegers {
    static constexpr int kMaxTerms = 128;
    int length = 0;
    int align_exp = 0;
    int64_t left_sig[kMaxTerms]{};
    int64_t right_sig[kMaxTerms]{};
    int left_exp[kMaxTerms]{};
    int right_exp[kMaxTerms]{};
};

// Scale both operands. The integer term is left_sig * right_sig * 2^(exp sum -
// align).
SCHEME_II_HD bool scaleSchemeII(const double* left, const double* right,
                                int length, SchemeIIIntegers* scaled);

// Sum of the scaled integer products modulo one modulus.
// A term below align_exp is left for a lower window and does not clear the sum.
SCHEME_II_HD uint32_t modularProductSchemeII(const SchemeIIIntegers& scaled,
                                             uint32_t modulus);

// Copy the leading unconsumed terms whose product exponents fit in one modulus
// window. `consumed` has one byte per scaled term.
SCHEME_II_HD bool takeSchemeIIWindow(const SchemeIIIntegers& scaled,
                                     char* consumed, SchemeIIIntegers* window);

struct SchemeIIWide {
    static constexpr int kLimbs = 4;
    uint64_t limb[kLimbs]{};
    bool negative = false;
};

// Reconstruct the signed integer from residues of schemeIIModulus().
SCHEME_II_HD SchemeIIWide crtSchemeII(const uint32_t* residues);

// coefficient * 2^exponent, rounded to binary64.
SCHEME_II_HD double unscaleSchemeII(const SchemeIIWide& coefficient,
                                    int exponent);

// Finite binary64 factors have significand exponents in [-1126, 971].
// Windows start at least at 2*(-1126)-120 = -2372. A product is below
// 2^2048; INT_MAX terms sum to less than 2^2079. Seventy 64-bit limbs
// cover that whole interval, including cancellation between windows.
struct ExactProductAccumulator {
    static constexpr int kMinExponent = -2372;
    struct Wide {
        static constexpr int kLimbs = 70;
        uint64_t limb[kLimbs]{};
        bool negative = false;
    } total{};

    // coefficient and exponent are the result of a bounded CRT window.
    SCHEME_II_HD void add(const SchemeIIWide& coefficient, int exponent);
    SCHEME_II_HD double value() const;
};

// Any nonnegative int length; storage is bounded independently of length.
SCHEME_II_HD double schemeIIProductRaw(const double* left, const double* right,
                                       int length);

}  // namespace gpr::linalg

#include "OzakiSchemeII.inl"
