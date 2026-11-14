// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include "OzakiSchemeII.h"

#if !defined(__CUDACC_RTC__)
#include <cmath>
#endif

namespace gpr::linalg {
namespace {

SCHEME_II_HD uint32_t mod_i64(int64_t value, uint32_t modulus)
{
    int64_t reduced = value % static_cast<int64_t>(modulus);
    if (reduced < 0) reduced += static_cast<int64_t>(modulus);
    return static_cast<uint32_t>(reduced);
}

SCHEME_II_HD uint32_t pow2_mod(int exponent, uint32_t modulus)
{
    uint64_t result = 1;
    uint64_t base = 2 % modulus;
    while (exponent > 0) {
        if (exponent & 1) result = (result * base) % modulus;
        base = (base * base) % modulus;
        exponent >>= 1;
    }
    return static_cast<uint32_t>(result);
}

SCHEME_II_HD uint32_t mul_mod(uint32_t left, uint32_t right, uint32_t modulus)
{
    return static_cast<uint32_t>((static_cast<uint64_t>(left) * right) %
                                 modulus);
}

SCHEME_II_HD double scheme_ii_frexp(double value, int* exponent)
{
#if defined(__CUDA_ARCH__)
    return frexp(value, exponent);
#else
    return std::frexp(value, exponent);
#endif
}

SCHEME_II_HD double scheme_ii_ldexp(double value, int exponent)
{
#if defined(__CUDA_ARCH__)
    return ldexp(value, exponent);
#else
    return std::ldexp(value, exponent);
#endif
}

SCHEME_II_HD bool scheme_ii_isfinite(double value)
{
#if defined(__CUDA_ARCH__)
    return isfinite(value);
#else
    return std::isfinite(value);
#endif
}

SCHEME_II_HD double scheme_ii_nan()
{
#if defined(__CUDA_ARCH__)
    return nan("");
#else
    return std::nan("");
#endif
}

SCHEME_II_HD void split_significand(double value, int64_t* sig, int* exponent)
{
    if (value == 0.0) {
        *sig = 0;
        *exponent = 0;
        return;
    }
    int binary = 0;
    const double fraction = scheme_ii_frexp(value, &binary);
    *sig = static_cast<int64_t>(scheme_ii_ldexp(fraction, 53));
    *exponent = binary - 53;
}

template <typename Wide>
SCHEME_II_HD bool wide_is_zero(const Wide& value)
{
    for (uint64_t limb: value.limb)
        if (limb != 0) return false;
    return true;
}

SCHEME_II_HD uint32_t wide_mod(const SchemeIIWide& value, uint32_t modulus)
{
    uint64_t fold = 1;
    uint64_t result = 0;
    uint64_t power = 1;
    for (int i = 0; i < SchemeIIWide::kLimbs; ++i) {
        uint64_t limb = value.limb[i];
        for (int half = 0; half < 2; ++half) {
            const uint64_t chunk = limb & 0xffffffffu;
            result = (result + chunk * power) % modulus;
            power = (power * (static_cast<uint64_t>(1) << 32)) % modulus;
            limb >>= 32;
        }
        (void)fold;
    }
    return static_cast<uint32_t>(result);
}

SCHEME_II_HD SchemeIIWide wide_mul_small(SchemeIIWide value, uint32_t factor)
{
    uint64_t carry = 0;
    for (int i = 0; i < SchemeIIWide::kLimbs; ++i) {
        const uint64_t low = value.limb[i] & 0xffffffffu;
        const uint64_t high = value.limb[i] >> 32;
        const uint64_t low_product = low * factor + (carry & 0xffffffffu);
        const uint64_t high_product =
            high * factor + (carry >> 32) + (low_product >> 32);
        value.limb[i] = (low_product & 0xffffffffu) | (high_product << 32);
        carry = high_product >> 32;
    }
    return value;
}

template <typename Wide>
SCHEME_II_HD Wide wide_add(Wide left, const Wide& right)
{
    uint64_t carry = 0;
    for (int i = 0; i < Wide::kLimbs; ++i) {
        const uint64_t sum = left.limb[i] + right.limb[i];
        const uint64_t carry_sum = sum < left.limb[i] ? 1 : 0;
        const uint64_t with_carry = sum + carry;
        const uint64_t carry_extra = with_carry < sum ? 1 : 0;
        left.limb[i] = with_carry;
        carry = carry_sum + carry_extra;
    }
    return left;
}

template <typename Wide>
SCHEME_II_HD int wide_cmp(const Wide& left, const Wide& right)
{
    for (int i = Wide::kLimbs - 1; i >= 0; --i) {
        if (left.limb[i] < right.limb[i]) return -1;
        if (left.limb[i] > right.limb[i]) return 1;
    }
    return 0;
}

template <typename Wide>
SCHEME_II_HD Wide wide_sub(Wide left, const Wide& right)
{
    uint64_t borrow = 0;
    for (int i = 0; i < Wide::kLimbs; ++i) {
        const uint64_t base = left.limb[i];
        const uint64_t term = right.limb[i];
        uint64_t diff = base - term;
        uint64_t borrow_out = base < term ? 1 : 0;
        if (borrow) {
            if (diff == 0) borrow_out = 1;
            diff -= 1;
        }
        left.limb[i] = diff;
        borrow = borrow_out;
    }
    return left;
}

template <typename Wide>
SCHEME_II_HD int wide_msb(const Wide& value)
{
    for (int i = Wide::kLimbs - 1; i >= 0; --i) {
        if (value.limb[i] == 0) continue;
        int bit = 63;
        uint64_t word = value.limb[i];
        while ((word & (static_cast<uint64_t>(1) << bit)) == 0)
            --bit;
        return i * 64 + bit;
    }
    return -1;
}

template <typename Wide>
SCHEME_II_HD uint64_t wide_extract_bits(const Wide& value, int low, int count)
{
    uint64_t result = 0;
    for (int bit = 0; bit < count && bit < 64; ++bit) {
        const int index = low + bit;
        if (index < 0) continue;
        const int limb = index / 64;
        const int offset = index % 64;
        if (limb >= Wide::kLimbs) break;
        if ((value.limb[limb] >> offset) & 1u)
            result |= static_cast<uint64_t>(1) << bit;
    }
    return result;
}

template <typename Wide>
SCHEME_II_HD bool wide_any_low_bits(const Wide& value, int count)
{
    for (int i = 0; i < Wide::kLimbs && count > 0; ++i, count -= 64) {
        if (count >= 64) {
            if (value.limb[i] != 0) return true;
        } else {
            return (value.limb[i] & ((uint64_t(1) << count) - 1)) != 0;
        }
    }
    return false;
}

SCHEME_II_HD uint32_t mod_inverse(uint32_t value, uint32_t modulus)
{
    int64_t old_r = modulus;
    int64_t r = value;
    int64_t old_s = 0;
    int64_t s = 1;
    while (r != 0) {
        const int64_t q = old_r / r;
        const int64_t next_r = old_r - q * r;
        old_r = r;
        r = next_r;
        const int64_t next_s = old_s - q * s;
        old_s = s;
        s = next_s;
    }
    int64_t inverse = old_s % static_cast<int64_t>(modulus);
    if (inverse < 0) inverse += modulus;
    return static_cast<uint32_t>(inverse);
}

template <typename Wide>
SCHEME_II_HD double wide_unscale(const Wide& coefficient, int exponent)
{
    if (wide_is_zero(coefficient)) return 0.0;
    const int msb = wide_msb(coefficient);
    // Subnormal values round on the 2^-1074 grid, without an intermediate
    // rounding to 53 significant bits.
    const int subnormal_shift = exponent < -1074 ? -1074 - exponent : 0;
    const int shift = msb - 52 > subnormal_shift ? msb - 52 : subnormal_shift;
    uint64_t mantissa = 0;
    int binary = exponent;
    if (shift > 0) {
        mantissa = wide_extract_bits(coefficient, shift, 53);
        const int round_bit =
            static_cast<int>(wide_extract_bits(coefficient, shift - 1, 1));
        const bool sticky = wide_any_low_bits(coefficient, shift - 1);
        if (round_bit && (sticky || (mantissa & 1ull))) ++mantissa;
        if (mantissa == (1ull << 53)) {
            mantissa >>= 1;
            ++binary;
        }
        binary += shift;
    } else {
        mantissa = wide_extract_bits(coefficient, 0, msb + 1);
    }
    double magnitude = scheme_ii_ldexp(static_cast<double>(mantissa), binary);
    return coefficient.negative ? -magnitude : magnitude;
}

}  // namespace

SCHEME_II_HD bool scaleSchemeII(const double* left, const double* right,
                                int length, SchemeIIIntegers* scaled)
{
    if (scaled == nullptr || length < 0 || length > SchemeIIIntegers::kMaxTerms)
        return false;
    scaled->length = length;
    int align = 0;
    bool have = false;
    for (int i = 0; i < length; ++i) {
        if (!scheme_ii_isfinite(left[i]) || !scheme_ii_isfinite(right[i]))
            return false;
        split_significand(left[i], &scaled->left_sig[i], &scaled->left_exp[i]);
        split_significand(right[i], &scaled->right_sig[i],
                          &scaled->right_exp[i]);
        if (scaled->left_sig[i] == 0 || scaled->right_sig[i] == 0) continue;
        const int product_exp = scaled->left_exp[i] + scaled->right_exp[i];
        if (!have || product_exp < align) align = product_exp;
        have = true;
    }
    scaled->align_exp = have ? align : 0;
    return true;
}

SCHEME_II_HD uint32_t modularProductSchemeII(const SchemeIIIntegers& scaled,
                                             uint32_t modulus)
{
    uint64_t acc = 0;
    for (int i = 0; i < scaled.length; ++i) {
        if (scaled.left_sig[i] == 0 || scaled.right_sig[i] == 0) continue;
        const int shift =
            scaled.left_exp[i] + scaled.right_exp[i] - scaled.align_exp;
        if (shift < 0) continue;
        const uint32_t left = mod_i64(scaled.left_sig[i], modulus);
        const uint32_t right = mod_i64(scaled.right_sig[i], modulus);
        uint32_t term = mul_mod(left, right, modulus);
        term = mul_mod(term, pow2_mod(shift, modulus), modulus);
        acc += term;
        if (acc >= modulus) acc -= modulus;
    }
    return static_cast<uint32_t>(acc);
}

SCHEME_II_HD SchemeIIWide crtSchemeII(const uint32_t* residues)
{
    SchemeIIWide value{};
    value.limb[0] = residues[0];
    SchemeIIWide modulus{};
    modulus.limb[0] = schemeIIModulus(0);
    for (int i = 1; i < kSchemeIIModulusCount; ++i) {
        const uint32_t current = schemeIIModulus(i);
        const uint32_t value_mod = wide_mod(value, current);
        const uint32_t modulus_mod = wide_mod(modulus, current);
        uint32_t delta = residues[i] >= value_mod
                             ? residues[i] - value_mod
                             : current - (value_mod - residues[i]);
        delta = mul_mod(delta, mod_inverse(modulus_mod, current), current);
        SchemeIIWide step = wide_mul_small(modulus, delta);
        value = wide_add(value, step);
        modulus = wide_mul_small(modulus, current);
    }
    SchemeIIWide half = modulus;
    uint64_t carry = 0;
    // half = modulus >> 1
    for (int i = SchemeIIWide::kLimbs - 1; i >= 0; --i) {
        const uint64_t word = half.limb[i];
        half.limb[i] = (word >> 1) | (carry ? 0x8000000000000000ull : 0ull);
        carry = word & 1ull;
    }
    if (wide_cmp(value, half) > 0) {
        value = wide_sub(modulus, value);
        value.negative = true;
    }
    return value;
}

SCHEME_II_HD double unscaleSchemeII(const SchemeIIWide& coefficient,
                                    int exponent)
{
    return wide_unscale(coefficient, exponent);
}

SCHEME_II_HD void ExactProductAccumulator::add(const SchemeIIWide& coefficient,
                                               int exponent)
{
    Wide shifted{};
    shifted.negative = coefficient.negative;
    const int shift = exponent - kMinExponent;
    const int word = shift / 64;
    const int bits = shift % 64;
    for (int i = 0; i < SchemeIIWide::kLimbs; ++i) {
        if (coefficient.limb[i] == 0) continue;
        shifted.limb[word + i] |= coefficient.limb[i] << bits;
        if (bits != 0)
            shifted.limb[word + i + 1] |= coefficient.limb[i] >> (64 - bits);
    }
    if (total.negative == shifted.negative) {
        total = wide_add(total, shifted);
    } else if (wide_cmp(total, shifted) >= 0) {
        total = wide_sub(total, shifted);
    } else {
        total = wide_sub(shifted, total);
    }
}

SCHEME_II_HD double ExactProductAccumulator::value() const
{
    return wide_unscale(total, kMinExponent);
}

SCHEME_II_HD bool takeSchemeIIWindow(const SchemeIIIntegers& scaled,
                                     char* consumed, SchemeIIIntegers* window)
{
    if (consumed == nullptr || window == nullptr) return false;
    int lead = 0;
    bool have = false;
    for (int i = 0; i < scaled.length; ++i) {
        if (consumed[i]) continue;
        if (scaled.left_sig[i] == 0 || scaled.right_sig[i] == 0) {
            consumed[i] = 1;
            continue;
        }
        const int product_exp = scaled.left_exp[i] + scaled.right_exp[i];
        if (!have || product_exp > lead) lead = product_exp;
        have = true;
    }
    if (!have) return false;
    const int align = lead - kSchemeIIMaxShift;
    window->length = 0;
    window->align_exp = align;
    for (int i = 0; i < scaled.length; ++i) {
        if (consumed[i]) continue;
        if (scaled.left_sig[i] == 0 || scaled.right_sig[i] == 0) continue;
        const int product_exp = scaled.left_exp[i] + scaled.right_exp[i];
        if (product_exp < align) continue;
        const int slot = window->length;
        window->left_sig[slot] = scaled.left_sig[i];
        window->right_sig[slot] = scaled.right_sig[i];
        window->left_exp[slot] = scaled.left_exp[i];
        window->right_exp[slot] = scaled.right_exp[i];
        window->length += 1;
        consumed[i] = 1;
    }
    return window->length > 0;
}

SCHEME_II_HD double schemeIIProductRaw(const double* left, const double* right,
                                       int length)
{
    if (length < 0 || (length > 0 && (left == nullptr || right == nullptr)))
        return scheme_ii_nan();
    ExactProductAccumulator total{};
    for (int offset = 0; offset < length;) {
        const int remaining = length - offset;
        const int count = remaining < SchemeIIIntegers::kMaxTerms
                              ? remaining
                              : SchemeIIIntegers::kMaxTerms;
        SchemeIIIntegers scaled{};
        if (!scaleSchemeII(left + offset, right + offset, count, &scaled))
            return scheme_ii_nan();
        char consumed[SchemeIIIntegers::kMaxTerms] = {};
        SchemeIIIntegers window{};
        while (takeSchemeIIWindow(scaled, consumed, &window)) {
            uint32_t residues[kSchemeIIModulusCount];
            for (int i = 0; i < kSchemeIIModulusCount; ++i)
                residues[i] =
                    modularProductSchemeII(window, schemeIIModulus(i));
            total.add(crtSchemeII(residues), window.align_exp);
        }
        offset += count;
    }
    return total.value();
}

}  // namespace gpr::linalg
