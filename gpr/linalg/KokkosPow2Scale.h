// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#ifndef GPR_LINALG_KOKKOS_POW2_SCALE_H_
#define GPR_LINALG_KOKKOS_POW2_SCALE_H_

#include <Kokkos_BitManipulation.hpp>
#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

// Kokkos::ilogb and Kokkos::scalbn first appear in Kokkos 5.1.0; 4.7.x and
// 5.0.x declare the names only as comments in Kokkos_MathematicalFunctions.hpp.
#if defined(KOKKOS_VERSION) && KOKKOS_VERSION >= 50100
#define GPR_KOKKOS_HAS_ILOGB_SCALBN 1
#else
#define GPR_KOKKOS_HAS_ILOGB_SCALBN 0
#endif

namespace gpr::linalg::detail::pow2 {

template <class T>
struct Ieee;
template <>
struct Ieee<float> {
    using Bits = std::uint32_t;
};
template <>
struct Ieee<double> {
    using Bits = std::uint64_t;
};

template <class T>
struct Layout {
    static_assert(std::numeric_limits<T>::is_iec559 &&
                      std::numeric_limits<T>::radix == 2,
                  "binary power-of-two scaling needs IEEE-754 binary types");
    using Bits = typename Ieee<std::remove_cv_t<T>>::Bits;
    static constexpr int total_bits = 8 * static_cast<int>(sizeof(Bits));
    static constexpr int frac_bits = std::numeric_limits<T>::digits - 1;
    static constexpr int exponent_bits = total_bits - 1 - frac_bits;
    static constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
    static constexpr int all_ones = (1 << exponent_bits) - 1;
    static constexpr Bits frac_mask = (Bits(1) << frac_bits) - 1;
    static constexpr Bits sign_mask = Bits(1) << (total_bits - 1);
};

/// Exact ilogb with the std::ilogb contract: the unbiased exponent of abs(x),
/// subnormals included; FP_ILOGB0 for zero, INT_MAX for infinity and
/// FP_ILOGBNAN for NaN. Integer-only, so it does not depend on the device's
/// subnormal handling.
template <class T>
KOKKOS_INLINE_FUNCTION int portable_ilogb(T x)
{
    using L = Layout<T>;
    using Bits = typename L::Bits;
    const Bits mag = Kokkos::bit_cast<Bits>(x) & ~L::sign_mask;
    const int biased = static_cast<int>(mag >> L::frac_bits);
    const Bits frac = mag & L::frac_mask;
    if (biased == L::all_ones)
        return frac == 0 ? std::numeric_limits<int>::max() : FP_ILOGBNAN;
    if (biased == 0) {
        if (frac == 0) return FP_ILOGB0;
        const int msb = L::total_bits - 1 - Kokkos::countl_zero(frac);
        return msb + 1 - L::bias - L::frac_bits;
    }
    return biased - L::bias;
}

/// Exact scalbn with the std::scalbn contract under round-to-nearest-even:
/// x * 2^n in one step, with a single rounding only when the result is
/// subnormal. Zero, infinity and NaN pass through; overflow gives a signed
/// infinity and total underflow a signed zero. Any int n is accepted.
template <class T>
KOKKOS_INLINE_FUNCTION T portable_scalbn(T x, int n)
{
    using L = Layout<T>;
    using Bits = typename L::Bits;
    const Bits bits = Kokkos::bit_cast<Bits>(x);
    const Bits sign = bits & L::sign_mask;
    const Bits mag = bits & ~L::sign_mask;
    const int biased = static_cast<int>(mag >> L::frac_bits);
    const Bits frac = mag & L::frac_mask;
    if (biased == L::all_ones || mag == 0) return x;

    // abs(x) = m * 2^e with m in [2^frac_bits, 2^(frac_bits+1)).
    Bits m;
    long long e;
    if (biased == 0) {
        const int shift =
            Kokkos::countl_zero(frac) - (L::total_bits - 1 - L::frac_bits);
        m = frac << shift;
        e = static_cast<long long>(1 - L::bias - L::frac_bits - shift);
    } else {
        m = frac | (Bits(1) << L::frac_bits);
        e = static_cast<long long>(biased - L::bias - L::frac_bits);
    }

    // The scaled magnitude is 1.f * 2^top.
    const long long top = e + static_cast<long long>(n) + L::frac_bits;
    Bits result;
    if (top > L::bias) {
        result = sign | (static_cast<Bits>(L::all_ones) << L::frac_bits);
    } else if (top >= 1 - L::bias) {
        result = sign | (static_cast<Bits>(top + L::bias) << L::frac_bits) |
                 (m & L::frac_mask);
    } else {
        const long long drop = (1 - L::bias) - top;
        if (drop > L::frac_bits + 1) {
            result = sign;
        } else {
            const int r = static_cast<int>(drop);
            Bits q = m >> r;
            const Bits rem = m & ((Bits(1) << r) - 1);
            const Bits half = Bits(1) << (r - 1);
            if (rem > half || (rem == half && (q & 1) != 0)) ++q;
            result = sign | q;
        }
    }
    return Kokkos::bit_cast<T>(result);
}

/// Kokkos' own math where the installed Kokkos provides it, otherwise the
/// portable implementation; both obey the std contracts above.
template <class T>
KOKKOS_INLINE_FUNCTION int ilogb(T x)
{
#if GPR_KOKKOS_HAS_ILOGB_SCALBN
    return Kokkos::ilogb(x);
#else
    return portable_ilogb(x);
#endif
}

template <class T>
KOKKOS_INLINE_FUNCTION T scalbn(T x, int n)
{
#if GPR_KOKKOS_HAS_ILOGB_SCALBN
    return Kokkos::scalbn(x, n);
#else
    return portable_scalbn(x, n);
#endif
}

}  // namespace gpr::linalg::detail::pow2

#endif  // GPR_LINALG_KOKKOS_POW2_SCALE_H_
