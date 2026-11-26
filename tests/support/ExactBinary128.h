// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Order and magnitude of IEEE binary128 values (__float128, or a long double
// with 113 significand bits) from their encodings, without the soft-float
// comparison calls __lttf2, __letf2, __gttf2, __getf2, __eqtf2 and __netf2.
// libgcc declares those to return CMPtype, a 64-bit integer on x86-64, and a
// caller compiled by GCC reads all 64 bits. The Rust compiler_builtins in the
// Rust staticlibs of this build define the same symbols with a 32-bit return,
// and whichever archive the linker meets first resolves them, so a relational
// operator on these types can return garbage. Arithmetic and conversions keep
// the libgcc ABI and are not affected.
#ifndef GPR_TESTS_SUPPORT_EXACT_BINARY128_H_
#define GPR_TESTS_SUPPORT_EXACT_BINARY128_H_

#include <cstring>

namespace gpr_test {

namespace binary128_detail {

using Bits = unsigned __int128;

inline constexpr Bits kSignBit = static_cast<Bits>(1) << 127;

template <typename T>
Bits bits(T value)
{
    static_assert(sizeof(T) == sizeof(Bits), "binary128 is 16 bytes");
    Bits out;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

template <typename T>
T fromBits(Bits encoded)
{
    T out;
    std::memcpy(&out, &encoded, sizeof(out));
    return out;
}

}  // namespace binary128_detail

// -1, 0 or 1 as a < b, a == b or a > b, for values that are not NaN. +0 and
// -0 are equal. Sign and magnitude order the encodings exactly as the values.
template <typename T>
int exactCompare(T a, T b)
{
    using namespace binary128_detail;
    const Bits ea = bits(a);
    const Bits eb = bits(b);
    const Bits ma = ea & ~kSignBit;
    const Bits mb = eb & ~kSignBit;
    if (ma == 0 && mb == 0) return 0;
    const bool na = (ea & kSignBit) != 0;
    const bool nb = (eb & kSignBit) != 0;
    if (na != nb) return na ? -1 : 1;
    const int magnitude = ma < mb ? -1 : (ma > mb ? 1 : 0);
    return na ? -magnitude : magnitude;
}

template <typename T>
bool exactLess(T a, T b)
{
    return exactCompare(a, b) < 0;
}

template <typename T>
bool exactLessEqual(T a, T b)
{
    return exactCompare(a, b) <= 0;
}

// -1, 0 or 1 as the value is negative, zero or positive.
template <typename T>
int exactSign(T value)
{
    return exactCompare(value, T(0));
}

template <typename T>
T exactAbs(T value)
{
    using namespace binary128_detail;
    return fromBits<T>(bits(value) & ~kSignBit);
}

}  // namespace gpr_test

#endif  // GPR_TESTS_SUPPORT_EXACT_BINARY128_H_
