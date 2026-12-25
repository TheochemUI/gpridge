// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ExactSum.h
 * @brief Exact floating-point accumulator (Kulisch long accumulator).
 *
 * Every finite double is an integer multiple of 2^-1074, and the exact
 * product of two finite doubles is an integer multiple of 2^-2148. The
 * accumulator stores that integer over 32-bit digits held in 64-bit limbs.
 * Adding a double or an exact product touches a few limbs and performs no
 * rounding, so the accumulated value is the exact sum of the addends
 * regardless of order. value() rounds the exact sum once to the nearest
 * double (ties to even).
 *
 * Merging two accumulators, or reducing accumulators across MPI ranks with
 * an integer MPI_SUM, is again exact. A reduction that feeds a decision
 * therefore returns the same bits for every partition of the addends over
 * ranks and threads, provided each addend is itself a deterministic double.
 */

#ifndef GPR_LINALG_EXACT_SUM_H_
#define GPR_LINALG_EXACT_SUM_H_

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace gpr {
namespace linalg {

template <bool FullTriple>
class ExactSumStorage {
public:
    /// Digits of 32 bits; digit k has weight 2^(32 k - kOrigin). Bit 0
    /// represents the product of two or three minimum subnormals. A product of
    /// two maximum finite doubles sits below 2^2048. A product of three sits
    /// below 2^3072, and a long sum of those products stays below 2^3104.
    /// Digits above that window absorb carries and the sign.
    static constexpr int kLimbs = FullTriple ? 203 : 169;
    /// Bit 0 has weight 2^-kOrigin.
    static constexpr int kOrigin = FullTriple ? 3222 : 2148;
    /// A finite double's least bit lies this many bits above bit 0.
    static constexpr int kDoubleShift = kOrigin - 1074;

    ExactSumStorage() noexcept
    {
        std::memset(limb_, 0, sizeof(limb_));
    }

    /// Adds a double exactly. Non-finite addends are tracked separately and
    /// propagate to value().
    void add(double x) noexcept
    {
        const Factor factor = factorOf(x);
        if (factor.nonfinite) {
            nonfinite_ += x;
            return;
        }
        addMagnitude(factor.significand, factor.lsb + kDoubleShift,
                     factor.negative);
    }

    /// Adds the exact product a * b. The integer significands are multiplied
    /// in full, including when fl(a*b) overflows or underflows. A rounded
    /// product of 2^1023 with itself is infinite, and the TwoProduct residual
    /// is then not a binary64; the significand product still cancels and
    /// leaves a representable sum such as 2^-1074.
    void addProduct(double a, double b) noexcept
    {
        const Factor left = factorOf(a);
        const Factor right = factorOf(b);
        if (left.nonfinite || right.nonfinite) {
            nonfinite_ += a * b;
            return;
        }
        addMagnitude(left.significand * right.significand,
                     left.lsb + right.lsb + kOrigin - 2148,
                     left.negative != right.negative);
    }

    /// Adds +/- a * a exactly, unpacking `a` once instead of twice. The state
    /// equals that of addProduct(+/- a, a); a NaN may carry the other sign.
    void addSquare(double a, bool negative = false) noexcept
    {
        const Factor f = factorOf(a);
        if (f.nonfinite) {
            nonfinite_ += negative ? -(a * a) : (a * a);
            return;
        }
        addMagnitude(f.significand * f.significand, 2 * f.lsb + kOrigin - 2148,
                     negative);
    }

    /// Adds a * b * c (full-range exact only in ExactTripleSum). The three
    /// significands are multiplied in full. A rounded a * b that overflows is
    /// infinite, and the TwoProduct residual is then not a binary64, so the
    /// product is not formed in binary64 first.
    void addTripleProduct(double a, double b, double c) noexcept
    {
        const Factor left = factorOf(a);
        const Factor middle = factorOf(b);
        const Factor right = factorOf(c);
        if (left.nonfinite || middle.nonfinite || right.nonfinite) {
            nonfinite_ += a * b * c;
            return;
        }
        const ExactWide product = left.significand * middle.significand;
        ExactWide low_magnitude =
            (product & static_cast<ExactWide>(~std::uint64_t{0})) *
            right.significand;
        ExactWide high_magnitude = (product >> 64) * right.significand;
        const int product_bit = left.lsb + middle.lsb + right.lsb;
        const bool negative =
            (left.negative != middle.negative) != right.negative;
        if constexpr (FullTriple) {
            // Combine the overlap so only one signed integer product is
            // deposited; no sticky or discarded low bits.
            const auto low64 = static_cast<std::uint64_t>(low_magnitude);
            addMagnitude(low64, product_bit, negative);
            addMagnitude(high_magnitude + (low_magnitude >> 64),
                         product_bit + 64, negative);
            return;
        }
        int low_bit = product_bit - 1074;
        int high_bit = low_bit + 64;
        // Bits below the origin are not stored. A nonzero residue stays as a
        // sticky bit at the origin so a later rounding still sees it. The
        // limb window holds every finite triple product, so a product that
        // still does not fit is the only one reported as infinite here.
        const auto align = [](ExactWide& magnitude, int& bit) noexcept {
            if (magnitude == 0) return true;
            if (bit < 0) {
                const int drop = -bit;
                bool sticky = true;
                if (drop < 128) {
                    sticky = (magnitude & ((ExactWide{1} << drop) - 1)) != 0;
                    magnitude >>= drop;
                } else {
                    magnitude = 0;
                }
                if (sticky) magnitude |= ExactWide{1};
                bit = 0;
                if (magnitude == 0) return true;
            }
            const int digit = bit >> 5;
            return digit >= 0 && digit + 4 < kLimbs;
        };
        if (!align(low_magnitude, low_bit) ||
            !align(high_magnitude, high_bit)) {
            nonfinite_ += negative ? -std::numeric_limits<double>::infinity()
                                   : std::numeric_limits<double>::infinity();
            return;
        }
        addMagnitude(low_magnitude, low_bit, negative);
        addMagnitude(high_magnitude, high_bit, negative);
    }

    /// Replaces the digits with canonical digits received from message
    /// passing (see limbs()).
    void assignLimbs(const std::int64_t* digits) noexcept
    {
        std::memcpy(limb_, digits, sizeof(limb_));
        pending_ = 0;
        normalize();
    }

    /// Adds another accumulator exactly.
    void merge(const ExactSumStorage& other) noexcept
    {
        normalize();
        ExactSumStorage copy = other;
        copy.normalize();
        for (int k = 0; k < kLimbs; ++k)
            limb_[k] += copy.limb_[k];
        nonfinite_ += copy.nonfinite_;
        normalize();
    }

    /// Carry-propagates so that digits 0..kLimbs-2 lie in [0, 2^32). The
    /// representation is then canonical: equal sums have equal digits.
    void normalize() noexcept
    {
        for (int k = 0; k + 1 < kLimbs; ++k) {
            const std::int64_t carry = limb_[k] >> 32;
            limb_[k] -= carry * (std::int64_t{1} << 32);
            limb_[k + 1] += carry;
        }
        pending_ = 0;
    }

    /// Canonical digits for message passing: normalize(), then limbs().
    std::int64_t* limbs() noexcept
    {
        return limb_;
    }
    const std::int64_t* limbs() const noexcept
    {
        return limb_;
    }

    /// Sum of the non-finite addends (0 when every addend was finite).
    double nonfinite() const noexcept
    {
        return nonfinite_;
    }
    void setNonfinite(double value) noexcept
    {
        nonfinite_ = value;
    }

    /// The exact sum rounded once to the nearest double, ties to even.
    double value() const noexcept
    {
        if (nonfinite_ != 0.0 || std::isnan(nonfinite_)) return nonfinite_;
        ExactSumStorage work = *this;
        work.normalize();
        bool negative = work.limb_[kLimbs - 1] < 0;
        if (negative) {
            for (int k = 0; k < kLimbs; ++k)
                work.limb_[k] = -work.limb_[k];
            work.normalize();
        }
        int top = kLimbs - 1;
        while (top >= 0 && work.limb_[top] == 0)
            --top;
        if (top < 0) return 0.0;
        int top_bit = 63;
        while (!((static_cast<std::uint64_t>(work.limb_[top]) >> top_bit) & 1u))
            --top_bit;
        const long msb = 32L * top + top_bit;  // weight 2^(msb - kOrigin)
        const auto bit = [&](long index) -> std::uint64_t {
            if (index < 0) return 0;
            return (static_cast<std::uint64_t>(work.limb_[index >> 5]) >>
                    (index & 31)) &
                   1u;
        };
        // A subnormal double has quantum 2^-1074. Rounding to a 53-bit
        // significand and then again inside ldexp is one ulp low, so the
        // quantum decision is made once, ties to even.
        constexpr long kSubnormalLimit = kOrigin - 1022;
        if (msb < kSubnormalLimit) {
            std::uint64_t quantum = 0;
            if (msb >= kDoubleShift) {
                for (long i = msb; i >= kDoubleShift; --i)
                    quantum = (quantum << 1) | bit(i);
                const std::uint64_t round_bit = bit(kDoubleShift - 1);
                bool sticky = false;
                for (long i = kDoubleShift - 2; i >= 0 && !sticky; --i)
                    sticky = bit(i) != 0;
                if (round_bit && (sticky || (quantum & 1u))) ++quantum;
            } else if (msb == kDoubleShift - 1) {
                bool sticky = false;
                for (long i = msb - 1; i >= 0 && !sticky; --i)
                    sticky = bit(i) != 0;
                if (sticky) quantum = 1;
            }
            const double magnitude =
                std::ldexp(static_cast<double>(quantum), -1074);
            return negative ? -magnitude : magnitude;
        }
        std::uint64_t mantissa = 0;
        for (long i = msb; i > msb - 53; --i)
            mantissa = (mantissa << 1) | bit(i);
        const std::uint64_t round_bit = bit(msb - 53);
        bool sticky = false;
        for (long i = msb - 54; i >= 0 && !sticky; --i)
            sticky = bit(i) != 0;
        if (round_bit && (sticky || (mantissa & 1u))) ++mantissa;
        const long scale = msb - 52 - kOrigin;
        const double magnitude =
            std::ldexp(static_cast<double>(mantissa), static_cast<int>(scale));
        return negative ? -magnitude : magnitude;
    }

private:
    // The widest integer the compiler offers is a GNU extension; __extension__
    // keeps -Wpedantic quiet for every includer of this header.
    __extension__ typedef unsigned __int128 ExactWide;

    struct Factor {
        ExactWide significand = 0;
        int lsb = 0;
        bool negative = false;
        bool nonfinite = false;
    };

    static Factor factorOf(double x) noexcept
    {
        Factor factor;
        std::uint64_t bits = 0;
        std::memcpy(&bits, &x, sizeof(bits));
        factor.negative = (bits >> 63) != 0;
        const std::uint64_t exponent = (bits >> 52) & 0x7ffu;
        if (exponent == 0x7ffu) {
            factor.nonfinite = true;
            return factor;
        }
        std::uint64_t mantissa = bits & ((std::uint64_t{1} << 52) - 1);
        if (exponent != 0) {
            mantissa |= std::uint64_t{1} << 52;
            factor.lsb = static_cast<int>(exponent) - 1;
        }
        factor.significand = mantissa;
        return factor;
    }

    /// Adds an integer whose least bit has weight 2^(bit - kOrigin).
    void addMagnitude(ExactWide magnitude, int bit, bool negative) noexcept
    {
        if (magnitude == 0) return;
        std::uint32_t piece[4];
        for (int i = 0; i < 4; ++i) {
            piece[i] = static_cast<std::uint32_t>(magnitude & 0xffffffffu);
            magnitude >>= 32;
        }
        const unsigned shift = static_cast<unsigned>(bit & 31);
        const int digit = bit >> 5;
        std::uint64_t spill = 0;
        for (int i = 0; i < 4; ++i) {
            const std::uint64_t wide =
                (static_cast<std::uint64_t>(piece[i]) << shift) | spill;
            const std::int64_t chunk =
                static_cast<std::int64_t>(wide & 0xffffffffu);
            spill = wide >> 32;
            if (negative)
                limb_[digit + i] -= chunk;
            else
                limb_[digit + i] += chunk;
        }
        if (spill != 0) {
            const std::int64_t chunk = static_cast<std::int64_t>(spill);
            if (negative)
                limb_[digit + 4] -= chunk;
            else
                limb_[digit + 4] += chunk;
        }
        if (++pending_ >= kNormalizeInterval) normalize();
    }

    static constexpr int kNormalizeInterval = 1 << 28;

    std::int64_t limb_[kLimbs];
    double nonfinite_ = 0.0;
    int pending_ = 0;
};

// Keep the existing sum/dot layout (including the current MPI digit count).
class ExactSum : public ExactSumStorage<false> { };
using ExactTripleSum = ExactSumStorage<true>;

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_EXACT_SUM_H_
