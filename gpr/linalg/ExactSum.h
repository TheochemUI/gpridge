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

class ExactSum {
public:
    /// Digits of 32 bits; digit k has weight 2^(32 k - 2148). Bit 0 is the
    /// product of two minimum subnormals. A product of two maximum finite
    /// doubles sits below 2^2048, and a long sum of those products stays
    /// below 2^2080. Two spare digits absorb carries into the sign.
    static constexpr int kLimbs = 136;
    /// Bit 0 has weight 2^-kOrigin.
    static constexpr int kOrigin = 2148;
    /// A finite double's least bit lies this many bits above bit 0.
    static constexpr int kDoubleShift = 1074;

    ExactSum() noexcept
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
        addMagnitude(left.significand * right.significand, left.lsb + right.lsb,
                     left.negative != right.negative);
    }

    /// Adds the exact product a * b * c: a * b is split into a rounded product
    /// and its exact residual, each of which is multiplied by c exactly.
    void addTripleProduct(double a, double b, double c) noexcept
    {
        const double ab = a * b;
        const double residual = std::fma(a, b, -ab);
        addProduct(ab, c);
        addProduct(residual, c);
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
    void merge(const ExactSum& other) noexcept
    {
        normalize();
        ExactSum copy = other;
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
    /// The significand is taken from the limbs that hold it. Bits below the
    /// round bit are tested a limb at a time, which is the same sticky bit
    /// as walking them one by one.
    double value() const noexcept
    {
        if (nonfinite_ != 0.0 || std::isnan(nonfinite_)) return nonfinite_;
        ExactSum work = *this;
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
        const std::uint64_t top_bits =
            static_cast<std::uint64_t>(work.limb_[top]);
        int top_bit = 63;
        while (((top_bits >> top_bit) & 1u) == 0)
            --top_bit;
        const long msb = 32L * top + top_bit;  // weight 2^(msb - kOrigin)
        const auto bit = [&](long index) -> std::uint64_t {
            if (index < 0) return 0;
            return (static_cast<std::uint64_t>(work.limb_[index >> 5]) >>
                    (index & 31)) &
                   1u;
        };
        std::uint64_t mantissa = 0;
        long scale = 0;
        if (msb <= 52) {
            // Every bit of a value this small sits in the first two limbs.
            mantissa = static_cast<std::uint64_t>(work.limb_[0]);
            if (top >= 1)
                mantissa |= static_cast<std::uint64_t>(work.limb_[1]) << 32;
            scale = -kOrigin;
        } else {
            for (long i = msb; i > msb - 53; --i)
                mantissa = (mantissa << 1) | bit(i);
            const long round_index = msb - 53;
            const std::uint64_t round_bit = bit(round_index);
            bool sticky = false;
            if (round_index > 0) {
                const int round_limb = static_cast<int>(round_index >> 5);
                const int round_pos = static_cast<int>(round_index & 31);
                if (round_pos > 0) {
                    const std::uint64_t low_mask =
                        (std::uint64_t{1} << round_pos) - 1u;
                    sticky = (static_cast<std::uint64_t>(
                                  work.limb_[round_limb]) &
                              low_mask) != 0;
                }
                for (int k = 0; k < round_limb && !sticky; ++k)
                    sticky = work.limb_[k] != 0;
            }
            if (round_bit && (sticky || (mantissa & 1u))) ++mantissa;
            scale = msb - 52 - kOrigin;
        }
        const double magnitude =
            std::ldexp(static_cast<double>(mantissa), static_cast<int>(scale));
        return negative ? -magnitude : magnitude;
    }

private:
    struct Factor {
        unsigned __int128 significand = 0;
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
    void addMagnitude(unsigned __int128 magnitude, int bit,
                      bool negative) noexcept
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

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_EXACT_SUM_H_
