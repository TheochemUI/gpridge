// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Working precision for the bordered variance certificate.
//
// Native long double is the working type when it is an IEEE binary format
// with more than 53 significand bits (x87 extended, binary128). Where long
// double is binary64 (macOS arm64, MSVC, and gcc/clang -mlong-double-64),
// the working type is a Dekker double-double. Its spacing at 1 is 2^-105.
// Dekker addition and multiplication are faithful to two such units, so the
// enclosure models the type with unit roundoff u = 2^-104.
//
// A platform whose double is not IEEE binary64 cannot form this fallback.
// The certificate then reports certified = 0.

#ifndef GPR_ML_GP_EXTENDED_REAL_H_
#define GPR_ML_GP_EXTENDED_REAL_H_

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace gpr {
namespace extended {

struct DoubleDouble {
    double hi = 0.0;
    double lo = 0.0;

    constexpr DoubleDouble() = default;
    constexpr DoubleDouble(double high, double low) : hi(high), lo(low) { }
    constexpr DoubleDouble(double value) : hi(value), lo(0.0) { }
    constexpr DoubleDouble(int value) : hi(static_cast<double>(value)), lo(0.0)
    {
    }
    // Eigen::Index is a 64-bit integer. A single constructor keeps
    // static_cast<DoubleDouble>(index) unambiguous next to the double and
    // long double constructors. Values are exact for magnitudes up to 2^53,
    // which covers every matrix order this certificate accepts.
    constexpr DoubleDouble(long long value)
        : hi(static_cast<double>(value)), lo(0.0)
    {
    }
    constexpr DoubleDouble(long value) : hi(static_cast<double>(value)), lo(0.0)
    {
    }
    DoubleDouble(long double value)
        : hi(static_cast<double>(value)),
          lo(static_cast<double>(value - static_cast<long double>(hi)))
    {
    }

    explicit operator double() const
    {
        return hi;
    }
};

// Spacing of a normalized double-double near 1 is 2^-105. Dekker
// operations are faithful to two of those units, so the model unit
// roundoff is 2^-104 and the model gap at 1 (machine epsilon) is 2^-103.
inline constexpr int kDoubleDoubleUnitRoundoffExp = -104;
inline constexpr int kDoubleDoubleEpsilonExp = -103;
inline constexpr int kDoubleDoubleDigits = 104;

inline double modelUnitRoundoff()
{
    return std::ldexp(1.0, kDoubleDoubleUnitRoundoffExp);
}

inline double modelEpsilon()
{
    return std::ldexp(1.0, kDoubleDoubleEpsilonExp);
}

inline void twoSum(double a, double b, double& sum, double& error)
{
    sum = a + b;
    const double b_virtual = sum - a;
    const double a_virtual = sum - b_virtual;
    error = (a - a_virtual) + (b - b_virtual);
}

inline void twoProd(double a, double b, double& product, double& error)
{
    product = a * b;
    error = std::fma(a, b, -product);
}

inline DoubleDouble renorm(double hi, double lo)
{
    double sum, error;
    twoSum(hi, lo, sum, error);
    return DoubleDouble(sum, error);
}

inline DoubleDouble operator+(DoubleDouble a, DoubleDouble b)
{
    double sum, error;
    twoSum(a.hi, b.hi, sum, error);
    error += a.lo;
    error += b.lo;
    return renorm(sum, error);
}

inline DoubleDouble operator-(DoubleDouble a, DoubleDouble b)
{
    return a + DoubleDouble(-b.hi, -b.lo);
}

inline DoubleDouble operator-(DoubleDouble a)
{
    return DoubleDouble(-a.hi, -a.lo);
}

inline DoubleDouble operator*(DoubleDouble a, DoubleDouble b)
{
    double product, error;
    twoProd(a.hi, b.hi, product, error);
    error += a.hi * b.lo;
    error += a.lo * b.hi;
    error += a.lo * b.lo;
    return renorm(product, error);
}

inline DoubleDouble operator/(DoubleDouble a, DoubleDouble b)
{
    if (b.hi == 0.0) {
        const double quotient = a.hi / b.hi;
        return DoubleDouble(quotient, 0.0);
    }
    const double q1 = a.hi / b.hi;
    DoubleDouble remainder = a - DoubleDouble(q1) * b;
    const double q2 = remainder.hi / b.hi;
    remainder = remainder - DoubleDouble(q2) * b;
    const double q3 = remainder.hi / b.hi;
    double sum, error;
    twoSum(q1, q2, sum, error);
    error += q3;
    return renorm(sum, error);
}

inline DoubleDouble& operator+=(DoubleDouble& a, DoubleDouble b)
{
    a = a + b;
    return a;
}

inline DoubleDouble& operator-=(DoubleDouble& a, DoubleDouble b)
{
    a = a - b;
    return a;
}

inline DoubleDouble& operator*=(DoubleDouble& a, DoubleDouble b)
{
    a = a * b;
    return a;
}

inline DoubleDouble& operator/=(DoubleDouble& a, DoubleDouble b)
{
    a = a / b;
    return a;
}

// Comparisons follow IEEE binary64: every ordered comparison and == are false
// when either operand is not a number, and != is true. A double-double is not
// a number when either limb is a NaN or its low limb is infinite (an
// overflowed product has hi = inf and lo = NaN). A clean infinity, hi = +-inf
// with a finite low limb, orders by its high limb, so -inf < 0 < +inf.
inline bool unordered(DoubleDouble a)
{
    return std::isnan(a.hi) || !std::isfinite(a.lo);
}

inline bool operator==(DoubleDouble a, DoubleDouble b)
{
    if (unordered(a) || unordered(b)) return false;
    return a.hi == b.hi && (!std::isfinite(a.hi) || a.lo == b.lo);
}

inline bool operator!=(DoubleDouble a, DoubleDouble b)
{
    return !(a == b);
}

inline bool operator<(DoubleDouble a, DoubleDouble b)
{
    if (unordered(a) || unordered(b)) return false;
    if (a.hi != b.hi) return a.hi < b.hi;
    return std::isfinite(a.hi) && a.lo < b.lo;
}

inline bool operator>(DoubleDouble a, DoubleDouble b)
{
    return b < a;
}

inline bool operator<=(DoubleDouble a, DoubleDouble b)
{
    return a < b || a == b;
}

inline bool operator>=(DoubleDouble a, DoubleDouble b)
{
    return b < a || a == b;
}

inline DoubleDouble abs(DoubleDouble a)
{
    if (a.hi < 0.0 || (a.hi == 0.0 && a.lo < 0.0))
        return DoubleDouble(-a.hi, -a.lo);
    return a;
}

inline DoubleDouble sqrt(DoubleDouble a)
{
    if (!(a.hi > 0.0)) {
        if (a.hi == 0.0 && a.lo == 0.0) return DoubleDouble(0.0);
        return DoubleDouble(std::numeric_limits<double>::quiet_NaN(), 0.0);
    }
    const double root = std::sqrt(a.hi);
    const DoubleDouble correction =
        (a - DoubleDouble(root) * DoubleDouble(root)) /
        DoubleDouble(2.0 * root);
    return DoubleDouble(root) + correction;
}

inline bool isfinite(DoubleDouble a)
{
    return std::isfinite(a.hi) && std::isfinite(a.lo);
}

inline bool isnan(DoubleDouble a)
{
    return std::isnan(a.hi) || std::isnan(a.lo);
}

inline constexpr bool nativeLongDoubleIsExtended()
{
    return std::numeric_limits<long double>::digits > 53 &&
           std::numeric_limits<long double>::radix == 2 &&
           std::numeric_limits<long double>::is_iec559;
}

inline constexpr bool binary64SupportsDoubleDouble()
{
    return std::numeric_limits<double>::digits == 53 &&
           std::numeric_limits<double>::radix == 2 &&
           std::numeric_limits<double>::is_iec559;
}

#if defined(GPR_SIMULATE_NO_EXTENDED)
inline constexpr bool certificationAvailable()
{
    return false;
}
using WorkingReal = long double;
#elif defined(GPR_FORCE_DOUBLE_DOUBLE)
inline constexpr bool certificationAvailable()
{
    return binary64SupportsDoubleDouble();
}
using WorkingReal = DoubleDouble;
#else
inline constexpr bool certificationAvailable()
{
    return nativeLongDoubleIsExtended() || binary64SupportsDoubleDouble();
}
using WorkingReal =
    std::conditional_t<nativeLongDoubleIsExtended(), long double, DoubleDouble>;
#endif

template <typename T>
struct WorkingPrecision;

// Where long double has the binary64 format (MSVC, macOS arm64, gcc/clang
// -mlong-double-64) a step is the binary64 nextafter. Under -mlong-double-64
// on x86-64 glibc, nextafterl still takes an x87 operand, so calling it
// returns garbage; the binary64 call is the same function of the value on
// every such platform.
template <>
struct WorkingPrecision<long double> {
    static constexpr bool kBinary64 =
        std::numeric_limits<long double>::digits ==
            std::numeric_limits<double>::digits &&
        std::numeric_limits<long double>::max_exponent ==
            std::numeric_limits<double>::max_exponent;

    static long double unitRoundoff()
    {
        return 0.5L * std::numeric_limits<long double>::epsilon();
    }

    static long double nextUp(long double value)
    {
        if constexpr (kBinary64)
            return std::nextafter(static_cast<double>(value),
                                  std::numeric_limits<double>::infinity());
        return std::nextafter(value,
                              std::numeric_limits<long double>::infinity());
    }

    static long double nextDown(long double value)
    {
        if constexpr (kBinary64)
            return std::nextafter(static_cast<double>(value),
                                  -std::numeric_limits<double>::infinity());
        return std::nextafter(value,
                              -std::numeric_limits<long double>::infinity());
    }
};

template <>
struct WorkingPrecision<DoubleDouble> {
    static DoubleDouble unitRoundoff()
    {
        return DoubleDouble(modelUnitRoundoff());
    }

    // One model gap (2 u |x|) upward. That covers a faithful Dekker
    // result, which sits at most one model unit roundoff below the truth,
    // and leaves a second unit for the step itself.
    static DoubleDouble nextUp(DoubleDouble value)
    {
        if (!std::isfinite(value.hi)) return value;
        const double magnitude = std::abs(value.hi);
        double step = std::ldexp(magnitude, kDoubleDoubleEpsilonExp);
        if (!(step > 0.0)) step = std::numeric_limits<double>::min();
        return value + DoubleDouble(step);
    }

    static DoubleDouble nextDown(DoubleDouble value)
    {
        if (!std::isfinite(value.hi)) return value;
        const double magnitude = std::abs(value.hi);
        double step = std::ldexp(magnitude, kDoubleDoubleEpsilonExp);
        if (!(step > 0.0)) step = std::numeric_limits<double>::min();
        return value - DoubleDouble(step);
    }
};

// Operations that form the directed scale 1 + k u / (1 - k u) on top of
// the expression being bounded.
inline constexpr int kDirectedScaleOps = 4;

template <typename Work>
bool workingFinite(Work value)
{
    using std::isfinite;
    return isfinite(value);
}

// The nearest binary64 not above / not below a working value. A NaN carries
// no bound, and neither does a double-double whose low limb is not finite (an
// overflowed product has hi = inf and lo = NaN): comparing such a value is
// false both ways, which used to return the high limb as if it were a bound.
// They throw std::range_error instead. A clean infinity rounds to itself, +inf
// being a valid upper bound and -inf a valid lower one.
inline bool lowLimbFinite(double)
{
    return true;
}

inline bool lowLimbFinite(long double)
{
    return true;
}

inline bool lowLimbFinite(const DoubleDouble& value)
{
    return std::isfinite(value.lo);
}

template <typename Work>
double roundedToDouble(Work value)
{
    const double result = static_cast<double>(value);
    if (std::isnan(result) || !lowLimbFinite(value))
        throw std::range_error(
            "a working-precision value is not finite and has no binary64 "
            "bound");
    return result;
}

template <typename Work>
double roundDownToDouble(Work value)
{
    double result = roundedToDouble(value);
    if (static_cast<Work>(result) > value)
        result =
            std::nextafter(result, -std::numeric_limits<double>::infinity());
    return result;
}

template <typename Work>
double roundUpToDouble(Work value)
{
    double result = roundedToDouble(value);
    if (static_cast<Work>(result) < value)
        result =
            std::nextafter(result, std::numeric_limits<double>::infinity());
    return result;
}

// Binary64 operations rounded toward +inf or -inf without changing the
// rounding mode. Each takes the round-to-nearest result and the exact
// rounding error of that operation (TwoSum for a sum, fma for a product, the
// fma remainder for a quotient), and steps one binary64 in the direction the
// error points when it is nonzero. The result is the correctly directed
// rounding of the exact value, so it is a rigorous bound and does not depend
// on the thread, the rank count or the rounding mode of the caller. A product
// or quotient below kUnderflowGuard is the one exception: it steps outward
// unconditionally, so it is a bound at most one binary64 looser. No bound
// crosses zero: the exact product or quotient has the sign of the operands,
// so the lower bound of a positive one is at least +0 and the upper bound of
// a negative one at most -0. A finite exact value whose rounding overflowed
// is bounded toward zero by the largest finite binary64, not by the
// infinity. A NaN operand, 0 * inf and inf - inf give NaN. Needs IEEE
// binary64 and no -ffast-math, as the rest of this header does.
namespace directed {

inline double stepUp(double x)
{
    return std::nextafter(x, std::numeric_limits<double>::infinity());
}

inline double stepDown(double x)
{
    return std::nextafter(x, -std::numeric_limits<double>::infinity());
}

// Below this magnitude an fma error term can itself underflow, so a product
// or quotient that small is rounded outward unconditionally.
inline constexpr double kUnderflowGuard = 0x1p-960;

// The rounded result of two finite operands is infinite: the exact value is
// finite and beyond the largest binary64.
inline bool finiteOverflow(double a, double b, double rounded)
{
    return std::isinf(rounded) && std::isfinite(a) && std::isfinite(b);
}

inline double addUp(double a, double b)
{
    const double s = a + b;
    if (!std::isfinite(s))
        return finiteOverflow(a, b, s) && s < 0.0
                   ? std::numeric_limits<double>::lowest()
                   : s;
    const double bb = s - a;
    const double err = (a - (s - bb)) + (b - bb);
    return err > 0.0 ? stepUp(s) : s;
}

inline double addDown(double a, double b)
{
    const double s = a + b;
    if (!std::isfinite(s))
        return finiteOverflow(a, b, s) && s > 0.0
                   ? std::numeric_limits<double>::max()
                   : s;
    const double bb = s - a;
    const double err = (a - (s - bb)) + (b - bb);
    return err < 0.0 ? stepDown(s) : s;
}

inline double subUp(double a, double b)
{
    return addUp(a, -b);
}

inline double subDown(double a, double b)
{
    return addDown(a, -b);
}

inline double mulUp(double a, double b)
{
    const double p = a * b;
    if (!std::isfinite(p))
        return finiteOverflow(a, b, p) && p < 0.0
                   ? std::numeric_limits<double>::lowest()
                   : p;
    if (a == 0.0 || b == 0.0) return 0.0;
    if (std::fabs(p) < kUnderflowGuard)
        return p == 0.0 && std::signbit(a) != std::signbit(b) ? -0.0
                                                              : stepUp(p);
    return std::fma(a, b, -p) > 0.0 ? stepUp(p) : p;
}

inline double mulDown(double a, double b)
{
    const double p = a * b;
    if (!std::isfinite(p))
        return finiteOverflow(a, b, p) && p > 0.0
                   ? std::numeric_limits<double>::max()
                   : p;
    if (a == 0.0 || b == 0.0) return 0.0;
    if (std::fabs(p) < kUnderflowGuard)
        return p == 0.0 && std::signbit(a) == std::signbit(b) ? 0.0
                                                              : stepDown(p);
    return std::fma(a, b, -p) < 0.0 ? stepDown(p) : p;
}

// Quotient rounded up. The divisor is nonzero. The fma remainder a - q b is
// exact when |a| >= kUnderflowGuard; below it the remainder can underflow to
// zero and hide a quotient that rounded down, so a small dividend is scaled
// with its divisor by 2^200 first, which is exact and keeps the quotient.
inline double divUp(double a, double b)
{
    if (a != 0.0 && std::fabs(a) < kUnderflowGuard && std::fabs(b) < 0x1p+800)
        return divUp(a * 0x1p+200, b * 0x1p+200);
    const double q = a / b;
    if (!std::isfinite(q))
        return finiteOverflow(a, b, q) && b != 0.0 && q < 0.0
                   ? std::numeric_limits<double>::lowest()
                   : q;
    if (a == 0.0 || std::isinf(b)) return q;
    if (std::fabs(q) < kUnderflowGuard)
        return q == 0.0 && std::signbit(a) != std::signbit(b) ? -0.0
                                                              : stepUp(q);
    const double remainder = std::fma(-q, b, a);
    const bool exact_above = (remainder > 0.0) == (b > 0.0) && remainder != 0.0;
    return exact_above ? stepUp(q) : q;
}

}  // namespace directed

// Upper bound on k u / (1 - k u) with k = expression_ops plus the operations
// that form the scale, computed in the working type and returned as a
// working number that is not below the exact value. Infinite when k u >= 1.
template <typename Work>
Work directedGammaUpper(long long expression_ops)
{
    using Prec = WorkingPrecision<Work>;
    const long long total = expression_ops + kDirectedScaleOps;
    if (total <= 0 || total > (1LL << 53))
        return Work(std::numeric_limits<double>::infinity());
    const Work k(static_cast<double>(total));
    const Work u = Prec::unitRoundoff();
    if (!(k * u < Work(1)))
        return Work(std::numeric_limits<double>::infinity());
    return (k * u) / (Work(1) - k * u);
}

// The next working number above value (1 + gamma_k). An exact zero stays
// zero: the value is a sum of rounded terms and carries no relative error
// when it is exactly zero. A residual that cancels in floating point is not
// such a value; see frobeniusResidualUpperBound.
template <typename Work>
Work directedUpperBound(Work value, long long expression_ops)
{
    using Prec = WorkingPrecision<Work>;
    if (!workingFinite(value))
        return Work(std::numeric_limits<double>::infinity());
    if (!(value > Work(0))) return Work(0);
    return Prec::nextUp(value *
                        (Work(1) + directedGammaUpper<Work>(expression_ops)));
}

// A bound on the Frobenius norm of the exact residual R, given the residual
// M the working type computed and the entrywise sum of absolute values A of
// the terms that formed each entry of M. Each entry of M differs from the
// exact entry by at most gamma_m times that sum, with m the operation depth
// of the entry in any summation order, so
//   ||R||_F <= ||M||_F + gamma_m ||A||_F.
// The second term does not vanish when M cancels to zero, which a bound that
// scales ||M|| alone cannot repair. Both norms carry their own sum-of-squares
// depth, entries + 2. The entries of A are themselves sums of m rounded
// nonnegative terms, so the computed A can lie below the exact one by gamma_m
// of it: the second term also carries the m operations of its entries.
template <typename Work, typename ComputedMatrix, typename AbsMatrix>
Work frobeniusResidualUpperBound(const ComputedMatrix& computed,
                                 const AbsMatrix& abs_terms,
                                 long long entry_ops)
{
    using Prec = WorkingPrecision<Work>;
    const long long norm_ops = static_cast<long long>(computed.size()) + 2;
    const Work inf(std::numeric_limits<double>::infinity());
    const Work u = Prec::unitRoundoff();
    const Work m(static_cast<double>(entry_ops));
    if (entry_ops <= 0 || !(m * u < Work(1))) return inf;
    const Work computed_norm = computed.norm();
    const Work abs_norm = abs_terms.norm();
    const Work gamma_entry = (m * u) / (Work(1) - m * u);
    const Work head = directedUpperBound<Work>(computed_norm, norm_ops);
    const Work tail = directedUpperBound<Work>(gamma_entry * abs_norm,
                                               3 + norm_ops + entry_ops + 1);
    return directedUpperBound<Work>(head + tail, 1);
}

// Enclosure [lower, upper] of y_scale^2 * calibration in the working type.
// Each rounded product is pushed one working step outward, which covers the
// product's rounding error in both working types. `valid` is false unless
// the enclosure is positive and finite.
template <typename Work>
struct VarianceScaleEnclosure {
    Work lower = Work(0);
    Work upper = Work(0);
    bool valid = false;
};

template <typename Work>
VarianceScaleEnclosure<Work> varianceScaleEnclosure(double y_scale,
                                                    double calibration)
{
    using Prec = WorkingPrecision<Work>;
    VarianceScaleEnclosure<Work> out;
    if (!std::isfinite(y_scale) || !std::isfinite(calibration) ||
        !(calibration > 0.0))
        return out;
    const Work y(y_scale);
    const Work square = y * y;
    const Work c(calibration);
    out.lower = Prec::nextDown(Prec::nextDown(square) * c);
    out.upper = Prec::nextUp(Prec::nextUp(square) * c);
    out.valid = out.lower > Work(0) && workingFinite(out.upper);
    return out;
}

// value * scale, rounded outward to binary64. An exact zero stays zero. A
// product beyond binary64 is still bounded: the upper bound is +inf (the
// lowest finite for a negative value, whose upper side overflows toward
// -inf) and the lower bound the largest finite value (-inf for a negative
// one), instead of the NaN a double-double overflow leaves in its limbs. A
// NaN value has no bound and throws std::range_error; an infinite value
// scales to itself. The exact product has the sign of value, so the bound on
// the side of zero never crosses it: a product that underflows in the working
// type steps to -DBL_MIN below a positive value, and its lower bound is 0
// instead (and its upper bound -0 for a negative value).
template <typename Work>
double scaledLowerBound(double value, const VarianceScaleEnclosure<Work>& scale)
{
    if (std::isnan(value))
        throw std::range_error("a NaN has no scaled binary64 bound");
    if (value == 0.0 || std::isinf(value)) return value == 0.0 ? 0.0 : value;
    using Prec = WorkingPrecision<Work>;
    const Work factor = value > 0.0 ? scale.lower : scale.upper;
    const Work product = Work(value) * factor;
    if (!workingFinite(product))
        return value > 0.0 ? std::numeric_limits<double>::max()
                           : -std::numeric_limits<double>::infinity();
    const Work below = Prec::nextDown(product);
    if (!workingFinite(below))
        return value > 0.0 ? std::numeric_limits<double>::max()
                           : -std::numeric_limits<double>::infinity();
    const double bound = roundDownToDouble<Work>(below);
    return value > 0.0 && std::signbit(bound) ? 0.0 : bound;
}

template <typename Work>
double scaledUpperBound(double value, const VarianceScaleEnclosure<Work>& scale)
{
    if (std::isnan(value))
        throw std::range_error("a NaN has no scaled binary64 bound");
    if (value == 0.0 || std::isinf(value)) return value == 0.0 ? 0.0 : value;
    using Prec = WorkingPrecision<Work>;
    const Work factor = value > 0.0 ? scale.upper : scale.lower;
    const Work product = Work(value) * factor;
    if (!workingFinite(product))
        return value > 0.0 ? std::numeric_limits<double>::infinity()
                           : std::numeric_limits<double>::lowest();
    const Work above = Prec::nextUp(product);
    if (!workingFinite(above))
        return value > 0.0 ? std::numeric_limits<double>::infinity()
                           : std::numeric_limits<double>::lowest();
    const double bound = roundUpToDouble<Work>(above);
    return value < 0.0 && !std::signbit(bound) ? -0.0 : bound;
}

// The exact product a * b of two binary64 values, as the nearest binary64
// not above and not below it (directed::mulDown and mulUp). The bounds are
// exact where the fma error is representable; near the subnormal range both
// step outward without crossing zero. A NaN operand and 0 * inf have no
// product, and both bounds are NaN.
inline void outwardProduct(double a, double b, double& down, double& up)
{
    down = directed::mulDown(a, b);
    up = directed::mulUp(a, b);
}

}  // namespace extended
}  // namespace gpr

namespace std {
template <>
struct numeric_limits<gpr::extended::DoubleDouble> {
    using value_type = gpr::extended::DoubleDouble;
    static constexpr bool is_specialized = true;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr bool is_iec559 = false;
    static constexpr bool is_bounded = true;
    static constexpr bool is_modulo = false;
    static constexpr int digits = gpr::extended::kDoubleDoubleDigits;
    static constexpr int digits10 = 31;
    static constexpr int max_digits10 = 36;
    static constexpr int radix = 2;
    static constexpr int min_exponent = numeric_limits<double>::min_exponent;
    static constexpr int max_exponent = numeric_limits<double>::max_exponent;
    static constexpr int min_exponent10 =
        numeric_limits<double>::min_exponent10;
    static constexpr int max_exponent10 =
        numeric_limits<double>::max_exponent10;
    static constexpr bool has_infinity = true;
    static constexpr bool has_quiet_NaN = true;
    static constexpr bool has_signaling_NaN = false;
    static constexpr float_denorm_style has_denorm = denorm_present;
    static constexpr bool has_denorm_loss = false;
    static constexpr bool traps = false;
    static constexpr bool tinyness_before = false;
    static constexpr float_round_style round_style = round_to_nearest;

    static value_type epsilon()
    {
        return value_type(gpr::extended::modelEpsilon());
    }
    static value_type round_error()
    {
        return value_type(0.5);
    }
    static value_type infinity()
    {
        return value_type(numeric_limits<double>::infinity(), 0.0);
    }
    static value_type quiet_NaN()
    {
        return value_type(numeric_limits<double>::quiet_NaN(), 0.0);
    }
    static value_type signaling_NaN()
    {
        return quiet_NaN();
    }
    static value_type denorm_min()
    {
        return value_type(numeric_limits<double>::denorm_min(), 0.0);
    }
    static value_type min()
    {
        return value_type(numeric_limits<double>::min(), 0.0);
    }
    static value_type max()
    {
        return value_type(numeric_limits<double>::max(), 0.0);
    }
    static value_type lowest()
    {
        return -max();
    }
};
}  // namespace std

namespace Eigen {
template <>
struct NumTraits<gpr::extended::DoubleDouble>
    : GenericNumTraits<gpr::extended::DoubleDouble> {
    using Real = gpr::extended::DoubleDouble;
    using NonInteger = gpr::extended::DoubleDouble;
    using Literal = gpr::extended::DoubleDouble;
    using Nested = gpr::extended::DoubleDouble;

    enum {
        IsComplex = 0,
        IsInteger = 0,
        IsSigned = 1,
        RequireInitialization = 1,
        ReadCost = 2,
        AddCost = 20,
        MulCost = 8
    };

    static inline Real epsilon()
    {
        return Real(gpr::extended::modelEpsilon());
    }

    // Eigen's fuzzy comparisons. 2^10 model gaps, not a certificate tolerance.
    static inline Real dummy_precision()
    {
        return Real(
            std::ldexp(1.0, gpr::extended::kDoubleDoubleEpsilonExp + 10));
    }

    static inline int digits10()
    {
        return 31;
    }

    static inline int digits()
    {
        return gpr::extended::kDoubleDoubleDigits;
    }

    static inline Real highest()
    {
        return Real(std::numeric_limits<double>::max(), 0.0);
    }

    static inline Real lowest()
    {
        return -highest();
    }
};
}  // namespace Eigen

#endif  // GPR_ML_GP_EXTENDED_REAL_H_
