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
#include <algorithm>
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
    // A rounded running sum of the cross terms is not faithful to the
    // model unit 2^-104: a normalized product can miss by more than one
    // unit. twoProd retains each cross term's rounding error and twoSum
    // folds those errors back into the low limb.
    double product, error;
    twoProd(a.hi, b.hi, product, error);
    double cross_hi_lo, cross_hi_lo_error;
    twoProd(a.hi, b.lo, cross_hi_lo, cross_hi_lo_error);
    double cross_lo_hi, cross_lo_hi_error;
    twoProd(a.lo, b.hi, cross_lo_hi, cross_lo_hi_error);
    double cross_lo_lo, cross_lo_lo_error;
    twoProd(a.lo, b.lo, cross_lo_lo, cross_lo_lo_error);
    double sum, residual;
    twoSum(error, cross_hi_lo, sum, residual);
    double sum2, residual2;
    twoSum(sum, cross_lo_hi, sum2, residual2);
    double sum3, residual3;
    twoSum(sum2, cross_lo_lo, sum3, residual3);
    const double extra = (residual + residual2) + residual3 +
                         (cross_hi_lo_error + cross_lo_hi_error) +
                         cross_lo_lo_error;
    double sum4, extra_residual;
    twoSum(sum3, extra, sum4, extra_residual);
    const DoubleDouble primary = renorm(product, sum4);
    double low, low_error;
    twoSum(primary.lo, extra_residual, low, low_error);
    (void)low_error;
    return renorm(primary.hi, low);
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

    // One model gap (2 u abs(x)) upward. That covers a faithful Dekker
    // result, which sits at most one model unit roundoff below the truth,
    // and leaves a second unit for the step itself.
    static DoubleDouble nextUp(DoubleDouble value)
    {
        if (!std::isfinite(value.hi)) return value;
        const double magnitude = std::abs(value.hi);
        double step = std::ldexp(magnitude, kDoubleDoubleEpsilonExp);
        // At the bottom of binary64's normal range, a relative
        // double-double step underflows. The next representable outward
        // value is nevertheless one binary64 subnormal away, not DBL_MIN.
        if (!(step > 0.0)) step = std::numeric_limits<double>::denorm_min();
        return value + DoubleDouble(step);
    }

    static DoubleDouble nextDown(DoubleDouble value)
    {
        if (!std::isfinite(value.hi)) return value;
        const double magnitude = std::abs(value.hi);
        double step = std::ldexp(magnitude, kDoubleDoubleEpsilonExp);
        if (!(step > 0.0)) step = std::numeric_limits<double>::denorm_min();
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
    // Fast2Sum needs its first input to have the greater magnitude. Besides
    // being shorter than TwoSum, this avoids s - a overflowing when b is the
    // larger operand and the finite sum lies near DBL_MAX.
    if (std::fabs(b) > std::fabs(a)) std::swap(a, b);
    const double err = b - (s - a);
    return err > 0.0 ? stepUp(s) : s;
}

inline double addDown(double a, double b)
{
    const double s = a + b;
    if (!std::isfinite(s))
        return finiteOverflow(a, b, s) && s > 0.0
                   ? std::numeric_limits<double>::max()
                   : s;
    if (std::fabs(b) > std::fabs(a)) std::swap(a, b);
    const double err = b - (s - a);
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
// exact when abs(a) >= kUnderflowGuard; below it the remainder can underflow to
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

namespace scaled {

// Exponent e with 2^(e-1) <= abs(leading limb) < 2^e, for a finite nonzero
// value.
inline int leadingExponent(long double value)
{
    int exponent = 0;
    std::frexp(value, &exponent);
    return exponent;
}

inline int leadingExponent(const DoubleDouble& value)
{
    int exponent = 0;
    std::frexp(value.hi != 0.0 ? value.hi : value.lo, &exponent);
    return exponent;
}

// value * 2^shift, limb by limb. exact is cleared when a limb was rounded,
// which happens only when it lands below the normal range; each limb is then
// off by at most half its smallest subnormal step.
inline long double scaleByPowerOfTwo(long double value, int shift, bool& exact)
{
    const long double scaled = std::ldexp(value, shift);
    if (std::ldexp(scaled, -shift) != value) exact = false;
    return scaled;
}

inline DoubleDouble scaleByPowerOfTwo(const DoubleDouble& value, int shift,
                                      bool& exact)
{
    const double hi = std::ldexp(value.hi, shift);
    const double lo = std::ldexp(value.lo, shift);
    if (std::ldexp(hi, -shift) != value.hi ||
        std::ldexp(lo, -shift) != value.lo)
        exact = false;
    return DoubleDouble(hi, lo);
}

// The smallest subnormal step of one limb.
template <typename Work>
Work limbDenormMin()
{
    if constexpr (std::is_same_v<Work, DoubleDouble>)
        return Work(std::numeric_limits<double>::denorm_min());
    else
        return std::numeric_limits<Work>::denorm_min();
}

// Entries with a magnitude in [2^kSafeLow, 2^kSafeHigh] square to at least
// 2^-900 and sum to below 2^953 for any order below 2^53.
inline constexpr int kSafeLow = -450;
inline constexpr int kSafeHigh = 450;
// Scaled entries below 2^kDroppedExp are not squared.
inline constexpr int kDroppedExp = -460;

// ||X||_F <= mantissa 2^exponent, where mantissa is what the working type
// computed for a norm whose rounding is covered by `ops` operations: an
// upper bound follows from directedUpperBound(mantissa, ops) 2^exponent.
template <typename Work>
struct ScaledNorm {
    Work mantissa = Work(0);
    int exponent = 0;
    long long ops = 0;
};

// When every nonzero entry lies in [2^kSafeLow, 2^kSafeHigh] this is
// X.norm() at exponent 0 with the depth entries + 2, as before. No square or
// partial sum then leaves the normal range, and a low-limb correction term of
// a double-double square that underflows errs by at most 2^-1075 <= 2^-175
// abs(x)^2, inside the u^2 abs(x)^2 that the faithful product model already
// allows for that term.
//
// Otherwise X is scaled by 2^-e, e the leading exponent of its largest entry,
// in the manner of LAPACK dnrm2: the largest scaled entry lies in [1/2, 1).
// Scaling up is exact. Scaling down (e > 0) can round a limb that falls below
// the normal range, by at most 2^-1075 per limb, so a scaled entry y is off
// by at most 2^-1074 and y_exact^2 <= y^2 + 2^-1072. Scaled entries below
// 2^kDroppedExp are not squared: each has y_exact^2 < 2^-919. The squares
// that are formed are at least 2^-920 and fall under the argument above. So
// with N entries
//   sum y_exact^2 <= sum_{y >= 2^kDroppedExp} y^2 + N 2^-917,
// and the second term is added to the computed sum explicitly. That sum is at
// least 1/4, so the extra addition stays in the normal range and costs one
// operation of depth, entries + 3 in all. A nonzero matrix has a positive
// mantissa however small its entries are.
template <typename Work, typename Plain>
ScaledNorm<Work> scaledFrobeniusNorm(const Plain& matrix, long long norm_ops)
{
    using std::abs;
    using std::sqrt;
    bool finite = true;
    bool nonzero = false;
    bool safe = true;
    int top = 0;
    for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
        for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
            const Work value = matrix(i, j);
            if (!workingFinite(value)) {
                finite = false;
                continue;
            }
            if (value == Work(0)) continue;
            const int exponent = leadingExponent(value);
            if (exponent - 1 < kSafeLow || exponent > kSafeHigh) safe = false;
            top = nonzero ? std::max(top, exponent) : exponent;
            nonzero = true;
        }
    }
    if (!finite || !nonzero || safe)
        return ScaledNorm<Work>{Work(matrix.norm()), 0, norm_ops};

    const Work dropped_below(std::ldexp(1.0, kDroppedExp));
    Work sum(0);
    for (Eigen::Index j = 0; j < matrix.cols(); ++j) {
        for (Eigen::Index i = 0; i < matrix.rows(); ++i) {
            const Work value = matrix(i, j);
            if (value == Work(0)) continue;
            bool exact = true;
            const Work y = abs(scaleByPowerOfTwo(value, -top, exact));
            if (y < dropped_below) continue;
            sum += y * y;
        }
    }
    sum += Work(std::ldexp(static_cast<double>(matrix.size()), -917));
    return ScaledNorm<Work>{sqrt(sum), top, norm_ops + 1};
}

}  // namespace scaled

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
//
// Each norm is formed by scaled::scaledFrobeniusNorm, so a residual whose
// squares underflow the working type (double-double has the binary64 range)
// still bounds to a positive value. The head and tail are bounded at their
// own scales, brought to the larger exponent K and summed there. Bringing one
// down can round each limb below the normal range by at most 2^-1075, so when
// that happened 2^-1072 is added before the sum is bounded, one more
// operation. The sum times 2^K is exact unless it lands below the normal
// range; then each limb is off by at most half a subnormal step, two steps
// are added and the result is pushed one working step up, which covers the
// rounding of that addition. When both norms are formed at exponent 0 (every
// entry in the safe range) this is the unscaled bound bit for bit.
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
    // Magnitudes, not computed.eval(): Eigen assigns X - A B as X, then
    // -= A B, which rounds differently from the product the norm of the
    // expression evaluates on its own.
    const auto computed_magnitude = computed.cwiseAbs().eval();
    const auto abs_magnitude = abs_terms.cwiseAbs().eval();
    const scaled::ScaledNorm<Work> computed_norm =
        scaled::scaledFrobeniusNorm<Work>(computed_magnitude, norm_ops);
    const scaled::ScaledNorm<Work> abs_norm =
        scaled::scaledFrobeniusNorm<Work>(abs_magnitude, norm_ops);
    const Work gamma_entry = (m * u) / (Work(1) - m * u);
    const Work head =
        directedUpperBound<Work>(computed_norm.mantissa, computed_norm.ops);
    const Work tail = directedUpperBound<Work>(
        gamma_entry * abs_norm.mantissa, 3 + abs_norm.ops + entry_ops + 1);
    if (!workingFinite(head) || !workingFinite(tail)) return inf;

    const bool has_head = head > Work(0);
    const bool has_tail = tail > Work(0);
    int top = 0;
    if (has_head && has_tail)
        top = std::max(computed_norm.exponent, abs_norm.exponent);
    else if (has_head)
        top = computed_norm.exponent;
    else if (has_tail)
        top = abs_norm.exponent;
    bool aligned_exact = true;
    const Work head_at_top =
        has_head ? scaled::scaleByPowerOfTwo(head, computed_norm.exponent - top,
                                             aligned_exact)
                 : Work(0);
    const Work tail_at_top =
        has_tail ? scaled::scaleByPowerOfTwo(tail, abs_norm.exponent - top,
                                             aligned_exact)
                 : Work(0);
    Work sum = head_at_top + tail_at_top;
    long long sum_ops = 1;
    if (!aligned_exact) {
        sum += Work(std::ldexp(1.0, -1072));
        sum_ops = 2;
    }
    const Work bound_at_top = directedUpperBound<Work>(sum, sum_ops);
    if (top == 0) return bound_at_top;
    bool unscaled_exact = true;
    const Work bound =
        scaled::scaleByPowerOfTwo(bound_at_top, top, unscaled_exact);
    if (!workingFinite(bound)) return inf;
    if (unscaled_exact) return bound;
    return Prec::nextUp(bound + Work(2) * scaled::limbDenormMin<Work>());
}

// Below this magnitude a rounded product or square root of the working type
// is no longer within u of the exact result. Double-double keeps 2^-104 only
// while its low limb is a normal binary64, about 2^-53 below the high limb.
template <typename Work>
Work formedEntryRelativeFloor()
{
    if constexpr (std::is_same_v<Work, DoubleDouble>)
        return Work(std::ldexp(1.0, -968));
    else
        return std::numeric_limits<Work>::min();
}

// The absolute error a product of the working type can add below that floor.
// A double-double product rounds at most four binary64 results that underflow
// (the error-free product and three cross terms), each by at most 2^-1075; a
// square root adds the error of a residual of that size divided by twice the
// root, which is at most this over the root. One rounding of a native type
// adds half its smallest subnormal step. Both carry a factor of 16 or more.
template <typename Work>
Work formedEntryAbsoluteError()
{
    if constexpr (std::is_same_v<Work, DoubleDouble>)
        return Work(std::ldexp(1.0, -1068));
    else
        return Work(64) * std::numeric_limits<Work>::denorm_min();
}

template <typename Work>
struct FormedFactor {
    Eigen::Matrix<Work, Eigen::Dynamic, Eigen::Dynamic> B;
    // >= ||B B^T - B* B*^T||_F, B* the exact products.
    Work gram_error = Work(0);
    // An upper bound on ||B||_F when some entry left the relative model or
    // its squares leave the normal range, else B.norm() as computed.
    Work norm = Work(0);
    bool underflow = false;
};

// B_ij = d_i v_ij sqrt(lambda_j) for the rank columns of the largest
// eigenvalues, in descending order, formed in the working type as
// (d_i v_ij) sqrt(lambda_j): three rounded operations per entry. While every
// result stays above formedEntryRelativeFloor each is within u of the exact
// one, so Bh_ij = B*_ij (1 + theta_ij) with abs(theta_ij) <= t = gamma_3 and
//   ||Bh Bh^T - B* B*^T||_F <= t (2 - t)/(1 - t)^2 ||Bh||_F^2
//                           <= bb ||Bh||_F^2,  bb = 2 t/(1 - t)^2,
// the bound before, bit for bit, when no entry is near underflow.
//
// Below the floor an operation also errs absolutely, by eta (see
// formedEntryAbsoluteError) for a product and by eta / sqrt(lambda_j) for the
// root. With p = fl(d v) and s = fl(sqrt(lambda)) that gives
//   Bh = B' + E,  B' = B* (1 + theta),
//   abs(E_ij) <= 2 eta abs(s_j) [p small] +
//                2 (abs(p_ij) + eta) eta / s_j [lambda_j small] +
//                eta [Bh_ij small] = h_ij,
// "small" meaning below twice the floor, so any exact result under the floor
// is caught. With H = sum h_ij >= ||E||_F, ||B'||_F <= ||Bh||_F + H and
//   Bh Bh^T - B' B'^T = E B'^T + B' E^T + E E^T,
// so the departure is at most bb (N + H)^2 + H (2 N + 3 H), N an upper bound
// on ||Bh||_F taken at a scale where its squares do not underflow. Each
// product there may itself land below the normal range; four subnormal steps
// cover their rounding.
template <typename Work, typename DiagScale, typename Vectors, typename Values>
FormedFactor<Work> formScaledFactor(const DiagScale& diag_scale,
                                    const Vectors& evecs_asc,
                                    const Values& evals_asc, Eigen::Index rank,
                                    int entry_ops)
{
    using std::abs;
    using std::sqrt;
    const Eigen::Index n = evecs_asc.rows();
    FormedFactor<Work> out;
    out.B.resize(n, rank);
    const Work floor2 = Work(2) * formedEntryRelativeFloor<Work>();
    const Work eta = formedEntryAbsoluteError<Work>();
    Work allowance(0);
    bool scaled_norm = false;
    for (Eigen::Index j = 0; j < rank; ++j) {
        const Eigen::Index src = n - 1 - j;
        const Work s = sqrt(evals_asc(src));
        const bool root_small = abs(evals_asc(src)) < floor2;
        for (Eigen::Index i = 0; i < n; ++i) {
            const Work product = diag_scale(i) * evecs_asc(i, src);
            const Work entry = product * s;
            out.B(i, j) = entry;
            if (entry != Work(0)) {
                const int exponent = scaled::leadingExponent(entry);
                if (exponent - 1 < scaled::kSafeLow ||
                    exponent > scaled::kSafeHigh)
                    scaled_norm = true;
            }
            const bool exact_zero =
                diag_scale(i) == Work(0) || evecs_asc(i, src) == Work(0);
            if (exact_zero) continue;
            const bool product_small = abs(product) < floor2;
            const bool entry_small = abs(entry) < floor2;
            if (!(product_small || root_small || entry_small)) continue;
            out.underflow = true;
            if (product_small) allowance += Work(2) * abs(s);
            if (root_small) allowance += Work(2) * (abs(product) + floor2) / s;
            if (entry_small) allowance += Work(1);
        }
    }

    const Work gamma = directedGammaUpper<Work>(entry_ops);
    if (!(gamma < Work(1))) {
        out.gram_error = Work(std::numeric_limits<double>::infinity());
        out.norm = out.gram_error;
        return out;
    }
    const Work gap = Work(1) - gamma;
    const Work bb = directedUpperBound<Work>(Work(2) * gamma / (gap * gap), 6);
    if (!out.underflow && !scaled_norm) {
        out.gram_error = bb * out.B.squaredNorm();
        out.norm = out.B.norm();
        return out;
    }

    const long long entries = static_cast<long long>(out.B.size());
    const Work dmin = scaled::limbDenormMin<Work>();
    const Work norm = frobeniusResidualUpperBound<Work>(
        out.B, decltype(out.B)::Zero(n, rank), 1);
    const Work H =
        directedUpperBound<Work>(
            eta * directedUpperBound<Work>(allowance, entries + 4), 1) +
        Work(2) * dmin;
    const Work total = norm + H;
    const Work relative = directedUpperBound<Work>(bb * total * total, 3);
    const Work absolute =
        directedUpperBound<Work>(H * (Work(2) * norm + Work(3) * H), 4);
    out.gram_error =
        directedUpperBound<Work>(relative + absolute + Work(4) * dmin, 2);
    out.norm = norm;
    out.underflow = true;
    return out;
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
    if (!std::isfinite(y_scale) || !(y_scale > 0.0) ||
        !std::isfinite(calibration) || !(calibration > 0.0))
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
