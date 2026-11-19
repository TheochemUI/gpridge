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

inline bool operator==(DoubleDouble a, DoubleDouble b)
{
    return a.hi == b.hi && a.lo == b.lo && std::isfinite(a.hi) &&
           std::isfinite(b.hi);
}

inline bool operator!=(DoubleDouble a, DoubleDouble b)
{
    return !(a == b);
}

inline bool operator<(DoubleDouble a, DoubleDouble b)
{
    if (!std::isfinite(a.hi) || !std::isfinite(b.hi)) return false;
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

inline bool operator>(DoubleDouble a, DoubleDouble b)
{
    return b < a;
}

inline bool operator<=(DoubleDouble a, DoubleDouble b)
{
    return !(b < a);
}

inline bool operator>=(DoubleDouble a, DoubleDouble b)
{
    return !(a < b);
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

template <>
struct WorkingPrecision<long double> {
    static long double unitRoundoff()
    {
        return 0.5L * std::numeric_limits<long double>::epsilon();
    }

    static long double nextUp(long double value)
    {
        return std::nextafter(value,
                              std::numeric_limits<long double>::infinity());
    }

    static long double nextDown(long double value)
    {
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

// The nearest binary64 not above / not below a working value.
template <typename Work>
double roundDownToDouble(Work value)
{
    double result = static_cast<double>(value);
    if (static_cast<Work>(result) > value)
        result =
            std::nextafter(result, -std::numeric_limits<double>::infinity());
    return result;
}

template <typename Work>
double roundUpToDouble(Work value)
{
    double result = static_cast<double>(value);
    if (static_cast<Work>(result) < value)
        result =
            std::nextafter(result, std::numeric_limits<double>::infinity());
    return result;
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

// value * scale, rounded outward to binary64. An exact zero stays zero.
template <typename Work>
double scaledLowerBound(double value, const VarianceScaleEnclosure<Work>& scale)
{
    if (value == 0.0) return 0.0;
    using Prec = WorkingPrecision<Work>;
    const Work factor = value > 0.0 ? scale.lower : scale.upper;
    return roundDownToDouble<Work>(Prec::nextDown(Work(value) * factor));
}

template <typename Work>
double scaledUpperBound(double value, const VarianceScaleEnclosure<Work>& scale)
{
    if (value == 0.0) return 0.0;
    using Prec = WorkingPrecision<Work>;
    const Work factor = value > 0.0 ? scale.upper : scale.lower;
    return roundUpToDouble<Work>(Prec::nextUp(Work(value) * factor));
}

// The exact product a * b of two binary64 values, as the nearest binary64
// not above and not below it. The product error is formed with fma, so the
// bounds are exact where the error is representable. Where the product is
// near the subnormal range the error is not, and both bounds step outward.
inline void outwardProduct(double a, double b, double& down, double& up)
{
    const double inf = std::numeric_limits<double>::infinity();
    if (a == 0.0 || b == 0.0) {
        down = 0.0;
        up = 0.0;
        return;
    }
    const double product = a * b;
    if (!std::isfinite(product)) {
        // Overflow of finite operands has the largest finite value below it.
        const bool overflow = std::isfinite(a) && std::isfinite(b);
        down = (overflow && product > 0.0) ? std::numeric_limits<double>::max()
                                           : product;
        up = (overflow && product < 0.0) ? std::numeric_limits<double>::lowest()
                                         : product;
        return;
    }
    if (std::abs(product) < std::ldexp(1.0, -960)) {
        down = std::nextafter(product, -inf);
        up = std::nextafter(product, inf);
        return;
    }
    const double error = std::fma(a, b, -product);
    down = error < 0.0 ? std::nextafter(product, -inf) : product;
    up = error > 0.0 ? std::nextafter(product, inf) : product;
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
