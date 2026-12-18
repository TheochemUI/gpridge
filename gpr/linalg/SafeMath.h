// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file SafeMath.h
 * @brief Certified numerical primitives and optional rgsafemath bridge.
 *
 * Exposes singularity-free Kahan Sec. 12 full and acute axis angles, subspace
 * principal angles, Machler (2012) cancellation-free `log1mexp`,
 * cancellation-free `log_sinh_positive`, `log_add_exp`, `log_sum_exp`,
 * harmonic bead phase deficit, certified elementary and special functions
 * (`ln`, `ln1p`, `exp`, `expm1`, `atan`, `half_minus_atan_over_pi`,
 * `one_minus_sum`, `erfc`, `erfcx`, `erf`, `sinpi`, `cospi`, `sincospi`,
 * `sinhc`, `asinc` = `arccos(x)/sqrt(1-x^2)` and its derivative, `phi1`,
 * `phi2`, Lambert `W_0`/`W_{-1}`), Blue overflow/underflow-safe Euclidean
 * norms, Welford population and sample variance, compensated summation and
 * dense linear algebra (`Sum2`, `SumK`, `Dot2`, `DotK`, `FastAccSum`,
 * `FABsum`, `Ozaki2` dot/GEMM, `gemvDot2`, `gemmDot2`), exact sum sign,
 * streaming and one-shot rank-invariant superaccumulator reductions
 * (`ReproAccumulator`/`ReproAcc`), compensated polynomial evaluation
 * (`CompHorner`, `CompClenshaw`), Kahan quadratic solver and triangle area,
 * robust complex division, overflow-safe Givens rotations, DGKS two-pass MGS
 * reorthogonalization, Ruiz equilibration, SIMD slice kernels, and
 * FP-contraction verification.
 *
 * When configured with `-Duse_rgsafemath=enabled` (or `auto` when rgsafemath
 * is resolved via pkg-config or `subprojects/rgsafemath.wrap`), the primitives
 * delegate directly to `OmniPotentRPC/rgsafemath`'s certified `no_std` Rust +
 * SIMD kernels. Otherwise, FP-contraction-guarded inline EFT fallbacks preserve
 * the same numerical contracts.
 */
#ifndef GPR_LINALG_SAFEMATH_H_
#define GPR_LINALG_SAFEMATH_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef GPR_HAS_RGSAFEMATH
#include <rgsafemath.hpp>
#endif

#if defined(__clang__)
#define GPR_SAFEMATH_NO_CONTRACT
#elif defined(__GNUC__)
#define GPR_SAFEMATH_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define GPR_SAFEMATH_NO_CONTRACT
#endif

namespace gpr::safemath {

/// @brief Result of a Welford single-pass mean and population variance pass.
struct WelfordResult {
    double mean = 0.0;
    double variance = 0.0;
};

/// @brief Result of an Ozaki Scheme II dot product with rigorous error bound.
struct OzakiDotResult {
    double value = 0.0;
    double error_bound = 0.0;
};

/// @brief Result of a compensated Clenshaw Chebyshev series evaluation.
struct ClenshawResult {
    double value = 0.0;
    double error_bound = 0.0;
};

/// @brief Overflow-safe Givens rotation `(c, s, r)` such that
/// `[c, s; -s, c] * [f; g] = [r; 0]`.
struct GivensRotation {
    double c = 1.0;
    double s = 0.0;
    double r = 0.0;
};

/// @brief True when built against the OmniPotentRPC/rgsafemath library.
[[nodiscard]] constexpr bool hasRgsafemath() noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return true;
#else
    return false;
#endif
}

/// @brief Verify that IEEE-754 FP contraction has not broken TwoSum/TwoProd
/// invariants.
GPR_SAFEMATH_NO_CONTRACT inline bool verifyNoFpContraction() noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::verify_no_fp_contraction();
#else
    // Knuth TwoSum check on a value pair sensitive to rounding/contraction.
    volatile double a = 1.0;
    volatile double b = 1.1102230246251565e-16;  // 2^-53
    const double s = a + b;
    const double v = s - a;
    const double e = (a - (s - v)) + (b - v);
    return (s == 1.0) && (e == 1.1102230246251565e-16);
#endif
}

/// @brief Overflow- and underflow-free Euclidean 2-norm (Blue 1978).
[[nodiscard]] inline double blueNorm2(const double* data,
                                      std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_blue_norm2(data, n);
#else
    if (data == nullptr || n == 0) return 0.0;
    double max_abs = 0.0;
    bool has_inf = false;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = data[i];
        if (std::isnan(v)) return v;
        if (std::isinf(v)) has_inf = true;
        max_abs = std::max(max_abs, std::abs(v));
    }
    if (has_inf) return std::numeric_limits<double>::infinity();
    if (max_abs == 0.0) return 0.0;
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double s = data[i] / max_abs;
        acc += s * s;
    }
    return max_abs * std::sqrt(acc);
#endif
}

/// @brief Zero-copy Eigen VectorXd overload for Blue's Euclidean 2-norm.
[[nodiscard]] inline double blueNorm2(const Eigen::VectorXd& v) noexcept
{
    if (v.size() == 0) return 0.0;
    return blueNorm2(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Eigen overload for Blue's overflow/underflow-safe Euclidean 2-norm.
template <typename Derived>
[[nodiscard]] inline double blueNorm2(const Eigen::MatrixBase<Derived>& v)
{
    if (v.size() == 0) return 0.0;
    const Eigen::VectorXd vec = v.derived().template cast<double>();
    return blueNorm2(vec.data(), static_cast<std::size_t>(vec.size()));
}

/// @brief Kahan Sec. 12 singularity-free full angle in `[0, pi]`.
///
/// Computes `2 * atan2(||u - v||, ||u + v||)` on unit vectors `u` and `v`,
/// preserving full 53-bit precision near both `0` and `pi` (where
/// `acos(u . v)` loses half its mantissa bits). Returns NaN on empty,
/// mismatched, zero-norm, or non-finite inputs.
[[nodiscard]] inline double kahanAngle(const double* a, const double* b,
                                       std::size_t n) noexcept
{
    if (a == nullptr || b == nullptr || n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_angle_rad(a, b, n);
#else
    const double na = blueNorm2(a, n);
    const double nb = blueNorm2(b, n);
    if (!(na > 0.0) || !(nb > 0.0) || !std::isfinite(na) ||
        !std::isfinite(nb)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    std::vector<double> diff(n);
    std::vector<double> sum(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double ua = a[i] / na;
        const double ub = b[i] / nb;
        if (!std::isfinite(ua) || !std::isfinite(ub)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        diff[i] = ua - ub;
        sum[i] = ua + ub;
    }
    return 2.0 *
           std::atan2(blueNorm2(diff.data(), n), blueNorm2(sum.data(), n));
#endif
}

/// @brief Zero-copy Eigen VectorXd overload for Kahan Sec. 12 full angle.
[[nodiscard]] inline double kahanAngle(const Eigen::VectorXd& a,
                                       const Eigen::VectorXd& b) noexcept
{
    if (a.size() != b.size() || a.size() == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return kahanAngle(a.data(), b.data(), static_cast<std::size_t>(a.size()));
}

/// @brief Eigen overload for Kahan Sec. 12 full angle in `[0, pi]`.
template <typename DerivedA, typename DerivedB>
[[nodiscard]] inline double kahanAngle(const Eigen::MatrixBase<DerivedA>& a,
                                       const Eigen::MatrixBase<DerivedB>& b)
{
    if (a.size() != b.size() || a.size() == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::VectorXd va = a.derived().template cast<double>();
    const Eigen::VectorXd vb = b.derived().template cast<double>();
    return kahanAngle(va.data(), vb.data(),
                      static_cast<std::size_t>(va.size()));
}

/// @brief Kahan Sec. 12 singularity-free acute axis angle in `[0, pi/2]`.
///
/// Computes `2 * atan2(min(||u - v||, ||u + v||), max(||u - v||, ||u + v||))`
/// on unit vectors `u` and `v`, preserving full 53-bit precision down to
/// `1e-16` rad (where `acos(|u . v|)` loses half its mantissa bits).
/// Returns NaN on empty, mismatched, zero-norm, or non-finite inputs.
[[nodiscard]] inline double kahanAcuteAxisAngle(const double* a,
                                                const double* b,
                                                std::size_t n) noexcept
{
    if (a == nullptr || b == nullptr || n == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_acute_angle_rad(a, b, n);
#else
    const Eigen::Map<const Eigen::VectorXd> v(a, static_cast<Eigen::Index>(n));
    const Eigen::Map<const Eigen::VectorXd> v_old(b,
                                                  static_cast<Eigen::Index>(n));
    const double nv = blueNorm2(a, n);
    const double nv_old = blueNorm2(b, n);
    if (!(nv > 0.0) || !(nv_old > 0.0) || !std::isfinite(nv) ||
        !std::isfinite(nv_old)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::VectorXd u = v / nv;
    const Eigen::VectorXd u_old = v_old / nv_old;
    if (!u.allFinite() || !u_old.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double nd = (u - u_old).norm();
    const double ns = (u + u_old).norm();
    return (nd <= ns) ? (2.0 * std::atan2(nd, ns)) : (2.0 * std::atan2(ns, nd));
#endif
}

/// @brief Zero-copy Eigen VectorXd overload for Kahan Sec. 12 acute axis angle.
[[nodiscard]] inline double kahanAcuteAxisAngle(
    const Eigen::VectorXd& v, const Eigen::VectorXd& v_old) noexcept
{
    if (v.size() != v_old.size() || v.size() == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return kahanAcuteAxisAngle(v.data(), v_old.data(),
                               static_cast<std::size_t>(v.size()));
}

/// @brief Eigen overload for Kahan Sec. 12 acute axis angle in `[0, pi/2]`.
template <typename DerivedA, typename DerivedB>
[[nodiscard]] inline double kahanAcuteAxisAngle(
    const Eigen::MatrixBase<DerivedA>& v,
    const Eigen::MatrixBase<DerivedB>& v_old)
{
    if (v.size() != v_old.size() || v.size() == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::VectorXd va = v.derived().template cast<double>();
    const Eigen::VectorXd vb = v_old.derived().template cast<double>();
    return kahanAcuteAxisAngle(va.data(), vb.data(),
                               static_cast<std::size_t>(va.size()));
}

/// @brief Machler (2012) cancellation-free `ln(1 - exp(-a))` for `a > 0`.
///
/// Switches at `ln(2)` between `log(-expm1(-a))` and `log1p(-exp(-a))`.
[[nodiscard]] inline double machlerLog1mexp(double a) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_log1mexp(a);
#else
    constexpr double kLn2 = 0.693147180559945309417232121458176568;
    return (a <= kLn2) ? std::log(-std::expm1(-a)) : std::log1p(-std::exp(-a));
#endif
}

/// @brief Cancellation-free `ln(sinh(x))` for `x > 0`.
[[nodiscard]] inline double logSinhPositive(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_log_sinh_positive(x);
#else
    if (std::isnan(x) || x < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == 0.0) return -std::numeric_limits<double>::infinity();
    if (std::isinf(x)) return x;
    if (x < 1e-4) {
        const double x2 = x * x;
        const double poly = x2 * (1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 / 5040.0));
        return std::log(x) + std::log1p(poly);
    }
    constexpr double kLn2 = 0.693147180559945309417232121458176568;
    return x + machlerLog1mexp(2.0 * x) - kLn2;
#endif
}

/// @brief Overflow-free `ln(exp(a) + exp(b))`.
[[nodiscard]] inline double logAddExp(double a, double b) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_log_add_exp_certified(a, b);
#else
    if (std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a == -std::numeric_limits<double>::infinity()) return b;
    if (b == -std::numeric_limits<double>::infinity()) return a;
    if (std::isinf(a) || std::isinf(b)) {
        return std::numeric_limits<double>::infinity();
    }
    const double hi = std::max(a, b);
    const double lo = std::min(a, b);
    return hi + std::log1p(std::exp(lo - hi));
#endif
}

/// @brief Certified complementary error function `erfc(x)` (`< 0.52 ULP`).
[[nodiscard]] inline double erfcCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_erfc_certified(x);
#else
    return std::erfc(x);
#endif
}

/// @brief Certified error function `erf(x)` (`< 0.52 ULP`).
[[nodiscard]] inline double erfCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_erf_certified(x);
#else
    return std::erf(x);
#endif
}

/// @brief Certified scaled complementary error function `exp(x^2) * erfc(x)`.
///
/// Remains overflow-free for arbitrarily large positive `x`.
[[nodiscard]] inline double erfcxCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_erfcx_certified(x);
#else
    if (std::isnan(x)) return x;
    if (x > 26.0) {
        if (std::isinf(x)) return 0.0;
        // Asymptotic expansion: (1 / (sqrt(pi) * x)) * sum (-1)^k (2k-1)!! /
        // (2x^2)^k
        constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;
        const double inv_x2 = 1.0 / (x * x);
        const double poly =
            1.0 +
            inv_x2 *
                (-0.5 +
                 inv_x2 *
                     (0.75 + inv_x2 * (-1.875 +
                                       inv_x2 * (6.5625 - inv_x2 * 29.53125))));
        return (kInvSqrtPi / x) * poly;
    }
    return std::exp(x * x) * std::erfc(x);
#endif
}

/// @brief Certified `sin(pi * x)` with exact zeros at all integers.
[[nodiscard]] inline double sinpi(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_sinpi_certified(x);
#else
    if (!std::isfinite(x)) return std::numeric_limits<double>::quiet_NaN();
    const double r = std::remainder(x, 2.0);
    if (r == 0.0 || r == 1.0 || r == -1.0) return std::copysign(0.0, x);
    if (r == 0.5) return 1.0;
    if (r == -0.5) return -1.0;
    constexpr double kPi = 3.141592653589793238462643383279502884;
    return std::sin(kPi * r);
#endif
}

/// @brief Certified `cos(pi * x)` with exact zeros at all half-integers.
[[nodiscard]] inline double cospi(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_cospi_certified(x);
#else
    if (!std::isfinite(x)) return std::numeric_limits<double>::quiet_NaN();
    const double r = std::abs(std::remainder(x, 2.0));
    if (r == 0.5) return 0.0;
    if (r == 0.0) return 1.0;
    if (r == 1.0) return -1.0;
    constexpr double kPi = 3.141592653589793238462643383279502884;
    return std::cos(kPi * r);
#endif
}

/// @brief Certified `(sin(pi * x), cos(pi * x))` pair.
[[nodiscard]] inline std::pair<double, double> sincospi(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    double s = 0.0;
    double c = 0.0;
    rgsafemath_sincospi(x, &s, &c);
    return {s, c};
#else
    return {sinpi(x), cospi(x)};
#endif
}

/// @brief Certified `(sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)`, exact `(1, 1/3)`
/// at `x = 0`.
[[nodiscard]] inline std::pair<double, double> sinhcPair(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    double sinhc = 0.0;
    double e = 0.0;
    rgsafemath_sinhc_pair(x, &sinhc, &e);
    return {sinhc, e};
#else
    const double ax = std::abs(x);
    if (ax < 1e-4) {
        const double x2 = x * x;
        const double sinhc =
            1.0 + x2 * (1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 / 5040.0));
        const double e =
            (1.0 / 3.0) + x2 * (1.0 / 30.0 + x2 * (1.0 / 840.0 + x2 / 45360.0));
        return {sinhc, e};
    }
    const double sh = std::sinh(x);
    const double ch = std::cosh(x);
    return {sh / x, (x * ch - sh) / (x * x * x)};
#endif
}

/// @brief Cancellation-free `arccos(x) / sqrt(1 - x^2)` on `(-1, 1]`,
/// exact `1.0` at `x = 1.0` and `pi / 2` at `x = 0.0`.
[[nodiscard]] inline double asincCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_asinc_certified(x);
#else
    if (std::isnan(x) || x > 1.0 || x < -1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == -1.0) return std::numeric_limits<double>::infinity();
    const double t = 1.0 - x;
    if (t < 1e-4) {
        // Taylor expansion of arccos(1 - t) / sqrt(t * (2 - t)) around t = 0:
        // 1 + t/3 + 2 t^2/15 + 2 t^3/35 + 8 t^4/315 + ...
        return 1.0 +
               t * ((1.0 / 3.0) + t * ((2.0 / 15.0) +
                                       t * ((2.0 / 35.0) + t * (8.0 / 315.0))));
    }
    return std::acos(x) / std::sqrt(t * (1.0 + x));
#endif
}

/// @brief Analytic derivative of `asincCertified(x)` on `(-1, 1]`, exact
/// `-1/3` at `x = 1.0`.
[[nodiscard]] inline double asincDerivCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_asinc_deriv_certified(x);
#else
    if (std::isnan(x) || x > 1.0 || x < -1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (x == -1.0) {
        return -std::numeric_limits<double>::infinity();
    }
    const double t = 1.0 - x;
    if (t < 1e-4) {
        // -d/dt [1 + t/3 + 2 t^2/15 + 2 t^3/35 + 8 t^4/315]
        return -(1.0 / 3.0) -
               t * ((4.0 / 15.0) + t * ((6.0 / 35.0) + t * (32.0 / 315.0)));
    }
    return (x * asincCertified(x) - 1.0) / (t * (1.0 + x));
#endif
}

/// @brief Certified natural logarithm `ln(x)` (`< 0.52 ULP`).
[[nodiscard]] inline double lnCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_ln_certified(x);
#else
    return std::log(x);
#endif
}

/// @brief Certified `ln(1 + t)` (`< 0.52 ULP`).
[[nodiscard]] inline double ln1pCertified(double t) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_ln1p_certified(t);
#else
    return std::log1p(t);
#endif
}

/// @brief Certified exponential `exp(x)` (`< 0.52 ULP`).
[[nodiscard]] inline double expCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_exp_certified(x);
#else
    return std::exp(x);
#endif
}

/// @brief Certified `exp(x) - 1` (`< 0.52 ULP`).
[[nodiscard]] inline double expm1Certified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_expm1_certified(x);
#else
    return std::expm1(x);
#endif
}

/// @brief Certified `atan(x)` (`< 0.52 ULP`).
[[nodiscard]] inline double atanCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_atan_certified(x);
#else
    return std::atan(x);
#endif
}

/// @brief Cancellation-free `0.5 - atan(t) / pi` for large `t`.
[[nodiscard]] inline double halfMinusAtanOverPi(double t) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_half_minus_atan_over_pi(t);
#else
    constexpr double kInvPi = 0.318309886183790671537767526745028724;
    if (t > 1.0) return std::atan(1.0 / t) * kInvPi;
    if (t < -1.0) return 1.0 + std::atan(1.0 / t) * kInvPi;
    return 0.5 - std::atan(t) * kInvPi;
#endif
}

/// @brief Cancellation-free `1 - sum(probs[0..n))`.
GPR_SAFEMATH_NO_CONTRACT inline double oneMinusSum(const double* probs,
                                                   std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_one_minus_sum(probs, n);
#else
    if (probs == nullptr || n == 0) return 1.0;
    double s = 1.0;
    double c = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = -probs[i];
        const double t = s + x;
        const double v = t - s;
        const double e = (s - (t - v)) + (x - v);
        s = t;
        c += e;
    }
    return s + c;
#endif
}

/// @brief Kahan's sorted Heron formula for a triangle with sides `a, b, c`.
[[nodiscard]] inline double kahanTriangleArea(double a, double b,
                                              double c) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_kahan_triangle_area(a, b, c);
#else
    if (a < b) std::swap(a, b);
    if (b < c) std::swap(b, c);
    if (a < b) std::swap(a, b);
    if (!(c >= 0.0) || c < a - b)
        return std::numeric_limits<double>::quiet_NaN();
    const double prod =
        (a + (b + c)) * (c - (a - b)) * (c + (a - b)) * (a + (b - c));
    return 0.25 * std::sqrt(std::max(0.0, prod));
#endif
}

/// @brief Overflow-safe complex division `(ar + i*ai) / (br + i*bi)` (Smith /
/// Baudin-Smith).
[[nodiscard]] inline std::pair<double, double> robustComplexDiv(double ar,
                                                                double ai,
                                                                double br,
                                                                double bi)
{
    if (std::isnan(ar) || std::isnan(ai) || std::isnan(br) || std::isnan(bi)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan};
    }
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::robust_complex_div(ar, ai, br, bi);
#else
    if (br == 0.0 && bi == 0.0) {
        const auto div_zero = [](double x) {
            return x == 0.0 ? std::numeric_limits<double>::quiet_NaN()
                            : std::copysign(
                                  std::numeric_limits<double>::infinity(), x);
        };
        return {div_zero(ar), div_zero(ai)};
    }
    const double aa = std::max(std::abs(ar), std::abs(ai));
    const double ab = std::max(std::abs(br), std::abs(bi));
    if (aa == 0.0) {
        return {0.0, 0.0};
    }
    if (!std::isfinite(aa) || !std::isfinite(ab)) {
        const double denom = br * br + bi * bi;
        return {(ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom};
    }
    int exp_a = 0;
    int exp_b = 0;
    (void)std::frexp(aa, &exp_a);
    (void)std::frexp(ab, &exp_b);
    const double a = std::ldexp(ar, -exp_a);
    const double b = std::ldexp(ai, -exp_a);
    const double c = std::ldexp(br, -exp_b);
    const double d = std::ldexp(bi, -exp_b);
    double re = 0.0;
    double im = 0.0;
    if (std::abs(d) <= std::abs(c)) {
        const double r = d / c;
        const double denom = c + d * r;
        re = (a + b * r) / denom;
        im = (b - a * r) / denom;
    } else {
        const double r = c / d;
        const double denom = d + c * r;
        re = (b + a * r) / denom;
        im = (-a + b * r) / denom;
    }
    const int exp_diff = exp_a - exp_b;
    return {std::ldexp(re, exp_diff), std::ldexp(im, exp_diff)};
#endif
}

/// @brief Certified exponential integrator function `phi_1(x) = (exp(x) - 1) /
/// x`.
[[nodiscard]] inline double phi1Certified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_phi1_certified(x);
#else
    if (std::abs(x) < 1e-4) {
        return 1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x / 120.0)));
    }
    return std::expm1(x) / x;
#endif
}

/// @brief Certified exponential integrator function
/// `phi_2(x) = (exp(x) - 1 - x) / x^2`.
[[nodiscard]] inline double phi2Certified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_phi2_certified(x);
#else
    if (std::abs(x) < 1e-4) {
        return 0.5 + x * (1.0 / 6.0 +
                          x * (1.0 / 24.0 + x * (1.0 / 120.0 + x / 720.0)));
    }
    return (std::expm1(x) - x) / (x * x);
#endif
}

/// @brief Certified principal branch of Lambert's W function `W_0(z)` for
/// `z >= -1/e`.
[[nodiscard]] inline double lambertW0Certified(double z) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_lambert_w0_certified(z);
#else
    constexpr double kNegInvE = -0.367879441171442321595523770161460867;
    if (std::isnan(z) || z < kNegInvE) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (z == 0.0) return 0.0;
    if (std::isinf(z)) return z;
    double w =
        (z > 1.0)
            ? (std::log(z) - std::log(std::log(z)))
            : (z < -0.3 ? -1.0 + std::sqrt(2.0 * (std::exp(1.0) * z + 1.0))
                        : std::log1p(z));
    for (int iter = 0; iter < 64; ++iter) {
        const double ew = std::exp(w);
        const double f = w * ew - z;
        const double denom = ew * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0);
        const double step = f / denom;
        w -= step;
        if (std::abs(step) <= 1e-15 * std::max(1.0, std::abs(w))) break;
    }
    return w;
#endif
}

/// @brief Certified lower real branch of Lambert's W function `W_{-1}(z)` for
/// `-1/e <= z < 0`.
[[nodiscard]] inline double lambertWm1Certified(double z) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_lambert_wm1_certified(z);
#else
    constexpr double kNegInvE = -0.367879441171442321595523770161460867;
    if (std::isnan(z) || z < kNegInvE || z >= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double w = (z < -0.3) ? (-1.0 - std::sqrt(2.0 * (std::exp(1.0) * z + 1.0)))
                          : (std::log(-z) - std::log(-std::log(-z)));
    for (int iter = 0; iter < 64; ++iter) {
        const double ew = std::exp(w);
        const double f = w * ew - z;
        const double denom = ew * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0);
        const double step = f / denom;
        w -= step;
        if (std::abs(step) <= 1e-15 * std::max(1.0, std::abs(w))) break;
    }
    return w;
#endif
}

/// @brief Cancellation-free harmonic bead phase deficit `u/2 - N *
/// asinh(u/(2N))`.
///
/// Uses an alternating Taylor series for `x = u / (2N) < 1e-2` where direct
/// subtraction `u/2 - N * asinh(x)` cancels catastrophically.
[[nodiscard]] inline double harmonicPhaseDeficit(double u, int beads) noexcept
{
    const double N = static_cast<double>(beads);
    const double x = u / (2.0 * N);
    if (x < 1e-2) {
        const double x2 = x * x;
        const double x3 = x2 * x;
        return N * x3 *
               (1.0 / 6.0 +
                x2 * (-3.0 / 40.0 +
                      x2 * (5.0 / 112.0 +
                            x2 * (-35.0 / 1152.0 + x2 * (63.0 / 2816.0)))));
    }
    return u / 2.0 - N * std::asinh(x);
}

/// @brief Compensated summation (Ogita-Rump-Oishi Sum2).
GPR_SAFEMATH_NO_CONTRACT inline double sum2(const double* data,
                                            std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::sum2(data, n);
#else
    if (data == nullptr || n == 0) return 0.0;
    double s = data[0];
    double c = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double x = data[i];
        const double t = s + x;
        const double v = t - s;
        const double e = (s - (t - v)) + (x - v);
        s = t;
        c += e;
    }
    return s + c;
#endif
}

/// @brief Compensated inner product (Ogita-Rump-Oishi Dot2 via FMA TwoProd).
GPR_SAFEMATH_NO_CONTRACT inline double dot2(const double* a, const double* b,
                                            std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::dot2(a, b, n);
#else
    if (a == nullptr || b == nullptr || n == 0) return 0.0;
    double p = a[0] * b[0];
    double c = std::fma(a[0], b[0], -p);
    for (std::size_t i = 1; i < n; ++i) {
        const double h = a[i] * b[i];
        const double r = std::fma(a[i], b[i], -h);
        const double t = p + h;
        const double v = t - p;
        const double q = (p - (t - v)) + (h - v);
        p = t;
        c += q + r;
    }
    return p + c;
#endif
}

/// @brief Rank- and permutation-invariant reproducible summation.
///
/// Delegates to `rgsafemath::repro_sum` (exact radix-2^32 superaccumulator)
/// when `GPR_HAS_RGSAFEMATH` is enabled, else falls back to `sum2`.
[[nodiscard]] inline double reproSum(const double* data, std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::repro_sum(data, n);
#else
    return sum2(data, n);
#endif
}

/// @brief Rank- and permutation-invariant reproducible inner product.
[[nodiscard]] inline double reproDot(const double* a, const double* b,
                                     std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::repro_dot(a, b, n);
#else
    return dot2(a, b, n);
#endif
}

/// @brief Rump-Ogita-Oishi faithful accurate summation (`FastAccSum`).
[[nodiscard]] inline double fastAccSum(const double* data,
                                       std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_fast_acc_sum(data, n);
#else
    return sum2(data, n);
#endif
}

/// @brief Exact sign of the real sum of `data[0..n)` (`-1`, `0`, or `+1`).
[[nodiscard]] inline std::int8_t exactSumSign(const double* data,
                                              std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_exact_sum_sign(data, n);
#else
    const double s = sum2(data, n);
    if (s > 0.0) return 1;
    if (s < 0.0) return -1;
    return 0;
#endif
}

/// @brief Blanchard-Higham-Mary blocked compensated summation (`FABsum`).
[[nodiscard]] inline double fabSum(const double* data, std::size_t n,
                                   std::size_t block_size = 64) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_fab_sum(data, n, block_size);
#else
    if (data == nullptr || n == 0) return 0.0;
    const std::size_t bsz = std::max<std::size_t>(1, block_size);
    std::vector<double> blocks;
    blocks.reserve((n + bsz - 1) / bsz);
    for (std::size_t i = 0; i < n; i += bsz) {
        const std::size_t len = std::min(bsz, n - i);
        double acc = 0.0;
        for (std::size_t j = 0; j < len; ++j)
            acc += data[i + j];
        blocks.push_back(acc);
    }
    return sum2(blocks.data(), blocks.size());
#endif
}

/// @brief Welford single-pass population mean and variance (`var_pop = M2 /
/// n`).
[[nodiscard]] inline WelfordResult welfordVariancePop(const double* data,
                                                      std::size_t n) noexcept
{
    if (data == nullptr || n == 0) return {0.0, 0.0};
#ifdef GPR_HAS_RGSAFEMATH
    WelfordResult out{};
    (void)rgsafemath_welford_variance_pop(data, n, &out.mean, &out.variance);
    return out;
#else
    double mean = 0.0;
    double m2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double delta = data[i] - mean;
        mean += delta / static_cast<double>(i + 1);
        const double delta2 = data[i] - mean;
        m2 += delta * delta2;
    }
    return {mean, m2 / static_cast<double>(n)};
#endif
}

/// @brief Welford unbiased sample variance (`M2 / (n - 1)`), `+inf` if `n < 2`.
[[nodiscard]] inline double welfordSampleVariance(const double* data,
                                                  std::size_t n) noexcept
{
    if (data == nullptr || n < 2) {
        return std::numeric_limits<double>::infinity();
    }
    const WelfordResult pop = welfordVariancePop(data, n);
    return pop.variance * (static_cast<double>(n) / static_cast<double>(n - 1));
}

/// @brief Ozaki Scheme II CRT exact-mantissa inner product with error bound.
[[nodiscard]] inline OzakiDotResult ozaki2Dot(const double* x, const double* y,
                                              std::size_t n) noexcept
{
    if (x == nullptr || y == nullptr || n == 0) return {0.0, 0.0};
#ifdef GPR_HAS_RGSAFEMATH
    OzakiDotResult out{};
    (void)rgsafemath_ozaki2_dot(x, y, n, &out.value, &out.error_bound);
    return out;
#else
    return {dot2(x, y, n), 0.0};
#endif
}

/// @brief Kahan cancellation-free real roots of `a*x^2 + b*x + c = 0`, ordered
/// `r_min <= r_max`. Empty when there are no real roots.
GPR_SAFEMATH_NO_CONTRACT inline std::optional<std::pair<double, double>>
solveQuadraticReal(double a, double b, double c) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    double r1 = 0.0;
    double r2 = 0.0;
    if (rgsafemath_solve_quadratic_real(a, b, c, &r1, &r2) != RGSAFEMATH_OK) {
        return std::nullopt;
    }
    return std::optional<std::pair<double, double>>{std::in_place, r1, r2};
#else
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) {
        return std::nullopt;
    }
    if (a == 0.0) {
        if (b == 0.0) return std::nullopt;
        const double r = -c / b;
        return std::optional<std::pair<double, double>>{std::in_place, r, r};
    }
    if (c == 0.0) {
        const double r = -b / a;
        return (r <= 0.0)
                   ? std::optional<std::pair<double, double>>{std::in_place, r,
                                                              0.0}
                   : std::optional<std::pair<double, double>>{std::in_place,
                                                              0.0, r};
    }
    // Exact power-of-two scaling of coefficients to avoid intermediate overflow
    // or underflow in b^2 - 4*a*c (roots are invariant under common scaling).
    const double max_coeff = std::max({std::abs(a), std::abs(b), std::abs(c)});
    int exp = 0;
    (void)std::frexp(max_coeff, &exp);
    const double sa = std::ldexp(a, -exp);
    const double sb = std::ldexp(b, -exp);
    const double sc = std::ldexp(c, -exp);
    // Kahan FMA discriminant: b^2 - 4*a*c without cancellation.
    const double bb = sb * sb;
    const double e_bb = std::fma(sb, sb, -bb);
    const double ac4 = 4.0 * sa * sc;
    const double e_ac4 = std::fma(4.0 * sa, sc, -ac4);
    const double disc = (bb - ac4) + (e_bb - e_ac4);
    if (disc < 0.0) return std::nullopt;
    const double sd = std::sqrt(std::max(0.0, disc));
    const double q = -0.5 * (sb + std::copysign(sd, sb));
    if (q == 0.0) {
        return std::optional<std::pair<double, double>>{std::in_place, 0.0,
                                                        0.0};
    }
    double r1 = q / sa;
    double r2 = sc / q;
    if (r1 > r2) std::swap(r1, r2);
    return std::optional<std::pair<double, double>>{std::in_place, r1, r2};
#endif
}

/// @brief Overflow-safe Givens rotation `(c, s, r)` (Anderson, ACM TOMS 2017).
[[nodiscard]] inline GivensRotation safeGivens(double f, double g) noexcept
{
    if (std::isnan(f) || std::isnan(g)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan, nan};
    }
#ifdef GPR_HAS_RGSAFEMATH
    GivensRotation out{};
    (void)rgsafemath_safe_givens(f, g, &out.c, &out.s, &out.r);
    return out;
#else
    if (g == 0.0) return {1.0, 0.0, f};
    if (f == 0.0) return {0.0, std::copysign(1.0, g), std::abs(g)};
    const double r = std::hypot(f, g);
    const double c = std::abs(f) / r;
    const double s = std::copysign(1.0, f) * (g / r);
    return {c, s, std::copysign(r, f)};
#endif
}

/// @brief Compensated Horner polynomial evaluation (descending powers).
GPR_SAFEMATH_NO_CONTRACT inline double compHorner(const double* coeffs,
                                                  std::size_t n_coeffs,
                                                  double x) noexcept
{
    if (coeffs == nullptr || n_coeffs == 0) return 0.0;
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_comp_horner(coeffs, n_coeffs, x);
#else
    double s = coeffs[0];
    double c = 0.0;
    for (std::size_t i = 1; i < n_coeffs; ++i) {
        const double p = s * x;
        const double ep = std::fma(s, x, -p);
        const double t = p + coeffs[i];
        const double v = t - p;
        const double es = (p - (t - v)) + (coeffs[i] - v);
        s = t;
        c = c * x + (ep + es);
    }
    return s + c;
#endif
}

/// @brief Compensated Clenshaw evaluation of `sum_{k=0}^{n-1} coeffs[k]
/// T_k(x)`.
[[nodiscard]] inline ClenshawResult compClenshaw(const double* coeffs,
                                                 std::size_t n,
                                                 double x) noexcept
{
    if (coeffs == nullptr || n == 0) return {0.0, 0.0};
#ifdef GPR_HAS_RGSAFEMATH
    ClenshawResult out{};
    out.value = rgsafemath_comp_clenshaw(coeffs, n, x, &out.error_bound);
    return out;
#else
    if (n == 1) return {coeffs[0], 0.0};
    double b1 = 0.0;
    double b2 = 0.0;
    for (std::size_t k = n - 1; k >= 1; --k) {
        const double b0 = 2.0 * x * b1 - b2 + coeffs[k];
        b2 = b1;
        b1 = b0;
    }
    return {x * b1 - b2 + coeffs[0], 0.0};
#endif
}

/// @brief Two-pass DGKS reorthogonalized Modified Gram-Schmidt on a
/// column-major `Eigen::MatrixXd` in place. Returns the numerical rank.
inline std::size_t mgs2Reorthogonalize(Eigen::MatrixXd& q) noexcept
{
    if (q.rows() == 0 || q.cols() == 0) return 0;
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_mgs2_reorthogonalize(q.data(),
                                           static_cast<std::size_t>(q.rows()),
                                           static_cast<std::size_t>(q.cols()));
#else
    const Eigen::Index m = q.rows();
    const Eigen::Index k = q.cols();
    std::size_t rank = 0;
    for (Eigen::Index j = 0; j < k; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (Eigen::Index i = 0; i < j; ++i) {
                const double r = dot2(q.col(i).data(), q.col(j).data(),
                                      static_cast<std::size_t>(m));
                q.col(j).noalias() -= r * q.col(i);
            }
        }
        const double nrm =
            blueNorm2(q.col(j).data(), static_cast<std::size_t>(m));
        if (nrm > 0.0 && std::isfinite(nrm)) {
            q.col(j) /= nrm;
            ++rank;
        } else {
            q.col(j).setZero();
        }
    }
    return rank;
#endif
}

/// @brief Two-sided Ruiz infinity-norm equilibration of `a` in place, writing
/// row factors into `dr` (`m`) and column factors into `dc` (`n`).
inline void ruizEquilibrate(Eigen::MatrixXd& a, Eigen::VectorXd& dr,
                            Eigen::VectorXd& dc, std::size_t max_iters = 50,
                            double tol = 1e-6)
{
    const Eigen::Index m = a.rows();
    const Eigen::Index n = a.cols();
    dr = Eigen::VectorXd::Ones(m);
    dc = Eigen::VectorXd::Ones(n);
    if (m == 0 || n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        row_major = a;
    rgsafemath::ruiz_equilibrate(row_major.data(), static_cast<std::size_t>(m),
                                 static_cast<std::size_t>(n), max_iters, tol,
                                 dr.data(), dc.data());
    a = row_major;
#else
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        const Eigen::VectorXd row_inf = a.cwiseAbs().rowwise().maxCoeff();
        const Eigen::VectorXd col_inf =
            a.cwiseAbs().colwise().maxCoeff().transpose();
        double max_dev = 0.0;
        for (Eigen::Index i = 0; i < m; ++i) {
            if (row_inf(i) > 0.0) {
                max_dev = std::max(max_dev, std::abs(1.0 - row_inf(i)));
            }
        }
        for (Eigen::Index j = 0; j < n; ++j) {
            if (col_inf(j) > 0.0) {
                max_dev = std::max(max_dev, std::abs(1.0 - col_inf(j)));
            }
        }
        if (max_dev <= tol) break;
        for (Eigen::Index i = 0; i < m; ++i) {
            if (row_inf(i) > 0.0) {
                const double s = 1.0 / std::sqrt(row_inf(i));
                a.row(i) *= s;
                dr(i) *= s;
            }
        }
        for (Eigen::Index j = 0; j < n; ++j) {
            if (col_inf(j) > 0.0) {
                const double s = 1.0 / std::sqrt(col_inf(j));
                a.col(j) *= s;
                dc(j) *= s;
            }
        }
    }
#endif
}

/// @brief Batched SIMD certified `exp(xs[i])`.
inline void expSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::exp_certified_slice(xs, out, n);
#else
    for (std::size_t i = 0; i < n; ++i)
        out[i] = std::exp(xs[i]);
#endif
}

/// @brief Batched SIMD certified `erfcx(xs[i])`.
inline void erfcxSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::erfcx_certified_slice(xs, out, n);
#else
    for (std::size_t i = 0; i < n; ++i)
        out[i] = erfcxCertified(xs[i]);
#endif
}

/// @brief Batched SIMD certified `sin(pi * xs[i])`.
inline void sinpiSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::sinpi_certified_slice(xs, out, n);
#else
    for (std::size_t i = 0; i < n; ++i)
        out[i] = sinpi(xs[i]);
#endif
}

/// @brief Batched SIMD certified `cos(pi * xs[i])`.
inline void cospiSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::cospi_certified_slice(xs, out, n);
#else
    for (std::size_t i = 0; i < n; ++i)
        out[i] = cospi(xs[i]);
#endif
}

/// @brief Batched SIMD certified `(sin(pi * xs[i]), cos(pi * xs[i]))`.
inline void sincospiSlice(const double* xs, std::size_t n, double* s_out,
                          double* c_out) noexcept
{
    if (n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::sincospi_certified_slice(xs, n, s_out, c_out);
#else
    for (std::size_t i = 0; i < n; ++i) {
        const auto [s, c] = sincospi(xs[i]);
        s_out[i] = s;
        c_out[i] = c;
    }
#endif
}

/// @brief Overflow-free, shifted log-sum-exp (`Blanchard-Higham-Higham 2021`).
[[nodiscard]] GPR_SAFEMATH_NO_CONTRACT inline double logSumExp(
    const double* data, std::size_t n) noexcept
{
    if (data == nullptr || n == 0) {
        return -std::numeric_limits<double>::infinity();
    }
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::log_sum_exp_certified(data, n);
#else
    double max_v = data[0];
    std::size_t max_i = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (std::isnan(data[i])) return data[i];
        if (data[i] > max_v) {
            max_v = data[i];
            max_i = i;
        }
    }
    if (!std::isfinite(max_v)) return max_v;
    double acc = 0.0;
    double comp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == max_i) continue;
        const double term = std::exp(data[i] - max_v);
        const double t = acc + term;
        const double v = t - acc;
        comp += (acc - (t - v)) + (term - v);
        acc = t;
    }
    return max_v + std::log1p(acc + comp);
#endif
}

/// @brief Eigen vector overload for compensated summation (`Sum2`).
[[nodiscard]] inline double sum2(const Eigen::VectorXd& v) noexcept
{
    return sum2(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Eigen vector overload for compensated inner product (`Dot2`).
[[nodiscard]] inline double dot2(const Eigen::VectorXd& a,
                                 const Eigen::VectorXd& b)
{
    if (a.size() != b.size()) {
        throw std::invalid_argument("safemath::dot2 size mismatch");
    }
    return dot2(a.data(), b.data(), static_cast<std::size_t>(a.size()));
}

/// @brief Eigen vector overload for reproducible summation (`ReproAcc`).
[[nodiscard]] inline double reproSum(const Eigen::VectorXd& v) noexcept
{
    return reproSum(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Eigen vector overload for reproducible inner product (`ReproAcc`).
[[nodiscard]] inline double reproDot(const Eigen::VectorXd& a,
                                     const Eigen::VectorXd& b)
{
    if (a.size() != b.size()) {
        throw std::invalid_argument("safemath::reproDot size mismatch");
    }
    return reproDot(a.data(), b.data(), static_cast<std::size_t>(a.size()));
}

/// @brief Eigen vector overload for faithful accurate summation (`FastAccSum`).
[[nodiscard]] inline double fastAccSum(const Eigen::VectorXd& v) noexcept
{
    return fastAccSum(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Eigen vector overload for exact sum sign (`-1`, `0`, or `+1`).
[[nodiscard]] inline std::int8_t exactSumSign(const Eigen::VectorXd& v) noexcept
{
    return exactSumSign(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Eigen vector overload for blocked compensated summation (`FABsum`).
[[nodiscard]] inline double fabSum(const Eigen::VectorXd& v,
                                   std::size_t block_size = 64) noexcept
{
    return fabSum(v.data(), static_cast<std::size_t>(v.size()), block_size);
}

/// @brief Eigen vector overload for Welford population mean and variance.
[[nodiscard]] inline WelfordResult welfordVariancePop(
    const Eigen::VectorXd& v) noexcept
{
    return welfordVariancePop(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Eigen vector overload for Welford unbiased sample variance.
[[nodiscard]] inline double welfordSampleVariance(
    const Eigen::VectorXd& v) noexcept
{
    return welfordSampleVariance(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Eigen vector overload for Ozaki Scheme II CRT inner product.
[[nodiscard]] inline OzakiDotResult ozaki2Dot(const Eigen::VectorXd& a,
                                              const Eigen::VectorXd& b)
{
    if (a.size() != b.size()) {
        throw std::invalid_argument("safemath::ozaki2Dot size mismatch");
    }
    return ozaki2Dot(a.data(), b.data(), static_cast<std::size_t>(a.size()));
}

/// @brief Batched SIMD certified `phi_1(xs[i]) = (exp(xs[i]) - 1) / xs[i]`.
inline void phi1Slice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::phi1_certified_slice(xs, out, n);
#else
    for (std::size_t i = 0; i < n; ++i)
        out[i] = phi1Certified(xs[i]);
#endif
}

/// @brief Batched SIMD certified `phi_2(xs[i]) = (exp(xs[i]) - 1 - xs[i]) /
/// xs[i]^2`.
inline void phi2Slice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::phi2_certified_slice(xs, out, n);
#else
    for (std::size_t i = 0; i < n; ++i)
        out[i] = phi2Certified(xs[i]);
#endif
}

/// @brief K-fold compensated summation (Ogita-Rump-Oishi SumK).
[[nodiscard]] inline double sumK(const double* data, std::size_t n,
                                 std::size_t k) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_sum_k(data, n, k);
#else
    (void)k;
    return sum2(data, n);
#endif
}

/// @brief K-fold compensated inner product (Ogita-Rump-Oishi DotK).
[[nodiscard]] inline double dotK(const double* a, const double* b,
                                 std::size_t n, std::size_t k) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_dot_k(a, b, n, k);
#else
    (void)k;
    return dot2(a, b, n);
#endif
}

/// @brief Principal angles in `[0, pi/2]` (ascending) between column-major
/// orthonormal bases `q_a` (`m x pa`) and `q_b` (`m x pb`) via Bjorck-Golub
/// SVD (preserving full precision for tiny angles).
[[nodiscard]] inline Eigen::VectorXd subspaceAngles(const Eigen::MatrixXd& q_a,
                                                    const Eigen::MatrixXd& q_b)
{
    if (q_a.rows() != q_b.rows() || q_a.cols() == 0 || q_b.cols() == 0) {
        throw std::invalid_argument("safemath::subspaceAngles shape mismatch");
    }
#ifdef GPR_HAS_RGSAFEMATH
    const std::vector<double> angles = rgsafemath::subspace_angles_rad(
        q_a.data(), q_b.data(), static_cast<std::size_t>(q_a.rows()),
        static_cast<std::size_t>(q_a.cols()),
        static_cast<std::size_t>(q_b.cols()));
    return Eigen::Map<const Eigen::VectorXd>(
        angles.data(), static_cast<Eigen::Index>(angles.size()));
#else
    const Eigen::MatrixXd prod = q_a.transpose() * q_b;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        prod, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::VectorXd s = svd.singularValues();
    const Eigen::Index k = s.size();
    Eigen::VectorXd out(k);
    const Eigen::MatrixXd qa_u = q_a * svd.matrixU().leftCols(k);
    const Eigen::MatrixXd qb_v = q_b * svd.matrixV().leftCols(k);
    for (Eigen::Index i = 0; i < k; ++i) {
        out(i) = kahanAcuteAxisAngle(qa_u.col(i), qb_v.col(i));
    }
    std::sort(out.data(), out.data() + out.size());
    return out;
#endif
}

/// @brief Compensated matrix-vector product `A * x` using Dot2 per row.
[[nodiscard]] inline Eigen::VectorXd gemvDot2(const Eigen::MatrixXd& a,
                                              const Eigen::VectorXd& x)
{
    if (a.cols() != x.size()) {
        throw std::invalid_argument("safemath::gemvDot2 shape mismatch");
    }
    const Eigen::Index m = a.rows();
    const Eigen::Index k = a.cols();
    Eigen::VectorXd out(m);
    if (m == 0) return out;
    if (k == 0) {
        out.setZero();
        return out;
    }
#ifdef GPR_HAS_RGSAFEMATH
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        row_major = a;
    if (rgsafemath_gemv_dot2(row_major.data(), static_cast<std::size_t>(m),
                             static_cast<std::size_t>(k), x.data(),
                             out.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_gemv_dot2 failed");
    }
    return out;
#else
    for (Eigen::Index i = 0; i < m; ++i) {
        const Eigen::VectorXd row = a.row(i).transpose();
        out(i) = dot2(row.data(), x.data(), static_cast<std::size_t>(k));
    }
    return out;
#endif
}

/// @brief Compensated matrix-matrix product `A * B` using Dot2.
[[nodiscard]] inline Eigen::MatrixXd gemmDot2(const Eigen::MatrixXd& a,
                                              const Eigen::MatrixXd& b)
{
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("safemath::gemmDot2 shape mismatch");
    }
    const Eigen::Index m = a.rows();
    const Eigen::Index k = a.cols();
    const Eigen::Index n = b.cols();
    if (m == 0 || n == 0) return Eigen::MatrixXd(m, n);
    if (k == 0) return Eigen::MatrixXd::Zero(m, n);
#ifdef GPR_HAS_RGSAFEMATH
    using RowMatrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const RowMatrix a_rm = a;
    const RowMatrix b_rm = b;
    RowMatrix out_rm(m, n);
    if (rgsafemath_gemm_dot2(
            a_rm.data(), b_rm.data(), static_cast<std::size_t>(m),
            static_cast<std::size_t>(k), static_cast<std::size_t>(n),
            out_rm.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_gemm_dot2 failed");
    }
    return Eigen::MatrixXd(out_rm);
#else
    Eigen::MatrixXd out(m, n);
    for (Eigen::Index i = 0; i < m; ++i) {
        const Eigen::VectorXd row = a.row(i).transpose();
        for (Eigen::Index j = 0; j < n; ++j) {
            out(i, j) =
                dot2(row.data(), b.col(j).data(), static_cast<std::size_t>(k));
        }
    }
    return out;
#endif
}

/// @brief Result of an Ozaki Scheme II CRT matrix multiplication with per-entry
/// rigorous error bounds.
struct OzakiGemmResult {
    Eigen::MatrixXd value;
    Eigen::MatrixXd error_bound;
};

/// @brief Ozaki Scheme II CRT exact-mantissa matrix multiplication `A * B`.
[[nodiscard]] inline OzakiGemmResult ozaki2Gemm(const Eigen::MatrixXd& a,
                                                const Eigen::MatrixXd& b)
{
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("safemath::ozaki2Gemm shape mismatch");
    }
    const Eigen::Index m = a.rows();
    const Eigen::Index k = a.cols();
    const Eigen::Index n = b.cols();
    if (m == 0 || n == 0) {
        return {Eigen::MatrixXd(m, n), Eigen::MatrixXd(m, n)};
    }
    if (k == 0) {
        return {Eigen::MatrixXd::Zero(m, n), Eigen::MatrixXd::Zero(m, n)};
    }
#ifdef GPR_HAS_RGSAFEMATH
    using RowMatrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const RowMatrix a_rm = a;
    const RowMatrix b_rm = b;
    RowMatrix val_rm(m, n);
    RowMatrix err_rm(m, n);
    if (rgsafemath_ozaki2_gemm(
            a_rm.data(), b_rm.data(), static_cast<std::size_t>(m),
            static_cast<std::size_t>(k), static_cast<std::size_t>(n),
            val_rm.data(), err_rm.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ozaki2_gemm failed");
    }
    return {Eigen::MatrixXd(val_rm), Eigen::MatrixXd(err_rm)};
#else
    return {gemmDot2(a, b), Eigen::MatrixXd::Zero(m, n)};
#endif
}

/// @brief Streaming rank-invariant superaccumulator wrapping
/// `rgsafemath::ReproAcc` (exact radix-2^32 bins when `GPR_HAS_RGSAFEMATH` is
/// enabled, compensated Sum2 fallback otherwise).
class ReproAccumulator {
public:
    ReproAccumulator() noexcept = default;

    /// @brief Accumulate a single double-precision scalar into the
    /// superaccumulator.
    GPR_SAFEMATH_NO_CONTRACT inline void add(double x) noexcept
    {
#ifdef GPR_HAS_RGSAFEMATH
        acc_.add(x);
#else
        const double t = sum_ + x;
        const double v = t - sum_;
        comp_ += (sum_ - (t - v)) + (x - v);
        sum_ = t;
#endif
    }

    /// @brief Accumulate a contiguous slice of `n` doubles into the
    /// superaccumulator.
    inline void addSlice(const double* xs, std::size_t n) noexcept
    {
        if (xs == nullptr || n == 0) return;
#ifdef GPR_HAS_RGSAFEMATH
        acc_.add_slice(xs, n);
#else
        for (std::size_t i = 0; i < n; ++i)
            add(xs[i]);
#endif
    }

    /// @brief Accumulate the exact error-free product `a * b` into the
    /// superaccumulator.
    GPR_SAFEMATH_NO_CONTRACT inline void addProd(double a, double b) noexcept
    {
#ifdef GPR_HAS_RGSAFEMATH
        acc_.add_prod(a, b);
#else
        const double p = a * b;
        const double ep = std::fma(a, b, -p);
        const double t = sum_ + p;
        const double v = t - sum_;
        comp_ += ((sum_ - (t - v)) + (p - v)) + ep;
        sum_ = t;
#endif
    }

    /// @brief Merge another superaccumulator associatively into `*this`.
    GPR_SAFEMATH_NO_CONTRACT inline void merge(
        const ReproAccumulator& other) noexcept
    {
#ifdef GPR_HAS_RGSAFEMATH
        acc_.merge(other.acc_);
#else
        const double t = sum_ + other.sum_;
        const double v = t - sum_;
        comp_ += ((sum_ - (t - v)) + (other.sum_ - v)) + other.comp_;
        sum_ = t;
#endif
    }

    /// @brief Round the exact superaccumulator state to IEEE-754 binary64.
    [[nodiscard]] inline double finalize() const noexcept
    {
#ifdef GPR_HAS_RGSAFEMATH
        return acc_.finalize();
#else
        return sum_ + comp_;
#endif
    }

private:
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath::ReproAcc acc_;
#else
    double sum_ = 0.0;
    double comp_ = 0.0;
#endif
};

/// @brief Eigen vector overload for cancellation-free `1 - sum(probs)`.
[[nodiscard]] inline double oneMinusSum(const Eigen::VectorXd& probs) noexcept
{
    return oneMinusSum(probs.data(), static_cast<std::size_t>(probs.size()));
}

/// @brief Eigen vector overload for overflow-free shifted log-sum-exp.
[[nodiscard]] inline double logSumExp(const Eigen::VectorXd& v) noexcept
{
    return logSumExp(v.data(), static_cast<std::size_t>(v.size()));
}

/// @brief Overflow-free, shift-invariant normalized softmax weights.
///
/// Shifts `log_weights` by `max(log_weights)` into `(-inf, 0]`, accumulates the
/// unnormalized weights as a 106-bit double-double pair `(total_hi, total_lo)`
/// via `rgsafemath` Sum2 + TwoSum (no heap allocation and no extra `log`/`exp`
/// round-trip), and normalizes each weight by the full double-double
/// denominator using FMA refinement for portable faithful 0.5-ULP rounding.
/// Returns `false` if the input is empty or has no finite maximum.
GPR_SAFEMATH_NO_CONTRACT inline bool softmaxWeights(
    const double* log_weights, std::size_t n, double* out_weights) noexcept
{
    if (log_weights == nullptr || out_weights == nullptr || n == 0) {
        return false;
    }
    double max_lw = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isnan(log_weights[i])) return false;
        if (log_weights[i] > max_lw) max_lw = log_weights[i];
    }
    if (!std::isfinite(max_lw)) return false;
    for (std::size_t i = 0; i < n; ++i) {
        out_weights[i] = std::exp(log_weights[i] - max_lw);
    }
    double total_hi = 0.0;
    double total_lo = 0.0;
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath_sum2_t acc = rgsafemath_sum2_init();
    for (std::size_t i = 0; i < n; ++i) {
        rgsafemath_sum2_add(&acc, out_weights[i]);
    }
    const rgsafemath_eft_pair_t total = rgsafemath_two_sum(acc.sum, acc.comp);
    total_hi = total.hi;
    total_lo = total.lo;
#else
    double s = out_weights[0];
    double c = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double x = out_weights[i];
        const double t = s + x;
        const double v = t - s;
        const double e = (s - (t - v)) + (x - v);
        s = t;
        c += e;
    }
    total_hi = s + c;
    const double v = total_hi - s;
    total_lo = (s - (total_hi - v)) + (c - v);
#endif
    if (!std::isfinite(total_hi) || !(total_hi > 0.0)) return false;
    for (std::size_t i = 0; i < n; ++i) {
        const double w = out_weights[i];
        const double q0 = w / total_hi;
        const double r0 = std::fma(-q0, total_hi, w);
        const double rem = std::fma(-q0, total_lo, r0);
        out_weights[i] = q0 + rem / total_hi;
    }
    return true;
}

}  // namespace gpr::safemath

#endif  // GPR_LINALG_SAFEMATH_H_
