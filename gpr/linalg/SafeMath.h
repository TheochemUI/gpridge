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
 * FP-contraction verification. v0.7.0 adds exact GEMM residuals, Loewner
 * goal certificates, RGO1 ordered reductions, and the exact-GEMM dispatcher.
 * v0.9.0 adds certified symmetric generalized eigenproblem (GEV) residual,
 * Rayleigh quotient, B-orthonormalization, subset / block-2 / Ogita-Aishima
 * refinement with Weyl and Kato-Temple bounds, and equilibrated SPD iterative
 * refinement. v0.10.0 adds zero-copy column-major (`_cm`) C ABI entry points
 * for Ruiz equilibration, compensated GEMV/GEMM, Ozaki Scheme II GEMM, exact
 * GEMM and residuals, goal-certified GP posterior and selective PCG, SIMD
 * Blue 2-norms (`blueNorm2`, `blueNorm2Rows`) and Kahan angles, and
 * zero-instruction register value barriers preserving `-O3` inlining.
 * v0.11.0 evaluates the elementary and special functions once in
 * double-double. The limits in ULP below are its largest measured errors,
 * rounded up. Releases up to v0.10.1 reach 1.41 ULP in `ln` and 1.78 ULP in
 * `ln1p`, and the fallbacks have the errors of the C++ standard library.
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
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef GPR_HAS_RGSAFEMATH
#include <rgsafemath.hpp>
#endif

// Keep GPR_SAFEMATH_NO_CONTRACT empty so GCC/Clang preserve full -O3 inlining;
// FP contraction on inline EFT fallbacks is prevented by detail::roundBarrier
// (zero-instruction register barrier) plus function-scoped Clang pragmas.
#define GPR_SAFEMATH_NO_CONTRACT

namespace gpr::safemath {

namespace detail {

/// @brief Zero-instruction register value barrier that prevents FMA contraction
/// across an intermediate binary64 rounding without disabling GCC `-O3`
/// inlining.
[[nodiscard]] inline double roundBarrier(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::detail::round_barrier(x);
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__)) && \
    defined(__SSE2__)
    __asm__ volatile("" : "+x"(x));
    return x;
#elif defined(__GNUC__) && defined(__aarch64__)
    __asm__ volatile("" : "+w"(x));
    return x;
#elif defined(__GNUC__)
    volatile double v = x;
    return v;
#else
    return x;
#endif
}

}  // namespace detail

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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // Knuth TwoSum check on a value pair sensitive to rounding/contraction.
    volatile double a = 1.0;
    volatile double b = 1.1102230246251565e-16;  // 2^-53
    const double s = detail::roundBarrier(a + b);
    const double v = detail::roundBarrier(s - a);
    const double e = (a - detail::roundBarrier(s - v)) + (b - v);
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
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
    // Power-of-two scaling (Blue 1978 / frexp binade). Squares stay normal
    // for subnormals and for values near the overflow threshold.
    int exp = 0;
    (void)std::frexp(max_abs, &exp);
    double sum = 0.0;
    double comp = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double s = std::ldexp(data[i], -exp);
        const double p = detail::roundBarrier(s * s);
        const double ep = std::fma(s, s, -p);
        const double t = detail::roundBarrier(sum + p);
        const double vv = detail::roundBarrier(t - sum);
        const double e = (sum - detail::roundBarrier(t - vv)) + (p - vv);
        sum = t;
        comp += e + ep;
    }
    const double acc = sum + comp;
    if (!(acc > 0.0)) return 0.0;
    return std::ldexp(std::sqrt(acc), exp);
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
    if constexpr (std::is_same_v<typename Derived::Scalar, double> &&
                  (Derived::Flags & Eigen::DirectAccessBit) != 0 &&
                  Derived::IsVectorAtCompileTime) {
        if (v.derived().innerStride() == 1) {
            return blueNorm2(v.derived().data(),
                             static_cast<std::size_t>(v.size()));
        }
    }
    const Eigen::VectorXd vec = v.derived().template cast<double>();
    return blueNorm2(vec.data(), static_cast<std::size_t>(vec.size()));
}

/// @brief Batched Euclidean 2-norms for each row of a contiguous row-major
/// `rows x cols` buffer, bit-identical to `blueNorm2` per row.
inline void blueNorm2Rows(const double* data, std::size_t rows,
                          std::size_t cols, double* out)
{
    if (rows == 0) return;
    if (out == nullptr || (cols > 0 && data == nullptr)) {
        throw std::invalid_argument("safemath::blueNorm2Rows null pointer");
    }
#ifdef GPR_HAS_RGSAFEMATH
    if (rgsafemath_blue_norm2_rows(data, rows, cols, out) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_blue_norm2_rows failed");
    }
#else
    for (std::size_t r = 0; r < rows; ++r) {
        out[r] = blueNorm2(data + r * cols, cols);
    }
#endif
}

/// @brief Visit contiguous row norms with a fixed-size scratch buffer.
/// The callback receives the row index and its Euclidean norm.
template <class Visit>
inline void forEachRowNorm2(const double* data, std::size_t rows,
                            std::size_t cols, Visit visit)
{
    if (rows == 0) return;
    if (!data || cols == 0 ||
        rows > std::numeric_limits<std::size_t>::max() / cols)
        throw std::invalid_argument("invalid row-norm buffer");
    std::array<double, 64> lengths;
    for (std::size_t i = 0; i < rows;) {
        const auto count = std::min(rows - i, lengths.size());
        blueNorm2Rows(data + cols * i, count, cols, lengths.data());
        for (std::size_t j = 0; j < count; ++j)
            visit(i + j, lengths[j]);
        i += count;
    }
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
    int exp_a = 0;
    int exp_b = 0;
    (void)std::frexp(na, &exp_a);
    (void)std::frexp(nb, &exp_b);
    const double na_s = std::ldexp(na, -exp_a);
    const double nb_s = std::ldexp(nb, -exp_b);
    double max_d = 0.0;
    double max_s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double ua = std::ldexp(a[i], -exp_a) / na_s;
        const double ub = std::ldexp(b[i], -exp_b) / nb_s;
        if (!std::isfinite(ua) || !std::isfinite(ub)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        max_d = std::max(max_d, std::abs(ua - ub));
        max_s = std::max(max_s, std::abs(ua + ub));
    }
    int exp_d = 0;
    int exp_s = 0;
    if (max_d > 0.0) (void)std::frexp(max_d, &exp_d);
    if (max_s > 0.0) (void)std::frexp(max_s, &exp_s);
    double sum_d = 0.0, comp_d = 0.0;
    double sum_s = 0.0, comp_s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double ua = std::ldexp(a[i], -exp_a) / na_s;
        const double ub = std::ldexp(b[i], -exp_b) / nb_s;
        if (max_d > 0.0) {
            const double sd = std::ldexp(ua - ub, -exp_d);
            const double pd = detail::roundBarrier(sd * sd);
            const double epd = std::fma(sd, sd, -pd);
            const double td = detail::roundBarrier(sum_d + pd);
            const double vd = detail::roundBarrier(td - sum_d);
            comp_d += (sum_d - detail::roundBarrier(td - vd)) + (pd - vd) + epd;
            sum_d = td;
        }
        if (max_s > 0.0) {
            const double ss = std::ldexp(ua + ub, -exp_s);
            const double ps = detail::roundBarrier(ss * ss);
            const double eps = std::fma(ss, ss, -ps);
            const double ts = detail::roundBarrier(sum_s + ps);
            const double vs = detail::roundBarrier(ts - sum_s);
            comp_s += (sum_s - detail::roundBarrier(ts - vs)) + (ps - vs) + eps;
            sum_s = ts;
        }
    }
    const double nd = (max_d > 0.0 && (sum_d + comp_d) > 0.0)
                          ? std::ldexp(std::sqrt(sum_d + comp_d), exp_d)
                          : 0.0;
    const double ns = (max_s > 0.0 && (sum_s + comp_s) > 0.0)
                          ? std::ldexp(std::sqrt(sum_s + comp_s), exp_s)
                          : 0.0;
    return 2.0 * std::atan2(nd, ns);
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
    const double nv = blueNorm2(a, n);
    const double nv_old = blueNorm2(b, n);
    if (!(nv > 0.0) || !(nv_old > 0.0) || !std::isfinite(nv) ||
        !std::isfinite(nv_old)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    int exp_v = 0;
    int exp_old = 0;
    (void)std::frexp(nv, &exp_v);
    (void)std::frexp(nv_old, &exp_old);
    const double nv_s = std::ldexp(nv, -exp_v);
    const double nv_old_s = std::ldexp(nv_old, -exp_old);
    double max_d = 0.0;
    double max_s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double u = std::ldexp(a[i], -exp_v) / nv_s;
        const double u_old = std::ldexp(b[i], -exp_old) / nv_old_s;
        if (!std::isfinite(u) || !std::isfinite(u_old)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        max_d = std::max(max_d, std::abs(u - u_old));
        max_s = std::max(max_s, std::abs(u + u_old));
    }
    int exp_d = 0;
    int exp_s = 0;
    if (max_d > 0.0) (void)std::frexp(max_d, &exp_d);
    if (max_s > 0.0) (void)std::frexp(max_s, &exp_s);
    double sum_d = 0.0, comp_d = 0.0;
    double sum_s = 0.0, comp_s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double u = std::ldexp(a[i], -exp_v) / nv_s;
        const double u_old = std::ldexp(b[i], -exp_old) / nv_old_s;
        if (max_d > 0.0) {
            const double sd = std::ldexp(u - u_old, -exp_d);
            const double pd = detail::roundBarrier(sd * sd);
            const double epd = std::fma(sd, sd, -pd);
            const double td = detail::roundBarrier(sum_d + pd);
            const double vd = detail::roundBarrier(td - sum_d);
            comp_d += (sum_d - detail::roundBarrier(td - vd)) + (pd - vd) + epd;
            sum_d = td;
        }
        if (max_s > 0.0) {
            const double ss = std::ldexp(u + u_old, -exp_s);
            const double ps = detail::roundBarrier(ss * ss);
            const double eps = std::fma(ss, ss, -ps);
            const double ts = detail::roundBarrier(sum_s + ps);
            const double vs = detail::roundBarrier(ts - sum_s);
            comp_s += (sum_s - detail::roundBarrier(ts - vs)) + (ps - vs) + eps;
            sum_s = ts;
        }
    }
    const double nd = (max_d > 0.0 && (sum_d + comp_d) > 0.0)
                          ? std::ldexp(std::sqrt(sum_d + comp_d), exp_d)
                          : 0.0;
    const double ns = (max_s > 0.0 && (sum_s + comp_s) > 0.0)
                          ? std::ldexp(std::sqrt(sum_s + comp_s), exp_s)
                          : 0.0;
    if (!std::isfinite(nd) || !std::isfinite(ns)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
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
    if (std::isnan(a) || a < 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a == 0.0) return -std::numeric_limits<double>::infinity();
    if (std::isinf(a)) return 0.0;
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
    const double diff = lo - hi;
    // exp(diff) underflows to 0 past this point and cannot change ln1p.
    if (diff <= -746.0) return hi;
    return hi + std::log1p(std::exp(diff));
#endif
}

/// @brief Certified complementary error function `erfc(x)` (`0.511 ULP`).
[[nodiscard]] inline double erfcCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_erfc_certified(x);
#else
    if (std::isnan(x)) return x;
    if (x == 0.0) return 1.0;
    if (x > 0.0 && std::isinf(x)) return 0.0;
    if (x < 0.0 && std::isinf(x)) return 2.0;
    // erfc(x) is below the binary64 subnormal threshold past this point.
    if (x > 27.3) return 0.0;
    if (x < -6.5) return 2.0;
    return std::erfc(x);
#endif
}

/// @brief Certified error function `erf(x)` (`0.505 ULP`).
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
    if (std::isnan(x)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan};
    }
    const double ax = std::abs(x);
    if (ax < 1e-4) {
        const double x2 = x * x;
        const double sinhc =
            1.0 + x2 * (1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 / 5040.0));
        const double e =
            (1.0 / 3.0) + x2 * (1.0 / 30.0 + x2 * (1.0 / 840.0 + x2 / 45360.0));
        return {sinhc, e};
    }
    if (std::isinf(ax)) {
        const double inf = std::numeric_limits<double>::infinity();
        return {inf, inf};
    }
    if (ax <= 680.0) {
        const double ep = std::exp(ax);
        const double em = std::exp(-ax);
        const double sh = 0.5 * (ep - em);
        const double ch = 0.5 * (ep + em);
        return {sh / ax, (ax * ch - sh) / (ax * ax * ax)};
    }
    // Shifted scaling: sinhc overflows near |x|~710 while the second
    // component stays finite a little longer.
    constexpr double kShift = 16.0;
    const double t = std::exp(ax - kShift);
    const double half_exp_shift = 0.5 * std::exp(kShift);
    const double sinhc = (t / ax) * half_exp_shift;
    const double e = ((t / (ax * ax)) * ((ax - 1.0) / ax)) * half_exp_shift;
    return {sinhc, e};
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

/// @brief Certified natural logarithm `ln(x)` (`0.501 ULP`).
[[nodiscard]] inline double lnCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_ln_certified(x);
#else
    return std::log(x);
#endif
}

/// @brief Certified `ln(1 + t)` (`0.501 ULP`).
[[nodiscard]] inline double ln1pCertified(double t) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_ln1p_certified(t);
#else
    return std::log1p(t);
#endif
}

/// @brief Certified exponential `exp(x)` (`0.502 ULP`).
[[nodiscard]] inline double expCertified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_exp_certified(x);
#else
    return std::exp(x);
#endif
}

/// @brief Certified `exp(x) - 1` (`0.502 ULP`).
[[nodiscard]] inline double expm1Certified(double x) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_expm1_certified(x);
#else
    return std::expm1(x);
#endif
}

/// @brief Certified `atan(x)` (`0.501 ULP`).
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (probs == nullptr || n == 0) return 1.0;
    double s = 1.0;
    double c = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = -probs[i];
        const double t = detail::roundBarrier(s + x);
        const double v = detail::roundBarrier(t - s);
        const double e = (s - detail::roundBarrier(t - v)) + (x - v);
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
    if (!(a >= 0.0) || !(b >= 0.0) || !(c >= 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (a < b) std::swap(a, b);
    if (b < c) std::swap(b, c);
    if (a < b) std::swap(a, b);
    if (a == 0.0) return 0.0;
    if (!std::isfinite(a)) return std::numeric_limits<double>::quiet_NaN();
    // Scale the longest side into [0.5, 1) so the four-factor product cannot
    // overflow or underflow before the final power-of-two restore.
    int exp = 0;
    (void)std::frexp(a, &exp);
    const double x = std::ldexp(a, -exp);
    const double y = std::ldexp(b, -exp);
    const double z = std::ldexp(c, -exp);
    const double t2 = z - (x - y);
    if (t2 < 0.0) return std::numeric_limits<double>::quiet_NaN();
    const double t1 = x + (y + z);
    const double t3 = z + (x - y);
    const double t4 = x + (y - z);
    const double prod = (t1 * t2) * (t3 * t4);
    if (!(prod > 0.0)) return 0.0;
    return std::ldexp(0.25 * std::sqrt(prod), 2 * exp);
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
    if (std::isnan(x)) return x;
    if (x == 0.0) return 1.0;
    if (std::isinf(x)) {
        return x > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
    }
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
    if (std::isnan(x)) return x;
    if (x == 0.0) return 0.5;
    if (std::isinf(x)) {
        return x > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
    }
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
    if (z == kNegInvE) return -1.0;
    if (std::isinf(z)) return z;
    double w =
        (z > 1.0)
            ? (std::log(z) - std::log(std::log(z)))
            : (z < -0.3 ? -1.0 + std::sqrt(std::max(
                                     0.0, 2.0 * (std::exp(1.0) * z + 1.0)))
                        : std::log1p(z));
    for (int iter = 0; iter < 64; ++iter) {
        const double wp1 = w + 1.0;
        if (wp1 == 0.0) break;
        const double ew = std::exp(w);
        const double f = w * ew - z;
        const double denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        if (!std::isfinite(denom) || denom == 0.0) break;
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
    if (z == kNegInvE) return -1.0;
    double w =
        (z < -0.3)
            ? (-1.0 - std::sqrt(std::max(0.0, 2.0 * (std::exp(1.0) * z + 1.0))))
            : (std::log(-z) - std::log(-std::log(-z)));
    for (int iter = 0; iter < 64; ++iter) {
        const double wp1 = w + 1.0;
        if (wp1 == 0.0) break;
        const double ew = std::exp(w);
        const double f = w * ew - z;
        const double denom = ew * wp1 - (w + 2.0) * f / (2.0 * wp1);
        if (!std::isfinite(denom) || denom == 0.0) break;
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
    if (beads <= 0 || !std::isfinite(u)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double N = static_cast<double>(beads);
    const double x = u / (2.0 * N);
    if (std::abs(x) < 1e-2) {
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (data == nullptr || n == 0) return 0.0;
    double s = data[0];
    double c = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double x = data[i];
        const double t = detail::roundBarrier(s + x);
        const double v = detail::roundBarrier(t - s);
        const double e = (s - detail::roundBarrier(t - v)) + (x - v);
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (a == nullptr || b == nullptr || n == 0) return 0.0;
    double p = detail::roundBarrier(a[0] * b[0]);
    double c = std::fma(a[0], b[0], -p);
    for (std::size_t i = 1; i < n; ++i) {
        const double h = detail::roundBarrier(a[i] * b[i]);
        const double r = std::fma(a[i], b[i], -h);
        const double t = detail::roundBarrier(p + h);
        const double v = detail::roundBarrier(t - p);
        const double q = (p - detail::roundBarrier(t - v)) + (h - v);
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#ifdef GPR_HAS_RGSAFEMATH
    double r1 = 0.0;
    double r2 = 0.0;
    if (rgsafemath_solve_quadratic_real(a, b, c, &r1, &r2) != RGSAFEMATH_OK) {
        return std::nullopt;
    }
    // Canonicalize -0.0 roots from -b/a when b == 0 and c == -0.0.
    if (r1 == 0.0) r1 = 0.0;
    if (r2 == 0.0) r2 = 0.0;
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
        // The root -b/a is invariant under a common power-of-two scale.
        // Canonicalize a zero root to +0 (c == -0 still takes this branch).
        const double max_ab = std::max(std::abs(a), std::abs(b));
        int exp_ab = 0;
        (void)std::frexp(max_ab == 0.0 ? 1.0 : max_ab, &exp_ab);
        const double sa0 = std::ldexp(a, -exp_ab);
        const double sb0 = std::ldexp(b, -exp_ab);
        double r = (sa0 == 0.0) ? (-b / a) : (-sb0 / sa0);
        if (r == 0.0) r = 0.0;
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
    // Dekker/FMA two-prod plus Knuth two-sum, matching the v0.7.0 discriminant.
    const double bb_hi = detail::roundBarrier(sb * sb);
    const double bb_lo = std::fma(sb, sb, -bb_hi);
    const double ac_hi = detail::roundBarrier((4.0 * sa) * sc);
    const double ac_lo = std::fma(4.0 * sa, sc, -ac_hi);
    const double d_hi = detail::roundBarrier(bb_hi + (-ac_hi));
    const double d_v = detail::roundBarrier(d_hi - bb_hi);
    const double d_lo =
        (bb_hi - detail::roundBarrier(d_hi - d_v)) + ((-ac_hi) - d_v);
    const double disc = d_hi + (d_lo + (bb_lo - ac_lo));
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
    if (f == 0.0) {
        const double s = g >= 0.0 ? 1.0 : -1.0;
        return {0.0, s, std::abs(g)};
    }
    const double scale = std::max(std::abs(f), std::abs(g));
    if (!std::isfinite(scale)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan, nan};
    }
    int exp = 0;
    (void)std::frexp(scale, &exp);
    const double fs = std::ldexp(f, -exp);
    const double gs = std::ldexp(g, -exp);
    const double r_scaled = std::sqrt(fs * fs + gs * gs);
    const double sign_f = fs >= 0.0 ? 1.0 : -1.0;
    const double r_signed = sign_f * r_scaled;
    const double c = fs / r_signed;
    const double s = gs / r_signed;
    return {c, s, std::ldexp(r_signed, exp)};
#endif
}

/// @brief Compensated Horner polynomial evaluation (descending powers).
GPR_SAFEMATH_NO_CONTRACT inline double compHorner(const double* coeffs,
                                                  std::size_t n_coeffs,
                                                  double x) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (coeffs == nullptr || n_coeffs == 0) return 0.0;
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_comp_horner(coeffs, n_coeffs, x);
#else
    double s = coeffs[0];
    double c = 0.0;
    for (std::size_t i = 1; i < n_coeffs; ++i) {
        const double p = detail::roundBarrier(s * x);
        const double ep = std::fma(s, x, -p);
        const double t = detail::roundBarrier(p + coeffs[i]);
        const double v = detail::roundBarrier(t - p);
        const double es = (p - detail::roundBarrier(t - v)) + (coeffs[i] - v);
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
    if (rgsafemath_ruiz_equilibrate_cm(
            a.data(), static_cast<std::size_t>(m), static_cast<std::size_t>(n),
            max_iters, tol, dr.data(), dc.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ruiz_equilibrate_cm failed");
    }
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
                          double* c_out)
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (data == nullptr || n == 0) {
        return -std::numeric_limits<double>::infinity();
    }
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::log_sum_exp_certified(data, n);
#else
    if (std::isnan(data[0])) return data[0];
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
        const double d = data[i] - max_v;
        if (!(d > -746.0)) continue;
        const double term = std::exp(d);
        const double t = detail::roundBarrier(acc + term);
        const double v = detail::roundBarrier(t - acc);
        comp += (acc - detail::roundBarrier(t - v)) + (term - v);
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (data == nullptr || n == 0) return 0.0;
    if (k <= 1) {
        double acc = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            acc += data[i];
        return acc;
    }
    if (k == 2 || n < 2) return sum2(data, n);
    std::vector<double> p(data, data + n);
    for (std::size_t pass = 0; pass + 1 < k; ++pass) {
        for (std::size_t i = 1; i < n; ++i) {
            const double s = detail::roundBarrier(p[i] + p[i - 1]);
            const double v = detail::roundBarrier(s - p[i]);
            const double e =
                (p[i] - detail::roundBarrier(s - v)) + (p[i - 1] - v);
            p[i] = s;
            p[i - 1] = e;
        }
    }
    return sum2(p.data(), p.size());
#endif
}

/// @brief K-fold compensated inner product (Ogita-Rump-Oishi DotK).
[[nodiscard]] inline double dotK(const double* a, const double* b,
                                 std::size_t n, std::size_t k) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath_dot_k(a, b, n, k);
#else
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (a == nullptr || b == nullptr || n == 0) return 0.0;
    if (k <= 1) {
        double acc = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            acc += a[i] * b[i];
        return acc;
    }
    if (k == 2) return dot2(a, b, n);
    std::vector<double> terms(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double hi = detail::roundBarrier(a[i] * b[i]);
        const double lo = std::fma(a[i], b[i], -hi);
        terms[2 * i] = lo;
        terms[2 * i + 1] = hi;
    }
    return sumK(terms.data(), terms.size(), k);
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
    if (rgsafemath_gemv_dot2_cm(a.data(), static_cast<std::size_t>(m),
                                static_cast<std::size_t>(k), x.data(),
                                out.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_gemv_dot2_cm failed");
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
    Eigen::MatrixXd out(m, n);
    if (rgsafemath_gemm_dot2_cm(a.data(), b.data(), static_cast<std::size_t>(m),
                                static_cast<std::size_t>(k),
                                static_cast<std::size_t>(n),
                                out.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_gemm_dot2_cm failed");
    }
    return out;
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
    Eigen::MatrixXd val(m, n);
    Eigen::MatrixXd err(m, n);
    if (rgsafemath_ozaki2_gemm_cm(
            a.data(), b.data(), static_cast<std::size_t>(m),
            static_cast<std::size_t>(k), static_cast<std::size_t>(n),
            val.data(), err.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ozaki2_gemm_cm failed");
    }
    return {std::move(val), std::move(err)};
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double t = detail::roundBarrier(sum_ + x);
        const double v = detail::roundBarrier(t - sum_);
        comp_ += (sum_ - detail::roundBarrier(t - v)) + (x - v);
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double p = detail::roundBarrier(a * b);
        const double ep = std::fma(a, b, -p);
        const double t = detail::roundBarrier(sum_ + p);
        const double v = detail::roundBarrier(t - sum_);
        comp_ += ((sum_ - detail::roundBarrier(t - v)) + (p - v)) + ep;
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
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const double t = detail::roundBarrier(sum_ + other.sum_);
        const double v = detail::roundBarrier(t - sum_);
        comp_ += ((sum_ - detail::roundBarrier(t - v)) + (other.sum_ - v)) +
                 other.comp_;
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
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        double s = out_weights[0];
        double c = 0.0;
        for (std::size_t i = 1; i < n; ++i) {
            const double x = out_weights[i];
            const double t = detail::roundBarrier(s + x);
            const double v = detail::roundBarrier(t - s);
            const double e = (s - detail::roundBarrier(t - v)) + (x - v);
            s = t;
            c += e;
        }
        total_hi = detail::roundBarrier(s + c);
        const double v = detail::roundBarrier(total_hi - s);
        total_lo = (s - detail::roundBarrier(total_hi - v)) + (c - v);
    }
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

/// @brief Status codes shared with rgsafemath v0.10.0 (`RGSAFEMATH_ERR_*`).
inline constexpr std::int32_t kStatusOk = 0;
inline constexpr std::int32_t kStatusInvalidArg = 1;
inline constexpr std::int32_t kStatusShape = 2;
inline constexpr std::int32_t kStatusRange = 3;
inline constexpr std::int32_t kStatusPivot = 4;
inline constexpr std::int32_t kStatusNotConverged = 5;

/// @brief Ordered-reduction status codes (`RGSAFEMATH_ORDERED_*`).
inline constexpr std::int32_t kOrderedInvalid = 1;
inline constexpr std::int32_t kOrderedOutOfRange = 2;
inline constexpr std::int32_t kOrderedOverlap = 3;
inline constexpr std::int32_t kOrderedIncompatible = 4;
inline constexpr std::int32_t kOrderedIncomplete = 5;
inline constexpr std::int32_t kOrderedBuffer = 6;
inline constexpr std::int32_t kOrderedWire = 7;

/// @brief Selectable exact-GEMM backend. Every backend is bit-identical for
/// finite inputs inside rgsafemath; the portable fallback has one algorithm.
enum class ExactGemmBackend : std::uint32_t {
    Auto = 0,
    BoundedLimbs = 1,
    OutputLatticeCrt = 2,
    OutputLatticeLowByte = 3,
    SparsePanel = 4,
};

/// @brief Online exact-GEMM dispatcher policy.
enum class DispatchPolicy : std::int32_t {
    Analytical = 0,
    BayesianLcb = 1,
    Thompson = 2,
};

/// @brief Logical reduction. Each internal node rounds once to nearest-even.
enum class OrderedOp : std::uint8_t {
    Sum = 0,
    Product = 1,
    Difference = 2,
};

/// @brief Host topology. `source` is 0 compile-time, 1 sysfs, 2 hwloc.
/// `simd_flags` bit0 avx512f, bit1 avx512vnni, bit2 avx2, bit3 fma, bit4 neon.
struct HardwareTopology {
    std::uint32_t source = 0;
    std::uint32_t physical_cores = 0;
    std::uint32_t logical_cpus = 0;
    std::uint32_t numa_nodes = 0;
    std::uint64_t l1d_bytes = 0;
    std::uint64_t l2_bytes = 0;
    std::uint64_t l3_bytes = 0;
    std::uint32_t simd_flags = 0;
};

/// @brief Sharp Loewner posterior bounds for `q = m_rhs - 1` queries.
struct GoalCertPosterior {
    Eigen::VectorXd mean_center;
    Eigen::VectorXd mean_half_width;
    Eigen::VectorXd var_lo;
    Eigen::VectorXd var_hi;
    Eigen::VectorXd var_width;
    std::vector<std::uint8_t> unfinished;
};

/// @brief Goal-certified PCG result. `converged` is true when every query
/// meets both tolerances.
struct GoalCertRefine {
    GoalCertPosterior bounds;
    std::size_t rounds_used = 0;
    std::size_t column_updates = 0;
    bool converged = false;
};

/// @brief Coarse-factor pivot failure (`RGSAFEMATH_ERR_PIVOT`).
///
/// The portable fallback reports the diagonal index. The C API reports the
/// status only, so the library path uses
/// `std::numeric_limits<std::size_t>::max()`.
class PivotBreakdown : public std::runtime_error {
public:
    explicit PivotBreakdown(std::size_t index)
        : std::runtime_error("safemath pivot breakdown at index " +
                             std::to_string(index)),
          index_(index)
    {
    }

    [[nodiscard]] std::size_t index() const noexcept
    {
        return index_;
    }

    [[nodiscard]] static constexpr std::int32_t code() noexcept
    {
        return kStatusPivot;
    }

private:
    std::size_t index_;
};

#if defined(GPR_HAS_RGSAFEMATH)
static_assert(kStatusOk == RGSAFEMATH_OK);
static_assert(kStatusInvalidArg == RGSAFEMATH_ERR_INVALID_ARG);
static_assert(kStatusShape == RGSAFEMATH_ERR_SHAPE);
static_assert(kStatusRange == RGSAFEMATH_ERR_RANGE);
static_assert(kStatusPivot == RGSAFEMATH_ERR_PIVOT);
static_assert(kStatusNotConverged == RGSAFEMATH_ERR_NOT_CONVERGED);
static_assert(kOrderedInvalid == RGSAFEMATH_ORDERED_INVALID);
static_assert(kOrderedOutOfRange == RGSAFEMATH_ORDERED_RANGE);
static_assert(kOrderedOverlap == RGSAFEMATH_ORDERED_OVERLAP);
static_assert(kOrderedIncompatible == RGSAFEMATH_ORDERED_INCOMPATIBLE);
static_assert(kOrderedIncomplete == RGSAFEMATH_ORDERED_INCOMPLETE);
static_assert(kOrderedBuffer == RGSAFEMATH_ORDERED_BUFFER);
static_assert(kOrderedWire == RGSAFEMATH_ORDERED_WIRE);
static_assert(static_cast<std::uint32_t>(ExactGemmBackend::Auto) ==
              RGSAFEMATH_EXACT_GEMM_AUTO);
static_assert(static_cast<std::uint32_t>(ExactGemmBackend::BoundedLimbs) ==
              RGSAFEMATH_EXACT_GEMM_BOUNDED_LIMBS);
static_assert(static_cast<std::uint32_t>(ExactGemmBackend::OutputLatticeCrt) ==
              RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT);
static_assert(
    static_cast<std::uint32_t>(ExactGemmBackend::OutputLatticeLowByte) ==
    RGSAFEMATH_EXACT_GEMM_OUTPUT_LATTICE_CRT_SPARSE_LOW_BYTE);
static_assert(static_cast<std::uint32_t>(ExactGemmBackend::SparsePanel) ==
              RGSAFEMATH_EXACT_GEMM_SPARSE_PANEL);
#endif

namespace detail {

inline constexpr std::uint64_t kSignBit = 1ull << 63;
inline constexpr std::uint64_t kFracMask = (1ull << 52) - 1ull;
inline constexpr std::uint64_t kInfBits = 0x7ff0000000000000ull;
inline constexpr std::uint64_t kNanBits = 0x7ff8000000000000ull;

[[nodiscard]] inline std::uint64_t bitsOf(double x) noexcept
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

[[nodiscard]] inline double doubleFromBits(std::uint64_t bits) noexcept
{
    double out = 0.0;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

[[nodiscard]] inline std::uint64_t canonicalBits(std::uint64_t bits) noexcept
{
    return (bits & ~kSignBit) > kInfBits ? kNanBits : bits;
}

__extension__ using Uint128 = unsigned __int128;

[[nodiscard]] inline int clz128(Uint128 x) noexcept
{
    if (x == 0) return 128;
    const auto hi = static_cast<unsigned long long>(x >> 64);
    if (hi != 0) return __builtin_clzll(hi);
    return 64 + __builtin_clzll(static_cast<unsigned long long>(x));
}

[[nodiscard]] inline std::pair<Uint128, int> finiteParts(
    std::uint64_t abs_bits) noexcept
{
    const int field = static_cast<int>(abs_bits >> 52);
    if (field == 0) {
        return {static_cast<Uint128>(abs_bits & kFracMask), -1074};
    }
    const auto sig =
        static_cast<Uint128>((abs_bits & kFracMask) | (1ull << 52));
    return {sig, field - 1075};
}

[[nodiscard]] inline std::uint64_t roundDyadic(Uint128 mag, int exp,
                                               std::uint64_t sign) noexcept
{
    if (mag == 0) return sign;
    const int width = 128 - clz128(mag);
    const int shift = std::max(0, std::max(width - 53, -1074 - exp));
    const auto sh = static_cast<unsigned>(shift);
    Uint128 q = 0;
    if (sh < 128) q = mag >> sh;
    if (sh > 0 && sh <= 128) {
        const Uint128 half = static_cast<Uint128>(1) << (sh - 1);
        const bool sticky = (mag & (half - 1)) != 0;
        if ((mag & half) != 0 && (sticky || (q & 1) != 0)) ++q;
    }
    if (q == 0) return sign;
    const int qe = exp + static_cast<int>(sh);
    const int qb = 128 - clz128(q);
    const int top = qe + qb - 1;
    if (top > 1023) return sign | kInfBits;
    if (top < -1022) {
        const int sub = qe + 1074;
        if (sub <= 0 || sub >= 64) return sign;
        return sign | (static_cast<std::uint64_t>(q) << sub);
    }
    const Uint128 norm = qb > 53 ? (q >> (qb - 53)) : (q << (53 - qb));
    return sign | (static_cast<std::uint64_t>(top + 1023) << 52) |
           (static_cast<std::uint64_t>(norm) & kFracMask);
}

[[nodiscard]] inline std::uint64_t combineBits(OrderedOp op, std::uint64_t x,
                                               std::uint64_t y) noexcept
{
    std::uint64_t a = x;
    std::uint64_t b = y;
    const std::uint64_t aa = a & ~kSignBit;
    const std::uint64_t bb = b & ~kSignBit;
    if (aa > kInfBits || bb > kInfBits) return kNanBits;
    if (op == OrderedOp::Product) {
        const std::uint64_t sign = (a ^ b) & kSignBit;
        if (aa == kInfBits || bb == kInfBits) {
            return (aa == 0 || bb == 0) ? kNanBits : (sign | kInfBits);
        }
        const auto px = finiteParts(aa);
        const auto py = finiteParts(bb);
        return roundDyadic(px.first * py.first, px.second + py.second, sign);
    }
    if (op == OrderedOp::Difference) b ^= kSignBit;
    const std::uint64_t bb2 = b & ~kSignBit;
    if (aa == kInfBits) {
        return (bb2 == kInfBits && a != b) ? kNanBits : a;
    }
    if (bb2 == kInfBits) return b;
    if (aa == 0 && bb2 == 0) return a & b;
    if (aa == 0) return b;
    if (bb2 == 0) return a;
    if (aa < bb2) std::swap(a, b);
    const auto px = finiteParts(a & ~kSignBit);
    const auto py = finiteParts(b & ~kSignBit);
    const int gap = px.second - py.second;
    if (gap > 74 || gap < 0) return a;
    const Uint128 aligned = px.first << static_cast<unsigned>(gap);
    const Uint128 z =
        ((a ^ b) & kSignBit) == 0 ? aligned + py.first : aligned - py.first;
    if (z == 0) return 0;
    return roundDyadic(z, py.second, a & kSignBit);
}

[[nodiscard]] inline std::uint64_t evaluateBlock(OrderedOp op,
                                                 const std::uint64_t* data,
                                                 std::size_t off,
                                                 std::size_t n) noexcept
{
    if (n == 1) return canonicalBits(data[off]);
    const std::size_t mid = n / 2;
    return combineBits(op, evaluateBlock(op, data, off, mid),
                       evaluateBlock(op, data, off + mid, mid));
}

inline void putLe64(std::uint8_t* dst, std::uint64_t value) noexcept
{
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<std::uint8_t>(value >> (8 * i));
    }
}

[[nodiscard]] inline std::uint64_t getLe64(const std::uint8_t* src) noexcept
{
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(src[i]) << (8 * i);
    }
    return value;
}

[[nodiscard]] inline double plusZero(double v) noexcept
{
    return v == 0.0 ? 0.0 : v;
}

[[nodiscard]] inline bool allFinite(const double* data, std::size_t n) noexcept
{
    if (n == 0) return true;
    if (data == nullptr) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

[[nodiscard]] inline double dot2Strided(const double* a, std::size_t a_stride,
                                        const double* b, std::size_t b_stride,
                                        std::size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (a == nullptr || b == nullptr || n == 0) return 0.0;
    double p = detail::roundBarrier(a[0] * b[0]);
    double c = std::fma(a[0], b[0], -p);
    for (std::size_t i = 1; i < n; ++i) {
        const double ai = a[i * a_stride];
        const double bi = b[i * b_stride];
        const double h = detail::roundBarrier(ai * bi);
        const double r = std::fma(ai, bi, -h);
        const double t = detail::roundBarrier(p + h);
        const double v = detail::roundBarrier(t - p);
        const double q = (p - detail::roundBarrier(t - v)) + (h - v);
        p = t;
        c += q + r;
    }
    return p + c;
}

struct DispatchShadow {
    std::atomic<std::int32_t> policy{
        static_cast<std::int32_t>(DispatchPolicy::BayesianLcb)};
    std::atomic<double> beta{0.25};
};

[[nodiscard]] inline DispatchShadow& dispatchShadow() noexcept
{
    static DispatchShadow state;
    return state;
}

struct RawPosterior {
    std::vector<double> mean_center;
    std::vector<double> mean_half_width;
    std::vector<double> var_lo;
    std::vector<double> var_hi;
    std::vector<double> var_width;
    std::vector<double> residual;
    std::vector<double> u_diag;
};

[[nodiscard]] inline bool lltApply(const std::vector<double>& l_mat,
                                   const std::vector<double>& rhs,
                                   std::size_t n, std::size_t m,
                                   const std::vector<bool>& active,
                                   std::vector<double>& out, std::size_t* pivot)
{
    std::vector<double> b_col(n);
    std::vector<double> z(n);
    std::vector<double> x(n);
    for (std::size_t col = 0; col < m; ++col) {
        if (!active[col]) continue;
        for (std::size_t i = 0; i < n; ++i)
            b_col[i] = rhs[i * m + col];
        for (std::size_t i = 0; i < n; ++i) {
            double sum = b_col[i];
            for (std::size_t j = 0; j < i; ++j) {
                sum -= l_mat[i * n + j] * z[j];
            }
            const double piv = l_mat[i * n + i];
            if (!std::isfinite(piv) || !(piv > 0.0)) {
                if (pivot != nullptr) *pivot = i;
                return false;
            }
            if (!std::isfinite(sum)) {
                if (pivot != nullptr) *pivot = n;
                return false;
            }
            z[i] = sum / piv;
        }
        for (std::size_t k = n; k-- > 0;) {
            double sum = z[k];
            for (std::size_t j = k + 1; j < n; ++j) {
                sum -= l_mat[j * n + k] * x[j];
            }
            const double piv = l_mat[k * n + k];
            x[k] = sum / piv;
            if (!std::isfinite(x[k])) {
                if (pivot != nullptr) *pivot = n;
                return false;
            }
        }
        for (std::size_t i = 0; i < n; ++i)
            out[i * m + col] = x[i];
    }
    return true;
}

[[nodiscard]] inline double columnDot(const std::vector<double>& a,
                                      const std::vector<double>& b,
                                      std::size_t n, std::size_t m,
                                      std::size_t col) noexcept
{
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i * m + col] * b[i * m + col];
    }
    return acc;
}

}  // namespace detail

/// @brief Read sysfs/CPUID topology. Falls back to compile-time CPU counts
/// when sysfs is absent. Does not call hwloc.
[[nodiscard]] inline HardwareTopology hardwareTopology()
{
#ifdef GPR_HAS_RGSAFEMATH
    HardwareTopology out{};
    rgsafemath_hardware_topology_t raw{};
    if (rgsafemath_hardware_topology(&raw) != RGSAFEMATH_OK) return out;
    out.source = raw.source;
    out.physical_cores = raw.physical_cores;
    out.logical_cpus = raw.logical_cpus;
    out.numa_nodes = raw.numa_nodes;
    out.l1d_bytes = raw.l1d_bytes;
    out.l2_bytes = raw.l2_bytes;
    out.l3_bytes = raw.l3_bytes;
    out.simd_flags = raw.simd_flags;
    return out;
#else
    HardwareTopology out{};
    bool saw_sysfs = false;
    std::vector<int> cpus;
    if (std::FILE* online = std::fopen("/sys/devices/system/cpu/online", "r")) {
        char buf[256] = {};
        if (std::fgets(buf, sizeof(buf), online) != nullptr) {
            saw_sysfs = true;
            const std::string text(buf);
            std::size_t i = 0;
            while (i < text.size()) {
                if (!std::isdigit(static_cast<unsigned char>(text[i]))) {
                    ++i;
                    continue;
                }
                int first = 0;
                while (i < text.size() &&
                       std::isdigit(static_cast<unsigned char>(text[i]))) {
                    first = first * 10 + (text[i] - '0');
                    ++i;
                }
                if (i < text.size() && text[i] == '-') {
                    ++i;
                    int last = 0;
                    while (i < text.size() &&
                           std::isdigit(static_cast<unsigned char>(text[i]))) {
                        last = last * 10 + (text[i] - '0');
                        ++i;
                    }
                    for (int cpu = first; cpu <= last; ++cpu)
                        cpus.push_back(cpu);
                } else {
                    cpus.push_back(first);
                }
            }
        }
        std::fclose(online);
    }
    if (cpus.empty()) {
        const unsigned hc = std::thread::hardware_concurrency();
        out.logical_cpus = hc == 0 ? 1u : static_cast<std::uint32_t>(hc);
        out.physical_cores = out.logical_cpus;
        out.numa_nodes = 1u;
    } else {
        out.logical_cpus = static_cast<std::uint32_t>(cpus.size());
        std::vector<std::pair<int, int>> cores;
        for (int cpu: cpus) {
            const std::string root = "/sys/devices/system/cpu/cpu" +
                                     std::to_string(cpu) + "/topology/";
            auto read_int = [](const std::string& path) -> int {
                std::FILE* file = std::fopen(path.c_str(), "r");
                if (file == nullptr) return -1;
                int value = -1;
                if (std::fscanf(file, "%d", &value) != 1) value = -1;
                std::fclose(file);
                return value;
            };
            const int package = read_int(root + "physical_package_id");
            const int core = read_int(root + "core_id");
            if (package >= 0 && core >= 0) {
                cores.emplace_back(package, core);
            }
        }
        std::sort(cores.begin(), cores.end());
        cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
        out.physical_cores = cores.empty()
                                 ? out.logical_cpus
                                 : static_cast<std::uint32_t>(cores.size());
        std::uint32_t nodes = 0;
        if (std::FILE* dirlist =
                std::fopen("/sys/devices/system/node/online", "r")) {
            char buf[256] = {};
            if (std::fgets(buf, sizeof(buf), dirlist) != nullptr) {
                int lo = 0;
                int hi = 0;
                if (std::sscanf(buf, "%d-%d", &lo, &hi) == 2 && hi >= lo) {
                    nodes = static_cast<std::uint32_t>(hi - lo + 1);
                } else if (std::sscanf(buf, "%d", &lo) == 1) {
                    nodes = 1;
                }
            }
            std::fclose(dirlist);
        }
        out.numa_nodes = nodes == 0 ? 1u : nodes;
    }
    auto cache_bytes = [](int level, const char* type) -> std::uint64_t {
        for (int index = 0; index < 8; ++index) {
            const std::string root =
                "/sys/devices/system/cpu/cpu0/cache/index" +
                std::to_string(index) + "/";
            std::FILE* level_file = std::fopen((root + "level").c_str(), "r");
            if (level_file == nullptr) continue;
            int got_level = -1;
            const int level_ok = std::fscanf(level_file, "%d", &got_level);
            std::fclose(level_file);
            if (level_ok != 1 || got_level != level) continue;
            std::FILE* type_file = std::fopen((root + "type").c_str(), "r");
            if (type_file == nullptr) continue;
            char kind[32] = {};
            const int type_ok = std::fscanf(type_file, "%31s", kind);
            std::fclose(type_file);
            if (type_ok != 1 || std::strcmp(kind, type) != 0) continue;
            std::FILE* size_file = std::fopen((root + "size").c_str(), "r");
            if (size_file == nullptr) continue;
            double value = 0.0;
            char unit[8] = {};
            const int size_ok = std::fscanf(size_file, "%lf%7s", &value, unit);
            std::fclose(size_file);
            if (size_ok < 1 || !(value > 0.0)) continue;
            double scale = 1.0;
            if (unit[0] == 'K' || unit[0] == 'k') scale = 1024.0;
            if (unit[0] == 'M' || unit[0] == 'm') scale = 1024.0 * 1024.0;
            return static_cast<std::uint64_t>(value * scale);
        }
        return 0;
    };
    out.l1d_bytes = cache_bytes(1, "Data");
    out.l2_bytes = cache_bytes(2, "Unified");
    if (out.l2_bytes == 0) out.l2_bytes = cache_bytes(2, "Data");
    out.l3_bytes = cache_bytes(3, "Unified");
    if (out.l3_bytes == 0) out.l3_bytes = cache_bytes(3, "Data");
    if (saw_sysfs || out.l1d_bytes != 0 || out.l2_bytes != 0) out.source = 1;
#if defined(__GNUC__) && !defined(__APPLE__) && \
    (defined(__x86_64__) || defined(__i386__))
    if (__builtin_cpu_supports("avx512f")) out.simd_flags |= 1u << 0;
    if (__builtin_cpu_supports("avx512vnni")) out.simd_flags |= 1u << 1;
    if (__builtin_cpu_supports("avx2")) out.simd_flags |= 1u << 2;
    if (__builtin_cpu_supports("fma")) out.simd_flags |= 1u << 3;
#elif defined(__aarch64__)
    out.simd_flags |= 1u << 4;
#endif
    return out;
#endif
}

/// @brief Restore the cold-start dispatcher prior (Bayesian LCB, beta 0.25).
inline void dispatcherReset() noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath_dispatcher_reset();
#endif
    auto& state = detail::dispatchShadow();
    state.policy.store(static_cast<std::int32_t>(DispatchPolicy::BayesianLcb),
                       std::memory_order_relaxed);
    state.beta.store(0.25, std::memory_order_relaxed);
}

/// @brief Set the exact-GEMM policy. Bayesian LCB requires finite `beta >= 0`.
[[nodiscard]] inline bool dispatcherSetPolicy(DispatchPolicy policy,
                                              double beta = 0.25) noexcept
{
    const auto code = static_cast<std::int32_t>(policy);
    if (policy == DispatchPolicy::BayesianLcb) {
        if (!std::isfinite(beta) || beta < 0.0) return false;
    } else if (policy != DispatchPolicy::Analytical &&
               policy != DispatchPolicy::Thompson) {
        return false;
    }
#ifdef GPR_HAS_RGSAFEMATH
    if (rgsafemath_dispatcher_set_policy(code, beta) != RGSAFEMATH_OK) {
        return false;
    }
#endif
    auto& state = detail::dispatchShadow();
    state.policy.store(code, std::memory_order_relaxed);
    if (policy == DispatchPolicy::BayesianLcb) {
        state.beta.store(beta, std::memory_order_relaxed);
    }
    return true;
}

/// @brief Return the active shadow dispatch policy.
[[nodiscard]] inline DispatchPolicy dispatcherPolicy() noexcept
{
    return static_cast<DispatchPolicy>(
        detail::dispatchShadow().policy.load(std::memory_order_relaxed));
}

/// @brief Return the active Bayesian LCB exploration parameter beta.
[[nodiscard]] inline double dispatcherBeta() noexcept
{
    return detail::dispatchShadow().beta.load(std::memory_order_relaxed);
}

/// @brief Move-only ordered binary64 reduction (RGO1 wire format).
///
/// The library path owns an `rgsafemath_ordered_t`. The fallback keeps the
/// same dyadic tree, so a length-2 node matches IEEE `a+b` / `a*b` / `a-b`
/// and fragments merge independently of insertion order.
class OrderedReduction {
public:
    OrderedReduction(const OrderedReduction&) = delete;
    OrderedReduction& operator=(const OrderedReduction&) = delete;

    OrderedReduction(OrderedReduction&& other) noexcept
    {
        moveFrom(other);
    }

    OrderedReduction& operator=(OrderedReduction&& other) noexcept
    {
        if (this != &other) {
            release();
            moveFrom(other);
        }
        return *this;
    }

    ~OrderedReduction()
    {
        release();
    }

    [[nodiscard]] static std::optional<OrderedReduction> create(
        std::uint64_t stream, std::uint64_t length, OrderedOp op)
    {
#ifdef GPR_HAS_RGSAFEMATH
        rgsafemath_ordered_t* handle = rgsafemath_ordered_new(
            stream, length, static_cast<std::uint8_t>(op));
        if (handle == nullptr) return std::nullopt;
        OrderedReduction out;
        out.handle_ = handle;
        return out;
#else
        if (length == 0 && op == OrderedOp::Difference) return std::nullopt;
        if (static_cast<std::uint8_t>(op) > 2) return std::nullopt;
        OrderedReduction out;
        out.stream_ = stream;
        out.length_ = length;
        out.op_ = op;
        out.alive_ = true;
        return out;
#endif
    }

    [[nodiscard]] std::int32_t push(std::uint64_t index, double value)
    {
        return pushBits(index, detail::bitsOf(value));
    }

    [[nodiscard]] std::int32_t pushBits(std::uint64_t index, std::uint64_t bits)
    {
#ifdef GPR_HAS_RGSAFEMATH
        if (handle_ == nullptr) return kOrderedInvalid;
        return rgsafemath_ordered_push_bits(handle_, index, bits);
#else
        if (!alive_) return kOrderedInvalid;
        if (index >= length_) return kOrderedOutOfRange;
        if (overlaps(index, index + 1)) return kOrderedOverlap;
        insertBlock(index, Block{0, detail::canonicalBits(bits)});
        ++filled_;
        return kStatusOk;
#endif
    }

    [[nodiscard]] std::int32_t pushSpan(std::uint64_t start, const double* data,
                                        std::size_t n)
    {
#ifdef GPR_HAS_RGSAFEMATH
        if (handle_ == nullptr) return kOrderedInvalid;
        if (n == 0) return kStatusOk;
        if (data == nullptr) return kOrderedInvalid;
        std::vector<std::uint64_t> raw(n);
        for (std::size_t i = 0; i < n; ++i)
            raw[i] = detail::bitsOf(data[i]);
        return rgsafemath_ordered_push_span_bits(handle_, start, raw.data(), n);
#else
        if (!alive_) return kOrderedInvalid;
        if (n == 0) return kStatusOk;
        if (data == nullptr) return kOrderedInvalid;
        if (n > length_ || start > length_ - n) return kOrderedOutOfRange;
        if (overlaps(start, start + n)) return kOrderedOverlap;
        std::vector<std::uint64_t> raw(n);
        for (std::size_t i = 0; i < n; ++i)
            raw[i] = detail::bitsOf(data[i]);
        std::uint64_t pos = start;
        std::size_t off = 0;
        const std::uint64_t end = start + static_cast<std::uint64_t>(n);
        while (pos != end) {
            const std::uint64_t remain = end - pos;
            const int lg = 63 - __builtin_clzll(remain);
            const int tz = pos == 0 ? 64 : __builtin_ctzll(pos);
            const int level = std::min(lg, tz);
            const std::size_t size = std::size_t{1}
                                     << static_cast<unsigned>(level);
            const std::uint64_t reduced =
                detail::evaluateBlock(op_, raw.data(), off, size);
            insertBlock(pos, Block{static_cast<std::uint8_t>(level), reduced});
            off += size;
            pos += static_cast<std::uint64_t>(size);
        }
        filled_ += static_cast<std::uint64_t>(n);
        return kStatusOk;
#endif
    }

    /// @brief Merge `other` into `*this`. On error `*this` is unchanged.
    [[nodiscard]] std::int32_t merge(const OrderedReduction& other)
    {
#ifdef GPR_HAS_RGSAFEMATH
        if (handle_ == nullptr || other.handle_ == nullptr) {
            return kOrderedInvalid;
        }
        return rgsafemath_ordered_merge(handle_, other.handle_);
#else
        if (!alive_ || !other.alive_) return kOrderedInvalid;
        if (stream_ != other.stream_ || length_ != other.length_ ||
            op_ != other.op_) {
            return kOrderedIncompatible;
        }
        for (const auto& entry: other.blocks_) {
            const std::uint64_t len = 1ull << entry.second.level;
            if (overlaps(entry.first, entry.first + len))
                return kOrderedOverlap;
        }
        for (const auto& entry: other.blocks_) {
            insertBlock(entry.first, entry.second);
        }
        filled_ += other.filled_;
        return kStatusOk;
#endif
    }

    [[nodiscard]] std::optional<double> finish() const
    {
#ifdef GPR_HAS_RGSAFEMATH
        if (handle_ == nullptr) return std::nullopt;
        std::uint64_t bits = 0;
        if (rgsafemath_ordered_finish_bits(handle_, &bits) != 0) {
            return std::nullopt;
        }
        return detail::doubleFromBits(bits);
#else
        if (!alive_ || filled_ != length_) return std::nullopt;
        if (blocks_.empty()) {
            return op_ == OrderedOp::Product ? 1.0 : 0.0;
        }
        auto it = blocks_.end();
        --it;
        std::uint64_t acc = it->second.bits;
        while (it != blocks_.begin()) {
            --it;
            acc = detail::combineBits(op_, it->second.bits, acc);
        }
        return detail::doubleFromBits(acc);
#endif
    }

    [[nodiscard]] std::size_t blockCount() const
    {
#ifdef GPR_HAS_RGSAFEMATH
        return 0;
#else
        return blocks_.size();
#endif
    }

    [[nodiscard]] std::optional<std::vector<std::uint8_t>> toWire() const
    {
#ifdef GPR_HAS_RGSAFEMATH
        if (handle_ == nullptr) return std::nullopt;
        const std::size_t bytes = rgsafemath_ordered_wire_size(handle_);
        std::vector<std::uint8_t> out(bytes);
        if (rgsafemath_ordered_write_wire(handle_, out.data(), bytes) != 0) {
            return std::nullopt;
        }
        return out;
#else
        if (!alive_) return std::nullopt;
        constexpr std::size_t kHeader = 32;
        constexpr std::size_t kRecord = 24;
        if (blocks_.size() >
            (static_cast<std::size_t>(-1) - kHeader) / kRecord) {
            return std::nullopt;
        }
        std::vector<std::uint8_t> out(kHeader + blocks_.size() * kRecord, 0);
        out[0] = 'R';
        out[1] = 'G';
        out[2] = 'O';
        out[3] = '1';
        out[4] = static_cast<std::uint8_t>(op_);
        detail::putLe64(out.data() + 8, stream_);
        detail::putLe64(out.data() + 16, length_);
        detail::putLe64(out.data() + 24,
                        static_cast<std::uint64_t>(blocks_.size()));
        std::size_t at = kHeader;
        for (const auto& entry: blocks_) {
            detail::putLe64(out.data() + at, entry.first);
            out[at + 8] = entry.second.level;
            detail::putLe64(out.data() + at + 16, entry.second.bits);
            at += kRecord;
        }
        return out;
#endif
    }

    [[nodiscard]] static std::optional<OrderedReduction> fromWire(
        const std::uint8_t* data, std::size_t n)
    {
#ifdef GPR_HAS_RGSAFEMATH
        if (data == nullptr && n != 0) return std::nullopt;
        rgsafemath_ordered_t* handle = rgsafemath_ordered_from_wire(data, n);
        if (handle == nullptr) return std::nullopt;
        OrderedReduction out;
        out.handle_ = handle;
        return out;
#else
        constexpr std::size_t kHeader = 32;
        constexpr std::size_t kRecord = 24;
        if (data == nullptr || n < kHeader) return std::nullopt;
        if (data[0] != 'R' || data[1] != 'G' || data[2] != 'O' ||
            data[3] != '1') {
            return std::nullopt;
        }
        if (data[5] != 0 || data[6] != 0 || data[7] != 0) return std::nullopt;
        if (data[4] > 2) return std::nullopt;
        const auto op = static_cast<OrderedOp>(data[4]);
        const std::uint64_t stream = detail::getLe64(data + 8);
        const std::uint64_t length = detail::getLe64(data + 16);
        auto state = create(stream, length, op);
        if (!state.has_value()) return std::nullopt;
        const std::uint64_t count = detail::getLe64(data + 24);
        if (count > (n - kHeader) / kRecord) return std::nullopt;
        if (kHeader + static_cast<std::size_t>(count) * kRecord != n) {
            return std::nullopt;
        }
        std::uint64_t prev_end = 0;
        for (std::uint64_t rec = 0; rec < count; ++rec) {
            const std::uint8_t* record =
                data + kHeader + static_cast<std::size_t>(rec) * kRecord;
            for (int pad = 9; pad < 16; ++pad) {
                if (record[pad] != 0) return std::nullopt;
            }
            const std::uint64_t start = detail::getLe64(record);
            const std::uint8_t level = record[8];
            const std::uint64_t bits = detail::getLe64(record + 16);
            if (level >= 64 || bits != detail::canonicalBits(bits)) {
                return std::nullopt;
            }
            const std::uint64_t len = 1ull << level;
            if (start > std::numeric_limits<std::uint64_t>::max() - len) {
                return std::nullopt;
            }
            const std::uint64_t end = start + len;
            if ((start & (len - 1)) != 0 || start < prev_end || end > length) {
                return std::nullopt;
            }
            state->insertBlock(start, Block{level, bits});
            state->filled_ += len;
            prev_end = end;
        }
        if (state->blocks_.size() != static_cast<std::size_t>(count)) {
            return std::nullopt;
        }
        return state;
#endif
    }

private:
    struct Block {
        std::uint8_t level = 0;
        std::uint64_t bits = 0;
    };

    OrderedReduction() = default;

    void release() noexcept
    {
#ifdef GPR_HAS_RGSAFEMATH
        if (handle_ != nullptr) {
            rgsafemath_ordered_free(handle_);
            handle_ = nullptr;
        }
#else
        blocks_.clear();
        alive_ = false;
        filled_ = 0;
#endif
    }

    void moveFrom(OrderedReduction& other) noexcept
    {
#ifdef GPR_HAS_RGSAFEMATH
        handle_ = other.handle_;
        other.handle_ = nullptr;
#else
        stream_ = other.stream_;
        length_ = other.length_;
        op_ = other.op_;
        filled_ = other.filled_;
        blocks_ = std::move(other.blocks_);
        alive_ = other.alive_;
        other.alive_ = false;
        other.filled_ = 0;
#endif
    }

#ifndef GPR_HAS_RGSAFEMATH
    [[nodiscard]] bool overlaps(std::uint64_t start, std::uint64_t end) const
    {
        auto upper = blocks_.upper_bound(start);
        if (upper != blocks_.begin()) {
            auto prev = std::prev(upper);
            const std::uint64_t len = 1ull << prev->second.level;
            if (prev->first + len > start) return true;
        }
        auto lower = blocks_.lower_bound(start);
        return lower != blocks_.end() && lower->first < end;
    }

    void insertBlock(std::uint64_t start, Block block)
    {
        while (block.level < 63) {
            const std::uint64_t len = 1ull << block.level;
            const std::uint64_t sibling = start ^ len;
            auto it = blocks_.find(sibling);
            if (it == blocks_.end() || it->second.level != block.level) break;
            const Block other = it->second;
            blocks_.erase(it);
            block.bits = start < sibling
                             ? detail::combineBits(op_, block.bits, other.bits)
                             : detail::combineBits(op_, other.bits, block.bits);
            block.level = static_cast<std::uint8_t>(block.level + 1);
            start = std::min(start, sibling);
        }
        blocks_[start] = block;
    }
#endif

#ifdef GPR_HAS_RGSAFEMATH
    rgsafemath_ordered_t* handle_ = nullptr;
#else
    std::uint64_t stream_ = 0;
    std::uint64_t length_ = 0;
    OrderedOp op_ = OrderedOp::Sum;
    std::uint64_t filled_ = 0;
    std::map<std::uint64_t, Block> blocks_;
    bool alive_ = false;
#endif
};

namespace detail {

[[nodiscard]] inline std::vector<double> rowMajor(const Eigen::MatrixXd& a)
{
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        copy = a;
    return {copy.data(), copy.data() + copy.size()};
}

[[nodiscard]] inline GoalCertPosterior packPosterior(const RawPosterior& raw,
                                                     double tau_mu,
                                                     double tau_var)
{
    const Eigen::Index q = static_cast<Eigen::Index>(raw.mean_center.size());
    GoalCertPosterior out;
    out.mean_center =
        Eigen::Map<const Eigen::VectorXd>(raw.mean_center.data(), q);
    out.mean_half_width =
        Eigen::Map<const Eigen::VectorXd>(raw.mean_half_width.data(), q);
    out.var_lo = Eigen::Map<const Eigen::VectorXd>(raw.var_lo.data(), q);
    out.var_hi = Eigen::Map<const Eigen::VectorXd>(raw.var_hi.data(), q);
    out.var_width = Eigen::Map<const Eigen::VectorXd>(raw.var_width.data(), q);
    out.unfinished.assign(static_cast<std::size_t>(q), 0);
    for (Eigen::Index j = 0; j < q; ++j) {
        const bool open =
            out.mean_half_width(j) > tau_mu || out.var_width(j) > tau_var;
        out.unfinished[static_cast<std::size_t>(j)] = open ? 1 : 0;
    }
    return out;
}

[[nodiscard]] inline RawPosterior posteriorRaw(
    const std::vector<double>& k_mat, const std::vector<double>& b_mat,
    const std::vector<double>& x_mat, const std::vector<double>& noise,
    const std::vector<double>& k_star, std::size_t n, std::size_t m_rhs)
{
    RawPosterior out;
    const std::size_t q = m_rhs - 1;
    out.residual.assign(n * m_rhs, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t col = 0; col < m_rhs; ++col) {
            const double prod = dot2Strided(k_mat.data() + i * n, 1,
                                            x_mat.data() + col, m_rhs, n);
            out.residual[i * m_rhs + col] =
                plusZero(b_mat[i * m_rhs + col] - prod);
        }
    }
    std::vector<double> b_col(n);
    std::vector<double> x_col(n);
    std::vector<double> r_col(n);
    std::vector<double> rs_col(n);
    auto load = [&](std::size_t col) {
        for (std::size_t i = 0; i < n; ++i) {
            b_col[i] = b_mat[i * m_rhs + col];
            x_col[i] = x_mat[i * m_rhs + col];
            r_col[i] = out.residual[i * m_rhs + col];
            rs_col[i] = r_col[i] / noise[i];
        }
    };
    out.u_diag.assign(m_rhs, 0.0);
    for (std::size_t col = 0; col < m_rhs; ++col) {
        load(col);
        out.u_diag[col] = std::max(0.0, dot2(r_col.data(), rs_col.data(), n));
    }
    const double u00 = out.u_diag[0];
    out.mean_center.resize(q);
    out.mean_half_width.resize(q);
    out.var_lo.resize(q);
    out.var_hi.resize(q);
    out.var_width.resize(q);
    std::vector<double> b0(n);
    std::vector<double> x0(n);
    std::vector<double> r0(n);
    std::vector<double> rs0(n);
    load(0);
    b0 = b_col;
    x0 = x_col;
    r0 = r_col;
    rs0 = rs_col;
    for (std::size_t j = 0; j < q; ++j) {
        const std::size_t col = j + 1;
        load(col);
        const double t_0j_a =
            dot2(b0.data(), x_col.data(), n) + dot2(x0.data(), r_col.data(), n);
        const double t_0j_b =
            dot2(b_col.data(), x0.data(), n) + dot2(x_col.data(), r0.data(), n);
        const double t_0j = 0.5 * (t_0j_a + t_0j_b);
        const double u_0j = dot2(r0.data(), rs_col.data(), n);
        const double u_jj = out.u_diag[col];
        const double t_jj = dot2(b_col.data(), x_col.data(), n) +
                            dot2(x_col.data(), r_col.data(), n);
        out.mean_center[j] = t_0j + 0.5 * u_0j;
        const double rad = u00 * u_jj;
        out.mean_half_width[j] = 0.5 * std::sqrt(std::max(0.0, rad));
        out.var_lo[j] = k_star[j] - t_jj - u_jj;
        out.var_hi[j] = k_star[j] - t_jj;
        out.var_width[j] = u_jj;
    }
    return out;
}

[[nodiscard]] inline std::vector<bool> selectiveActive(const RawPosterior& raw,
                                                       double tau_mu,
                                                       double tau_var)
{
    std::vector<bool> active(raw.u_diag.size(), false);
    bool any_mean = false;
    for (std::size_t j = 0; j < raw.mean_center.size(); ++j) {
        const bool mean_open = raw.mean_half_width[j] > tau_mu;
        const bool var_open = raw.var_width[j] > tau_var;
        if (mean_open) any_mean = true;
        active[j + 1] = mean_open || var_open;
    }
    if (!active.empty()) active[0] = any_mean;
    return active;
}

}  // namespace detail

/// @brief Single nearest-even residual `C - A*B` for finite matrices.
/// Exact zeros are `+0`.
[[nodiscard]] inline Eigen::MatrixXd gemmExactResidual(const Eigen::MatrixXd& a,
                                                       const Eigen::MatrixXd& b,
                                                       const Eigen::MatrixXd& c)
{
    if (a.cols() != b.rows() || a.rows() != c.rows() || b.cols() != c.cols()) {
        throw std::invalid_argument(
            "safemath::gemmExactResidual shape mismatch");
    }
    const Eigen::Index m = a.rows();
    const Eigen::Index k = a.cols();
    const Eigen::Index n = b.cols();
#ifdef GPR_HAS_RGSAFEMATH
    Eigen::MatrixXd out(m, n);
    const std::int32_t rc = rgsafemath_gemm_exact_residual_cm(
        m == 0 || k == 0 ? nullptr : a.data(),
        k == 0 || n == 0 ? nullptr : b.data(),
        m == 0 || n == 0 ? nullptr : c.data(), static_cast<std::size_t>(m),
        static_cast<std::size_t>(k), static_cast<std::size_t>(n),
        m == 0 || n == 0 ? nullptr : out.data());
    if (rc == RGSAFEMATH_ERR_INVALID_ARG) {
        throw std::invalid_argument(
            "safemath::gemmExactResidual non-finite input");
    }
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::gemmExactResidual failed");
    }
    return out;
#else
    if (!detail::allFinite(a.data(), static_cast<std::size_t>(a.size())) ||
        !detail::allFinite(b.data(), static_cast<std::size_t>(b.size())) ||
        !detail::allFinite(c.data(), static_cast<std::size_t>(c.size()))) {
        throw std::invalid_argument(
            "safemath::gemmExactResidual non-finite input");
    }
    if (m == 0 || n == 0) return Eigen::MatrixXd(m, n);
    if (k == 0) {
        Eigen::MatrixXd out = c;
        for (Eigen::Index i = 0; i < m; ++i) {
            for (Eigen::Index j = 0; j < n; ++j)
                out(i, j) = detail::plusZero(out(i, j));
        }
        return out;
    }
    Eigen::MatrixXd out(m, n);
    for (Eigen::Index i = 0; i < m; ++i) {
        const Eigen::VectorXd row = a.row(i).transpose();
        for (Eigen::Index j = 0; j < n; ++j) {
            const double prod =
                dot2(row.data(), b.col(j).data(), static_cast<std::size_t>(k));
            out(i, j) = detail::plusZero(c(i, j) - prod);
        }
    }
    return out;
#endif
}

/// @brief `A*B` rounded once per dot product. Finite inputs only.
[[nodiscard]] inline Eigen::MatrixXd exactGemm(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& b,
    ExactGemmBackend backend = ExactGemmBackend::Auto)
{
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("safemath::exactGemm shape mismatch");
    }
    const auto which = static_cast<std::uint32_t>(backend);
    if (which > static_cast<std::uint32_t>(ExactGemmBackend::SparsePanel)) {
        throw std::invalid_argument("safemath::exactGemm unknown backend");
    }
    const Eigen::Index m = a.rows();
    const Eigen::Index k = a.cols();
    const Eigen::Index n = b.cols();
#ifdef GPR_HAS_RGSAFEMATH
    Eigen::MatrixXd out(m, n);
    const std::int32_t rc = rgsafemath_exact_gemm_cm(
        m == 0 || k == 0 ? nullptr : a.data(),
        k == 0 || n == 0 ? nullptr : b.data(), static_cast<std::size_t>(m),
        static_cast<std::size_t>(k), static_cast<std::size_t>(n), which,
        m == 0 || n == 0 ? nullptr : out.data());
    if (rc == RGSAFEMATH_ERR_INVALID_ARG) {
        throw std::invalid_argument("safemath::exactGemm rejected input");
    }
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::exactGemm failed");
    }
    return out;
#else
    (void)which;
    if (!detail::allFinite(a.data(), static_cast<std::size_t>(a.size())) ||
        !detail::allFinite(b.data(), static_cast<std::size_t>(b.size()))) {
        throw std::invalid_argument("safemath::exactGemm non-finite input");
    }
    if (m == 0 || n == 0) return Eigen::MatrixXd(m, n);
    if (k == 0) return Eigen::MatrixXd::Zero(m, n);
    Eigen::MatrixXd out(m, n);
    for (Eigen::Index i = 0; i < m; ++i) {
        const Eigen::VectorXd row = a.row(i).transpose();
        for (Eigen::Index j = 0; j < n; ++j) {
            out(i, j) = detail::plusZero(
                dot2(row.data(), b.col(j).data(), static_cast<std::size_t>(k)));
        }
    }
    return out;
#endif
}

/// @brief Loewner posterior bounds for `X ~= K^{-1} B` with `K >= diag(noise)`.
[[nodiscard]] inline GoalCertPosterior goalCertGpPosterior(
    const Eigen::MatrixXd& k_mat, const Eigen::MatrixXd& b_mat,
    const Eigen::MatrixXd& x_mat, const Eigen::VectorXd& noise_floor,
    const Eigen::VectorXd& k_star_diag, double tau_mu = 0.0,
    double tau_var = 0.0)
{
    const Eigen::Index n = k_mat.rows();
    const Eigen::Index m_rhs = b_mat.cols();
    if (n <= 0 || m_rhs < 2 || k_mat.cols() != n || b_mat.rows() != n ||
        x_mat.rows() != n || x_mat.cols() != m_rhs || noise_floor.size() != n ||
        k_star_diag.size() != m_rhs - 1) {
        throw std::invalid_argument(
            "safemath::goalCertGpPosterior shape mismatch");
    }
    if (!std::isfinite(tau_mu) || !std::isfinite(tau_var) || tau_mu < 0.0 ||
        tau_var < 0.0) {
        throw std::invalid_argument(
            "safemath::goalCertGpPosterior invalid tolerance");
    }
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!std::isfinite(noise_floor(i)) || !(noise_floor(i) > 0.0)) {
            throw std::invalid_argument(
                "safemath::goalCertGpPosterior invalid noise");
        }
    }
    for (Eigen::Index j = 0; j < k_star_diag.size(); ++j) {
        if (!std::isfinite(k_star_diag(j))) {
            throw std::invalid_argument(
                "safemath::goalCertGpPosterior non-finite k**");
        }
    }
#ifdef GPR_HAS_RGSAFEMATH
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t mm = static_cast<std::size_t>(m_rhs);
    const std::size_t q = mm - 1;
    detail::RawPosterior raw;
    raw.mean_center.assign(q, 0.0);
    raw.mean_half_width.assign(q, 0.0);
    raw.var_lo.assign(q, 0.0);
    raw.var_hi.assign(q, 0.0);
    raw.var_width.assign(q, 0.0);
    std::vector<std::uint8_t> mask(q, 0);
    const std::int32_t rc = rgsafemath_goal_cert_gp_posterior_cm(
        k_mat.data(), b_mat.data(), x_mat.data(), noise_floor.data(),
        k_star_diag.data(), nn, mm, tau_mu, tau_var, raw.mean_center.data(),
        raw.mean_half_width.data(), raw.var_lo.data(), raw.var_hi.data(),
        raw.var_width.data(), mask.data());
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::goalCertGpPosterior failed");
    }
    auto out = detail::packPosterior(raw, tau_mu, tau_var);
    out.unfinished = mask;
    return out;
#else
    if (!detail::allFinite(k_mat.data(),
                           static_cast<std::size_t>(k_mat.size())) ||
        !detail::allFinite(b_mat.data(),
                           static_cast<std::size_t>(b_mat.size())) ||
        !detail::allFinite(x_mat.data(),
                           static_cast<std::size_t>(x_mat.size()))) {
        throw std::invalid_argument(
            "safemath::goalCertGpPosterior non-finite input");
    }
    const auto raw = detail::posteriorRaw(
        detail::rowMajor(k_mat), detail::rowMajor(b_mat),
        detail::rowMajor(x_mat), {noise_floor.data(), noise_floor.data() + n},
        {k_star_diag.data(), k_star_diag.data() + k_star_diag.size()},
        static_cast<std::size_t>(n), static_cast<std::size_t>(m_rhs));
    return detail::packPosterior(raw, tau_mu, tau_var);
#endif
}

/// @brief Selective PCG. A non-positive diagonal of `l_mat` throws
/// `PivotBreakdown` and does not iterate.
[[nodiscard]] inline GoalCertRefine goalCertPcgRefine(
    const Eigen::MatrixXd& k_mat, const Eigen::VectorXd& sigma2,
    const Eigen::MatrixXd& l_mat, const Eigen::MatrixXd& b_mat,
    const Eigen::VectorXd& k_star_star, double tau_mu, double tau_var,
    std::size_t max_rounds)
{
    const Eigen::Index n = k_mat.rows();
    const Eigen::Index m_rhs = b_mat.cols();
    if (n <= 0 || m_rhs < 2 || k_mat.cols() != n || l_mat.rows() != n ||
        l_mat.cols() != n || b_mat.rows() != n || sigma2.size() != n ||
        k_star_star.size() != m_rhs - 1) {
        throw std::invalid_argument(
            "safemath::goalCertPcgRefine shape mismatch");
    }
    if (!std::isfinite(tau_mu) || !std::isfinite(tau_var) || tau_mu < 0.0 ||
        tau_var < 0.0) {
        throw std::invalid_argument(
            "safemath::goalCertPcgRefine invalid tolerance");
    }
#ifdef GPR_HAS_RGSAFEMATH
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t mm = static_cast<std::size_t>(m_rhs);
    const std::size_t q = mm - 1;
    detail::RawPosterior raw;
    raw.mean_center.assign(q, 0.0);
    raw.mean_half_width.assign(q, 0.0);
    raw.var_lo.assign(q, 0.0);
    raw.var_hi.assign(q, 0.0);
    raw.var_width.assign(q, 0.0);
    std::size_t rounds = 0;
    std::size_t updates = 0;
    std::int32_t converged = 0;
    const std::int32_t rc = rgsafemath_goal_cert_pcg_refine_cm(
        k_mat.data(), sigma2.data(), l_mat.data(), b_mat.data(),
        k_star_star.data(), tau_mu, tau_var, max_rounds, nn, mm,
        raw.mean_center.data(), raw.mean_half_width.data(), raw.var_lo.data(),
        raw.var_hi.data(), raw.var_width.data(), &rounds, &updates, &converged);
    if (rc == RGSAFEMATH_ERR_PIVOT) {
        throw PivotBreakdown(std::numeric_limits<std::size_t>::max());
    }
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::goalCertPcgRefine failed");
    }
    GoalCertRefine out;
    out.bounds = detail::packPosterior(raw, tau_mu, tau_var);
    out.rounds_used = rounds;
    out.column_updates = updates;
    out.converged = converged != 0;
    return out;
#else
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!std::isfinite(sigma2(i)) || !(sigma2(i) > 0.0)) {
            throw std::invalid_argument(
                "safemath::goalCertPcgRefine invalid noise");
        }
    }
    const std::size_t nn = static_cast<std::size_t>(n);
    const std::size_t mm = static_cast<std::size_t>(m_rhs);
    const auto k_rm = detail::rowMajor(k_mat);
    const auto l_rm = detail::rowMajor(l_mat);
    const auto b_rm = detail::rowMajor(b_mat);
    const std::vector<double> noise(sigma2.data(), sigma2.data() + n);
    const std::vector<double> k_star(k_star_star.data(),
                                     k_star_star.data() + k_star_star.size());
    if (!detail::allFinite(k_rm.data(), k_rm.size()) ||
        !detail::allFinite(b_rm.data(), b_rm.size())) {
        throw std::invalid_argument(
            "safemath::goalCertPcgRefine non-finite input");
    }
    for (std::size_t i = 0; i < nn; ++i) {
        const double piv = l_rm[i * nn + i];
        if (!std::isfinite(piv) || !(piv > 0.0)) throw PivotBreakdown(i);
    }
    if (!detail::allFinite(l_rm.data(), l_rm.size())) {
        throw std::invalid_argument(
            "safemath::goalCertPcgRefine non-finite factor");
    }
    std::vector<double> x(nn * mm, 0.0);
    std::vector<bool> all_on(mm, true);
    std::size_t pivot = 0;
    if (!detail::lltApply(l_rm, b_rm, nn, mm, all_on, x, &pivot)) {
        if (pivot < nn) throw PivotBreakdown(pivot);
        throw std::invalid_argument(
            "safemath::goalCertPcgRefine non-finite solve");
    }
    std::vector<double> p(nn * mm, 0.0);
    std::vector<double> z(nn * mm, 0.0);
    std::vector<double> q_mat(nn * mm, 0.0);
    std::vector<double> working_r(nn * mm, 0.0);
    std::vector<double> rz(mm, 0.0);
    std::vector<bool> have_dir(mm, false);
    std::size_t rounds_used = 0;
    std::size_t column_updates = 0;
    for (;;) {
        const auto cert =
            detail::posteriorRaw(k_rm, b_rm, x, noise, k_star, nn, mm);
        const auto active = detail::selectiveActive(cert, tau_mu, tau_var);
        std::size_t n_active = 0;
        for (bool flag: active) {
            if (flag) ++n_active;
        }
        if (n_active == 0) {
            GoalCertRefine done;
            done.bounds = detail::packPosterior(cert, tau_mu, tau_var);
            done.rounds_used = rounds_used;
            done.column_updates = column_updates;
            done.converged = true;
            return done;
        }
        if (rounds_used >= max_rounds) {
            GoalCertRefine stalled;
            stalled.bounds = detail::packPosterior(cert, tau_mu, tau_var);
            stalled.rounds_used = rounds_used;
            stalled.column_updates = column_updates;
            stalled.converged = false;
            return stalled;
        }
        std::vector<bool> need_init(mm, false);
        bool any_init = false;
        for (std::size_t col = 0; col < mm; ++col) {
            if (active[col] && !have_dir[col]) {
                need_init[col] = true;
                any_init = true;
                for (std::size_t i = 0; i < nn; ++i) {
                    working_r[i * mm + col] = cert.residual[i * mm + col];
                }
            }
        }
        if (any_init) {
            if (!detail::lltApply(l_rm, working_r, nn, mm, need_init, z,
                                  &pivot)) {
                if (pivot < nn) throw PivotBreakdown(pivot);
                throw std::invalid_argument(
                    "safemath::goalCertPcgRefine non-finite solve");
            }
            for (std::size_t col = 0; col < mm; ++col) {
                if (!need_init[col]) continue;
                for (std::size_t i = 0; i < nn; ++i) {
                    p[i * mm + col] = z[i * mm + col];
                }
                rz[col] = detail::columnDot(working_r, z, nn, mm, col);
                have_dir[col] = true;
            }
        }
        for (std::size_t i = 0; i < nn; ++i) {
            for (std::size_t col = 0; col < mm; ++col) {
                if (!active[col]) {
                    q_mat[i * mm + col] = 0.0;
                    continue;
                }
                double sum = 0.0;
                for (std::size_t t = 0; t < nn; ++t) {
                    sum += k_rm[i * nn + t] * p[t * mm + col];
                }
                q_mat[i * mm + col] = sum;
            }
        }
        for (std::size_t col = 0; col < mm; ++col) {
            if (!active[col]) continue;
            const double pq = detail::columnDot(p, q_mat, nn, mm, col);
            const double alpha =
                (pq > 0.0 && std::isfinite(rz[col])) ? rz[col] / pq : 0.0;
            if (!std::isfinite(alpha)) {
                throw std::invalid_argument(
                    "safemath::goalCertPcgRefine non-finite step");
            }
            for (std::size_t i = 0; i < nn; ++i) {
                const std::size_t idx = i * mm + col;
                x[idx] += alpha * p[idx];
                working_r[idx] -= alpha * q_mat[idx];
            }
            ++column_updates;
        }
        if (!detail::lltApply(l_rm, working_r, nn, mm, active, z, &pivot)) {
            if (pivot < nn) throw PivotBreakdown(pivot);
            throw std::invalid_argument(
                "safemath::goalCertPcgRefine non-finite solve");
        }
        for (std::size_t col = 0; col < mm; ++col) {
            if (!active[col]) continue;
            const double rz_new = detail::columnDot(working_r, z, nn, mm, col);
            const double beta = (rz[col] != 0.0 && std::isfinite(rz[col]))
                                    ? rz_new / rz[col]
                                    : 0.0;
            if (!std::isfinite(beta)) {
                throw std::invalid_argument(
                    "safemath::goalCertPcgRefine non-finite step");
            }
            for (std::size_t i = 0; i < nn; ++i) {
                const std::size_t idx = i * mm + col;
                p[idx] = z[idx] + beta * p[idx];
            }
            rz[col] = rz_new;
        }
        ++rounds_used;
    }
#endif
}

/// @brief Exact Rayleigh quotient and quadratic forms `(x^T A x, x^T B x)`.
struct ExactRayleighResult {
    double lambda = 0.0;
    double xax = 0.0;
    double xbx = 0.0;
};

/// @brief Certified symmetric definite GEV refinement summary.
struct GevRefineResult {
    std::size_t iters_used = 0;
    double max_rel_residual = 0.0;
    Eigen::VectorXd weyl_eig_bounds;
    Eigen::VectorXd kato_temple_bounds;
};

/// @brief Equilibrated SPD iterative-refinement summary.
struct SpdRefineResult {
    std::size_t iters_used = 0;
    double max_backward_err = 0.0;
};

namespace detail {

inline void throwGevStatus(std::int32_t rc, const char* what)
{
    if (rc == kStatusOk) return;
    if (rc == kStatusPivot) {
        throw PivotBreakdown(std::numeric_limits<std::size_t>::max());
    }
    if (rc == kStatusNotConverged) throw std::runtime_error(what);
    throw std::invalid_argument(what);
}

inline bool matricesOverlap(const Eigen::MatrixXd& lhs,
                            const Eigen::MatrixXd& rhs) noexcept
{
    if (lhs.size() == 0 || rhs.size() == 0) return false;
    const auto a0 = reinterpret_cast<std::uintptr_t>(lhs.data());
    const auto a1 =
        a0 + static_cast<std::uintptr_t>(lhs.size()) * sizeof(double);
    const auto b0 = reinterpret_cast<std::uintptr_t>(rhs.data());
    const auto b1 =
        b0 + static_cast<std::uintptr_t>(rhs.size()) * sizeof(double);
    return a0 < b1 && b0 < a1;
}

}  // namespace detail

/// @brief Exact single-rounding symmetric GEV residual `A X - B X
/// diag(lambda)`.
///
/// `a` and `b` are symmetric `n x n` matrices; `x` is `n x m` and `lambda` has
/// length `m`. Delegates to `rgsafemath_sym_gev_exact_residual_cm` when linked.
[[nodiscard]] inline Eigen::MatrixXd symGevExactResidual(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& b,
    const Eigen::MatrixXd& x, const Eigen::VectorXd& lambda)
{
    const Eigen::Index n = a.rows();
    const Eigen::Index m = x.cols();
    if (a.cols() != n || b.rows() != n || b.cols() != n || x.rows() != n ||
        lambda.size() != m) {
        throw std::invalid_argument(
            "safemath::symGevExactResidual shape mismatch");
    }
    Eigen::MatrixXd out(n, m);
    if (n == 0 || m == 0) return out;
#ifdef GPR_HAS_RGSAFEMATH
    const std::int32_t rc = rgsafemath_sym_gev_exact_residual_cm(
        a.data(), b.data(), x.data(), lambda.data(),
        static_cast<std::size_t>(n), static_cast<std::size_t>(m), out.data());
    detail::throwGevStatus(rc, "safemath::symGevExactResidual failed");
    return out;
#else
    if (!a.allFinite() || !b.allFinite() || !x.allFinite() ||
        !lambda.allFinite()) {
        throw std::invalid_argument(
            "safemath::symGevExactResidual non-finite input");
    }
    for (Eigen::Index k = 0; k < m; ++k) {
        const double lam = lambda(k);
        for (Eigen::Index i = 0; i < n; ++i) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            ReproAccumulator acc;
            for (Eigen::Index j = 0; j < n; ++j) {
                const double xjk = x(j, k);
                const double ap = detail::roundBarrier(a(i, j) * xjk);
                const double ae = std::fma(a(i, j), xjk, -ap);
                acc.add(ap);
                acc.add(ae);

                const double bp = detail::roundBarrier(b(i, j) * xjk);
                const double be = std::fma(b(i, j), xjk, -bp);
                const double lp = detail::roundBarrier(bp * (-lam));
                const double le = std::fma(bp, -lam, -lp);
                acc.add(lp);
                acc.add(le);
                acc.add(be * (-lam));
            }
            out(i, k) = acc.finalize();
        }
    }
    return out;
#endif
}

/// @brief Exact Rayleigh quotient `lambda = (x^T A x) / (x^T B x)` for
/// symmetric `a` and `b`.
[[nodiscard]] inline ExactRayleighResult symGevExactRayleigh(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& b,
    const Eigen::VectorXd& x)
{
    const Eigen::Index n = a.rows();
    if (n == 0 || a.cols() != n || b.rows() != n || b.cols() != n ||
        x.size() != n) {
        throw std::invalid_argument(
            "safemath::symGevExactRayleigh shape mismatch");
    }
    ExactRayleighResult out;
#ifdef GPR_HAS_RGSAFEMATH
    const std::int32_t rc = rgsafemath_sym_gev_exact_rayleigh(
        a.data(), b.data(), x.data(), static_cast<std::size_t>(n), &out.lambda,
        &out.xax, &out.xbx);
    detail::throwGevStatus(rc, "safemath::symGevExactRayleigh failed");
    return out;
#else
    if (!a.allFinite() || !b.allFinite() || !x.allFinite()) {
        throw std::invalid_argument(
            "safemath::symGevExactRayleigh non-finite input");
    }
    Eigen::VectorXd ax(n);
    Eigen::VectorXd bx(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        ax(i) =
            reproDot(a.col(i).data(), x.data(), static_cast<std::size_t>(n));
        bx(i) =
            reproDot(b.col(i).data(), x.data(), static_cast<std::size_t>(n));
    }
    out.xax = reproDot(x.data(), ax.data(), static_cast<std::size_t>(n));
    out.xbx = reproDot(x.data(), bx.data(), static_cast<std::size_t>(n));
    if (!(out.xbx > 0.0) || !std::isfinite(out.xbx) ||
        !std::isfinite(out.xax)) {
        throw PivotBreakdown(0);
    }
    out.lambda = out.xax / out.xbx;
    if (!std::isfinite(out.lambda)) {
        throw std::runtime_error("safemath::symGevExactRayleigh non-finite");
    }
    return out;
#endif
}

/// @brief Two-pass modified Gram-Schmidt in the exact `B`-inner product.
///
/// Overwrites `x` (`n x m`) in place with a `B`-orthonormal basis and returns
/// `max |x_i^T B x_j - delta_ij|`.
inline double symGevBOrthonormalize(const Eigen::MatrixXd& b,
                                    Eigen::MatrixXd& x)
{
    const Eigen::Index n = b.rows();
    const Eigen::Index m = x.cols();
    if (b.cols() != n || x.rows() != n || m > n) {
        throw std::invalid_argument(
            "safemath::symGevBOrthonormalize shape mismatch");
    }
    if (detail::matricesOverlap(b, x)) {
        throw std::invalid_argument(
            "safemath::symGevBOrthonormalize aliased buffers");
    }
    if (n == 0 || m == 0) return 0.0;
#ifdef GPR_HAS_RGSAFEMATH
    double orth_err = 0.0;
    const std::int32_t rc = rgsafemath_sym_gev_b_orthonormalize_cm(
        b.data(), x.data(), static_cast<std::size_t>(n),
        static_cast<std::size_t>(m), &orth_err);
    detail::throwGevStatus(rc, "safemath::symGevBOrthonormalize failed");
    return orth_err;
#else
    if (!b.allFinite() || !x.allFinite()) {
        throw std::invalid_argument(
            "safemath::symGevBOrthonormalize non-finite input");
    }
    const auto bDot = [&](const Eigen::VectorXd& u,
                          const Eigen::VectorXd& v) -> double {
        Eigen::VectorXd bv(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            bv(i) = reproDot(b.col(i).data(), v.data(),
                             static_cast<std::size_t>(n));
        }
        return reproDot(u.data(), bv.data(), static_cast<std::size_t>(n));
    };
    for (Eigen::Index k = 0; k < m; ++k) {
        Eigen::VectorXd col = x.col(k);
        for (int pass = 0; pass < 2; ++pass) {
            for (Eigen::Index j = 0; j < k; ++j) {
                const double coeff = bDot(x.col(j), col);
                col.noalias() -= coeff * x.col(j);
            }
        }
        const double norm2 = bDot(col, col);
        if (!(norm2 > 0.0) || !std::isfinite(norm2)) {
            throw PivotBreakdown(static_cast<std::size_t>(k));
        }
        x.col(k) = col / std::sqrt(norm2);
    }
    double max_err = 0.0;
    for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = i; j < m; ++j) {
            const double target = (i == j) ? 1.0 : 0.0;
            const double err = std::abs(bDot(x.col(i), x.col(j)) - target);
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
#endif
}

/// @brief Certified symmetric definite GEV subset refinement (`A X = B X
/// diag(lambda)`).
///
/// Updates `x` (`n x m`) and `lambda` (`m`) in place and returns Weyl and
/// Kato-Temple eigenvalue error bounds (with Rayleigh-quotient rounding error
/// accounted for in the Kato-Temple radius).
inline GevRefineResult symGevSubsetRefine(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& b, Eigen::MatrixXd& x,
    Eigen::VectorXd& lambda, std::size_t max_iters = 8, double tol = 1e-13)
{
    const Eigen::Index n = a.rows();
    const Eigen::Index m = x.cols();
    if (a.cols() != n || b.rows() != n || b.cols() != n || x.rows() != n ||
        lambda.size() != m || m > n || !(tol >= 0.0) || !std::isfinite(tol)) {
        throw std::invalid_argument(
            "safemath::symGevSubsetRefine invalid arguments");
    }
    if (detail::matricesOverlap(a, x) || detail::matricesOverlap(b, x)) {
        throw std::invalid_argument(
            "safemath::symGevSubsetRefine aliased buffers");
    }
    GevRefineResult out;
    out.weyl_eig_bounds.resize(m);
    out.kato_temple_bounds.resize(m);
    if (n == 0 || m == 0) return out;
#ifdef GPR_HAS_RGSAFEMATH
    const std::int32_t rc = rgsafemath_sym_gev_subset_refine_cm(
        a.data(), b.data(), x.data(), lambda.data(),
        static_cast<std::size_t>(n), static_cast<std::size_t>(m), max_iters,
        tol, out.weyl_eig_bounds.data(), out.kato_temple_bounds.data(),
        &out.max_rel_residual, &out.iters_used);
    detail::throwGevStatus(rc, "safemath::symGevSubsetRefine failed");
    return out;
#else
    if (!a.allFinite() || !b.allFinite() || !x.allFinite() ||
        !lambda.allFinite()) {
        throw std::invalid_argument(
            "safemath::symGevSubsetRefine non-finite input");
    }
    Eigen::LLT<Eigen::MatrixXd> llt(b);
    if (llt.info() != Eigen::Success) {
        throw PivotBreakdown(0);
    }
    const Eigen::MatrixXd l_mat = llt.matrixL().toDenseMatrix();
    Eigen::MatrixXd linv_a = l_mat.triangularView<Eigen::Lower>().solve(a);
    Eigen::MatrixXd m_std =
        l_mat.triangularView<Eigen::Lower>().solve(linv_a.transpose());
    m_std = 0.5 * (m_std + m_std.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(m_std);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error(
            "safemath::symGevSubsetRefine eigensolve failed");
    }
    const Eigen::MatrixXd full_x =
        l_mat.transpose().triangularView<Eigen::Upper>().solve(
            solver.eigenvectors());
    if (max_iters > 0) {
        std::vector<bool> used(static_cast<std::size_t>(n), false);
        for (Eigen::Index k = 0; k < m; ++k) {
            Eigen::Index best = -1;
            double best_score = -1.0;
            const Eigen::VectorXd bxk = b * x.col(k);
            for (Eigen::Index j = 0; j < n; ++j) {
                if (used[static_cast<std::size_t>(j)]) continue;
                const double overlap = std::abs(full_x.col(j).dot(bxk));
                if (overlap > best_score) {
                    best_score = overlap;
                    best = j;
                }
            }
            if (best >= 0) {
                used[static_cast<std::size_t>(best)] = true;
                Eigen::VectorXd v = full_x.col(best);
                if (v.dot(bxk) < 0.0) v = -v;
                x.col(k) = v;
            }
        }
        (void)symGevBOrthonormalize(b, x);
        out.iters_used = 1;
    }
    for (Eigen::Index k = 0; k < m; ++k) {
        const auto rq = symGevExactRayleigh(a, b, x.col(k));
        lambda(k) = rq.lambda;
    }
    const Eigen::MatrixXd res = symGevExactResidual(a, b, x, lambda);
    const double a_norm = a.norm();
    const double b_norm = b.norm();
    out.max_rel_residual = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (Eigen::Index k = 0; k < m; ++k) {
        const Eigen::VectorXd linv_r =
            l_mat.triangularView<Eigen::Lower>().solve(res.col(k));
        const double rho = blueNorm2(linv_r);
        out.weyl_eig_bounds(k) = rho;
        const double x_norm = blueNorm2(x.col(k));
        const double denom = (a_norm + std::abs(lambda(k)) * b_norm) * x_norm;
        const double rel = denom > 0.0 ? blueNorm2(res.col(k)) / denom : 0.0;
        if (rel > out.max_rel_residual) out.max_rel_residual = rel;
        double kt = rho;
        if (m == n && n > 1) {
            double gap = std::numeric_limits<double>::infinity();
            for (Eigen::Index j = 0; j < n; ++j) {
                if (j == k) continue;
                const double g = std::abs(lambda(j) - lambda(k)) - rho;
                if (g < gap) gap = g;
            }
            const double d = 4.0 * eps * std::abs(lambda(k));
            if (gap > d && std::isfinite(gap)) {
                kt = std::min(rho, d + (rho * rho) / (gap - d));
            }
        }
        out.kato_temple_bounds(k) = kt;
    }
    return out;
#endif
}

/// @brief Certified symmetric definite subset refinement for block-diagonal
/// `B = blkdiag(S11, S11)` with `n = 2 * nb`.
///
/// `l11` is the lower Cholesky factor of `diag(d_scale) * S11 * diag(d_scale)`.
inline GevRefineResult symGevSubsetRefineBlock2(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& s11,
    const Eigen::MatrixXd& l11, const Eigen::VectorXd& d_scale,
    Eigen::MatrixXd& x, Eigen::VectorXd& lambda, std::size_t max_iters = 8,
    double tol = 1e-13)
{
    const Eigen::Index nb = s11.rows();
    const Eigen::Index n = 2 * nb;
    const Eigen::Index m = x.cols();
    if (s11.cols() != nb || l11.rows() != nb || l11.cols() != nb ||
        d_scale.size() != nb || a.rows() != n || a.cols() != n ||
        x.rows() != n || lambda.size() != m || m > n || !(tol >= 0.0) ||
        !std::isfinite(tol)) {
        throw std::invalid_argument(
            "safemath::symGevSubsetRefineBlock2 invalid arguments");
    }
    if (detail::matricesOverlap(a, x) || detail::matricesOverlap(s11, x) ||
        detail::matricesOverlap(l11, x)) {
        throw std::invalid_argument(
            "safemath::symGevSubsetRefineBlock2 aliased buffers");
    }
    GevRefineResult out;
    out.weyl_eig_bounds.resize(m);
    out.kato_temple_bounds.resize(m);
    if (nb == 0 || m == 0) return out;
#ifdef GPR_HAS_RGSAFEMATH
    const std::int32_t rc = rgsafemath_sym_gev_subset_refine_block2_cm(
        a.data(), s11.data(), l11.data(), d_scale.data(), x.data(),
        lambda.data(), static_cast<std::size_t>(nb),
        static_cast<std::size_t>(m), max_iters, tol, out.weyl_eig_bounds.data(),
        out.kato_temple_bounds.data(), &out.max_rel_residual, &out.iters_used);
    detail::throwGevStatus(rc, "safemath::symGevSubsetRefineBlock2 failed");
    return out;
#else
    Eigen::MatrixXd b = Eigen::MatrixXd::Zero(n, n);
    b.topLeftCorner(nb, nb) = s11;
    b.bottomRightCorner(nb, nb) = s11;
    return symGevSubsetRefine(a, b, x, lambda, max_iters, tol);
#endif
}

/// @brief Full-spectrum Ogita-Aishima symmetric definite GEV refinement.
///
/// Updates the `n x n` eigenvector matrix `x` and length-`n` `lambda` in place
/// and returns Weyl and Kato-Temple eigenvalue error bounds.
inline GevRefineResult ogitaAishimaSygevRefine(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& b, Eigen::MatrixXd& x,
    Eigen::VectorXd& lambda, std::size_t max_iters = 8, double tol = 1e-13)
{
    const Eigen::Index n = a.rows();
    if (a.cols() != n || b.rows() != n || b.cols() != n || x.rows() != n ||
        x.cols() != n || lambda.size() != n || !(tol >= 0.0) ||
        !std::isfinite(tol)) {
        throw std::invalid_argument(
            "safemath::ogitaAishimaSygevRefine invalid arguments");
    }
    if (detail::matricesOverlap(a, x) || detail::matricesOverlap(b, x)) {
        throw std::invalid_argument(
            "safemath::ogitaAishimaSygevRefine aliased buffers");
    }
    GevRefineResult out;
    out.weyl_eig_bounds.resize(n);
    out.kato_temple_bounds.resize(n);
    if (n == 0) return out;
#ifdef GPR_HAS_RGSAFEMATH
    const std::int32_t rc = rgsafemath_ogita_aishima_sygev_refine_cm(
        a.data(), b.data(), x.data(), lambda.data(),
        static_cast<std::size_t>(n), max_iters, tol, out.weyl_eig_bounds.data(),
        out.kato_temple_bounds.data(), &out.max_rel_residual, &out.iters_used);
    detail::throwGevStatus(rc, "safemath::ogitaAishimaSygevRefine failed");
    return out;
#else
    return symGevSubsetRefine(a, b, x, lambda, max_iters, tol);
#endif
}

/// @brief Equilibrated Cholesky solve of symmetric positive definite `A X = B`
/// with exact-residual iterative refinement.
///
/// `x` (`n x nrhs`) must be finite on entry and is overwritten by the refined
/// solution.
inline SpdRefineResult spdSolveRefine(const Eigen::MatrixXd& a,
                                      const Eigen::MatrixXd& b,
                                      Eigen::MatrixXd& x,
                                      std::size_t max_iters = 8,
                                      double tol = 1e-14)
{
    const Eigen::Index n = a.rows();
    const Eigen::Index nrhs = b.cols();
    if (a.cols() != n || b.rows() != n || x.rows() != n || x.cols() != nrhs ||
        !(tol >= 0.0) || !std::isfinite(tol)) {
        throw std::invalid_argument("safemath::spdSolveRefine shape mismatch");
    }
    if (detail::matricesOverlap(a, x) || detail::matricesOverlap(b, x)) {
        throw std::invalid_argument("safemath::spdSolveRefine aliased buffers");
    }
    SpdRefineResult out;
    if (n == 0 || nrhs == 0) return out;
#ifdef GPR_HAS_RGSAFEMATH
    const std::int32_t rc = rgsafemath_spd_solve_refine_cm(
        a.data(), b.data(), x.data(), static_cast<std::size_t>(n),
        static_cast<std::size_t>(nrhs), max_iters, tol, &out.max_backward_err,
        &out.iters_used);
    detail::throwGevStatus(rc, "safemath::spdSolveRefine failed");
    return out;
#else
    if (!a.allFinite() || !b.allFinite() || !x.allFinite()) {
        throw std::invalid_argument(
            "safemath::spdSolveRefine non-finite input");
    }
    Eigen::VectorXd d(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!(a(i, i) > 0.0) || !std::isfinite(a(i, i))) {
            throw PivotBreakdown(static_cast<std::size_t>(i));
        }
        d(i) = 1.0 / std::sqrt(a(i, i));
    }
    Eigen::MatrixXd a_eq = d.asDiagonal() * a * d.asDiagonal();
    a_eq = 0.5 * (a_eq + a_eq.transpose());
    Eigen::LLT<Eigen::MatrixXd> llt(a_eq);
    if (llt.info() != Eigen::Success) {
        throw PivotBreakdown(0);
    }
    x = d.asDiagonal() * llt.solve(d.asDiagonal() * b);
    const double a_inf = a.cwiseAbs().rowwise().sum().maxCoeff();
    auto computeBwdErr = [&](Eigen::MatrixXd& res) -> double {
        res = gemmExactResidual(a, x, b);
        double max_err = 0.0;
        for (Eigen::Index j = 0; j < nrhs; ++j) {
            const double r_inf = res.col(j).cwiseAbs().maxCoeff();
            const double x_inf = x.col(j).cwiseAbs().maxCoeff();
            const double b_inf = b.col(j).cwiseAbs().maxCoeff();
            const double denom = a_inf * x_inf + b_inf;
            const double err = denom > 0.0 ? r_inf / denom : r_inf;
            if (err > max_err) max_err = err;
        }
        return max_err;
    };
    Eigen::MatrixXd res(n, nrhs);
    out.max_backward_err = computeBwdErr(res);
    out.iters_used = 0;
    for (std::size_t iter = 0; iter < max_iters && out.max_backward_err > tol;
         ++iter) {
        const Eigen::MatrixXd delta =
            d.asDiagonal() * llt.solve(d.asDiagonal() * res);
        if (!delta.allFinite()) {
            throw std::runtime_error(
                "safemath::spdSolveRefine non-finite step");
        }
        x += delta;
        out.iters_used = iter + 1;
        out.max_backward_err = computeBwdErr(res);
    }
    return out;
#endif
}

}  // namespace gpr::safemath

#endif  // GPR_LINALG_SAFEMATH_H_
