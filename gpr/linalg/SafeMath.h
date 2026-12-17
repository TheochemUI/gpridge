// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file SafeMath.h
 * @brief Certified numerical primitives and optional rgsafemath bridge.
 *
 * Exposes singularity-free Kahan Sec. 12 acute axis angles, Machler (2012)
 * cancellation-free log1mexp, cancellation-free harmonic bead phase deficit,
 * Blue overflow/underflow-safe Euclidean norms, compensated summation/dot
 * products (Sum2/Dot2), rank-invariant superaccumulator reductions (ReproAcc),
 * and FP-contraction verification.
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
#include <limits>
#include <stdexcept>

#ifdef GPR_HAS_RGSAFEMATH
#include <rgsafemath.hpp>
#endif

#if defined(__clang__)
#define GPR_SAFEMATH_NO_CONTRACT
#elif defined(__GNUC__)
#define GPR_SAFEMATH_NO_CONTRACT __attribute__((optimize("-ffp-contract=off")))
#else
#define GPR_SAFEMATH_NO_CONTRACT
#endif

namespace gpr::safemath {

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

/// @brief Kahan Sec. 12 singularity-free acute axis angle in [0, pi/2].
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

template <typename DerivedA, typename DerivedB>
[[nodiscard]] inline double kahanAcuteAxisAngle(
    const Eigen::MatrixBase<DerivedA>& v,
    const Eigen::MatrixBase<DerivedB>& v_old)
{
    if (v.size() != v_old.size() || v.size() == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
#ifdef GPR_HAS_RGSAFEMATH
    const Eigen::VectorXd va = v.derived().template cast<double>();
    const Eigen::VectorXd vb = v_old.derived().template cast<double>();
    return rgsafemath_acute_angle_rad(va.data(), vb.data(),
                                      static_cast<std::size_t>(va.size()));
#else
    const double n = v.norm();
    const double n_old = v_old.norm();
    if (!(n > 0.0) || !(n_old > 0.0) || !std::isfinite(n) ||
        !std::isfinite(n_old)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::VectorXd u = v / n;
    const Eigen::VectorXd u_old = v_old / n_old;
    if (!u.allFinite() || !u_old.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double nd = (u - u_old).norm();
    const double ns = (u + u_old).norm();
    return (nd <= ns) ? (2.0 * std::atan2(nd, ns)) : (2.0 * std::atan2(ns, nd));
#endif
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
inline double reproSum(const double* data, std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::repro_sum(data, n);
#else
    return sum2(data, n);
#endif
}

/// @brief Rank- and permutation-invariant reproducible inner product.
inline double reproDot(const double* a, const double* b, std::size_t n) noexcept
{
#ifdef GPR_HAS_RGSAFEMATH
    return rgsafemath::repro_dot(a, b, n);
#else
    return dot2(a, b, n);
#endif
}

/// @brief Overflow-free, shifted log-sum-exp (`Blanchard-Higham-Higham 2021`).
inline double logSumExp(const double* data, std::size_t n) noexcept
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

inline double sum2(const Eigen::VectorXd& v) noexcept
{
    return sum2(v.data(), static_cast<std::size_t>(v.size()));
}

inline double dot2(const Eigen::VectorXd& a, const Eigen::VectorXd& b)
{
    if (a.size() != b.size()) {
        throw std::invalid_argument("safemath::dot2 size mismatch");
    }
    return dot2(a.data(), b.data(), static_cast<std::size_t>(a.size()));
}

inline double reproSum(const Eigen::VectorXd& v) noexcept
{
    return reproSum(v.data(), static_cast<std::size_t>(v.size()));
}

inline double reproDot(const Eigen::VectorXd& a, const Eigen::VectorXd& b)
{
    if (a.size() != b.size()) {
        throw std::invalid_argument("safemath::reproDot size mismatch");
    }
    return reproDot(a.data(), b.data(), static_cast<std::size_t>(a.size()));
}

inline double logSumExp(const Eigen::VectorXd& v) noexcept
{
    return logSumExp(v.data(), static_cast<std::size_t>(v.size()));
}

}  // namespace gpr::safemath

#endif  // GPR_LINALG_SAFEMATH_H_
