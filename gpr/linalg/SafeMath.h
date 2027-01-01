// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file SafeMath.h
 * @brief Certified numerical primitives from rgsafemath v0.27.1.
 *
 * Exposes singularity-free Kahan Sec. 12 full and acute axis angles (with
 * optional fused norms), subspace principal angles, Machler (2012)
 * cancellation-free `log1mexp`, cancellation-free `log_sinh_positive`,
 * `log_add_exp`, `log_sum_exp`, harmonic bead phase deficit, certified
 * elementary and special functions (`ln`, `lnFast`, `ln1p`, `log2`, `log10`,
 * `exp`, `expScalar`, `expArray`, `fmaScalar`, `expm1`, `atan`,
 * `half_minus_atan_over_pi`, `one_minus_sum`, `erfc`, `erfcx`, `erfcx_deriv`,
 * `erf`, `sinpi`, `cospi`, `sincospi`, `sin`, `cos`, `tan`, `sincos`, `sinh`,
 * `cosh`, `tanh`, `sinhcosh`, `asinh`, `acosh`, `atanh`, `pow`, `hypot`,
 * `cbrt`, `sinhc`, `asinc` = `arccos(x)/sqrt(1-x^2)` and its derivative,
 * `phi1`, `phi2`, Lambert `W_0`/`W_{-1}`), certified statistical distributions
 * (`ln_gamma`, standard normal PDF/CDF/SF/quantile/ISF, `ln_beta`, regularized
 * incomplete beta and gamma tails, beta quantiles, Student-t CDF/SF/quantile),
 * Blue overflow/underflow-safe Euclidean norms, fused norm+dot, batched row
 * norms and row dots, Welford population and sample variance, compensated
 * summation and dense linear algebra (`Sum2`, `SumK`, `Dot2`, `DotK`,
 * `FastAccSum`, `FABsum`, `Ozaki2` dot/GEMM, `gemvDot2`, `gemmDot2`,
 * `trsmDot2Cm`), exact sum sign, streaming and one-shot rank-invariant
 * superaccumulator reductions
 * (`ReproAccumulator`/`ReproAcc`), compensated polynomial evaluation
 * (`CompHorner`, `CompClenshaw`), Kahan quadratic solver and triangle area,
 * robust complex division, overflow-safe Givens rotations, DGKS two-pass MGS
 * reorthogonalization, Ruiz equilibration, power-of-two equilibration, SIMD
 * slice kernels, Layer-1 certified enclosures (`divisionCutoffGe`,
 * `affineNormSqCmp`, `exactWeightedDot`, `logdetMomentBounds`,
 * `erfcxMomentsCertified`, `erfcxGapCertified`, `rowAbsUpperCm`,
 * `fmaResidualBoundCm`, `inverseResidualBound`), SPD Cholesky factors,
 * positive-definiteness and noise-floor proofs, compensated SPD residuals, and
 * adaptive correctly-rounded SPD query certificates (`SpdFactor`,
 * `provesPositiveDefinite`, `provesNoiseFloor`, `compensatedSpdResidual`,
 * `roundedSpdQueries`, `roundedSpdQueriesDiag`, `certifySpdQueriesDual`),
 * subtraction-free GTH elimination and solves (`gthEliminateFront`,
 * `gthSymEliminateFront`, `gthSolveCm`, `gthSymSolveCm`), compensated CSR
 * residuals (`csrDot2Residual`), NUMA page placement (`placeLocal`), and
 * FP-contraction verification. Column-major entry points operate directly on
 * Eigen matrices. Exact products and residuals round once to binary64.
 */
#ifndef GPR_LINALG_SAFEMATH_H_
#define GPR_LINALG_SAFEMATH_H_

#include <rgsafemath_exp.h>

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
#include <rgsafemath.hpp>
#include <rgsafemath_exact.hpp>
#include <rgsafemath_solve.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace gpr::safemath {

namespace detail {

/// @brief Zero-instruction register value barrier that prevents FMA contraction
/// across an intermediate binary64 rounding without disabling GCC `-O3`
/// inlining.
[[nodiscard]] inline double roundBarrier(double x) noexcept
{
    return rgsafemath::detail::round_barrier(x);
}

struct SerialRows {
    template <class Work>
    void operator()(std::size_t n, Work&& work) const
    {
        for (std::size_t i = 0; i < n; ++i)
            work(i);
    }
};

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

/// @brief Result of a single-pass fused norm and compensated inner product.
struct FusedNormDot {
    double norm_x = 0.0;
    double norm_y = 0.0;
    double dot = 0.0;
};

/// @brief Result of a Kahan angle evaluation paired with both Blue norms.
struct AngleWithNorms {
    double angle = 0.0;
    double norm_x = 0.0;
    double norm_y = 0.0;
};

/// @brief Closed certified binary64 interval `[lo, hi]`.
struct CertifiedInterval {
    double lo = 0.0;
    double hi = 0.0;
};

/// @brief Certified `erfcx` derivative moments `[lo[j], hi[j]]` for
/// `j = 0..=max_order`.
struct ErfcxMomentsResult {
    std::vector<double> lo;
    std::vector<double> hi;
    std::uint32_t method = 0;
};

/// @brief Certified asymptotic gap `erfcx(x) - 1 / (sqrt(pi) * x) < 0`.
struct ErfcxGapResult {
    CertifiedInterval interval;
    std::uint32_t method = 0;
};

/// @brief Outward Neumann-series inverse error bounds for `||I - A Z||_inf <
/// 1`.
struct InverseResidualBound {
    double r_inf = 0.0;
    double z_inf = 0.0;
    double inv_error = 0.0;
};

/// @brief True when built against the OmniPotentRPC/rgsafemath library.
[[nodiscard]] constexpr bool hasRgsafemath() noexcept
{
    return true;
}

/// @brief Verify that IEEE-754 FP contraction has not broken TwoSum/TwoProd
/// invariants.
inline bool verifyNoFpContraction() noexcept
{
    return rgsafemath::verify_no_fp_contraction();
}

/// @brief Overflow- and underflow-free Euclidean 2-norm (Blue 1978).
[[nodiscard]] inline double blueNorm2(const double* data,
                                      std::size_t n) noexcept
{
    return rgsafemath_blue_norm2(data, n);
}

/// @brief Zero-copy Eigen VectorXd overload for Blue's Euclidean 2-norm.
[[nodiscard]] inline double blueNorm2(const Eigen::VectorXd& v) noexcept
{
    if (v.size() == 0) return 0.0;
    return blueNorm2(v.data(), static_cast<std::size_t>(v.size()));
}

namespace detail {

// A block can have unit inner stride and gaps between columns or rows.
// Keep temporary storage alive only for the duration of the kernel call.
template <bool RowMajor, class Derived, class Kernel>
[[nodiscard]] inline double withDenseDoubles(
    const Eigen::MatrixBase<Derived>& v, const Kernel& kernel)
{
    if constexpr (std::is_same_v<typename Derived::Scalar, double> &&
                  (Derived::Flags & Eigen::DirectAccessBit) != 0) {
        const bool same_order = bool(Derived::IsRowMajor) == RowMajor ||
                                v.rows() == 1 || v.cols() == 1;
        if (same_order && v.derived().innerStride() == 1 &&
            (v.outerSize() <= 1 || v.derived().outerStride() == v.innerSize()))
            return kernel(v.derived().data());
    }
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                        RowMajor ? Eigen::RowMajor : Eigen::ColMajor>
        dense = v.derived().template cast<double>();
    return kernel(dense.data());
}

using AngleKernel = double (*)(const double*, const double*,
                               std::size_t) noexcept;

template <typename A, typename B>
[[nodiscard]] inline double matrixAngle(const Eigen::MatrixBase<A>& a,
                                        const Eigen::MatrixBase<B>& b,
                                        AngleKernel kernel)
{
    const bool vectors =
        (a.rows() == 1 || a.cols() == 1) && (b.rows() == 1 || b.cols() == 1);
    if (a.size() == 0 || a.size() != b.size() ||
        (!vectors && (a.rows() != b.rows() || a.cols() != b.cols())))
        return std::numeric_limits<double>::quiet_NaN();

    // Pair the same coordinates even when the storage orders differ.
    constexpr bool rows = A::IsRowMajor && B::IsRowMajor;
    return withDenseDoubles<rows>(a, [&](const double* x) {
        return withDenseDoubles<rows>(b, [&](const double* y) {
            return kernel(x, y, static_cast<std::size_t>(a.size()));
        });
    });
}

inline bool validRowExtents(std::size_t rows, std::size_t cols) noexcept
{
    constexpr auto max =
        std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
    return rows == 0 || (rows <= max && cols <= max / rows);
}

}  // namespace detail

/// @brief Overflow-safe Euclidean vector norm or Frobenius matrix norm.
template <typename Derived>
[[nodiscard]] inline double blueNorm2(const Eigen::MatrixBase<Derived>& v)
{
    if (v.size() == 0) return 0.0;
    return detail::withDenseDoubles<Derived::IsRowMajor>(
        v, [&](const double* data) {
            return blueNorm2(data, static_cast<std::size_t>(v.size()));
        });
}

/// @brief Batched Euclidean 2-norms for each row of a contiguous row-major
/// `rows x cols` buffer, bit-identical to `blueNorm2` per row.
inline void blueNorm2Rows(const double* data, std::size_t rows,
                          std::size_t cols, double* out)
{
    if (rows == 0) return;
    if (!detail::validRowExtents(rows, cols))
        throw std::invalid_argument("safemath::blueNorm2Rows invalid extent");
    if (out == nullptr || (cols > 0 && data == nullptr)) {
        throw std::invalid_argument("safemath::blueNorm2Rows null pointer");
    }
    if (rgsafemath_blue_norm2_rows(data, rows, cols, out) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_blue_norm2_rows failed");
    }
}

/// @brief Batched compensated inner products for each row of two contiguous
/// row-major `rows x cols` buffers, bit-identical to `dot2` per row.
inline void dot2Rows(const double* x, const double* y, std::size_t rows,
                     std::size_t cols, double* out)
{
    if (rows == 0) return;
    if (!detail::validRowExtents(rows, cols)) {
        throw std::invalid_argument("safemath::dot2Rows invalid extent");
    }
    if (out == nullptr || (cols > 0 && (x == nullptr || y == nullptr))) {
        throw std::invalid_argument("safemath::dot2Rows null pointer");
    }
    if (rgsafemath_dot2_rows(x, y, rows, cols, out) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_dot2_rows failed");
    }
}

/// @brief Single-pass certified Blue norms `||x||_2`, `||y||_2`, and
/// compensated inner product `dot2(x, y)`.
[[nodiscard]] inline FusedNormDot fusedNormDot(const double* x, const double* y,
                                               std::size_t n)
{
    FusedNormDot out{};
    if (n == 0) return out;
    if (x == nullptr || y == nullptr) {
        throw std::invalid_argument("safemath::fusedNormDot null pointer");
    }
    if (rgsafemath_fused_norm_dot(x, y, n, &out.norm_x, &out.norm_y,
                                  &out.dot) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_fused_norm_dot failed");
    }
    return out;
}

/// @brief Zero-copy Eigen VectorXd overload for `fusedNormDot`.
[[nodiscard]] inline FusedNormDot fusedNormDot(const Eigen::VectorXd& x,
                                               const Eigen::VectorXd& y)
{
    if (x.size() != y.size()) {
        throw std::invalid_argument("safemath::fusedNormDot size mismatch");
    }
    return fusedNormDot(x.data(), y.data(), static_cast<std::size_t>(x.size()));
}

/// @brief Visit contiguous row norms with a fixed-size scratch buffer.
/// The callback receives the row index and its Euclidean norm.
template <class Visit>
inline void forEachRowNorm2(const double* data, std::size_t rows,
                            std::size_t cols, Visit visit)
{
    if (rows == 0) return;
    if (!data || cols == 0 || !detail::validRowExtents(rows, cols))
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
    return rgsafemath_angle_rad(a, b, n);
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
    return detail::matrixAngle(a, b, kahanAngle);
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
    return rgsafemath_acute_angle_rad(a, b, n);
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
    return detail::matrixAngle(v, v_old, kahanAcuteAxisAngle);
}

/// @brief Kahan Sec. 12 full angle in `[0, pi]` together with both Blue norms.
[[nodiscard]] inline AngleWithNorms kahanAngleWithNorms(const double* a,
                                                        const double* b,
                                                        std::size_t n)
{
    if (a == nullptr || b == nullptr || n == 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, 0.0, 0.0};
    }
    AngleWithNorms out{};
    if (rgsafemath_angle_rad_with_norms(a, b, n, &out.angle, &out.norm_x,
                                        &out.norm_y) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_angle_rad_with_norms failed");
    }
    return out;
}

/// @brief Eigen VectorXd overload for `kahanAngleWithNorms`.
[[nodiscard]] inline AngleWithNorms kahanAngleWithNorms(
    const Eigen::VectorXd& a, const Eigen::VectorXd& b)
{
    if (a.size() != b.size() || a.size() == 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, 0.0, 0.0};
    }
    return kahanAngleWithNorms(a.data(), b.data(),
                               static_cast<std::size_t>(a.size()));
}

/// @brief Kahan Sec. 12 acute axis angle in `[0, pi/2]` with both Blue norms.
[[nodiscard]] inline AngleWithNorms kahanAcuteAxisAngleWithNorms(
    const double* a, const double* b, std::size_t n)
{
    if (a == nullptr || b == nullptr || n == 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, 0.0, 0.0};
    }
    AngleWithNorms out{};
    if (rgsafemath_acute_angle_rad_with_norms(a, b, n, &out.angle, &out.norm_x,
                                              &out.norm_y) != RGSAFEMATH_OK) {
        throw std::invalid_argument(
            "rgsafemath_acute_angle_rad_with_norms failed");
    }
    return out;
}

/// @brief Eigen VectorXd overload for `kahanAcuteAxisAngleWithNorms`.
[[nodiscard]] inline AngleWithNorms kahanAcuteAxisAngleWithNorms(
    const Eigen::VectorXd& a, const Eigen::VectorXd& b)
{
    if (a.size() != b.size() || a.size() == 0) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, 0.0, 0.0};
    }
    return kahanAcuteAxisAngleWithNorms(a.data(), b.data(),
                                        static_cast<std::size_t>(a.size()));
}

/// @brief Machler (2012) cancellation-free `ln(1 - exp(-a))` for `a > 0`.
///
/// Switches at `ln(2)` between `log(-expm1(-a))` and `log1p(-exp(-a))`.
[[nodiscard]] inline double machlerLog1mexp(double a) noexcept
{
    return rgsafemath_log1mexp(a);
}

/// @brief Cancellation-free `ln(sinh(x))` for `x > 0`.
[[nodiscard]] inline double logSinhPositive(double x) noexcept
{
    return rgsafemath_log_sinh_positive(x);
}

/// @brief Overflow-free `ln(exp(a) + exp(b))`.
[[nodiscard]] inline double logAddExp(double a, double b) noexcept
{
    return rgsafemath_log_add_exp_certified(a, b);
}

/// @brief Certified complementary error function `erfc(x)` (`0.511 ULP`).
[[nodiscard]] inline double erfcCertified(double x) noexcept
{
    return rgsafemath_erfc_certified(x);
}

/// @brief Certified error function `erf(x)` (`0.505 ULP`).
[[nodiscard]] inline double erfCertified(double x) noexcept
{
    return rgsafemath_erf_certified(x);
}

/// @brief Certified scaled complementary error function `exp(x^2) * erfc(x)`.
///
/// Remains overflow-free for arbitrarily large positive `x`.
[[nodiscard]] inline double erfcxCertified(double x) noexcept
{
    return rgsafemath_erfcx_certified(x);
}

/// @brief Certified `sin(pi * x)` with exact zeros at all integers.
[[nodiscard]] inline double sinpi(double x) noexcept
{
    return rgsafemath_sinpi_certified(x);
}

/// @brief Certified `cos(pi * x)` with exact zeros at all half-integers.
[[nodiscard]] inline double cospi(double x) noexcept
{
    return rgsafemath_cospi_certified(x);
}

/// @brief Certified `(sin(pi * x), cos(pi * x))` pair.
[[nodiscard]] inline std::pair<double, double> sincospi(double x) noexcept
{
    double s = 0.0;
    double c = 0.0;
    rgsafemath_sincospi(x, &s, &c);
    return {s, c};
}

/// @brief Certified `(sinh(x)/x, (x*cosh(x) - sinh(x))/x^3)`, exact `(1, 1/3)`
/// at `x = 0`.
[[nodiscard]] inline std::pair<double, double> sinhcPair(double x) noexcept
{
    double sinhc = 0.0;
    double e = 0.0;
    rgsafemath_sinhc_pair(x, &sinhc, &e);
    return {sinhc, e};
}

/// @brief Cancellation-free `arccos(x) / sqrt(1 - x^2)` on `(-1, 1]`,
/// exact `1.0` at `x = 1.0` and `pi / 2` at `x = 0.0`.
[[nodiscard]] inline double asincCertified(double x) noexcept
{
    return rgsafemath_asinc_certified(x);
}

/// @brief Analytic derivative of `asincCertified(x)` on `(-1, 1]`, exact
/// `-1/3` at `x = 1.0`.
[[nodiscard]] inline double asincDerivCertified(double x) noexcept
{
    return rgsafemath_asinc_deriv_certified(x);
}

/// @brief Certified natural logarithm `ln(x)` (`0.501 ULP`).
[[nodiscard]] inline double lnCertified(double x) noexcept
{
    return rgsafemath_ln_certified(x);
}

/// @brief Fast cross-platform natural logarithm `ln(x)` within `1 ULP` of
/// `lnCertified`, matching its special values.
[[nodiscard]] inline double lnFast(double x) noexcept
{
    return rgsafemath_ln_fast(x);
}

/// @brief Certified `ln(1 + t)` (`0.501 ULP`).
[[nodiscard]] inline double ln1pCertified(double t) noexcept
{
    return rgsafemath_ln1p_certified(t);
}

/// @brief Certified exponential `exp(x)` (`0.502 ULP`).
[[nodiscard]] inline double expCertified(double x) noexcept
{
    return rgsafemath_exp_certified(x);
}

/// @brief Header-only binary64 exponential with the exact reduction and
/// rounding of `expCertified`, using hardware FMA where available.
[[nodiscard]] inline double expScalar(double x) noexcept
{
    return rgsafemath_exp_scalar(x);
}

/// @brief Header-only vectorized binary64 exponential (`out[i] =
/// expScalar(xs[i])`).
///
/// Uses 4-wide AVX2+FMA when supported by the CPU. `out` may equal `xs` for
/// in-place evaluation and must not otherwise overlap.
inline void expArray(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (xs == nullptr || out == nullptr) {
        throw std::invalid_argument("safemath::expArray null pointer");
    }
    rgsafemath_exp_array(xs, out, n);
}

/// @brief Single-rounding `a * b + c` on every CPU (hardware FMA where
/// supported, Boldo-Melquiond software FMA elsewhere).
[[nodiscard]] inline double fmaScalar(double a, double b, double c) noexcept
{
    return rgsafemath_fma_scalar(a, b, c);
}

/// @brief Certified `exp(x) - 1` (`0.502 ULP`).
[[nodiscard]] inline double expm1Certified(double x) noexcept
{
    return rgsafemath_expm1_certified(x);
}

/// @brief Certified `atan(x)` (`0.501 ULP`).
[[nodiscard]] inline double atanCertified(double x) noexcept
{
    return rgsafemath_atan_certified(x);
}

/// @brief Cancellation-free `0.5 - atan(t) / pi` for large `t`.
[[nodiscard]] inline double halfMinusAtanOverPi(double t) noexcept
{
    return rgsafemath_half_minus_atan_over_pi(t);
}

/// @brief Cancellation-free `1 - sum(probs[0..n))`.
inline double oneMinusSum(const double* probs, std::size_t n) noexcept
{
    return rgsafemath_one_minus_sum(probs, n);
}

/// @brief Kahan's sorted Heron formula for a triangle with sides `a, b, c`.
[[nodiscard]] inline double kahanTriangleArea(double a, double b,
                                              double c) noexcept
{
    return rgsafemath_kahan_triangle_area(a, b, c);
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
    return rgsafemath::robust_complex_div(ar, ai, br, bi);
}

/// @brief Certified exponential integrator function `phi_1(x) = (exp(x) - 1) /
/// x`.
[[nodiscard]] inline double phi1Certified(double x) noexcept
{
    return rgsafemath_phi1_certified(x);
}

/// @brief Certified exponential integrator function
/// `phi_2(x) = (exp(x) - 1 - x) / x^2`.
[[nodiscard]] inline double phi2Certified(double x) noexcept
{
    return rgsafemath_phi2_certified(x);
}

/// @brief Certified principal branch of Lambert's W function `W_0(z)` for
/// `z >= -1/e`.
[[nodiscard]] inline double lambertW0Certified(double z) noexcept
{
    return rgsafemath_lambert_w0_certified(z);
}

/// @brief Certified lower real branch of Lambert's W function `W_{-1}(z)` for
/// `-1/e <= z < 0`.
[[nodiscard]] inline double lambertWm1Certified(double z) noexcept
{
    return rgsafemath_lambert_wm1_certified(z);
}

/// @brief Certified base-2 logarithm `log2(x)` (`0.501 ULP`).
[[nodiscard]] inline double log2Certified(double x) noexcept
{
    return rgsafemath_log2_certified(x);
}

/// @brief Certified base-10 logarithm `log10(x)` (`0.501 ULP`).
[[nodiscard]] inline double log10Certified(double x) noexcept
{
    return rgsafemath_log10_certified(x);
}

/// @brief Certified cancellation-free derivative
/// `d/dx erfcx(x) = 2 * x * erfcx(x) - 2 / sqrt(pi)`.
[[nodiscard]] inline double erfcxDerivCertified(double x) noexcept
{
    return rgsafemath_erfcx_deriv_certified(x);
}

/// @brief Certified sine `sin(x)` in radians over the full binary64 range.
[[nodiscard]] inline double sinCertified(double x) noexcept
{
    return rgsafemath_sin_certified(x);
}

/// @brief Certified cosine `cos(x)` in radians over the full binary64 range.
[[nodiscard]] inline double cosCertified(double x) noexcept
{
    return rgsafemath_cos_certified(x);
}

/// @brief Certified tangent `tan(x)` in radians over the full binary64 range.
[[nodiscard]] inline double tanCertified(double x) noexcept
{
    return rgsafemath_tan_certified(x);
}

/// @brief Certified `(sin(x), cos(x))` pair from one argument reduction.
[[nodiscard]] inline std::pair<double, double> sincosCertified(
    double x) noexcept
{
    double s = 0.0;
    double c = 0.0;
    rgsafemath_sincos(x, &s, &c);
    return {s, c};
}

/// @brief Certified hyperbolic sine `sinh(x)` (`0.502 ULP`).
[[nodiscard]] inline double sinhCertified(double x) noexcept
{
    return rgsafemath_sinh_certified(x);
}

/// @brief Certified hyperbolic cosine `cosh(x)` (`0.502 ULP`).
[[nodiscard]] inline double coshCertified(double x) noexcept
{
    return rgsafemath_cosh_certified(x);
}

/// @brief Certified hyperbolic tangent `tanh(x)` (`0.501 ULP`).
[[nodiscard]] inline double tanhCertified(double x) noexcept
{
    return rgsafemath_tanh_certified(x);
}

/// @brief Certified `(sinh(x), cosh(x))` pair from one exponential evaluation.
[[nodiscard]] inline std::pair<double, double> sinhcoshCertified(
    double x) noexcept
{
    double s = 0.0;
    double c = 0.0;
    rgsafemath_sinhcosh(x, &s, &c);
    return {s, c};
}

/// @brief Certified inverse hyperbolic sine `asinh(x)` (`0.501 ULP`).
[[nodiscard]] inline double asinhCertified(double x) noexcept
{
    return rgsafemath_asinh_certified(x);
}

/// @brief Certified inverse hyperbolic cosine `acosh(x)` (`0.501 ULP`).
[[nodiscard]] inline double acoshCertified(double x) noexcept
{
    return rgsafemath_acosh_certified(x);
}

/// @brief Certified inverse hyperbolic tangent `atanh(x)` (`0.501 ULP`).
[[nodiscard]] inline double atanhCertified(double x) noexcept
{
    return rgsafemath_atanh_certified(x);
}

/// @brief Certified power `x^y` with C99 special-value handling (`0.501 ULP`).
[[nodiscard]] inline double powCertified(double x, double y) noexcept
{
    return rgsafemath_pow_certified(x, y);
}

/// @brief Certified overflow- and underflow-free `sqrt(x^2 + y^2)`
/// (`0.501 ULP`).
[[nodiscard]] inline double hypotCertified(double x, double y) noexcept
{
    return rgsafemath_hypot_certified(x, y);
}

/// @brief Certified cube root `cbrt(x)` (`0.501 ULP`).
[[nodiscard]] inline double cbrtCertified(double x) noexcept
{
    return rgsafemath_cbrt_certified(x);
}

/// @brief Certified log-gamma `ln|Gamma(x)|` over all real `x`.
[[nodiscard]] inline double lnGammaCertified(double x) noexcept
{
    return rgsafemath_ln_gamma_certified(x);
}

/// @brief Certified standard normal cumulative distribution function `Phi(x)`.
[[nodiscard]] inline double normalCdfCertified(double x) noexcept
{
    return rgsafemath_normal_cdf_certified(x);
}

/// @brief Certified standard normal survival function `1 - Phi(x)`.
[[nodiscard]] inline double normalSfCertified(double x) noexcept
{
    return rgsafemath_normal_sf_certified(x);
}

/// @brief Certified standard normal probability density function `phi(x)`.
[[nodiscard]] inline double normalPdfCertified(double x) noexcept
{
    return rgsafemath_normal_pdf_certified(x);
}

/// @brief Certified standard normal quantile `Phi^{-1}(p)`.
[[nodiscard]] inline double normalQuantileCertified(double p) noexcept
{
    return rgsafemath_normal_quantile_certified(p);
}

/// @brief Certified standard normal inverse survival function `Phi^{-1}(1 -
/// q)`.
[[nodiscard]] inline double normalIsfCertified(double q) noexcept
{
    return rgsafemath_normal_isf_certified(q);
}

/// @brief Certified log-beta `ln B(a, b)` for `a, b >= 0`.
[[nodiscard]] inline double lnBetaCertified(double a, double b) noexcept
{
    return rgsafemath_ln_beta_certified(a, b);
}

/// @brief Certified regularized incomplete beta tails `(I_x(a, b), I_y(b, a))`
/// with `y = 1 - x`, keeping full precision in both tails.
[[nodiscard]] inline std::pair<double, double> betaIncCertified(
    double a, double b, double x, double y) noexcept
{
    double lower = 0.0;
    double upper = 0.0;
    rgsafemath_beta_inc_certified(a, b, x, y, &lower, &upper);
    return {lower, upper};
}

/// @brief Certified beta distribution quantile `(x, 1 - x)` satisfying
/// `I_x(a, b) = p` with `q = 1 - p`.
[[nodiscard]] inline std::pair<double, double> betaQuantileCertified(
    double a, double b, double p, double q) noexcept
{
    double x = 0.0;
    double y = 0.0;
    rgsafemath_beta_quantile_certified(a, b, p, q, &x, &y);
    return {x, y};
}

/// @brief Certified regularized incomplete gamma tails `(P(a, x), Q(a, x))`.
[[nodiscard]] inline std::pair<double, double> gammaIncCertified(
    double a, double x) noexcept
{
    double lower = 0.0;
    double upper = 0.0;
    rgsafemath_gamma_inc_certified(a, x, &lower, &upper);
    return {lower, upper};
}

/// @brief Certified Student-t survival function `P(T_nu > t)` for `nu > 0`.
[[nodiscard]] inline double studentTSfCertified(double t, double nu) noexcept
{
    return rgsafemath_student_t_sf_certified(t, nu);
}

/// @brief Certified Student-t cumulative distribution function `P(T_nu <= t)`
/// for `nu > 0`.
[[nodiscard]] inline double studentTCdfCertified(double t, double nu) noexcept
{
    return rgsafemath_student_t_cdf_certified(t, nu);
}

/// @brief Certified Student-t quantile `F_nu^{-1}(p)` for `nu > 0`.
[[nodiscard]] inline double studentTQuantileCertified(double p,
                                                      double nu) noexcept
{
    return rgsafemath_student_t_quantile_certified(p, nu);
}

/// @brief Harmonic bead phase deficit `u/2 - N * asinh(u/(2N))`, accurate to
/// rounding for every `u`.
///
/// With `x = u/(2N)` and `t = asinh(x)` the deficit is `N * (sinh(t) - t)`.
/// The Maclaurin series of the hyperbolic sine (NIST Digital Library of
/// Mathematical Functions, 4.33.1) gives `t^3/3! + t^5/5! + ...` for the
/// bracket. Its terms share one sign, while the subtraction `x - asinh(x)`
/// loses a factor `6/x^2`. For `|x| <= 1` the terms up to `t^17/17!` leave
/// out less than 1e-17 of the sum. For larger `|x|` the subtraction amplifies
/// the error of `asinh` by at most 7.5.
[[nodiscard]] inline double harmonicPhaseDeficit(double u, int beads) noexcept
{
    if (beads <= 0 || !std::isfinite(u)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double N = static_cast<double>(beads);
    const double x = u / (2.0 * N);
    const double t = std::asinh(x);
    if (std::abs(x) > 1.0) return N * (x - t);
    const double t2 = t * t;
    double sum = 1.0;
    for (int k = 7; k >= 1; --k) {
        sum = 1.0 + sum * t2 / ((2.0 * k + 2.0) * (2.0 * k + 3.0));
    }
    return N * t * t2 * sum / 6.0;
}

/// @brief Compensated summation (Ogita-Rump-Oishi Sum2).
inline double sum2(const double* data, std::size_t n) noexcept
{
    return rgsafemath::sum2(data, n);
}

/// @brief Compensated inner product (Ogita-Rump-Oishi Dot2 via FMA TwoProd).
inline double dot2(const double* a, const double* b, std::size_t n) noexcept
{
    return rgsafemath::dot2(a, b, n);
}

namespace detail {
namespace reproducible = ::rgsafemath;
}  // namespace detail

/// @brief Sum binary64 terms exactly and round once, independent of order.
[[nodiscard]] inline double reproSum(const double* data, std::size_t n) noexcept
{
    return detail::reproducible::repro_sum(data, n);
}

/// @brief Rank- and permutation-invariant reproducible inner product.
[[nodiscard]] inline double reproDot(const double* a, const double* b,
                                     std::size_t n) noexcept
{
    return detail::reproducible::repro_dot(a, b, n);
}

/// @brief Rump-Ogita-Oishi faithful accurate summation (`FastAccSum`).
[[nodiscard]] inline double fastAccSum(const double* data,
                                       std::size_t n) noexcept
{
    return rgsafemath_fast_acc_sum(data, n);
}

/// @brief Exact sign of the real sum of `data[0..n)` (`-1`, `0`, or `+1`).
[[nodiscard]] inline std::int8_t exactSumSign(const double* data,
                                              std::size_t n) noexcept
{
    return rgsafemath_exact_sum_sign(data, n);
}

/// @brief Blanchard-Higham-Mary blocked compensated summation (`FABsum`).
[[nodiscard]] inline double fabSum(const double* data, std::size_t n,
                                   std::size_t block_size = 64) noexcept
{
    return rgsafemath_fab_sum(data, n, block_size);
}

/// @brief Welford single-pass population mean and variance (`var_pop = M2 /
/// n`).
[[nodiscard]] inline WelfordResult welfordVariancePop(const double* data,
                                                      std::size_t n) noexcept
{
    if (data == nullptr || n == 0) return {0.0, 0.0};
    WelfordResult out{};
    (void)rgsafemath_welford_variance_pop(data, n, &out.mean, &out.variance);
    return out;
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
    OzakiDotResult out{};
    (void)rgsafemath_ozaki2_dot(x, y, n, &out.value, &out.error_bound);
    return out;
}

/// @brief Kahan cancellation-free real roots of `a*x^2 + b*x + c = 0`, ordered
/// `r_min <= r_max`. Empty when there are no real roots.
inline std::optional<std::pair<double, double>> solveQuadraticReal(
    double a, double b, double c) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    double r1 = 0.0;
    double r2 = 0.0;
    if (rgsafemath_solve_quadratic_real(a, b, c, &r1, &r2) != RGSAFEMATH_OK) {
        return std::nullopt;
    }
    // Canonicalize -0.0 roots from -b/a when b == 0 and c == -0.0.
    if (r1 == 0.0) r1 = 0.0;
    if (r2 == 0.0) r2 = 0.0;
    return std::optional<std::pair<double, double>>{std::in_place, r1, r2};
}

/// @brief Overflow-safe Givens rotation `(c, s, r)` (Anderson, ACM TOMS 2017).
[[nodiscard]] inline GivensRotation safeGivens(double f, double g) noexcept
{
    if (std::isnan(f) || std::isnan(g)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan, nan};
    }
    GivensRotation out{};
    (void)rgsafemath_safe_givens(f, g, &out.c, &out.s, &out.r);
    return out;
}

/// @brief Compensated Horner polynomial evaluation (descending powers).
inline double compHorner(const double* coeffs, std::size_t n_coeffs,
                         double x) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (coeffs == nullptr || n_coeffs == 0) return 0.0;
    return rgsafemath_comp_horner(coeffs, n_coeffs, x);
}

/// @brief Compensated Clenshaw evaluation of `sum_{k=0}^{n-1} coeffs[k]
/// T_k(x)`.
[[nodiscard]] inline ClenshawResult compClenshaw(const double* coeffs,
                                                 std::size_t n,
                                                 double x) noexcept
{
    if (coeffs == nullptr || n == 0) return {0.0, 0.0};
    ClenshawResult out{};
    out.value = rgsafemath_comp_clenshaw(coeffs, n, x, &out.error_bound);
    return out;
}

/// @brief Two-pass DGKS reorthogonalized Modified Gram-Schmidt on a
/// column-major `Eigen::MatrixXd` in place. Returns the numerical rank.
inline std::size_t mgs2Reorthogonalize(Eigen::MatrixXd& q) noexcept
{
    if (q.rows() == 0 || q.cols() == 0) return 0;
    return rgsafemath_mgs2_reorthogonalize(q.data(),
                                           static_cast<std::size_t>(q.rows()),
                                           static_cast<std::size_t>(q.cols()));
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
    if (rgsafemath_ruiz_equilibrate_cm(
            a.data(), static_cast<std::size_t>(m), static_cast<std::size_t>(n),
            max_iters, tol, dr.data(), dc.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ruiz_equilibrate_cm failed");
    }
}

/// @brief Batched SIMD certified `exp(xs[i])`.
inline void expSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    rgsafemath::exp_certified_slice(xs, out, n);
}

/// @brief Batched SIMD certified `erfcx(xs[i])`.
inline void erfcxSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    rgsafemath::erfcx_certified_slice(xs, out, n);
}

/// @brief Batched SIMD certified `sin(pi * xs[i])`.
inline void sinpiSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    rgsafemath::sinpi_certified_slice(xs, out, n);
}

/// @brief Batched SIMD certified `cos(pi * xs[i])`.
inline void cospiSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    rgsafemath::cospi_certified_slice(xs, out, n);
}

/// @brief Batched SIMD certified `(sin(pi * xs[i]), cos(pi * xs[i]))`.
inline void sincospiSlice(const double* xs, std::size_t n, double* s_out,
                          double* c_out)
{
    if (n == 0) return;
    rgsafemath::sincospi_certified_slice(xs, n, s_out, c_out);
}

/// @brief Batched SIMD certified `ln(xs[i])`.
inline void lnSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_ln_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ln_slice failed");
    }
}

/// @brief Batched SIMD fast logarithm matching the bits of `lnFast`.
inline void lnFastSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_ln_fast_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ln_fast_slice failed");
    }
}

/// @brief Batched SIMD certified `ln(1 + xs[i])`.
inline void ln1pSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_ln1p_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ln1p_slice failed");
    }
}

/// @brief Batched SIMD certified `exp(xs[i]) - 1`.
inline void expm1Slice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_expm1_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_expm1_slice failed");
    }
}

/// @brief Batched SIMD certified `erf(xs[i])`.
inline void erfSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_erf_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_erf_slice failed");
    }
}

/// @brief Batched SIMD certified `erfc(xs[i])`.
inline void erfcSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_erfc_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_erfc_slice failed");
    }
}

/// @brief Batched SIMD certified `d/dx erfcx(xs[i])`.
inline void erfcxDerivSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_erfcx_deriv_certified_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument(
            "rgsafemath_erfcx_deriv_certified_slice failed");
    }
}

/// @brief Batched SIMD certified `atan(xs[i])`.
inline void atanSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_atan_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_atan_slice failed");
    }
}

/// @brief Batched SIMD certified `atan2(ys[i], xs[i])`.
inline void atan2Slice(const double* ys, const double* xs, double* out,
                       std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_atan2_slice(ys, xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_atan2_slice failed");
    }
}

/// @brief Batched SIMD certified `sin(xs[i])`.
inline void sinSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_sin_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_sin_slice failed");
    }
}

/// @brief Batched SIMD certified `cos(xs[i])`.
inline void cosSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_cos_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_cos_slice failed");
    }
}

/// @brief Batched SIMD certified `(sin(xs[i]), cos(xs[i]))`.
inline void sincosSlice(const double* xs, std::size_t n, double* s_out,
                        double* c_out)
{
    if (n == 0) return;
    if (xs == nullptr || (s_out != nullptr && s_out == c_out)) {
        throw std::invalid_argument("safemath::sincosSlice invalid arguments");
    }
    rgsafemath_sincos_slice(xs, n, s_out, c_out);
}

/// @brief Batched SIMD certified `sinh(xs[i])`.
inline void sinhSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_sinh_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_sinh_slice failed");
    }
}

/// @brief Batched SIMD certified `cosh(xs[i])`.
inline void coshSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_cosh_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_cosh_slice failed");
    }
}

/// @brief Batched SIMD certified `(sinh(xs[i]), cosh(xs[i]))`.
inline void sinhcoshSlice(const double* xs, std::size_t n, double* s_out,
                          double* c_out)
{
    if (n == 0) return;
    if (xs == nullptr || (s_out != nullptr && s_out == c_out)) {
        throw std::invalid_argument(
            "safemath::sinhcoshSlice invalid arguments");
    }
    rgsafemath_sinhcosh_slice(xs, n, s_out, c_out);
}

/// @brief Batched SIMD certified `tanh(xs[i])`.
inline void tanhSlice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    if (rgsafemath_tanh_slice(xs, out, n) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_tanh_slice failed");
    }
}

/// @brief Overflow-free, shifted log-sum-exp (`Blanchard-Higham-Higham 2021`).
[[nodiscard]] inline double logSumExp(const double* data,
                                      std::size_t n) noexcept
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (data == nullptr || n == 0) {
        return -std::numeric_limits<double>::infinity();
    }
    return rgsafemath::log_sum_exp_certified(data, n);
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
    rgsafemath::phi1_certified_slice(xs, out, n);
}

/// @brief Batched SIMD certified `phi_2(xs[i]) = (exp(xs[i]) - 1 - xs[i]) /
/// xs[i]^2`.
inline void phi2Slice(const double* xs, double* out, std::size_t n)
{
    if (n == 0) return;
    rgsafemath::phi2_certified_slice(xs, out, n);
}

/// @brief K-fold compensated summation (Ogita-Rump-Oishi SumK).
[[nodiscard]] inline double sumK(const double* data, std::size_t n,
                                 std::size_t k) noexcept
{
    return rgsafemath_sum_k(data, n, k);
}

/// @brief K-fold compensated inner product (Ogita-Rump-Oishi DotK).
[[nodiscard]] inline double dotK(const double* a, const double* b,
                                 std::size_t n, std::size_t k) noexcept
{
    return rgsafemath_dot_k(a, b, n, k);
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
    const std::vector<double> angles = rgsafemath::subspace_angles_rad(
        q_a.data(), q_b.data(), static_cast<std::size_t>(q_a.rows()),
        static_cast<std::size_t>(q_a.cols()),
        static_cast<std::size_t>(q_b.cols()));
    return Eigen::Map<const Eigen::VectorXd>(
        angles.data(), static_cast<Eigen::Index>(angles.size()));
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
    if (rgsafemath_gemv_dot2_cm(a.data(), static_cast<std::size_t>(m),
                                static_cast<std::size_t>(k), x.data(),
                                out.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_gemv_dot2_cm failed");
    }
    return out;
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
    Eigen::MatrixXd out(m, n);
    if (rgsafemath_gemm_dot2_cm(a.data(), b.data(), static_cast<std::size_t>(m),
                                static_cast<std::size_t>(k),
                                static_cast<std::size_t>(n),
                                out.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_gemm_dot2_cm failed");
    }
    return out;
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
    Eigen::MatrixXd val(m, n);
    Eigen::MatrixXd err(m, n);
    if (rgsafemath_ozaki2_gemm_cm(
            a.data(), b.data(), static_cast<std::size_t>(m),
            static_cast<std::size_t>(k), static_cast<std::size_t>(n),
            val.data(), err.data()) != RGSAFEMATH_OK) {
        throw std::invalid_argument("rgsafemath_ozaki2_gemm_cm failed");
    }
    return {std::move(val), std::move(err)};
}

/// @brief Exact streaming reduction over the full binary64 product range.
class ReproAccumulator {
public:
    void add(double x) noexcept
    {
        acc_.add(x);
    }

    void addSlice(const double* xs, std::size_t n) noexcept
    {
        if (xs && n) acc_.add_slice(xs, n);
    }

    void addProd(double a, double b) noexcept
    {
        acc_.add_prod(a, b);
    }

    void merge(const ReproAccumulator& other) noexcept
    {
        acc_.merge(other.acc_);
    }

    [[nodiscard]] double finalize() const noexcept
    {
        return acc_.finalize();
    }

private:
    // The C ABI accumulator spans single values. A streamed product
    // needs both exponent tails until all partitions have merged.
    ::rgsafemath::portable::ReproAcc acc_;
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
inline bool softmaxWeights(const double* log_weights, std::size_t n,
                           double* out_weights) noexcept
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
        out_weights[i] = log_weights[i] - max_lw;
    }
    rgsafemath_exp_array(out_weights, out_weights, n);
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

/// @brief Status codes shared with rgsafemath v0.26.0 (`RGSAFEMATH_ERR_*`).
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
/// finite inputs inside rgsafemath.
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
/// The C API reports only a status. An unknown index is represented by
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

namespace detail {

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

}  // namespace detail

/// @brief Read sysfs/CPUID topology. Falls back to compile-time CPU counts
/// when sysfs is absent. Does not call hwloc.
[[nodiscard]] inline HardwareTopology hardwareTopology()
{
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
}

/// @brief Restore the cold-start dispatcher prior (Bayesian LCB, beta 0.25).
inline void dispatcherReset() noexcept
{
    rgsafemath_dispatcher_reset();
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
    if (rgsafemath_dispatcher_set_policy(code, beta) != RGSAFEMATH_OK) {
        return false;
    }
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
/// Owns a dyadic tree in an `rgsafemath_ordered_t`. Thus a length-2 node
/// matches IEEE `a+b` / `a*b` / `a-b` and fragments merge independently of
/// insertion order.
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
        rgsafemath_ordered_t* handle = rgsafemath_ordered_new(
            stream, length, static_cast<std::uint8_t>(op));
        if (handle == nullptr) return std::nullopt;
        OrderedReduction out;
        out.handle_ = handle;
        return out;
    }

    [[nodiscard]] std::int32_t push(std::uint64_t index, double value)
    {
        return pushBits(index, detail::bitsOf(value));
    }

    [[nodiscard]] std::int32_t pushBits(std::uint64_t index, std::uint64_t bits)
    {
        if (handle_ == nullptr) return kOrderedInvalid;
        return rgsafemath_ordered_push_bits(handle_, index, bits);
    }

    [[nodiscard]] std::int32_t pushSpan(std::uint64_t start, const double* data,
                                        std::size_t n)
    {
        if (handle_ == nullptr) return kOrderedInvalid;
        if (n == 0) return kStatusOk;
        if (data == nullptr) return kOrderedInvalid;
        std::vector<std::uint64_t> raw(n);
        for (std::size_t i = 0; i < n; ++i)
            raw[i] = detail::bitsOf(data[i]);
        return rgsafemath_ordered_push_span_bits(handle_, start, raw.data(), n);
    }

    /// @brief Merge `other` into `*this`. On error `*this` is unchanged.
    [[nodiscard]] std::int32_t merge(const OrderedReduction& other)
    {
        if (handle_ == nullptr || other.handle_ == nullptr) {
            return kOrderedInvalid;
        }
        return rgsafemath_ordered_merge(handle_, other.handle_);
    }

    [[nodiscard]] std::optional<double> finish() const
    {
        if (handle_ == nullptr) return std::nullopt;
        std::uint64_t bits = 0;
        if (rgsafemath_ordered_finish_bits(handle_, &bits) != 0) {
            return std::nullopt;
        }
        return detail::doubleFromBits(bits);
    }

    [[nodiscard]] std::size_t blockCount() const
    {
        return 0;
    }

    [[nodiscard]] std::optional<std::vector<std::uint8_t>> toWire() const
    {
        if (handle_ == nullptr) return std::nullopt;
        const std::size_t bytes = rgsafemath_ordered_wire_size(handle_);
        std::vector<std::uint8_t> out(bytes);
        if (rgsafemath_ordered_write_wire(handle_, out.data(), bytes) != 0) {
            return std::nullopt;
        }
        return out;
    }

    [[nodiscard]] static std::optional<OrderedReduction> fromWire(
        const std::uint8_t* data, std::size_t n)
    {
        if (data == nullptr && n != 0) return std::nullopt;
        rgsafemath_ordered_t* handle = rgsafemath_ordered_from_wire(data, n);
        if (handle == nullptr) return std::nullopt;
        OrderedReduction out;
        out.handle_ = handle;
        return out;
    }

private:
    OrderedReduction() = default;

    void release() noexcept
    {
        if (handle_ != nullptr) {
            rgsafemath_ordered_free(handle_);
            handle_ = nullptr;
        }
    }

    void moveFrom(OrderedReduction& other) noexcept
    {
        handle_ = other.handle_;
        other.handle_ = nullptr;
    }

    rgsafemath_ordered_t* handle_ = nullptr;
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
/// length `m`. Delegates to `rgsafemath_sym_gev_exact_residual_cm` for
/// column-major matrices.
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
    const std::int32_t rc = rgsafemath_sym_gev_exact_residual_cm(
        a.data(), b.data(), x.data(), lambda.data(),
        static_cast<std::size_t>(n), static_cast<std::size_t>(m), out.data());
    detail::throwGevStatus(rc, "safemath::symGevExactResidual failed");
    return out;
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
    const std::int32_t rc = rgsafemath_sym_gev_exact_rayleigh(
        a.data(), b.data(), x.data(), static_cast<std::size_t>(n), &out.lambda,
        &out.xax, &out.xbx);
    detail::throwGevStatus(rc, "safemath::symGevExactRayleigh failed");
    return out;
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
    double orth_err = 0.0;
    const std::int32_t rc = rgsafemath_sym_gev_b_orthonormalize_cm(
        b.data(), x.data(), static_cast<std::size_t>(n),
        static_cast<std::size_t>(m), &orth_err);
    detail::throwGevStatus(rc, "safemath::symGevBOrthonormalize failed");
    return orth_err;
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
    const std::int32_t rc = rgsafemath_sym_gev_subset_refine_cm(
        a.data(), b.data(), x.data(), lambda.data(),
        static_cast<std::size_t>(n), static_cast<std::size_t>(m), max_iters,
        tol, out.weyl_eig_bounds.data(), out.kato_temple_bounds.data(),
        &out.max_rel_residual, &out.iters_used);
    detail::throwGevStatus(rc, "safemath::symGevSubsetRefine failed");
    return out;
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
    const std::int32_t rc = rgsafemath_sym_gev_subset_refine_block2_cm(
        a.data(), s11.data(), l11.data(), d_scale.data(), x.data(),
        lambda.data(), static_cast<std::size_t>(nb),
        static_cast<std::size_t>(m), max_iters, tol, out.weyl_eig_bounds.data(),
        out.kato_temple_bounds.data(), &out.max_rel_residual, &out.iters_used);
    detail::throwGevStatus(rc, "safemath::symGevSubsetRefineBlock2 failed");
    return out;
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
    const std::int32_t rc = rgsafemath_ogita_aishima_sygev_refine_cm(
        a.data(), b.data(), x.data(), lambda.data(),
        static_cast<std::size_t>(n), max_iters, tol, out.weyl_eig_bounds.data(),
        out.kato_temple_bounds.data(), &out.max_rel_residual, &out.iters_used);
    detail::throwGevStatus(rc, "safemath::ogitaAishimaSygevRefine failed");
    return out;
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
    const std::int32_t rc = rgsafemath_spd_solve_refine_cm(
        a.data(), b.data(), x.data(), static_cast<std::size_t>(n),
        static_cast<std::size_t>(nrhs), max_iters, tol, &out.max_backward_err,
        &out.iters_used);
    detail::throwGevStatus(rc, "safemath::spdSolveRefine failed");
    return out;
}

/// @brief Exact binary64 division threshold inversion: smallest binary64 `x`
/// such that `x / divisor >= bound` in round-to-nearest-even arithmetic.
[[nodiscard]] inline double divisionCutoffGe(double bound,
                                             double divisor) noexcept
{
    return rgsafemath_division_cutoff_ge(bound, divisor);
}

/// @brief Exact full-range 3D affine squared-norm predicate comparing
/// `||q - p + sum_j s[j] * h[:, j]||_2^2` against `radius^2`.
///
/// `h_col_major` stores a column-major 3x3 lattice matrix. Returns `-1` (`<`),
/// `0` (`==`), or `+1` (`>`).
[[nodiscard]] inline int affineNormSqCmp(const double* p, const double* q,
                                         const double* h_col_major,
                                         const std::int32_t* s, double radius)
{
    std::int32_t cmp = 0;
    const std::int32_t rc =
        rgsafemath_affine_norm_sq_cmp(p, q, h_col_major, s, radius, &cmp);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::affineNormSqCmp invalid input");
    }
    return static_cast<int>(cmp);
}

/// @brief Eigen 3D overload for `affineNormSqCmp`.
[[nodiscard]] inline int affineNormSqCmp(const Eigen::Vector3d& p,
                                         const Eigen::Vector3d& q,
                                         const Eigen::Matrix3d& h,
                                         const Eigen::Vector3i& s,
                                         double radius)
{
    const std::array<std::int32_t, 3> shift = {static_cast<std::int32_t>(s[0]),
                                               static_cast<std::int32_t>(s[1]),
                                               static_cast<std::int32_t>(s[2])};
    return affineNormSqCmp(p.data(), q.data(), h.data(), shift.data(), radius);
}

/// @brief Exact single-rounding weighted inner product `sum_i w[i] * a[i] *
/// b[i]`.
[[nodiscard]] inline double exactWeightedDot(const double* a, const double* b,
                                             const double* w, std::size_t n)
{
    double out = 0.0;
    const std::int32_t rc = rgsafemath_exact_weighted_dot(a, b, w, n, &out);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::exactWeightedDot invalid input");
    }
    return out;
}

/// @brief Eigen VectorXd overload for `exactWeightedDot`.
[[nodiscard]] inline double exactWeightedDot(const Eigen::VectorXd& a,
                                             const Eigen::VectorXd& b,
                                             const Eigen::VectorXd& w)
{
    if (a.size() != b.size() || a.size() != w.size()) {
        throw std::invalid_argument("safemath::exactWeightedDot size mismatch");
    }
    const auto n = static_cast<std::size_t>(a.size());
    return exactWeightedDot(n == 0 ? nullptr : a.data(),
                            n == 0 ? nullptr : b.data(),
                            n == 0 ? nullptr : w.data(), n);
}

/// @brief Third-order certified scalar enclosure for `ln det(I + E)` from
/// trace/square-trace moment intervals and spectral bound `rho < 1`.
///
/// Returns `std::nullopt` when inputs lie outside the valid enclosure domain.
[[nodiscard]] inline std::optional<CertifiedInterval> logdetMomentBounds(
    double trace_lo, double trace_hi, double sq_lo, double sq_hi, double rho)
{
    CertifiedInterval iv{};
    const std::int32_t rc = rgsafemath_logdet_moment_bounds(
        trace_lo, trace_hi, sq_lo, sq_hi, rho, &iv.lo, &iv.hi);
    if (rc == RGSAFEMATH_ERR_RANGE) return std::nullopt;
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::logdetMomentBounds failed");
    }
    return iv;
}

/// @brief Jointly certified enclosures `[lo[j], hi[j]]` for
/// `F_j(x) = (-1)^j erfcx^(j)(x)`, `j = 0..=max_order`, for `x >= 0` and
/// `max_order <= 64`.
[[nodiscard]] inline ErfcxMomentsResult erfcxMomentsCertified(
    double x, std::size_t max_order)
{
    ErfcxMomentsResult res;
    res.lo.resize(max_order + 1);
    res.hi.resize(max_order + 1);
    const std::int32_t rc = rgsafemath_erfcx_moments_certified(
        x, max_order, res.lo.data(), res.hi.data(), &res.method);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument(
            "safemath::erfcxMomentsCertified invalid input");
    }
    return res;
}

/// @brief Certified enclosure of the asymptotic gap
/// `erfcx(x) - 1 / (sqrt(pi) * x) < 0` for `x > 0`.
[[nodiscard]] inline ErfcxGapResult erfcxGapCertified(double x)
{
    ErfcxGapResult res;
    const std::int32_t rc = rgsafemath_erfcx_gap_certified(
        x, &res.interval.lo, &res.interval.hi, &res.method);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument(
            "safemath::erfcxGapCertified invalid input");
    }
    return res;
}

/// @brief Outward row-wise 1-norm upper bounds `out[i] >= sum_j |A[i, j]|` for
/// column-major `a`.
[[nodiscard]] inline Eigen::VectorXd rowAbsUpperCm(const Eigen::MatrixXd& a)
{
    const auto m = static_cast<std::size_t>(a.rows());
    const auto k = static_cast<std::size_t>(a.cols());
    Eigen::VectorXd out(a.rows());
    if (m == 0) return out;
    const std::int32_t rc = rgsafemath_row_abs_upper_cm(
        m, k, k == 0 ? nullptr : a.data(), out.data());
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::rowAbsUpperCm failed");
    }
    return out;
}

/// @brief Sequential FMA residual `r_out = c - a * b` (column-major) and
/// outward entrywise error radii `e_out` using precomputed `row_abs` bounds
/// (`row_abs[i] >= sum_j abs(a(i, j))`).
inline void fmaResidualBoundCm(const Eigen::MatrixXd& a,
                               const Eigen::MatrixXd& b,
                               const Eigen::MatrixXd& c,
                               const Eigen::VectorXd& row_abs,
                               Eigen::MatrixXd& r_out, Eigen::MatrixXd& e_out)
{
    if (a.cols() != b.rows() || a.rows() != c.rows() || b.cols() != c.cols() ||
        row_abs.size() != a.rows()) {
        throw std::invalid_argument("safemath::fmaResidualBoundCm shape error");
    }
    if (&r_out == &e_out) {
        throw std::invalid_argument(
            "safemath::fmaResidualBoundCm aliased outputs");
    }
    const auto m = static_cast<std::size_t>(a.rows());
    const auto k = static_cast<std::size_t>(a.cols());
    const auto n = static_cast<std::size_t>(b.cols());
    r_out.resize(c.rows(), c.cols());
    e_out.resize(c.rows(), c.cols());
    const std::int32_t rc = rgsafemath_fma_residual_bound_cm(
        m, k, n, m == 0 || k == 0 ? nullptr : a.data(),
        k == 0 || n == 0 ? nullptr : b.data(),
        m == 0 || n == 0 ? nullptr : c.data(),
        m == 0 ? nullptr : row_abs.data(),
        m == 0 || n == 0 ? nullptr : r_out.data(),
        m == 0 || n == 0 ? nullptr : e_out.data());
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::fmaResidualBoundCm failed");
    }
}

/// @brief Certify `||I - A Z||_inf < 1` for row-major `n x n` matrices `a` and
/// `z`, returning outward bounds on `||I - A Z||_inf`, `||Z||_inf`, and
/// `||A^{-1} - Z||_inf`.
///
/// Returns `std::nullopt` when contraction `||I - A Z||_inf < 1` is not
/// certified or overflows.
[[nodiscard]] inline std::optional<InverseResidualBound>
inverseResidualBoundRowMajor(std::size_t n, const double* a, const double* z)
{
    InverseResidualBound out{};
    const std::int32_t rc = rgsafemath_inverse_residual_bound(
        n, a, z, &out.r_inf, &out.z_inf, &out.inv_error);
    if (rc == RGSAFEMATH_ERR_NOT_CONVERGED || rc == RGSAFEMATH_ERR_RANGE) {
        return std::nullopt;
    }
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument(
            "safemath::inverseResidualBoundRowMajor invalid input");
    }
    return out;
}

/// @brief Certify `||I - A Z||_inf < 1` for square column-major Eigen matrices
/// `a` and `z`.
[[nodiscard]] inline std::optional<InverseResidualBound> inverseResidualBound(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& z)
{
    if (a.rows() != a.cols() || z.rows() != a.rows() || z.cols() != a.cols()) {
        throw std::invalid_argument(
            "safemath::inverseResidualBound shape mismatch");
    }
    const auto n = static_cast<std::size_t>(a.rows());
    if (n == 0) return inverseResidualBoundRowMajor(0, nullptr, nullptr);
    const std::vector<double> a_rm = detail::rowMajor(a);
    const std::vector<double> z_rm = detail::rowMajor(z);
    return inverseResidualBoundRowMajor(n, a_rm.data(), z_rm.data());
}

/// @brief Owned Cholesky factor `L` of `A + shift * I` from rgsafemath.
using SpdFactor = ::rgsafemath::SpdFactor;

/// @brief Certify that `a + shift * I` is symmetric positive definite from its
/// lower triangle. Returning `false` makes no negative statement.
[[nodiscard]] inline bool provesPositiveDefinite(const Eigen::MatrixXd& a,
                                                 double shift = 0.0)
{
    if (a.rows() != a.cols()) {
        throw std::invalid_argument(
            "safemath::provesPositiveDefinite non-square matrix");
    }
    const auto n = static_cast<std::size_t>(a.rows());
    std::int32_t proved = 0;
    const std::int32_t rc = rgsafemath_proves_positive_definite(
        n == 0 ? nullptr : a.data(), n, RGSAFEMATH_ORDER_COL_MAJOR, shift,
        &proved);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::provesPositiveDefinite failed");
    }
    return proved == 1;
}

/// @brief Outcome of a certified solve or query certificate from rgsafemath.
using SolveStatus = ::rgsafemath::SolveStatus;

/// @brief Options controlling adaptive correctly-rounded SPD query refinement.
using AdaptiveQueryOptions = ::rgsafemath::AdaptiveQueryOptions;

/// @brief Diagnostics from one adaptive correctly-rounded SPD query solve.
using AdaptiveQueryStats = ::rgsafemath::AdaptiveQueryStats;

/// @brief Certify that `a - diag(floor)` is strictly symmetric positive
/// definite from the lower triangle of `a`. Returning `false` makes no
/// negative statement.
[[nodiscard]] inline bool provesNoiseFloor(const Eigen::MatrixXd& a,
                                           const Eigen::VectorXd& floor)
{
    if (a.rows() != a.cols() || floor.size() != a.rows()) {
        throw std::invalid_argument(
            "safemath::provesNoiseFloor shape mismatch");
    }
    const auto n = static_cast<std::size_t>(a.rows());
    std::int32_t proved = 0;
    const std::int32_t rc = rgsafemath_proves_noise_floor(
        n == 0 ? nullptr : a.data(), n, RGSAFEMATH_ORDER_COL_MAJOR,
        n == 0 ? nullptr : floor.data(), &proved);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::provesNoiseFloor failed");
    }
    return proved == 1;
}

/// @brief Compute a twofold compensated residual `r = b - a * x` with rigorous
/// componentwise error radii `|r_i - (hi_i + lo_i)| <= radius_i`.
///
/// Only `SolveStatus::certified` modifies `hi`, `lo`, and `radius`.
template <class Rows = detail::SerialRows>
[[nodiscard]] inline SolveStatus compensatedSpdResidual(
    const Eigen::MatrixXd& a, const Eigen::VectorXd& b,
    const Eigen::VectorXd& x, Eigen::VectorXd& hi, Eigen::VectorXd& lo,
    Eigen::VectorXd& radius, Rows rows = {})
{
    if (a.rows() <= 0 || a.rows() != a.cols() || b.size() != a.rows() ||
        x.size() != a.rows()) {
        return SolveStatus::invalid_input;
    }
    const auto n = static_cast<std::size_t>(a.rows());
    Eigen::VectorXd hi_buf(a.rows());
    Eigen::VectorXd lo_buf(a.rows());
    Eigen::VectorXd rad_buf(a.rows());
    const SolveStatus status = ::rgsafemath::compensated_spd_residual_cm(
        std::span<const double>(a.data(), static_cast<std::size_t>(a.size())),
        n, std::span<const double>(b.data(), n),
        std::span<const double>(x.data(), n),
        std::span<double>(hi_buf.data(), n),
        std::span<double>(lo_buf.data(), n),
        std::span<double>(rad_buf.data(), n), std::move(rows));
    if (status == SolveStatus::certified) {
        hi = std::move(hi_buf);
        lo = std::move(lo_buf);
        radius = std::move(rad_buf);
    }
    return status;
}

/// @brief Certify nearest-even binary64 rounding of linear queries
/// `queries.col(j)^T a^{-1} b` under a positive scalar floor `a >= floor * I`.
///
/// `solve` replaces a length-`n` residual `std::span<double>` in place with an
/// approximate solution of `a * delta = r` and returns `true` on success. Only
/// `SolveStatus::certified` modifies `result`.
template <class Solve, class Rows = detail::SerialRows>
[[nodiscard]] inline SolveStatus roundedSpdQueries(
    const Eigen::MatrixXd& a, const Eigen::VectorXd& b,
    const Eigen::MatrixXd& queries, Eigen::VectorXd& result, double floor,
    Solve&& solve, AdaptiveQueryOptions options = {},
    AdaptiveQueryStats* stats = nullptr, Rows rows = {})
{
    if (a.rows() <= 0 || a.rows() != a.cols() || b.size() != a.rows() ||
        queries.rows() != a.rows() || queries.cols() <= 0) {
        if (stats != nullptr) {
            *stats = AdaptiveQueryStats{};
            stats->undecided = queries.cols() > 0
                                   ? static_cast<std::size_t>(queries.cols())
                                   : 0;
        }
        return SolveStatus::invalid_input;
    }
    const auto n = static_cast<std::size_t>(a.rows());
    const auto k = static_cast<std::size_t>(queries.cols());
    Eigen::VectorXd out(queries.cols());
    const SolveStatus status = ::rgsafemath::rounded_spd_queries_cm(
        std::span<const double>(a.data(), static_cast<std::size_t>(a.size())),
        n, std::span<const double>(b.data(), n),
        std::span<const double>(queries.data(),
                                static_cast<std::size_t>(queries.size())),
        std::span<double>(out.data(), k), floor, std::forward<Solve>(solve),
        options, stats, std::move(rows));
    if (status == SolveStatus::certified) result = std::move(out);
    return status;
}

/// @brief Certify nearest-even binary64 rounding of linear queries
/// `queries.col(j)^T a^{-1} b` under a positive diagonal floor
/// `a >= diag(diag_floor)`.
///
/// Preferred over `roundedSpdQueries` for heteroscedastic observation noise.
/// Only `SolveStatus::certified` modifies `result`.
template <class Solve, class Rows = detail::SerialRows>
[[nodiscard]] inline SolveStatus roundedSpdQueriesDiag(
    const Eigen::MatrixXd& a, const Eigen::VectorXd& b,
    const Eigen::MatrixXd& queries, Eigen::VectorXd& result,
    const Eigen::VectorXd& diag_floor, Solve&& solve,
    AdaptiveQueryOptions options = {}, AdaptiveQueryStats* stats = nullptr,
    Rows rows = {})
{
    if (a.rows() <= 0 || a.rows() != a.cols() || b.size() != a.rows() ||
        queries.rows() != a.rows() || queries.cols() <= 0 ||
        diag_floor.size() != a.rows()) {
        if (stats != nullptr) {
            *stats = AdaptiveQueryStats{};
            stats->undecided = queries.cols() > 0
                                   ? static_cast<std::size_t>(queries.cols())
                                   : 0;
        }
        return SolveStatus::invalid_input;
    }
    const auto n = static_cast<std::size_t>(a.rows());
    const auto k = static_cast<std::size_t>(queries.cols());
    Eigen::VectorXd out(queries.cols());
    const SolveStatus status = ::rgsafemath::rounded_spd_queries_diag_cm(
        std::span<const double>(a.data(), static_cast<std::size_t>(a.size())),
        n, std::span<const double>(b.data(), n),
        std::span<const double>(queries.data(),
                                static_cast<std::size_t>(queries.size())),
        std::span<double>(out.data(), k),
        std::span<const double>(diag_floor.data(), n),
        std::forward<Solve>(solve), options, stats, std::move(rows));
    if (status == SolveStatus::certified) result = std::move(out);
    return status;
}

/// @brief Certify nearest-even binary64 rounding of linear queries
/// `queries.col(j)^T a^{-1} b` from approximate primal `x` and dual solves
/// `dual_solves` using the sharp signed dual-residual contraction bound.
///
/// Only `SolveStatus::certified` modifies `result`.
template <class Rows = detail::SerialRows>
[[nodiscard]] inline SolveStatus certifySpdQueriesDual(
    const Eigen::MatrixXd& a, const Eigen::VectorXd& b,
    const Eigen::VectorXd& x, const Eigen::MatrixXd& queries,
    const Eigen::MatrixXd& dual_solves, Eigen::VectorXd& result, double floor,
    bool verify_floor = false, Rows rows = {})
{
    if (a.rows() <= 0 || a.rows() != a.cols() || b.size() != a.rows() ||
        x.size() != a.rows() || queries.rows() != a.rows() ||
        queries.cols() <= 0 || dual_solves.rows() != a.rows() ||
        dual_solves.cols() != queries.cols()) {
        return SolveStatus::invalid_input;
    }
    const auto n = static_cast<std::size_t>(a.rows());
    const auto k = static_cast<std::size_t>(queries.cols());
    Eigen::VectorXd out(queries.cols());
    const SolveStatus status = ::rgsafemath::certify_spd_queries_dual_cm(
        std::span<const double>(a.data(), static_cast<std::size_t>(a.size())),
        n, std::span<const double>(b.data(), n),
        std::span<const double>(x.data(), n),
        std::span<const double>(queries.data(),
                                static_cast<std::size_t>(queries.size())),
        std::span<const double>(dual_solves.data(),
                                static_cast<std::size_t>(dual_solves.size())),
        std::span<double>(out.data(), k), floor, verify_floor, std::move(rows));
    if (status == SolveStatus::certified) result = std::move(out);
    return status;
}

/// @brief Exact power-of-two equilibration factor for a maximum rate magnitude.
[[nodiscard]] inline double equilibratePow2(double max_rate) noexcept
{
    return rgsafemath_equilibrate_pow2(max_rate);
}

/// @brief Compensated Dot2 column-major triangular solve on `b` in place.
///
/// Solves `op(A) X = B` for triangular `a` (`n x n`) and right-hand side `b`
/// (`n x nrhs`), with optional `diag_override` replacing the diagonal of `a`
/// when `unit_diag` is `false`.
inline void trsmDot2Cm(bool upper, bool unit_diag, bool transpose,
                       bool sub_free, const Eigen::MatrixXd& a,
                       Eigen::MatrixXd& b,
                       const Eigen::VectorXd* diag_override = nullptr)
{
    const Eigen::Index n = a.rows();
    const Eigen::Index nrhs = b.cols();
    if (a.cols() != n || b.rows() != n ||
        (diag_override != nullptr && diag_override->size() != n)) {
        throw std::invalid_argument("safemath::trsmDot2Cm shape mismatch");
    }
    if (detail::matricesOverlap(a, b)) {
        throw std::invalid_argument("safemath::trsmDot2Cm aliased buffers");
    }
    if (n == 0 || nrhs == 0) return;
    const std::int32_t rc = rgsafemath_trsm_dot2_cm(
        upper ? 1u : 0u, unit_diag ? 1u : 0u, transpose ? 1u : 0u,
        sub_free ? 1u : 0u, a.data(), static_cast<std::size_t>(n),
        static_cast<std::size_t>(a.outerStride()),
        diag_override != nullptr ? diag_override->data() : nullptr, b.data(),
        static_cast<std::size_t>(nrhs),
        static_cast<std::size_t>(b.outerStride()));
    detail::throwGevStatus(rc, "safemath::trsmDot2Cm failed");
}

/// @brief Place full memory pages of `buf[0..n)` on the calling thread's NUMA
/// node without changing values. Returns true when placement succeeded.
[[nodiscard]] inline bool placeLocal(double* buf, std::size_t n) noexcept
{
    if (buf == nullptr || n == 0) return false;
    return rgsafemath_place_local(buf, n) == 1;
}

/// @brief Compensated CSR residual `out_r = b - A * x` and optional
/// `out_abs = |A| |x|` (row-major `m x rhs_cols` for `b`, `out_r`, `out_abs`;
/// `n_cols x rhs_cols` for `x`).
inline void csrDot2Residual(const std::size_t* indptr,
                            const std::size_t* indices, const double* data,
                            std::size_t nnz, const double* x, const double* b,
                            std::size_t m, std::size_t n_cols,
                            std::size_t rhs_cols, double* out_r,
                            double* out_abs)
{
    const std::int32_t rc = rgsafemath_csr_dot2_residual(
        indptr, indices, data, nnz, x, b, m, n_cols, rhs_cols, out_r, out_abs);
    detail::throwGevStatus(rc, "safemath::csrDot2Residual failed");
}

/// @brief Subtraction-free dense Grassmann-Taksar-Heyman (GTH) front
/// elimination (`(I - L)(S - U)`).
inline void gthEliminateFront(double* low, double* up, std::size_t p,
                              std::size_t c, std::size_t cols,
                              std::size_t out_cols, double* pivot, double* next,
                              double min_pivot = 0.0)
{
    const std::int32_t rc = rgsafemath_gth_eliminate_front(
        low, up, p, c, cols, out_cols, pivot, next, min_pivot);
    detail::throwGevStatus(rc, "safemath::gthEliminateFront failed");
}

/// @brief Subtraction-free symmetric conductance `LDL^T` GTH front elimination.
inline void gthSymEliminateFront(double* low, double* up, std::size_t p,
                                 std::size_t c, std::size_t cols,
                                 std::size_t out_cols, double* pivot,
                                 double* next_low, double* next_up,
                                 double min_pivot = 0.0)
{
    const std::int32_t rc = rgsafemath_gth_sym_eliminate_front(
        low, up, p, c, cols, out_cols, pivot, next_low, next_up, min_pivot);
    detail::throwGevStatus(rc, "safemath::gthSymEliminateFront failed");
}

/// @brief Solve a column-major GTH front factorized by `gthEliminateFront`
/// (`trans == false` for forward, `true` for adjoint).
inline void gthSolveCm(const double* low, std::size_t p, std::size_t ld,
                       const double* pivot, double* b, std::size_t nrhs,
                       std::size_t ldb, bool trans = false)
{
    const std::int32_t rc = rgsafemath_gth_solve_cm(low, p, ld, pivot, b, nrhs,
                                                    ldb, trans ? 1u : 0u);
    detail::throwGevStatus(rc, "safemath::gthSolveCm failed");
}

/// @brief Solve a column-major symmetric conductance `LDL^T` GTH front
/// factorized by `gthSymEliminateFront`.
inline void gthSymSolveCm(const double* low, std::size_t p, std::size_t ld,
                          const double* pivot, double* b, std::size_t nrhs,
                          std::size_t ldb)
{
    const std::int32_t rc =
        rgsafemath_gth_sym_solve_cm(low, p, ld, pivot, b, nrhs, ldb);
    detail::throwGevStatus(rc, "safemath::gthSymSolveCm failed");
}

/// @brief Number of elements `n * (n + 1) / 2` in a row-major packed lower
/// triangle of order `n`.
[[nodiscard]] inline std::size_t spdPackedLen(std::size_t n)
{
    std::size_t out = 0;
    const std::int32_t rc = rgsafemath_spd_packed_len(n, &out);
    if (rc != RGSAFEMATH_OK) {
        throw std::invalid_argument("safemath::spdPackedLen overflow");
    }
    return out;
}

/// @brief Pack the lower triangle of square `a` in row-major order
/// (`a(i, j)` for `0 <= j <= i < n`).
[[nodiscard]] inline std::vector<double> packLowerRowMajor(
    const Eigen::MatrixXd& a)
{
    if (a.rows() != a.cols()) {
        throw std::invalid_argument(
            "safemath::packLowerRowMajor non-square matrix");
    }
    const auto n = static_cast<std::size_t>(a.rows());
    std::vector<double> packed(spdPackedLen(n));
    std::size_t pos = 0;
    for (Eigen::Index i = 0; i < a.rows(); ++i) {
        for (Eigen::Index j = 0; j <= i; ++j) {
            packed[pos++] = a(i, j);
        }
    }
    return packed;
}

/// @brief Compensated `Dot2` triangular solve against a row-major packed lower
/// triangle `lower_packed` (`L X = B` when `!transpose`, `L^T X = B` when
/// `transpose`), updating column-major `b` in place.
inline void packedTrsmDot2(bool transpose, const double* lower_packed,
                           std::size_t n, Eigen::MatrixXd& b)
{
    if (static_cast<std::size_t>(b.rows()) != n) {
        throw std::invalid_argument("safemath::packedTrsmDot2 shape mismatch");
    }
    if (n == 0 || b.cols() == 0) return;
    const std::int32_t rc = rgsafemath_packed_trsm_dot2(
        transpose ? 1u : 0u, lower_packed, n, b.data(), b.data(),
        static_cast<std::size_t>(b.cols()), RGSAFEMATH_ORDER_COL_MAJOR);
    detail::throwGevStatus(rc, "safemath::packedTrsmDot2 failed");
}

/// @brief Certified non-negative rank-1 Schur diagonal residual
/// `diag_orig - sum_{t < len} c_row[t]^2`.
[[nodiscard]] inline double schurRank1ResidualCertified(
    double diag_orig, const double* c_row, std::size_t len) noexcept
{
    return rgsafemath_schur_rank1_residual_certified(diag_orig, c_row, len);
}

/// @brief One certified incremental Cholesky rank-1 Schur update step for
/// `pivot`, updating row-major `c_mat` (`n x stride`) and `d2` (`n`) in place
/// and returning `ln(d2_pivot)`.
[[nodiscard]] inline double schurRank1UpdateCertified(
    const Eigen::VectorXd& diag_orig, const Eigen::VectorXd& kernel_col,
    std::vector<double>& c_mat, Eigen::VectorXd& d2, std::size_t stride,
    std::size_t step, std::size_t pivot)
{
    const auto n = static_cast<std::size_t>(diag_orig.size());
    if (static_cast<std::size_t>(kernel_col.size()) != n ||
        static_cast<std::size_t>(d2.size()) != n || stride == 0 ||
        n > std::numeric_limits<std::size_t>::max() / stride ||
        c_mat.size() != n * stride || step >= stride || pivot >= n) {
        throw std::invalid_argument(
            "safemath::schurRank1UpdateCertified shape mismatch");
    }
    double log_gain = 0.0;
    const std::int32_t rc = rgsafemath_schur_rank1_update_certified(
        diag_orig.data(), kernel_col.data(), c_mat.data(), d2.data(), n, stride,
        step, pivot, &log_gain);
    detail::throwGevStatus(rc, "safemath::schurRank1UpdateCertified failed");
    return log_gain;
}

/// @brief Output of certified greedy MAP-DPP selection.
struct DppMapResult {
    std::vector<std::size_t> selected;
    std::vector<double> gains;
    double log_det = 0.0;
};

/// @brief Certified greedy MAP-DPP subset selection on a symmetric PSD column-
/// major kernel matrix `kernel` (`n x n`), reading only its lower triangle.
///
/// Stops after `min(max_select, n)` items or once the largest remaining
/// certified Schur residual is `<= min_gain`. Ties break to the lowest index.
[[nodiscard]] inline DppMapResult dppGreedyMapCertified(
    const Eigen::MatrixXd& kernel, std::size_t max_select,
    double min_gain = 0.0)
{
    if (kernel.rows() != kernel.cols()) {
        throw std::invalid_argument(
            "safemath::dppGreedyMapCertified non-square kernel");
    }
    if (!std::isfinite(min_gain) || min_gain < 0.0) {
        throw std::invalid_argument(
            "safemath::dppGreedyMapCertified invalid min_gain");
    }
    const auto n = static_cast<std::size_t>(kernel.rows());
    const std::size_t k_lim = std::min(max_select, n);
    DppMapResult out;
    if (k_lim == 0) return out;
    out.selected.resize(k_lim);
    out.gains.resize(k_lim);
    std::size_t count = 0;
    const std::int32_t rc = rgsafemath_dpp_greedy_map_certified(
        kernel.data(), n, RGSAFEMATH_ORDER_COL_MAJOR, max_select, min_gain,
        out.selected.data(), out.gains.data(), &count, &out.log_det);
    detail::throwGevStatus(rc, "safemath::dppGreedyMapCertified failed");
    out.selected.resize(count);
    out.gains.resize(count);
    return out;
}

/// @brief Certified greedy MAP-DPP selection conditioned on `required` items.
///
/// Conditions the Schur residuals on each unique valid index in `required`
/// using `rgsafemath_schur_rank1_update_certified` (retaining linearly
/// dependent anchors with gain `0.0`), then greedily picks remaining items
/// whose certified Schur residual exceeds `min_gain` until `min(max_select, n)`
/// items are selected. Delegates to `dppGreedyMapCertified` when `required` is
/// empty.
[[nodiscard]] inline DppMapResult dppConditionedGreedyMapCertified(
    const Eigen::MatrixXd& kernel, const std::vector<std::size_t>& required,
    std::size_t max_select, double min_gain = 0.0)
{
    if (required.empty()) {
        return dppGreedyMapCertified(kernel, max_select, min_gain);
    }
    if (kernel.rows() != kernel.cols()) {
        throw std::invalid_argument(
            "safemath::dppConditionedGreedyMapCertified non-square kernel");
    }
    if (!std::isfinite(min_gain) || min_gain < 0.0) {
        throw std::invalid_argument(
            "safemath::dppConditionedGreedyMapCertified invalid min_gain");
    }
    const auto n = static_cast<std::size_t>(kernel.rows());
    const std::size_t k_lim = std::min(max_select, n);
    DppMapResult out;
    if (k_lim == 0) return out;

    Eigen::VectorXd diag_orig(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        const double v = kernel(static_cast<Eigen::Index>(i),
                                static_cast<Eigen::Index>(i));
        if (!std::isfinite(v) || v < 0.0) {
            throw PivotBreakdown(i);
        }
        diag_orig(static_cast<Eigen::Index>(i)) = v;
    }
    Eigen::VectorXd d2 = diag_orig;
    std::vector<double> c_mat(n * k_lim, 0.0);
    Eigen::VectorXd col(static_cast<Eigen::Index>(n));
    std::vector<std::uint8_t> chosen(n, 0);
    std::vector<double> log_gains;
    log_gains.reserve(k_lim);
    out.selected.reserve(k_lim);
    out.gains.reserve(k_lim);

    auto extract_col = [&](std::size_t pivot) {
        const auto p = static_cast<Eigen::Index>(pivot);
        for (std::size_t i = 0; i < n; ++i) {
            const auto row = static_cast<Eigen::Index>(i);
            col(row) = row >= p ? kernel(row, p) : kernel(p, row);
        }
    };

    std::size_t cholesky_step = 0;
    for (const std::size_t idx: required) {
        if (idx >= n || chosen[idx]) continue;
        if (out.selected.size() >= k_lim) break;
        chosen[idx] = 1;
        out.selected.push_back(idx);
        const double pivot_d2 = d2(static_cast<Eigen::Index>(idx));
        if (std::isfinite(pivot_d2) && pivot_d2 > 0.0) {
            extract_col(idx);
            const double lg = schurRank1UpdateCertified(
                diag_orig, col, c_mat, d2, k_lim, cholesky_step++, idx);
            out.gains.push_back(pivot_d2);
            log_gains.push_back(lg);
        } else {
            out.gains.push_back(0.0);
            d2(static_cast<Eigen::Index>(idx)) = 0.0;
        }
    }

    while (out.selected.size() < k_lim) {
        std::size_t best_idx = n;
        double best_val = min_gain;
        for (std::size_t i = 0; i < n; ++i) {
            if (chosen[i]) continue;
            const double val = d2(static_cast<Eigen::Index>(i));
            if (!std::isfinite(val)) {
                throw std::invalid_argument(
                    "safemath::dppConditionedGreedyMapCertified non-finite "
                    "residual");
            }
            if (val > best_val) {
                best_val = val;
                best_idx = i;
            }
        }
        if (best_idx == n || !(best_val > 0.0)) break;
        chosen[best_idx] = 1;
        out.selected.push_back(best_idx);
        out.gains.push_back(best_val);
        extract_col(best_idx);
        const double lg = schurRank1UpdateCertified(
            diag_orig, col, c_mat, d2, k_lim, cholesky_step++, best_idx);
        log_gains.push_back(lg);
    }

    out.log_det = log_gains.empty()
                      ? 0.0
                      : sum2(log_gains.data(), log_gains.size());
    return out;
}

}  // namespace gpr::safemath

#endif  // GPR_LINALG_SAFEMATH_H_
