// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file CertifiedVarianceGate.h
 * @brief Three-tier certified residual and posterior-variance argmax gate.
 *
 * Certifies strict argmax selection over candidate posterior variances
 *
 *   S_j = d_j - k_j^T A^{-1} k_j
 *
 * for symmetric positive-definite `A >= g I` (`g > 0`), given untrusted
 * candidate solves `X` (`m x n`) for `A X ≈ K` (`m x n`) and prior diagonals
 * `D` (`n`), using the exact quadratic identity
 *
 *   S_j = (d_j - k_j^T x_j - x_j^T r_j) - r_j^T A^{-1} r_j,
 *   r_j = k_j - A x_j,
 *   0 <= r_j^T A^{-1} r_j <= ||r_j||_2^2 / g.
 *
 * Three certified tiers escalate automatically only when intervals overlap:
 *  1. Fast outward-rounded explicit-FMA residual (`residualBoundFma`) using
 *     cached outward row-1-norms of `A` (`CertifiedVarianceRowCache`).
 *  2. Exact single-rounding residual `rgsafemath_gemm_exact_residual_cm` with
 *     1-ULP per-entry radii.
 *  3. Exact single-rounding center `H_j = d_j - [k_j; x_j]^T [x_j; r_j]` via
 *     `rgsafemath_gemm_exact_residual_cm` to eliminate catastrophic
 *     cancellation between `d_j`, `k_j^T x_j`, and `x_j^T r_j`.
 *
 * Strict interval separation (`lower[best] > upper[j]` for every `j != best`)
 * is required; overlapping scores or exact duplicates return `Ambiguous`
 * rather than forcing an uncertified selection.
 */
#ifndef GPR_LINALG_CERTIFIED_VARIANCE_GATE_H_
#define GPR_LINALG_CERTIFIED_VARIANCE_GATE_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <rgsafemath.h>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

namespace gpr::linalg {

/// @brief Tier that resolved a certified variance-gate evaluation.
enum class VarianceGateTier {
    None = 0,
    FastFma = 1,
    ExactResidual = 2,
    ExactCenter = 3,
};

/// @brief Outcome of a certified posterior-variance argmax gate.
enum class VarianceGateStatus {
    /// Strict argmax certified: `lower[winner] > upper[j]` for all `j != winner`.
    Certified = 0,
    /// Valid finite intervals were produced, but intervals overlap or tie.
    Ambiguous = 1,
    /// Invalid dimensions, non-finite inputs, non-positive floor, or invalid
    /// IEEE-754 rounding / flush-to-zero environment.
    Invalid = 2,
};

/// @brief Certified posterior-variance intervals and strict argmax result.
struct CertifiedVarianceGateResult {
    VarianceGateStatus status = VarianceGateStatus::Invalid;
    VarianceGateTier tier = VarianceGateTier::None;
    Eigen::Index winner = -1;
    double margin = 0.0;
    Eigen::VectorXd lower;
    Eigen::VectorXd upper;

    [[nodiscard]] bool certified() const noexcept
    {
        return status == VarianceGateStatus::Certified && winner >= 0;
    }
};

namespace detail {

[[nodiscard]] inline double stepUp(double x) noexcept
{
    return std::nextafter(x, std::numeric_limits<double>::infinity());
}

[[nodiscard]] inline double stepDown(double x) noexcept
{
    return std::nextafter(x, -std::numeric_limits<double>::infinity());
}

/// @brief Verify nearest-even IEEE-754 rounding and gradual underflow (no FTZ/DAZ).
[[nodiscard]] inline bool validVarianceGateEnv() noexcept
{
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__x86_64__) || defined(__i386__)
    // Reject x86 MXCSR FTZ (bit 15) and DAZ (bit 6).
    if ((_mm_getcsr() & ((1u << 15) | (1u << 6))) != 0u) return false;
#endif
    return true;
}

/// @brief Outward Higham rounding constants `(gamma_n, sub_n)` for `n` operations.
[[nodiscard]] inline bool outwardBounds(std::size_t n, double& gamma,
                                        double& sub) noexcept
{
    if (n > 0x100000000ULL) return false;
    constexpr double kUnitRoundoff = 0x1p-53;
    const double nu = stepUp(static_cast<double>(n) * kUnitRoundoff);
    const double den = stepDown(1.0 - nu);
    if (!(den > 0.0)) return false;
    gamma = stepUp(nu / den);
    sub = stepUp(stepUp(static_cast<double>(n) * DBL_TRUE_MIN) / den);
    return std::isfinite(gamma) && std::isfinite(sub) && gamma < 1.0;
}

/// @brief Outward upper bound on a nonnegative sum/FMA accumulator.
[[nodiscard]] inline double posUpper(double s, double gamma,
                                     double sub) noexcept
{
    return stepUp(stepUp(s + sub) / stepDown(1.0 - gamma));
}

/// @brief Outward interval `[lo, hi]` enclosing `a^T b` via explicit FMA.
[[nodiscard]] inline bool fmaDotInterval(std::size_t n, const double* a,
                                         const double* b, double& lo,
                                         double& hi) noexcept
{
    double gamma = 0.0;
    double sub = 0.0;
    if (!outwardBounds(n, gamma, sub)) return false;
    double s = 0.0;
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s = std::fma(a[i], b[i], s);
        m = std::fma(std::abs(a[i]), std::abs(b[i]), m);
    }
    const double rad = stepUp(stepUp(gamma * posUpper(m, gamma, sub)) + sub);
    lo = stepDown(s - rad);
    hi = stepUp(s + rad);
    return std::isfinite(lo) && std::isfinite(hi);
}

/// @brief Select unique strict argmax from certified `[lower, upper]` intervals.
inline void finalizeGateSelection(CertifiedVarianceGateResult& res,
                                  VarianceGateTier tier) noexcept
{
    const Eigen::Index n = res.lower.size();
    if (n == 0 || res.upper.size() != n) {
        res.status = VarianceGateStatus::Invalid;
        res.tier = VarianceGateTier::None;
        res.winner = -1;
        res.margin = 0.0;
        return;
    }
    Eigen::Index best = 0;
    for (Eigen::Index j = 1; j < n; ++j) {
        if (res.lower(j) > res.lower(best)) best = j;
    }
    double best_other_upper = -std::numeric_limits<double>::infinity();
    bool strictly_separated = true;
    for (Eigen::Index j = 0; j < n; ++j) {
        if (j == best) continue;
        if (res.upper(j) > best_other_upper) best_other_upper = res.upper(j);
        if (!(res.lower(best) > res.upper(j))) strictly_separated = false;
    }
    res.tier = tier;
    if (strictly_separated) {
        res.status = VarianceGateStatus::Certified;
        res.winner = best;
        res.margin = n > 1 ? (res.lower(best) - best_other_upper)
                           : std::numeric_limits<double>::infinity();
    } else {
        res.status = VarianceGateStatus::Ambiguous;
        res.winner = -1;
        res.margin = 0.0;
    }
}

}  // namespace detail

/// @brief Reusable outward upper bounds on row 1-norms `||A_{i,:}||_1`.
struct CertifiedVarianceRowCache {
    Eigen::VectorXd row_abs;
    Eigen::Index rows = 0;
    Eigen::Index cols = 0;

    [[nodiscard]] bool validFor(const Eigen::MatrixXd& a) const noexcept
    {
        return rows == a.rows() && cols == a.cols() &&
               row_abs.size() == a.rows() && row_abs.allFinite();
    }

    /// @brief Build outward upper bounds on row 1-norms of column-major `a`.
    /// Returns an empty cache on invalid environment or non-finite entries.
    [[nodiscard]] static CertifiedVarianceRowCache build(
        const Eigen::MatrixXd& a)
    {
        CertifiedVarianceRowCache cache;
        if (!detail::validVarianceGateEnv()) return cache;
        const auto m = static_cast<std::size_t>(a.rows());
        const auto k = static_cast<std::size_t>(a.cols());
        double gamma = 0.0;
        double sub = 0.0;
        if (!detail::outwardBounds(k, gamma, sub)) return cache;

        Eigen::VectorXd row = Eigen::VectorXd::Zero(a.rows());
        const double* data = a.data();
        for (std::size_t j = 0; j < k; ++j) {
            const double* col = data + j * m;
            for (std::size_t i = 0; i < m; ++i) {
                const double v = col[i];
                if (!std::isfinite(v)) return cache;
                row(static_cast<Eigen::Index>(i)) += std::abs(v);
            }
        }
        for (std::size_t i = 0; i < m; ++i) {
            const double u =
                detail::posUpper(row(static_cast<Eigen::Index>(i)), gamma, sub);
            if (!std::isfinite(u)) return cache;
            row(static_cast<Eigen::Index>(i)) = u;
        }
        cache.row_abs = std::move(row);
        cache.rows = a.rows();
        cache.cols = a.cols();
        return cache;
    }
};

/// @brief Tier-1 explicit-FMA residual `R = K - A X` with outward per-entry
/// error radii `E` satisfying `|R_{ij} - (K - A X)_{ij}| <= E_{ij}`.
[[nodiscard]] inline bool residualBoundFma(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& x,
    const Eigen::MatrixXd& k, const CertifiedVarianceRowCache& cache,
    Eigen::MatrixXd& residual, Eigen::MatrixXd& radius)
{
    if (!detail::validVarianceGateEnv()) return false;
    if (a.cols() != x.rows() || a.rows() != k.rows() || x.cols() != k.cols()) {
        return false;
    }
    if (!cache.validFor(a)) return false;

    const auto m = static_cast<std::size_t>(a.rows());
    const auto k_dim = static_cast<std::size_t>(a.cols());
    const auto n = static_cast<std::size_t>(k.cols());
    double gamma = 0.0;
    double sub = 0.0;
    if (!detail::outwardBounds(k_dim, gamma, sub)) return false;

    residual.resize(k.rows(), k.cols());
    radius.resize(k.rows(), k.cols());

    const double* a_ptr = a.data();
    const double* x_ptr = x.data();
    const double* k_ptr = k.data();
    const double* row_ptr = cache.row_abs.data();
    double* r_ptr = residual.data();
    double* e_ptr = radius.data();

    for (std::size_t j = 0; j < n; ++j) {
        double x_max = 0.0;
        const double* x_col = x_ptr + j * k_dim;
        for (std::size_t l = 0; l < k_dim; ++l) {
            const double v = std::abs(x_col[l]);
            if (!std::isfinite(v)) return false;
            if (v > x_max) x_max = v;
        }
        const double* k_col = k_ptr + j * m;
        double* r_col = r_ptr + j * m;
        double* e_col = e_ptr + j * m;
        for (std::size_t i = 0; i < m; ++i) {
            const double v = k_col[i];
            if (!std::isfinite(v)) return false;
            const double scale =
                detail::stepUp(std::abs(v) + detail::stepUp(row_ptr[i] * x_max));
            const double rad = detail::stepUp(detail::stepUp(gamma * scale) + sub);
            if (!std::isfinite(scale) || !std::isfinite(rad) ||
                !std::isfinite(detail::stepUp(scale + rad))) {
                return false;
            }
            r_col[i] = v;
            e_col[i] = rad;
        }
        for (std::size_t l = 0; l < k_dim; ++l) {
            const double neg_x = -x_col[l];
            const double* a_col = a_ptr + l * m;
            for (std::size_t i = 0; i < m; ++i) {
                r_col[i] = std::fma(a_col[i], neg_x, r_col[i]);
            }
        }
        for (std::size_t i = 0; i < m; ++i) {
            if (!std::isfinite(r_col[i])) return false;
        }
    }
    return true;
}

/// @brief Compute certified posterior-variance intervals and strict argmax
/// from a residual matrix `R` and per-entry error radii `E`, given a verified
/// spectral lower bound `spectral_floor` (`A >= g I`, `g > 0`).
///
/// When `exact_center` is `true`, evaluates `H_j = d_j - [k_j; x_j]^T [x_j; r_j]`
/// with a single rounding via `rgsafemath_gemm_exact_residual_cm` (Tier 3).
[[nodiscard]] inline CertifiedVarianceGateResult varianceGateIntervals(
    const Eigen::MatrixXd& x, const Eigen::MatrixXd& k,
    const Eigen::VectorXd& d, const Eigen::MatrixXd& residual,
    const Eigen::MatrixXd& radius, double spectral_floor,
    bool exact_center = false)
{
    CertifiedVarianceGateResult out;
    if (!detail::validVarianceGateEnv()) return out;
    if (!(spectral_floor > 0.0) || !std::isfinite(spectral_floor)) return out;

    const Eigen::Index m_idx = k.rows();
    const Eigen::Index n_idx = k.cols();
    if (m_idx <= 0 || n_idx <= 0 || x.rows() != m_idx || x.cols() != n_idx ||
        d.size() != n_idx || residual.rows() != m_idx ||
        residual.cols() != n_idx || radius.rows() != m_idx ||
        radius.cols() != n_idx) {
        return out;
    }

    const auto m = static_cast<std::size_t>(m_idx);
    const auto n = static_cast<std::size_t>(n_idx);
    double gamma = 0.0;
    double sub = 0.0;
    if (!detail::outwardBounds(m, gamma, sub)) return out;

    out.lower.resize(n_idx);
    out.upper.resize(n_idx);

    std::vector<double> left_buf;
    std::vector<double> right_buf;
    if (exact_center) {
        if (m > std::numeric_limits<std::size_t>::max() / 2) return out;
        left_buf.resize(2 * m);
        right_buf.resize(2 * m);
    }

    const double* x_ptr = x.data();
    const double* k_ptr = k.data();
    const double* d_ptr = d.data();
    const double* r_ptr = residual.data();
    const double* e_ptr = radius.data();

    for (std::size_t j = 0; j < n; ++j) {
        const double dj = d_ptr[j];
        if (!std::isfinite(dj)) return CertifiedVarianceGateResult{};
        const double* xx = x_ptr + j * m;
        const double* kk = k_ptr + j * m;
        const double* rr = r_ptr + j * m;
        const double* ee = e_ptr + j * m;

        double err = 0.0;
        double q = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            if (!(ee[i] >= 0.0) || !std::isfinite(ee[i]) ||
                !std::isfinite(xx[i]) || !std::isfinite(kk[i]) ||
                !std::isfinite(rr[i])) {
                return CertifiedVarianceGateResult{};
            }
            err = std::fma(std::abs(xx[i]), ee[i], err);
            const double v = detail::stepUp(std::abs(rr[i]) + ee[i]);
            q = std::fma(v, v, q);
        }
        err = detail::posUpper(err, gamma, sub);
        q = detail::posUpper(q, gamma, sub);
        const double quad_bound = detail::stepUp(q / spectral_floor);
        if (!std::isfinite(err) || !std::isfinite(quad_bound)) {
            return CertifiedVarianceGateResult{};
        }

        double lo_j = 0.0;
        double hi_j = 0.0;
        if (!exact_center) {
            double k0 = 0.0, k1 = 0.0, r0 = 0.0, r1 = 0.0;
            if (!detail::fmaDotInterval(m, kk, xx, k0, k1) ||
                !detail::fmaDotInterval(m, xx, rr, r0, r1)) {
                return CertifiedVarianceGateResult{};
            }
            lo_j = detail::stepDown(
                detail::stepDown(
                    detail::stepDown(detail::stepDown(dj - k1) - r1) - err) -
                quad_bound);
            hi_j = detail::stepUp(
                detail::stepUp(detail::stepUp(dj - k0) - r0) + err);
        } else {
            std::memcpy(left_buf.data(), kk, m * sizeof(double));
            std::memcpy(left_buf.data() + m, xx, m * sizeof(double));
            std::memcpy(right_buf.data(), xx, m * sizeof(double));
            std::memcpy(right_buf.data() + m, rr, m * sizeof(double));
            double h = 0.0;
            if (rgsafemath_gemm_exact_residual_cm(left_buf.data(),
                                                  right_buf.data(), &dj, 1,
                                                  2 * m, 1, &h) !=
                    RGSAFEMATH_OK ||
                !std::isfinite(h)) {
                return CertifiedVarianceGateResult{};
            }
            const double h_rad = detail::stepUp(std::abs(h)) - std::abs(h);
            const double total_err = detail::stepUp(err + h_rad);
            lo_j = detail::stepDown(detail::stepDown(h - total_err) - quad_bound);
            hi_j = detail::stepUp(h + total_err);
        }

        if (!std::isfinite(lo_j) || !std::isfinite(hi_j) || lo_j > hi_j) {
            return CertifiedVarianceGateResult{};
        }
        out.lower(static_cast<Eigen::Index>(j)) = lo_j;
        out.upper(static_cast<Eigen::Index>(j)) = hi_j;
    }

    detail::finalizeGateSelection(
        out, exact_center ? VarianceGateTier::ExactCenter
                          : VarianceGateTier::FastFma);
    return out;
}

/// @brief Three-tier certified posterior-variance argmax gate.
///
/// Runs Tier 1 (fast outward FMA residual) -> Tier 2 (exact single-rounding
/// residual via `rgsafemath_gemm_exact_residual_cm`) -> Tier 3 (exact
/// single-rounding center `d_j - [k_j; x_j]^T [x_j; r_j]`). Escalates only
/// when intervals overlap, and returns `VarianceGateStatus::Ambiguous` rather
/// than an uncertified winner when all three tiers still overlap.
[[nodiscard]] inline CertifiedVarianceGateResult certifiedVarianceArgmax(
    const Eigen::MatrixXd& a, const Eigen::MatrixXd& x,
    const Eigen::MatrixXd& k, const Eigen::VectorXd& d, double spectral_floor,
    const CertifiedVarianceRowCache* cache = nullptr)
{
    if (!detail::validVarianceGateEnv()) return CertifiedVarianceGateResult{};
    if (!(spectral_floor > 0.0) || !std::isfinite(spectral_floor)) {
        return CertifiedVarianceGateResult{};
    }
    if (a.rows() <= 0 || a.rows() != a.cols() || x.rows() != a.rows() ||
        k.rows() != a.rows() || x.cols() != k.cols() || k.cols() <= 0 ||
        d.size() != k.cols()) {
        return CertifiedVarianceGateResult{};
    }

    CertifiedVarianceRowCache local_cache;
    const CertifiedVarianceRowCache* active_cache = cache;
    if (active_cache == nullptr || !active_cache->validFor(a)) {
        local_cache = CertifiedVarianceRowCache::build(a);
        if (!local_cache.validFor(a)) return CertifiedVarianceGateResult{};
        active_cache = &local_cache;
    }

    // Tier 1: fast outward FMA residual bound.
    Eigen::MatrixXd residual;
    Eigen::MatrixXd radius;
    if (residualBoundFma(a, x, k, *active_cache, residual, radius)) {
        auto tier1 = varianceGateIntervals(x, k, d, residual, radius,
                                           spectral_floor, false);
        if (tier1.status == VarianceGateStatus::Certified) {
            tier1.tier = VarianceGateTier::FastFma;
            return tier1;
        }
    }

    // Tier 2: exact single-rounding residual R = K - A X with 1-ULP radii.
    residual.resize(k.rows(), k.cols());
    radius.resize(k.rows(), k.cols());
    const std::int32_t rc = rgsafemath_gemm_exact_residual_cm(
        a.data(), x.data(), k.data(), static_cast<std::size_t>(a.rows()),
        static_cast<std::size_t>(a.cols()), static_cast<std::size_t>(k.cols()),
        residual.data());
    if (rc != RGSAFEMATH_OK) return CertifiedVarianceGateResult{};

    const Eigen::Index total_entries = residual.size();
    const double* r_ptr = residual.data();
    double* e_ptr = radius.data();
    for (Eigen::Index idx = 0; idx < total_entries; ++idx) {
        const double av = std::abs(r_ptr[idx]);
        if (!std::isfinite(av)) return CertifiedVarianceGateResult{};
        e_ptr[idx] = detail::stepUp(av) - av;
    }

    auto tier2 = varianceGateIntervals(x, k, d, residual, radius,
                                       spectral_floor, false);
    if (tier2.status == VarianceGateStatus::Invalid) return tier2;
    if (tier2.status == VarianceGateStatus::Certified) {
        tier2.tier = VarianceGateTier::ExactResidual;
        return tier2;
    }

    // Tier 3: exact single-rounding center d_j - [k_j; x_j]^T [x_j; r_j].
    auto tier3 = varianceGateIntervals(x, k, d, residual, radius,
                                       spectral_floor, true);
    if (tier3.status != VarianceGateStatus::Invalid) {
        tier3.tier = VarianceGateTier::ExactCenter;
    }
    return tier3;
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_CERTIFIED_VARIANCE_GATE_H_
