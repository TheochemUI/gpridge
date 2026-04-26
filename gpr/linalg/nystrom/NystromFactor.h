// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file NystromFactor.h
 * @brief Public Nystrom subset-of-data factorisation type. Drop-in
 *        replacement for a dense SPD Cholesky on the GP per-particle
 *        oracle path when m << n.
 *
 * Math (Williams-Seeger 2001, Titsias 2009):
 *
 *   Pick m inducing rows Z (a subset of training X). Build the
 *   m x m K_mm = K(Z, Z) and the n x m K_nm = K(X, Z). Define the
 *   Nystrom approximation
 *
 *       Q := K_nm K_mm^{-1} K_nm^T   (n x n, rank <= m, PSD).
 *
 *   For the GP inversion target M := Q + sigma^2 I we have M PD when
 *   sigma^2 > 0. The Sherman-Morrison-Woodbury identity gives
 *
 *       M^{-1} = sigma^{-2} I
 *              - sigma^{-2} K_nm A^{-1} K_nm^T sigma^{-2}
 *
 *   where A := K_mm + K_nm^T K_nm / sigma^2. log determinant via the
 *   matrix-determinant lemma + Sylvester's identity:
 *
 *       log det(M) = n log(sigma^2) + log det(A) - log det(K_mm).
 *
 *   Both identities are pinned in
 *   python/tests/test_sympy_kernel_approximations.py (A1 exactness when
 *   m == n, A2 Titsias VFE upper bound -NLML <= -F when m < n).
 *
 * Cost summary (n training rows, m inducing rows, m << n):
 *
 *   - Assemble K_nm, K_mm: O(n m + m^2) kernel evaluations.
 *   - Form A = K_mm + K_nm^T K_nm / sigma^2: O(n m^2).
 *   - Cholesky of A and K_mm: O(m^3) total.
 *   - Solve(y) for one RHS: O(n m).
 *   - solve_mat(B) for c columns: O(n m c).
 *
 * Numerical contract: the relative L2 error of solve(v) against the
 * exact dense LLT solve is bounded by ||K - Q||_F / ||K||_F times the
 * spectral condition number of (K + sigma^2 I). For PETMAD-style
 * stacked GP-with-derivatives kernels the achieved error at m = 64 on
 * n = 200 is ~1e-2 to ~5e-2 (the SVGD oracle gradient budget), tighter
 * than that requires increasing m toward n. Validated in
 * tests/gpr/linalg/NystromBackendTest.cpp.
 */

#ifndef GPR_LINALG_NYSTROM_NYSTROMFACTOR_H_
#define GPR_LINALG_NYSTROM_NYSTROMFACTOR_H_

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gpr {
namespace linalg {
namespace nystrom {

/**
 * @brief Farthest-point sampling over rows of @p X.
 *
 * Returns @p m row indices spread across the row set: starts from row
 * 0, then iteratively appends the row whose minimum L2 distance to all
 * previously chosen rows is maximal. When m >= n the full identity
 * permutation [0, n) is returned (the caller should detect this and
 * skip the Nystrom path entirely; with m == n the Nystrom factor is
 * algebraically exact but no cheaper than the dense LLT it replaces).
 *
 * Cost: O(m * n * d) where d = X.cols(). Bounded by the production
 * default m = 64, d = O(n_obs * D).
 *
 * Determinism: the seed row is fixed at index 0, no RNG, no thread
 * scheduling sensitivity.
 *
 * @tparam Derived  any dense Eigen matrix expression.
 * @param  X        n x d row-major / col-major matrix of training rows.
 * @param  m        target inducing-point count. Capped at n.
 * @returns         vector of m distinct row indices into X.
 */
template <typename Derived>
inline std::vector<std::size_t> farthestPointSample(
    const Eigen::MatrixBase<Derived>& X, std::size_t m)
{
    const auto n = static_cast<std::size_t>(X.rows());
    if (m >= n) {
        std::vector<std::size_t> idx(n);
        for (std::size_t i = 0; i < n; ++i) idx[i] = i;
        return idx;
    }

    std::vector<std::size_t> chosen;
    chosen.reserve(m);
    chosen.push_back(0);

    // min_dist[i] = min over j in chosen of ||X.row(i) - X.row(j)||.
    Eigen::VectorXd min_dist(n);
    for (std::size_t i = 0; i < n; ++i) {
        min_dist(i) = (X.row(static_cast<Eigen::Index>(i))
                       - X.row(static_cast<Eigen::Index>(chosen[0])))
                          .norm();
    }

    for (std::size_t k = 1; k < m; ++k) {
        Eigen::Index next_idx;
        min_dist.maxCoeff(&next_idx);
        const std::size_t next_i = static_cast<std::size_t>(next_idx);
        chosen.push_back(next_i);
        // Update min_dist[i] = min(min_dist[i], ||X.row(i) -
        // X.row(next)||).
        for (std::size_t i = 0; i < n; ++i) {
            const double d = (X.row(static_cast<Eigen::Index>(i))
                              - X.row(static_cast<Eigen::Index>(next_i)))
                                 .norm();
            if (d < min_dist(i)) min_dist(i) = d;
        }
    }
    return chosen;
}

/**
 * @brief Nystrom factor encapsulating K_nm, A's Cholesky, sigma^2,
 *        and the precomputed log_det.
 *
 * Public API mirrors HodlrFactor where it makes sense: factorise(),
 * solve(), solve_mat(), log_det(), rank().
 */
class NystromFactor {
public:
    NystromFactor() = default;

    /// True if a successful factorise() call has completed.
    [[nodiscard]] bool factorised() const noexcept { return factorised_; }

    /// Number of inducing points actually used (capped at n).
    [[nodiscard]] std::size_t rank() const noexcept { return m_; }

    /// Outer matrix dimension n.
    [[nodiscard]] std::size_t n() const noexcept { return n_; }

    /**
     * @brief Factorise (Q + sigma^2 I) where Q = K_nm K_mm^{-1} K_nm^T.
     *
     * @param K_nm     n x m cross-covariance K(X, Z). Caller supplies
     *                 the kernel evaluations, the factor only does
     *                 linear algebra.
     * @param K_mm     m x m inducing-point covariance K(Z, Z). Must be
     *                 SPD; jitter the caller's responsibility.
     * @param sigma2   noise variance. Must be > 0; the SMW identity
     *                 used here divides by sigma2 in two places.
     * @param m        inducing-point count. Must equal K_mm.rows() and
     *                 K_nm.cols().
     * @returns        true on success; false if K_mm Cholesky fails,
     *                 if sigma2 <= 0, if A's Cholesky fails, or if the
     *                 log determinant becomes non-finite (caller should
     *                 fall back to dense).
     */
    bool factorise(const Eigen::MatrixXd& K_nm, const Eigen::MatrixXd& K_mm,
                   double sigma2, std::size_t m)
    {
        factorised_ = false;
        if (sigma2 <= 0.0) return false;
        if (K_mm.rows() != static_cast<Eigen::Index>(m)) return false;
        if (K_mm.cols() != static_cast<Eigen::Index>(m)) return false;
        if (K_nm.cols() != static_cast<Eigen::Index>(m)) return false;
        if (K_nm.rows() <= 0) return false;
        if (m == 0) return false;

        n_ = static_cast<std::size_t>(K_nm.rows());
        m_ = m;
        sigma2_ = sigma2;

        // Store K_nm by value: solve / solve_mat consume it on every
        // call. The matrix is n x m which is small relative to the
        // outer n x n dense Cholesky we are replacing.
        K_nm_ = K_nm;

        // K_mm Cholesky: needed for log det term. We do NOT need to
        // store K_mm^{-1} K_nm^T explicitly because the SMW solve
        // routes through A^{-1} only.
        K_mm_llt_.compute(K_mm);
        if (K_mm_llt_.info() != Eigen::Success) return false;
        const double log_det_K_mm =
            2.0 * K_mm_llt_.matrixL().toDenseMatrix().diagonal().array().log()
                      .sum();
        if (!std::isfinite(log_det_K_mm)) return false;

        // A = K_mm + K_nm^T K_nm / sigma^2 (m x m, SPD by construction
        // since K_mm SPD and K_nm^T K_nm PSD).
        const Eigen::MatrixXd A =
            K_mm + (K_nm.transpose() * K_nm) / sigma2;
        A_llt_.compute(A);
        if (A_llt_.info() != Eigen::Success) return false;
        const double log_det_A =
            2.0
            * A_llt_.matrixL().toDenseMatrix().diagonal().array().log().sum();
        if (!std::isfinite(log_det_A)) return false;

        // log det(Q + sigma^2 I) = n log(sigma^2) + log det(A) -
        // log det(K_mm). Derivation:
        //
        //   det(Q + s2 I) = det(s2 I + B B^T) where B = K_nm K_mm^{-1/2}
        //                 = s2^n det(I + B B^T / s2)
        //                 = s2^n det(I_m + B^T B / s2)        (Sylvester)
        //                 = s2^n det(K_mm)^{-1} det(A).        (M-D lemma)
        //
        // Reconciles with the eigenvalue form (n - m) log(s2) +
        // sum log(lambda_i(Q) + s2): the SMW form combines the m
        // non-zero ev contribution with the (n - m) zero-ev block.
        log_det_ = static_cast<double>(n_) * std::log(sigma2_) + log_det_A
                   - log_det_K_mm;
        if (!std::isfinite(log_det_)) return false;

        factorised_ = true;
        return true;
    }

    /**
     * @brief (Q + sigma^2 I)^{-1} v via SMW.
     *
     *   M^{-1} v = (1/sigma^2) v
     *            - (1/sigma^4) K_nm A^{-1} (K_nm^T v).
     *
     * Cost: 2 mat-vec O(n m) + 1 m x m solve O(m^2) + 1 axpy O(n).
     */
    [[nodiscard]] Eigen::VectorXd solve(const Eigen::VectorXd& v) const
    {
        check_factorised_();
        if (v.size() != static_cast<Eigen::Index>(n_)) {
            throw std::invalid_argument(
                "NystromFactor::solve: size mismatch");
        }
        const Eigen::VectorXd Kt_v = K_nm_.transpose() * v;
        const Eigen::VectorXd A_inv_Kt_v = A_llt_.solve(Kt_v);
        Eigen::VectorXd out = v / sigma2_;
        out.noalias() -= (K_nm_ * A_inv_Kt_v) / (sigma2_ * sigma2_);
        return out;
    }

    /**
     * @brief Apply (Q + sigma^2 I)^{-1} to a matrix column-by-column
     *        with the same SMW shortcut.
     *
     *   M^{-1} B = (1/sigma^2) B
     *            - (1/sigma^4) K_nm A^{-1} (K_nm^T B).
     *
     * Cost: O(n m c) + O(m^2 c) for c = B.cols(). Used by the GPR
     * gradient path that needs invC = M^{-1} I for
     * calculateGradientWithCovFunc; on the n x n identity that costs
     * O(n^2 m) instead of O(n^3).
     */
    [[nodiscard]] Eigen::MatrixXd solve_mat(const Eigen::MatrixXd& B) const
    {
        check_factorised_();
        if (B.rows() != static_cast<Eigen::Index>(n_)) {
            throw std::invalid_argument(
                "NystromFactor::solve_mat: row count mismatch");
        }
        const Eigen::MatrixXd Kt_B = K_nm_.transpose() * B;
        const Eigen::MatrixXd A_inv_Kt_B = A_llt_.solve(Kt_B);
        Eigen::MatrixXd out = B / sigma2_;
        out.noalias() -= (K_nm_ * A_inv_Kt_B) / (sigma2_ * sigma2_);
        return out;
    }

    /**
     * @brief log det(Q + sigma^2 I). Constant-time after factorisation.
     */
    [[nodiscard]] double log_det() const
    {
        check_factorised_();
        return log_det_;
    }

private:
    void check_factorised_() const
    {
        if (!factorised_) {
            throw std::logic_error(
                "NystromFactor: solve/log_det called before factorise");
        }
    }

    bool factorised_ = false;
    std::size_t n_ = 0;
    std::size_t m_ = 0;
    double sigma2_ = 0.0;
    double log_det_ = 0.0;
    Eigen::MatrixXd K_nm_;             ///< n x m (stored by value).
    Eigen::LLT<Eigen::MatrixXd> K_mm_llt_;
    Eigen::LLT<Eigen::MatrixXd> A_llt_;
};

}  // namespace nystrom
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_NYSTROM_NYSTROMFACTOR_H_
