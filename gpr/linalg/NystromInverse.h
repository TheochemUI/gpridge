// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file NystromInverse.h
 * @brief Rank-local Nystrom subset-of-data implementation of KernelInverse.
 *
 * Wraps gpr::linalg::nystrom::NystromFactor (m inducing rows picked by
 * farthest-point sampling, Sherman-Morrison-Woodbury solves, log det via
 * the matrix-determinant lemma). The wrapper handles the row-block
 * extraction that NystromFactor leaves to its caller: it picks the
 * inducing-row indices via NystromFactor::farthestPointSample and slices
 * K_nm = K(:, idx), K_mm = K(idx, idx) before delegating.
 *
 * Backend equivalence:
 *   - At m == n the Nystrom approximation is algebraically exact (Q == K)
 *     so solve / log_det / trace_inv_times match DenseLLTInverse to
 *     machine epsilon (validated to 1e-10 rel error in
 *     KernelInverseTest.cpp on the 200-row PSD fixture).
 *   - At m << n the relative L2 error of solve scales like ||K - Q||_F /
 *     ||K||_F times cond(K + sigma^2 I). The m << n VFE-bound regime is
 *     pinned in NystromBackendTest.cpp; this wrapper does not retest it.
 *
 * Cost (vs DenseLLT O(n^3) factor + O(n^2) solve):
 *   - factorise: O(n m^2) form A + O(m^3) two LLT.
 *   - solve / column of solve_mat: O(n m).
 *   - log_det: O(1) post-factorise.
 *   - trace_inv_times(A): routed through solve_mat(A).trace(), so
 *     O(n^2 m) for A in R^{n x n}; matches the base-class fallback path
 *     used by HodlrInverse.
 */

#ifndef GPR_LINALG_NYSTROM_INVERSE_H_
#define GPR_LINALG_NYSTROM_INVERSE_H_

#include <cstddef>

#include "KernelInverse.h"
#include "nystrom/NystromFactor.h"

namespace gpr {
namespace linalg {

class NystromInverse final : public KernelInverse {
public:
    /// Factor (Q + sigma^2 I) with Q = K_nm K_mm^{-1} K_nm^T via Nystrom.
    /// Returns true on success, false if knobs are out of contract
    /// (sigma2 <= 0, m == 0, m > K.rows()), if K_mm Cholesky fails, if
    /// A's Cholesky fails, or if the log determinant becomes non-finite
    /// (the caller should fall back to DenseLLTInverse on false). Each
    /// subsequent solve / solve_mat / log_det / trace_inv_times call
    /// requires a successful factorise; otherwise the op throws
    /// std::logic_error.
    ///
    /// @param K       N x N dense SPD matrix; jitter must already be added.
    /// @param sigma2  noise variance feeding the (Q + sigma^2 I) target.
    ///                Must be > 0; the SMW identity divides by sigma2 in
    ///                two places.
    /// @param m       inducing-point count. Must satisfy 0 < m <= K.rows();
    ///                m == K.rows() is algebraically exact (Q == K) and the
    ///                bar enforced by the unit tests in this directory.
    // Knob types match NystromFactor::factorise (double, std::size_t) to
    // keep the call-site free of narrowing conversions; mirrors the rule
    // already locked in for HodlrInverse (Task 2) and the upcoming
    // ScalapackPDPotrfInverse (Task 5).
    [[nodiscard]] bool factorise(const EigenMatrix& K, double sigma2,
                                 std::size_t m);

    [[nodiscard]] Kind kind() const noexcept override
    {
        return Kind::RankLocal;
    }
    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::VectorXd& b) const override;
    [[nodiscard]] EigenMatrix solve_mat(const EigenMatrix& B) const override;
    [[nodiscard]] double log_det() const override;
    [[nodiscard]] double trace_inv_times(const EigenMatrix& A) const override;

private:
    nystrom::NystromFactor factor_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_NYSTROM_INVERSE_H_
