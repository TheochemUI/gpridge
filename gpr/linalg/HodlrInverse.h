// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file HodlrInverse.h
 * @brief Rank-local HODLR implementation of KernelInverse.
 *
 * Wraps gpr::linalg::hodlr::HodlrFactor (ACA-compressed off-diagonal blocks
 * with leaf-wise dense Cholesky and Sherman-Morrison-Woodbury solves at
 * each internal node). Backend-equivalent to DenseLLTInverse on SPD K up
 * to ACA truncation: relative L2 error of solve scales like the ACA
 * Frobenius tolerance times cond(K).
 *
 * Cost (vs DenseLLT O(n^3) factor + O(n^2) solve):
 *   - factorise: O(n * leaf^2) leaves + O(n^2 * r * log(n/leaf)) ACA reads
 *   - solve / column of solve_mat: O(n * r * log(n/leaf))
 *   - log_det: O(1) post-factorise
 *
 * The wrapper exposes the HODLR knobs (leaf, max_rank, tol) at factorise
 * with sensible defaults; callers that want to retune for very large or
 * very ill-conditioned K override per-call.
 */

#ifndef GPR_LINALG_HODLR_INVERSE_H_
#define GPR_LINALG_HODLR_INVERSE_H_

#include "KernelInverse.h"
#include "hodlr/HodlrFactor.h"

namespace gpr {
namespace linalg {

class HodlrInverse final : public KernelInverse {
public:
    /// Factor K via HODLR. Returns true on success, false if any leaf LLT
    /// or any internal SMW inner-block LU is numerically singular (the
    /// caller should fall back to DenseLLTInverse on false). Each
    /// subsequent solve / solve_mat / log_det / trace_inv_times call
    /// requires a successful factorise; otherwise the op throws
    /// std::logic_error.
    ///
    /// @param K        N x N dense SPD matrix; jitter must already be added.
    /// @param leaf     leaf block size (typical 64-128).
    /// @param max_rank cap on per-internal-node ACA rank (typical 40-120).
    /// @param tol      relative Frobenius tolerance for ACA early
    ///                 termination (typical 1e-8).
    // Knob types match HodlrFactor::factoriseDense (int, int, double) so
    // no narrowing happens at the call site. Tasks 3-5 (NystromInverse,
    // ScalapackPDPotrfInverse) follow the same rule: pick the underlying
    // backend's signature.
    [[nodiscard]] bool factorise(const EigenMatrix& K, int leaf = 64,
                                 int max_rank = 120, double tol = 1e-8);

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
    hodlr::HodlrFactor factor_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_HODLR_INVERSE_H_
