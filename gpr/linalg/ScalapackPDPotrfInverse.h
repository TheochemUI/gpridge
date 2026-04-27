// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file ScalapackPDPotrfInverse.h
 * @brief Distributed ScaLAPACK pdpotrf-based KernelInverse impl.
 *
 * First @c Kind::Distributed concrete impl of @ref KernelInverse: the four
 * ops (solve / solve_mat / log_det / trace_inv_times) are MPI collectives
 * over the BLACS process grid managed by @c gpr::linalg::ScalapackState.
 * Every rank must enter each op together, so @c ProbeExecutor (Task 5)
 * runs the probe loop on every rank rather than partitioning probes
 * round-robin (which would deadlock at the next pdtrsm).
 *
 * The factorise entry point takes a tile-distributed K buffer (per a
 * 9-element BLACS descriptor) plus the global dimension n, calls
 * @c gpr::linalg::cholesky_distributed (in-place pdpotrf), and stores
 * the resulting distributed L factor in the operator's own state. The
 * dense K cannot be the input here -- this impl is built to consume the
 * distributed buffer assembled via the
 * @c GaussianProcessRegression::decomposeCovarianceMatrixScalapack tile
 * loop pattern.
 *
 * Backend-equivalent to @c DenseLLTInverse on SPD K within 1e-10 relative
 * error at @c np=1 (single-rank distributed-plumbing pin) on the 200-row
 * PSD fixture used in @c KernelInverseTest.cpp. Multi-rank correctness
 * (np=4) is exercised by the upstream integration tests; this wrapper
 * covers the routing layer.
 *
 * Cost:
 *   - factorise: O(n^3 / 3) pdpotrf, parallelised over the BLACS grid.
 *   - solve / column of solve_mat: two pdtrsm's (forward + back), each
 *     O(n^2) global FLOPs over the grid.
 *   - log_det: O(n) diagonal traversal of L on the diagonal owners
 *     followed by an ordered_sum_bcast collective.
 *   - trace_inv_times(A): two pdtrsm's of an n x n RHS = O(n^3) global
 *     FLOPs (matches the dense LLT cost; no extra ScaLAPACK trace
 *     primitive avoids materialising K^{-1} A explicitly).
 *
 * Symmetry contract: @c trace_inv_times treats A as a general dense
 * matrix; @c trace_cholesky_solve_scalapack does not exploit symmetry
 * of A. Inherits the base contract silently.
 */

#ifndef GPR_LINALG_SCALAPACK_PDPOTRF_INVERSE_H_
#define GPR_LINALG_SCALAPACK_PDPOTRF_INVERSE_H_

#ifdef GPR_LINALG_SCALAPACK

#include <vector>

#include "KernelInverse.h"

namespace gpr {
namespace linalg {

class ScalapackPDPotrfInverse final : public KernelInverse {
public:
    /// Factor K via pdpotrf on the BLACS grid.
    ///
    /// @param K_distributed  Per-rank local buffer of the tile-distributed
    ///                       K (column-major, owned slab per the descriptor).
    ///                       The buffer is consumed (moved into the in-place
    ///                       pdpotrf scratch); on success the operator owns
    ///                       the resulting L slab.
    /// @param desc           9-element BLACS descriptor describing the
    ///                       (n x n) global layout of @p K_distributed on
    ///                       the active grid.
    /// @param n              Global row/column count of K. Must be > 0.
    /// @return @c true on success, @c false if @p n <= 0 or pdpotrf reports
    ///         non-zero info (i.e. K not numerically PD on the distributed
    ///         layout). Each subsequent solve / solve_mat / log_det /
    ///         trace_inv_times call requires a successful factorise;
    ///         otherwise the op throws @c std::logic_error.
    // Knob types match linalg::cholesky_distributed's signature
    // (std::vector<double>, const int*, int) so no narrowing happens at
    // the call site. Mirrors the rule already locked in for HodlrInverse
    // and NystromInverse: pick the underlying backend's signature.
    [[nodiscard]] bool factorise(std::vector<double> K_distributed,
                                 const int desc[9], int n);

    [[nodiscard]] Kind kind() const noexcept override
    {
        return Kind::Distributed;
    }
    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::VectorXd& b) const override;
    [[nodiscard]] EigenMatrix solve_mat(const EigenMatrix& B) const override;
    [[nodiscard]] double log_det() const override;
    [[nodiscard]] double trace_inv_times(const EigenMatrix& A) const override;

private:
    // Always reseed ScalapackState's singleton L_cache_ from this
    // operator's own L_dist_ before each backend op. There is no
    // fast-path: even when has_cached_L() && cached_n() == n_, the
    // cached L may belong to a sibling ScalapackPDPotrfInverse that
    // factorised a different K of matching dimension between this
    // operator's factorise and its next solve. Skipping the reseed in
    // that case would produce silent wrong answers. Reseed cost is
    // a vector copy of L_dist_ plus a 9-int descriptor copy and is
    // dominated by the pdtrsm pair that immediately follows.
    void prime_cache_for_op() const;

    std::vector<double> L_dist_{};
    int L_desc_[9] = {};
    int n_{0};
    bool factored_{false};
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACK

#endif  // GPR_LINALG_SCALAPACK_PDPOTRF_INVERSE_H_
