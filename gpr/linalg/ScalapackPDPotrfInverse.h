// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ScalapackPDPotrfInverse.h
 * @brief Cholesky inverse operator for a distributed covariance.
 *
 * The operator owns the factor on a block-cyclic BLACS grid. Every rank
 * participates in factorization, triangular solves and trace reductions.
 * Substitution keeps the transpose across right-hand sides. The trace
 * operation accepts a general dense matrix.
 */

#ifndef GPR_LINALG_SCALAPACK_PDPOTRF_INVERSE_H_
#define GPR_LINALG_SCALAPACK_PDPOTRF_INVERSE_H_

#ifdef GPR_LINALG_SCALAPACK
#include <cstdint>
#include <memory>
#include <vector>

#include "CanonicalTriangular.h"
#include "CholeskyPanels.h"
#include "KernelInverse.h"

namespace gpr {
namespace linalg {

class DistributedState;

class ScalapackPDPotrfInverse final : public KernelInverse {
public:
    ScalapackPDPotrfInverse() = default;
    explicit ScalapackPDPotrfInverse(std::shared_ptr<DistributedState> state);
    /// Scatter a replicated covariance and factor it on this process group.
    [[nodiscard]] bool factorise(const EigenMatrix& covariance);
    /// @brief Factor K in tile order on the BLACS grid.
    ///
    /// @param K_distributed  Per-rank local buffer of the tile-distributed
    ///                       K (column-major, owned slab per the descriptor).
    ///                       On success the operator owns the resulting L slab.
    /// @param desc           9-element BLACS descriptor describing the
    ///                       (n x n) global layout of @p K_distributed on
    ///                       the active grid.
    /// @param n              Global row/column count of K. Must be > 0.
    /// @return True on success. An invalid layout or a nonpositive pivot
    ///         leaves the operator unfactored.
    // Knob types match the distributed factorisation input so no narrowing
    // happens at the call site.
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

    /// Collective materialization for local posterior prediction and LOO.
    [[nodiscard]] EigenMatrix lowerFactor() const;

    /// Collective transfer of lower panels for independent local prediction.
    [[nodiscard]] CholeskyPanels lowerFactorPanels() const;

    /// Collective inverse from a temporary copy of the owned factor. The
    /// factor stays unchanged and no inverse is retained between calls.
    [[nodiscard]] EigenMatrix precision() const;

private:
    [[nodiscard]] DistributedState& state() const;
    void require_factor() const;
    void solveInPlace(double* rhs, const int* desc, int columns) const;

    std::shared_ptr<DistributedState> state_;
    std::uint64_t grid_generation_ = 0;
    std::uint64_t factorization_generation_ = 0;
    std::vector<double> L_dist_{};
    mutable canonical::SubstitutionCache substitution_{};
    int L_desc_[9] = {};
    int n_{0};
    bool factored_{false};
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SCALAPACK

#endif  // GPR_LINALG_SCALAPACK_PDPOTRF_INVERSE_H_
