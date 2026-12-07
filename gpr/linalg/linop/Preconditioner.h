// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Partial pivoted Cholesky of the kernel part A0 of K = A0 + diag(s), and the
// preconditioner P = F F^T + diag(s) it defines (Gardner et al., "GPyTorch",
// NeurIPS 2018). K - P is the positive semi-definite pivot residual E, so the
// eigenvalues of P^{-1} K lie in [1, 1 + lambda_max(E) / min(s)] and
// 1 + tr(E) / min(s) bounds the condition number CG sees.

#ifndef GPR_LINALG_LINOP_PRECONDITIONER_H_
#define GPR_LINALG_LINOP_PRECONDITIONER_H_

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <functional>
#include <vector>

#include "Operator.h"

namespace gpr::linalg::linop {

struct PartialCholesky {
    Eigen::MatrixXd factor;  ///< order x rank
    std::vector<Eigen::Index> pivots;
    Eigen::VectorXd residual_diagonal;
    /// residual_trace[r] = tr(A0 - F_r F_r^T) after r pivots.
    std::vector<double> residual_trace;
    /// Operations spent, counting column reads at the operator's cost.
    double flops = 0.0;
};

/// Greedy pivoted Cholesky. After each pivot `keep_going(rank, trace,
/// flops)` decides whether to take another; pivoting also stops on a zero
/// residual or at full rank.
[[nodiscard]] PartialCholesky partialPivotedCholesky(
    const SymmetricOperator& kernel,
    const std::function<bool(Eigen::Index, double, double)>& keep_going);

/// Randomized Nystrom low-rank factor F (order x r, F F^T ~ A0) computed from
/// ONE block matvec Y = A0 * Omega (Frangella, Tropp & Udell, SIMAX 2023).
/// Replaces r sequential column reads with one BLAS-3 / OpenMP block apply,
/// producing a factor directly usable by PivotedCholeskyPreconditioner.
[[nodiscard]] Eigen::MatrixXd randomizedNystromFactor(
    const SymmetricOperator& kernel, Eigen::Index rank,
    std::uint64_t seed = 0x4e757374ULL, double* flops_out = nullptr);

/// Convenience builder for a randomized Nystrom preconditioner P = F F^T + diag(s).
[[nodiscard]] PivotedCholeskyPreconditioner randomizedNystromPreconditioner(
    const SymmetricOperator& kernel, Eigen::VectorXd shift, Eigen::Index rank,
    std::uint64_t seed = 0x4e757374ULL, double* flops_out = nullptr);

/// Pivot cost: one column read and the update against the previous pivots.
[[nodiscard]] double pivotFlops(double column_flops, Eigen::Index order,
                                Eigen::Index rank);

/// tr(S_r) for every r, S_r the Schur complement left by the first r rows of
/// the lower factor L. For K = A0 + diag(s) >= A0 it bounds the residual
/// trace of A0 under the same pivot order, at O(n^2) from a factor in hand.
[[nodiscard]] std::vector<double> schurResidualTraces(const Eigen::MatrixXd& L);

class PivotedCholeskyPreconditioner {
public:
    PivotedCholeskyPreconditioner() = default;
    PivotedCholeskyPreconditioner(Eigen::MatrixXd factor,
                                  Eigen::VectorXd shift);

    [[nodiscard]] Eigen::Index order() const noexcept
    {
        return shift_.size();
    }
    [[nodiscard]] Eigen::Index rank() const noexcept
    {
        return factor_.cols();
    }
    [[nodiscard]] bool valid() const noexcept
    {
        return valid_;
    }

    /// P^{-1} X by Woodbury.
    [[nodiscard]] Eigen::MatrixXd solve(const Eigen::MatrixXd& X) const;
    /// P X.
    [[nodiscard]] Eigen::MatrixXd apply(const Eigen::MatrixXd& X) const;
    [[nodiscard]] double logDeterminant() const;
    /// Columns distributed as N(0, P) from standard normal G (order + rank
    /// rows): F G_top + sqrt(s) G_bottom.
    [[nodiscard]] Eigen::MatrixXd sample(const Eigen::MatrixXd& G) const;
    [[nodiscard]] double solveFlops(Eigen::Index rhs) const;

private:
    Eigen::MatrixXd factor_;
    Eigen::VectorXd shift_;
    Eigen::VectorXd inv_shift_;
    Eigen::LLT<Eigen::MatrixXd> capacitance_;
    bool valid_ = false;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_PRECONDITIONER_H_
