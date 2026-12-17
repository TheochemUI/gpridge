// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Partial pivoted Cholesky and randomized Nystrom preconditioners for
// K = A0 + diag(s), plus generic LinearPreconditioner and two-level spectral
// DeflatedPreconditioner interfaces for gpr::linalg::linop Krylov solvers.

#ifndef GPR_LINALG_LINOP_PRECONDITIONER_H_
#define GPR_LINALG_LINOP_PRECONDITIONER_H_

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "Operator.h"

namespace gpr::linalg::linop {

class PivotedCholeskyPreconditioner;

/// @brief Abstract symmetric positive-definite preconditioner P for K X = B.
class LinearPreconditioner {
public:
    virtual ~LinearPreconditioner() = default;

    [[nodiscard]] virtual Eigen::Index order() const noexcept = 0;
    [[nodiscard]] virtual bool valid() const noexcept = 0;
    /// Apply P^{-1} X.
    [[nodiscard]] virtual Eigen::MatrixXd solve(
        const Eigen::MatrixXd& X) const = 0;
    /// Exact or approximate log|P| (NaN if unavailable).
    [[nodiscard]] virtual double logDeterminant() const = 0;
    /// Operation count for P^{-1} X on `rhs` columns.
    [[nodiscard]] virtual double solveFlops(Eigen::Index rhs) const = 0;
};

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

/// Convenience builder for a randomized Nystrom preconditioner P = F F^T +
/// diag(s).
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

class PivotedCholeskyPreconditioner : public LinearPreconditioner {
public:
    PivotedCholeskyPreconditioner() = default;
    PivotedCholeskyPreconditioner(Eigen::MatrixXd factor,
                                  Eigen::VectorXd shift);

    [[nodiscard]] Eigen::Index order() const noexcept override
    {
        return shift_.size();
    }
    [[nodiscard]] Eigen::Index rank() const noexcept
    {
        return factor_.cols();
    }
    [[nodiscard]] bool valid() const noexcept override
    {
        return valid_;
    }

    /// P^{-1} X by Woodbury.
    [[nodiscard]] Eigen::MatrixXd solve(
        const Eigen::MatrixXd& X) const override;
    /// P X.
    [[nodiscard]] Eigen::MatrixXd apply(const Eigen::MatrixXd& X) const;
    [[nodiscard]] double logDeterminant() const override;
    /// Columns distributed as N(0, P) from standard normal G (order + rank
    /// rows): F G_top + sqrt(s) G_bottom.
    [[nodiscard]] Eigen::MatrixXd sample(const Eigen::MatrixXd& G) const;
    [[nodiscard]] double solveFlops(Eigen::Index rhs) const override;

private:
    Eigen::MatrixXd factor_;
    Eigen::VectorXd shift_;
    Eigen::VectorXd inv_shift_;
    Eigen::LLT<Eigen::MatrixXd> capacitance_;
    bool valid_ = false;
};

/// @brief Two-level additive/balanced spectral deflation preconditioner
///   M^{-1} = Q P^{-1} Q^T + W (W^T K W)^{-1} W^T
/// where Q = I - W (W^T K W)^{-1} W^T K (Nicolaides / Nabben-Vuik balanced
/// Neumann-Neumann / recycled Krylov deflation).
///
/// SPD whenever K and P are SPD and W has full column rank, eliminating the
/// deflated eigenmodes in 1 CG step for sequential solves across BO,
/// hyperparameter sweeps, or continuum geometry edits.
class DeflatedPreconditioner final : public LinearPreconditioner {
public:
    DeflatedPreconditioner(std::shared_ptr<const SymmetricOperator> op,
                           std::shared_ptr<const LinearPreconditioner> base,
                           Eigen::MatrixXd subspace);

    [[nodiscard]] Eigen::Index order() const noexcept override
    {
        return base_ ? base_->order() : 0;
    }
    [[nodiscard]] Eigen::Index subspaceRank() const noexcept
    {
        return W_.cols();
    }
    [[nodiscard]] bool valid() const noexcept override
    {
        return valid_;
    }

    [[nodiscard]] Eigen::MatrixXd solve(
        const Eigen::MatrixXd& X) const override;
    [[nodiscard]] double logDeterminant() const override;
    [[nodiscard]] double solveFlops(Eigen::Index rhs) const override;

private:
    std::shared_ptr<const SymmetricOperator> op_;
    std::shared_ptr<const LinearPreconditioner> base_;
    Eigen::MatrixXd W_;                   ///< n x k deflation basis
    Eigen::MatrixXd KW_;                  ///< n x k cached K * W
    Eigen::LLT<Eigen::MatrixXd> coarse_;  ///< Cholesky of E = W^T K W
    bool valid_ = false;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_PRECONDITIONER_H_
