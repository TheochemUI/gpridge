// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Solvers for the conditioned training Gram K = A0 + diag(s) + u u^T.
//
// Every consumer of K (conditioning, prediction weights, posterior variance,
// the hyperparameter objective and its gradient) asks for the same four
// quantities: K^{-1} y, log det K, y^T K^{-1} y and diag(B^T K^{-1} B). The
// dense backend answers them with the Cholesky factor and the existing
// BackendContext kernels, call for call, so results are bitwise those of the
// factor code it replaces. The operator backend only applies K: CG for the
// solves, stochastic Lanczos quadrature for log det K and Hutchinson probes
// for the traces.

#ifndef GPR_LINALG_LINOP_COVARIANCE_SOLVER_H_
#define GPR_LINALG_LINOP_COVARIANCE_SOLVER_H_

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <optional>

#include "../../../backend/Macros.h"
#include "Krylov.h"
#include "Operator.h"
#include "Preconditioner.h"

namespace gpr::linalg {
class BackendContext;
class KokkosFactor;
}

namespace gpr::linalg::linop {

class CovarianceSolver {
public:
    virtual ~CovarianceSolver() = default;

    [[nodiscard]] virtual Eigen::Index order() const = 0;
    [[nodiscard]] virtual Eigen::VectorXd solve(const Eigen::VectorXd& y) const = 0;
    [[nodiscard]] virtual double logDeterminant() const = 0;
    [[nodiscard]] virtual double inverseQuadratic(
        const Eigen::VectorXd& y) const = 0;
    /// diag(B^T K^{-1} B), the explained part of a posterior variance.
    [[nodiscard]] virtual Eigen::VectorXd quadraticDiagonal(
        const EigenMatrix& B) const = 0;
};

/// Results of the dense backend for the factor they were computed from.
/// A hit requires the factor to be equal entry for entry, so a hit returns
/// the bits a recomputation would. Only the inverse is kept: the entry
/// compare costs O(n^2) per call, which an O(n^3) inverse repays and a
/// variance diagonal, already cached upstream by the variance solve, does
/// not.
class DenseResultCache {
public:
    [[nodiscard]] const EigenMatrix* inverse(const EigenMatrix& factor) const;
    void storeInverse(const EigenMatrix& factor, const EigenMatrix& inverse);
    void clear();

    /// Evaluations that missed, for tests.
    [[nodiscard]] long inverseEvaluations() const noexcept
    {
        return inverse_evaluations_;
    }

private:
    EigenMatrix inverse_factor_;
    EigenMatrix inverse_;
    bool inverse_valid_ = false;
    long inverse_evaluations_ = 0;
};

/// K = L L^T held in caller storage, operated on through BackendContext.
class DenseCholeskySolver final : public CovarianceSolver {
public:
    DenseCholeskySolver(BackendContext& backend, const EigenMatrix& factor,
                        DenseResultCache* cache = nullptr,
                        std::shared_ptr<const KokkosFactor> resident = nullptr);

    /// factor factor^T = covariance + rank_one rank_one^T.
    [[nodiscard]] static bool factorize(BackendContext& backend,
                                        const EigenMatrix& covariance,
                                        const Eigen::VectorXd& rank_one,
                                        EigenMatrix& factor);

    [[nodiscard]] Eigen::VectorXd whiten(const Eigen::VectorXd& y) const;
    [[nodiscard]] EigenMatrix whitenColumns(const EigenMatrix& B) const;
    [[nodiscard]] Eigen::VectorXd unwhiten(const Eigen::VectorXd& b) const;
    [[nodiscard]] EigenMatrix unwhitenColumns(const EigenMatrix& B) const;
    /// K^{-1} B through the two triangular solves.
    [[nodiscard]] EigenMatrix solveColumns(const EigenMatrix& B) const;
    [[nodiscard]] double halfLogDeterminant() const;
    [[nodiscard]] EigenMatrix inverse() const;

    [[nodiscard]] Eigen::Index order() const override;
    [[nodiscard]] Eigen::VectorXd solve(const Eigen::VectorXd& y) const override;
    [[nodiscard]] double logDeterminant() const override;
    [[nodiscard]] double inverseQuadratic(
        const Eigen::VectorXd& y) const override;
    [[nodiscard]] Eigen::VectorXd quadraticDiagonal(
        const EigenMatrix& B) const override;

private:
    BackendContext& backend_;
    const EigenMatrix& factor_;
    DenseResultCache* cache_;
    std::shared_ptr<const KokkosFactor> resident_;
};

/// Accuracy the Krylov backend must deliver, in the objective's units.
struct KrylovTolerances {
    /// Absolute error allowed on the negative log marginal likelihood.
    double objective = 0.0;
    /// Absolute error allowed on each gradient component.
    double gradient = 0.0;
    /// Coefficient of tr(K^{-1}) in the gradient (the likelihood-noise
    /// component carries half the noise variance); zero when absent.
    double inverse_trace_weight = 0.0;
};

/// @brief Matrix-free solver for K: preconditioned batched CG, stochastic
/// Lanczos quadrature for log det K and Hutchinson probes for the traces.
///
/// K is only applied. The preconditioner is a pivoted Cholesky factor of
/// K - diag(s) of rank below the order, optionally with the FITC diagonal
/// or block Jacobi on the observation blocks; no n by n matrix is formed.
class KrylovCovarianceSolver final : public CovarianceSolver {
public:
    /// `covariance` is the full K; `added_diagonal` its noise and jitter s,
    /// so that K - diag(s) is the positive semi-definite part the
    /// preconditioner pivots on.
    KrylovCovarianceSolver(std::shared_ptr<const SymmetricOperator> covariance,
                           Eigen::VectorXd added_diagonal);

    /// @brief Pivot to `rank`, then solve for y and enough probes that the
    /// log-determinant and trace estimates meet `tolerances`.
    ///
    /// The probe count starts at max(2, `minimum_probes`) and grows until
    /// the standard error of the log determinant is at most twice the
    /// objective tolerance and, when the gradient carries tr(K^{-1}), the
    /// trace's standard error times its weight is at most the gradient
    /// tolerance. A rank of -1 is adaptive: it grows the pivoted factor,
    /// then tries the FITC diagonal and block Jacobi, and never reaches the
    /// order. True only when the estimate reached those tolerances. False
    /// when `flop_budget` runs out, CG does not converge, or the estimate
    /// stays short; estimatorReached() then reports the miss.
    [[nodiscard]] bool prepare(const Eigen::VectorXd& y, Eigen::Index rank,
                               const KrylovTolerances& tolerances,
                               double flop_budget, std::uint64_t seed,
                               Eigen::Index minimum_probes = 0);

    [[nodiscard]] Eigen::Index order() const override;
    [[nodiscard]] Eigen::VectorXd solve(const Eigen::VectorXd& y) const override;
    [[nodiscard]] double logDeterminant() const override;
    [[nodiscard]] double inverseQuadratic(
        const Eigen::VectorXd& y) const override;
    /// Lanczos-cached quadratic forms, each within the noise-floor bound of
    /// `variance_tolerance` set by setVarianceTolerance.
    [[nodiscard]] Eigen::VectorXd quadraticDiagonal(
        const EigenMatrix& B) const override;
    /// @brief K^{-1} B by batched CG to the residual of the objective.
    [[nodiscard]] Eigen::MatrixXd solveColumns(const Eigen::MatrixXd& B) const;

    void setVarianceTolerance(double tolerance) noexcept
    {
        variance_tolerance_ = tolerance;
    }

    [[nodiscard]] const Eigen::VectorXd& weights() const noexcept
    {
        return alpha_;
    }
    /// @brief Contiguous observation block, 0 when the Gram has no geometry
    /// blocks. The block-Jacobi rung uses these blocks.
    void setObservationBlock(Eigen::Index block)
    {
        observation_block_ = block > 1 ? block : 0;
    }
    /// @brief Which rung produced the preconditioner: "pivot", "fitc" or
    /// "block".
    [[nodiscard]] const char* preconditionerKind() const noexcept
    {
        return preconditioner_kind_;
    }
    /// @brief True when the last prepare met its tolerances.
    [[nodiscard]] bool estimatorReached() const noexcept
    {
        return estimator_reached_;
    }
    /// @brief Squared standard error of the log-determinant estimate.
    [[nodiscard]] double estimatorVariance() const noexcept
    {
        return estimator_variance_;
    }
    /// @brief Standard error that estimate had to reach, twice the
    /// objective tolerance.
    [[nodiscard]] double estimatorTolerance() const noexcept
    {
        return estimator_tolerance_;
    }
    /// W = K^{-1} Z for the Hutch++ probes Z. The mean of w_j^T M z_j is
    /// the Hutch++ estimate of tr(K^{-1} M).
    [[nodiscard]] const Eigen::MatrixXd& probeSolutions() const noexcept
    {
        return probe_solutions_;
    }
    /// @brief The probes Z matching probeSolutions().
    [[nodiscard]] const Eigen::MatrixXd& probePreconditioned() const noexcept
    {
        return probe_preconditioned_;
    }
    /// @brief Hutch++ estimate of tr(K^{-1}).
    [[nodiscard]] double traceInverse() const;
    /// @brief Floating-point operations the last prepare spent.
    [[nodiscard]] double flops() const noexcept { return flops_; }
    /// @brief Columns of the trace estimator: the Hutch++ subspace plus the
    /// residual probes.
    [[nodiscard]] Eigen::Index probes() const noexcept
    {
        return probe_solutions_.cols();
    }
    /// @brief Residual probes of the log determinant and the trace, the
    /// count the tolerance and `minimum_probes` decide.
    [[nodiscard]] Eigen::Index residualProbes() const noexcept
    {
        return logdet_draws_.size();
    }
    /// @brief One-draw variance of the preconditioned log determinant, the
    /// quantity the probe count was derived from.
    [[nodiscard]] double probeVariance() const noexcept
    {
        return probe_variance_;
    }
    /// @brief Rank of the pivoted-Cholesky preconditioner.
    [[nodiscard]] Eigen::Index rank() const noexcept
    {
        return preconditioner_.rank();
    }
    /// @brief Bytes held now: the operator, the preconditioner, the probes,
    /// the weights and the variance cache.
    [[nodiscard]] std::uint64_t residentBytes() const noexcept
    {
        return resident_bytes_;
    }
    /// @brief High-water mark of every allocation since the last prepare:
    /// the operator and its apply workspace, the pivots, the probe draws,
    /// the CG blocks, the stored probes and the variance cache.
    [[nodiscard]] std::uint64_t peakBytes() const noexcept
    {
        return peak_bytes_;
    }
    [[nodiscard]] double noiseFloor() const noexcept { return noise_floor_; }
    /// Absolute residual each column is solved to: y^T K^{-1} y then errs by
    /// at most r^T K^{-1} r <= (r^T r) / min(s) = objective tolerance.
    [[nodiscard]] static double residualTolerance(double objective_tolerance,
                                                  double noise_floor);

private:
    /// Batch CG on B with at most order() iterations, the exact-arithmetic
    /// termination bound.
    [[nodiscard]] BatchSolve solveColumns(const Eigen::MatrixXd& B,
                                          double residual) const;
    /// @brief Raise the high-water mark to the operator plus `transient` bytes.
    void notePeak(std::uint64_t transient) const noexcept;

    std::shared_ptr<const SymmetricOperator> covariance_;
    Eigen::VectorXd added_diagonal_;
    double noise_floor_ = 0.0;
    PivotedCholeskyPreconditioner preconditioner_;
    Eigen::VectorXd alpha_;
    Eigen::VectorXd y_;
    Eigen::MatrixXd probe_solutions_;
    Eigen::MatrixXd probe_preconditioned_;
    Eigen::VectorXd logdet_draws_;
    double residual_ = 0.0;
    double flops_ = 0.0;
    double probe_variance_ = 0.0;
    double estimator_variance_ = 0.0;
    double estimator_tolerance_ = 0.0;
    bool estimator_reached_ = false;
    Eigen::Index observation_block_ = 0;
    const char* preconditioner_kind_ = "pivot";
    Eigen::Index subspace_columns_ = 0;
    std::uint64_t resident_bytes_ = 0;
    mutable std::uint64_t peak_bytes_ = 0;
    double variance_tolerance_ = 0.0;
    mutable std::optional<LanczosVarianceCache> variance_cache_;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_COVARIANCE_SOLVER_H_
