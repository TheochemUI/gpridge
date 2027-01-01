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
// factor code it replaces. The Krylov backend answers them with
// preconditioned batched CG, stochastic Lanczos quadrature and Lanczos
// variance caching, to tolerances its caller derives from the objective.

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
}  // namespace gpr::linalg

namespace gpr::linalg::linop {

class CovarianceSolver {
public:
    virtual ~CovarianceSolver() = default;

    [[nodiscard]] virtual Eigen::Index order() const = 0;
    [[nodiscard]] virtual Eigen::VectorXd solve(
        const Eigen::VectorXd& y) const = 0;
    [[nodiscard]] virtual double logDeterminant() const = 0;
    [[nodiscard]] virtual double inverseQuadratic(
        const Eigen::VectorXd& y) const = 0;
    /// diag(B^T K^{-1} B), the explained part of a posterior variance.
    [[nodiscard]] virtual Eigen::VectorXd quadraticDiagonal(
        const EigenMatrix& B) const = 0;
    /**
     * @brief Posterior variance diagonal diag(prior) - diag(B^T K^{-1} B).
     *
     * Dense Cholesky solvers evaluate the bordered pivots directly;
     * approximate solvers may subtract their certified quadratic estimate
     * from the prior.
     *
     * @param B Cross covariance between the training rows, in factor
     *          order, and the query columns.
     * @param prior Prior variance of each query column.
     * @return One posterior variance per column of @p B.
     * @throws std::invalid_argument if @p prior and @p B disagree.
     */
    [[nodiscard]] virtual Eigen::VectorXd posteriorVarianceDiagonal(
        const EigenMatrix& B, const Eigen::VectorXd& prior) const;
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
    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::VectorXd& y) const override;
    [[nodiscard]] double logDeterminant() const override;
    [[nodiscard]] double inverseQuadratic(
        const Eigen::VectorXd& y) const override;
    [[nodiscard]] Eigen::VectorXd quadraticDiagonal(
        const EigenMatrix& B) const override;
    /**
     * @brief Bordered Cholesky posterior variance diagonal.
     *
     * Reads the resident device factor when one is attached, else the host
     * factor through the backend. Each pivot is an ExactSum reduction
     * checked by requireStablePosteriorVariance.
     *
     * @throws StableVarianceError if a stable pivot is not finite or is
     *         materially negative.
     */
    [[nodiscard]] Eigen::VectorXd posteriorVarianceDiagonal(
        const EigenMatrix& B, const Eigen::VectorXd& prior) const override;
    /// @brief Check the pivots of a block already whitened by this factor.
    [[nodiscard]] Eigen::VectorXd diagonalFromWhitened(
        const EigenMatrix& solved, const Eigen::VectorXd& prior) const;

    /**
     * @brief Relative forward error of a Schur complement that this factor's
     *        triangular solve produced (choleskySchurRelativeError).
     *
     * Reads the resident device factor when one is attached, else the host
     * factor, else the cached distributed factor when the host factor is
     * empty. Collective when the factor is distributed.
     */
    [[nodiscard]] double schurRelativeError() const;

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

enum class KrylovPreconditionerKind {
    PivotedCholesky,
    RandomizedNystrom,
};

class KrylovCovarianceSolver final : public CovarianceSolver {
public:
    /// `covariance` is the full K; `added_diagonal` its noise and jitter s,
    /// so that K - diag(s) is the positive semi-definite part the
    /// preconditioner pivots on.
    KrylovCovarianceSolver(std::shared_ptr<const SymmetricOperator> covariance,
                           Eigen::VectorXd added_diagonal);

    void setPreconditionerKind(KrylovPreconditionerKind kind) noexcept
    {
        preconditioner_kind_ = kind;
    }

    /**
     * @brief Prepare one objective solve and its probe estimates.
     *
     * @param y Right-hand side, with length order().
     * @param rank Preconditioner rank. The PivotedCholesky branch pivots up
     *        to this many columns and stops early when the flop budget is
     *        spent. The RandomizedNystrom branch does not pivot. It builds a
     *        Nystrom factor of at most min(rank, order()) columns, and of
     *        none when `rank` is not positive. Its sketch counts against
     *        the flop budget but is not cut short by it.
     * @param tolerances Accuracies in the objective's units.
     *        `tolerances.objective` must be positive. Each column is solved
     *        to residualTolerance(`tolerances.objective`, noise floor).
     *        When `tolerances.gradient` and
     *        `tolerances.inverse_trace_weight` are both positive, the trace
     *        estimate can raise the probe count.
     * @param flop_budget Operation allowance. Positive infinity is the
     *        forced path. On that path a forecast is declined for size only
     *        when it exceeds both max(4 n, 4096) and the integer quotient
     *        4096 * 4096 / n. At the quotient, probeSolutions() and
     *        probePreconditioned() together use at most 256 MiB. That
     *        figure is those two matrices, not the memory of the solve.
     *        Above order 2048 the quotient is below the cap, so the forced
     *        path keeps the cap. A finite budget returns false when the
     *        forecast exceeds max(4 n, 4096).
     * @param seed Seeds the probe stream (seed + batch per batch) and, for
     *        RandomizedNystrom, the Nystrom sketch (seed ^ 0x4e757374).
     * @return true once @p y is recorded and the weights, probe matrices
     *         and log-determinant draws for that request are stored.
     *         false, with @p y left unrecorded, when the preconditioner is
     *         not valid, a batch does not converge (including when its
     *         conjugate gradients run out of the flop budget left after the
     *         preconditioner and earlier batches), a residual restart has
     *         discarded its Lanczos coefficients, a quadrature value is not
     *         finite, the forecast's variance is not finite or the count
     *         does not fit in an index, the forecast exceeds the size cap
     *         above, or the remaining probes would exceed @p flop_budget.
     *         Probe columns and weights() written before that return stay
     *         stored. When the preconditioner is not valid, no probe is
     *         written: the probe matrices and log-determinant draws still
     *         hold the previous call's values.
     * @throws std::invalid_argument when @p y has the wrong length or
     *         `tolerances.objective` is not positive.
     */
    [[nodiscard]] bool prepare(const Eigen::VectorXd& y, Eigen::Index rank,
                               const KrylovTolerances& tolerances,
                               double flop_budget, std::uint64_t seed);

    [[nodiscard]] Eigen::Index order() const override;
    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::VectorXd& y) const override;
    [[nodiscard]] double logDeterminant() const override;
    [[nodiscard]] double inverseQuadratic(
        const Eigen::VectorXd& y) const override;
    /// Lanczos-cached quadratic forms, each within the noise-floor bound of
    /// `variance_tolerance` set by setVarianceTolerance.
    [[nodiscard]] Eigen::VectorXd quadraticDiagonal(
        const EigenMatrix& B) const override;

    void setVarianceTolerance(double tolerance) noexcept
    {
        variance_tolerance_ = tolerance;
    }

    [[nodiscard]] const Eigen::VectorXd& weights() const noexcept
    {
        return alpha_;
    }
    /// W = K^{-1} Z and P^{-1} Z for probes Z ~ N(0, P), so that
    /// E[sum_j W_j^T M (P^{-1} Z)_j] / m = tr(K^{-1} M).
    [[nodiscard]] const Eigen::MatrixXd& probeSolutions() const noexcept
    {
        return probe_solutions_;
    }
    [[nodiscard]] const Eigen::MatrixXd& probePreconditioned() const noexcept
    {
        return probe_preconditioned_;
    }
    [[nodiscard]] double traceInverse() const;
    [[nodiscard]] double flops() const noexcept
    {
        return flops_;
    }
    [[nodiscard]] Eigen::Index probes() const noexcept
    {
        return probe_solutions_.cols();
    }
    [[nodiscard]] Eigen::Index rank() const noexcept
    {
        return preconditioner_.rank();
    }
    [[nodiscard]] double noiseFloor() const noexcept
    {
        return noise_floor_;
    }
    /// Absolute residual each column is solved to: y^T K^{-1} y then errs by
    /// at most r^T K^{-1} r <= (r^T r) / min(s) = objective tolerance.
    [[nodiscard]] static double residualTolerance(double objective_tolerance,
                                                  double noise_floor);

private:
    /// Batch CG on B with at most order() iterations, the exact-arithmetic
    /// termination bound.
    [[nodiscard]] BatchSolve solveColumns(const Eigen::MatrixXd& B,
                                          double residual) const;

    std::shared_ptr<const SymmetricOperator> covariance_;
    Eigen::VectorXd added_diagonal_;
    double noise_floor_ = 0.0;
    KrylovPreconditionerKind preconditioner_kind_ =
        KrylovPreconditionerKind::PivotedCholesky;
    PivotedCholeskyPreconditioner preconditioner_;
    Eigen::VectorXd alpha_;
    Eigen::VectorXd y_;
    Eigen::MatrixXd probe_solutions_;
    Eigen::MatrixXd probe_preconditioned_;
    Eigen::VectorXd logdet_draws_;
    double residual_ = 0.0;
    double flops_ = 0.0;
    double variance_tolerance_ = 0.0;
    mutable std::optional<LanczosVarianceCache> variance_cache_;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_COVARIANCE_SOLVER_H_
