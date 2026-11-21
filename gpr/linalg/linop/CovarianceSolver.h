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
// factor code it replaces. The operator backend factors the same action
// with those kernels. The symmetric eigenbasis is an explicit opt-in.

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
    /// ||g|| from the previous evaluation. NaN on the first one.
    double gradient_norm = std::numeric_limits<double>::quiet_NaN();
    /// Number of parameters in g. The per-component budget divides by
    /// the square root of this.
    int parameters = 1;
};

/// Absolute gap the quadrature may leave in the log determinant, and in
/// each trace the gradient differentiates that log determinant into.
///
/// The MAP step stops when ||g|| <= tau, with
/// tau = min(tolerance_func, tolerance_sol). A component is
/// g_j = 1/2 tr(K^{-1} dK_j) - 1/2 alpha^T dK_j alpha, so an error eps
/// in the trace moves g_j by eps/2. Requiring
/// ||delta g|| <= rho * max(||g||, tau) with rho = 1/10 keeps the
/// stop test on the same side of tau outside that neighbourhood, and
/// keeps an L-BFGS step that is proportional to g pointing the same way
/// while ||g|| > tau. Spread evenly over `parameters` components, the
/// trace error, and the log-det remainder that differentiates into it,
/// is at most 2 * rho * max(||g||, tau) / sqrt(parameters). The first
/// evaluation has no ||g|| and uses tau. A constant log-det offset does
/// not move g; a parameter-dependent quadrature error does.
[[nodiscard]] inline double estimatorBudget(double objective_tolerance,
                                            double gradient_tolerance,
                                            double gradient_norm,
                                            int parameters)
{
    const double tau = gradient_tolerance > 0.0
                           ? std::min(objective_tolerance, gradient_tolerance)
                           : objective_tolerance;
    const double scale =
        std::isfinite(gradient_norm) ? std::max(gradient_norm, tau) : tau;
    constexpr double rho = 0.1;
    const double spread =
        std::sqrt(static_cast<double>(std::max(parameters, 1)));
    return 2.0 * rho * scale / spread;
}

class KrylovCovarianceSolver final : public CovarianceSolver {
public:
    /// `covariance` is the full K; `added_diagonal` its noise and jitter s,
    /// so that K - diag(s) is the positive semi-definite part the
    /// preconditioner pivots on.
    KrylovCovarianceSolver(std::shared_ptr<const SymmetricOperator> covariance,
                           Eigen::VectorXd added_diagonal);

    /// Pivot to `rank`, then factor the materialized action with the same
    /// Cholesky the dense path uses. The log determinant and the solves
    /// are that factor, so the estimate has reached `estimatorBudget`.
    /// `setEigenSpectrum` keeps the symmetric eigenbasis instead: at
    /// dimension n that basis spans the scaled matrix and the quadrature
    /// is exact. The pivoted-Cholesky rank stays strictly below the order.
    /// A rank of -1 grows that preconditioner while its residual trace
    /// falls. False when the budget runs out or the factor is not positive
    /// definite. `minimum_probes` is accepted for the call and does not
    /// cap the factorization.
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

    void setVarianceTolerance(double tolerance) noexcept
    {
        variance_tolerance_ = tolerance;
    }

    [[nodiscard]] const Eigen::VectorXd& weights() const noexcept
    {
        return alpha_;
    }
    /// Contiguous observation block, 0 when the Gram has no geometry blocks.
    /// The stronger rung uses these as block-Jacobi blocks. The default
    /// rung is the pivoted Cholesky, not the blocks.
    void setObservationBlock(Eigen::Index block)
    {
        observation_block_ = block > 1 ? block : 0;
    }
    /// The symmetric eigenbasis of the materialized action. Off by
    /// default: prepare factors that action with the dense Cholesky.
    void setEigenSpectrum(bool enabled) noexcept
    {
        eigen_spectrum_ = enabled;
    }
    /// The constant kernel as the rank-one update the dense factor applies
    /// after equilibration. Empty leaves the action as it was assembled.
    void setRankOne(Eigen::VectorXd update)
    {
        rank_one_ = std::move(update);
    }
    /// The pivoted-Cholesky rung. The factor path does not apply it, so the
    /// training posterior leaves it off. The eigenbasis still builds it.
    void setBuildPreconditioner(bool enabled) noexcept
    {
        build_preconditioner_ = enabled;
    }
    /// Which rung produced the factor: "factor", "pivot", "fitc", or "block".
    [[nodiscard]] const char* preconditionerKind() const noexcept
    {
        return preconditioner_kind_;
    }
    /// True when the Hutch++ standard error is within the tolerance.
    [[nodiscard]] bool estimatorReached() const noexcept
    {
        return estimator_reached_;
    }
    /// Variance of the gradient trace estimator, after Hutch++.
    [[nodiscard]] double estimatorVariance() const noexcept
    {
        return estimator_variance_;
    }
    /// Absolute tolerance that variance was compared with.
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
    [[nodiscard]] const Eigen::MatrixXd& probePreconditioned() const noexcept
    {
        return probe_preconditioned_;
    }
    [[nodiscard]] double traceInverse() const;
    [[nodiscard]] double flops() const noexcept { return flops_; }
    [[nodiscard]] Eigen::MatrixXd covarianceInverse() const;
    /// True when prepare stored the Cholesky of the action.
    [[nodiscard]] bool factorized() const noexcept;
    /// L^{-1} B for that factor. Empty when the eigenbasis was requested.
    [[nodiscard]] Eigen::MatrixXd whitenColumns(const Eigen::MatrixXd& B) const;
    [[nodiscard]] Eigen::Index probes() const noexcept
    {
        return factor_.rows() == order() ? order() : probe_solutions_.cols();
    }
    /// One-draw variance of the preconditioned log determinant, the
    /// quantity the probe count was derived from.
    [[nodiscard]] double probeVariance() const noexcept
    {
        return probe_variance_;
    }
    [[nodiscard]] Eigen::Index rank() const noexcept
    {
        return factor_rank_ >= 0 ? factor_rank_ : preconditioner_.rank();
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
    bool eigen_spectrum_ = false;
    bool build_preconditioner_ = true;
    /// u in K = A + u u^T, applied after the equilibrated factor of A.
    Eigen::VectorXd rank_one_;
    /// Cholesky factor of the materialized action, in the physical units
    /// the dense path returns. Empty when the eigenbasis was requested.
    Eigen::MatrixXd factor_;
    /// Rank of a completed factor when it is not stored as the Woodbury
    /// factor. Negative leaves rank() on the pivoted-Cholesky factor.
    /// The matrix-free path leaves this negative: a full factor is not a
    /// silent substitute for the estimator.
    Eigen::Index factor_rank_ = -1;
    double variance_tolerance_ = 0.0;
    mutable std::optional<LanczosVarianceCache> variance_cache_;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_COVARIANCE_SOLVER_H_
