// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Krylov kernels on a lazy operator: batched preconditioned CG that records
// the Lanczos coefficients of every column (mBCG, Gardner et al. 2018),
// stochastic Lanczos quadrature for log det from those coefficients,
// Gaussian probes in the preconditioner's metric for Hutchinson traces, and
// a Lanczos cache for predictive variances (LOVE, Pleiss et al. 2018) whose
// error is bounded from the Lanczos relation.

#ifndef GPR_LINALG_LINOP_KRYLOV_H_
#define GPR_LINALG_LINOP_KRYLOV_H_

#include <Eigen/Core>
#include <cstdint>
#include <limits>
#include <vector>

#include "Operator.h"
#include "Preconditioner.h"

namespace gpr::linalg::linop {

struct BatchSolveSettings {
    /// Absolute residual 2-norm each column must reach.
    Eigen::VectorXd tolerance;
    /// Operations after which the solve gives up unconverged.
    double flop_budget = 0.0;
    /// Stop after this many steps even when the residual and the budget
    /// allow more. The default is the order, which is CG's exact limit.
    Eigen::Index max_iterations = std::numeric_limits<Eigen::Index>::max();
};

struct BatchSolve {
    Eigen::MatrixXd X;
    /// CG step lengths and direction updates of each column, from which
    /// the Lanczos tridiagonal of the preconditioned operator follows.
    std::vector<std::vector<double>> step;
    std::vector<std::vector<double>> update;
    /// r0^T P^{-1} r0 of each column.
    Eigen::VectorXd initial_norm;
    Eigen::VectorXd residual_norm;
    int iterations = 0;
    double flops = 0.0;
    bool converged = false;
    /// The flop budget stopped the solve before the residual tolerance.
    bool budget_exhausted = false;
    /// Log and squared-log quadratures already reduced on device. Empty on
    /// the host path, which builds them from `step` and `update`.
    std::vector<double> device_log;
    std::vector<double> device_log_squared;
};

/// Preconditioned CG on K X = B, all columns advanced by one block apply per
/// iteration until each meets its tolerance or the budget is spent.
[[nodiscard]] BatchSolve batchConjugateGradients(
    const SymmetricOperator& K, const PivotedCholeskyPreconditioner& P,
    const Eigen::MatrixXd& B, const BatchSolveSettings& settings);

/// e1^T log(T) e1 scaled by r0^T P^{-1} r0 for column j: the quadrature
/// estimate of z^T P^{-1/2} log(P^{-1/2} K P^{-1/2}) P^{-1/2} z.
[[nodiscard]] double lanczosLogQuadrature(const BatchSolve& solve,
                                          Eigen::Index column);

/// The same quadrature for log^2: its mean over Gaussian probes estimates
/// the squared Frobenius norm of log(P^{-1/2} K P^{-1/2}), half the
/// variance of one log det draw.
/// Unlike a sample variance of a few draws it is a trace of a positive
/// semi-definite matrix and does not collapse when the draws agree.
[[nodiscard]] double lanczosSquaredLogQuadrature(const BatchSolve& solve,
                                                 Eigen::Index column);

/// Standard normal draws from a fixed-seed counter generator, identical on
/// every platform and thread count.
[[nodiscard]] Eigen::MatrixXd standardNormalProbes(Eigen::Index rows,
                                                   Eigen::Index cols,
                                                   std::uint64_t seed);

/// Probes needed for the sample mean of draws with this sample variance to
/// reach the standard error `target`; at least the draws already taken.
[[nodiscard]] Eigen::Index probesForStandardError(double sample_variance,
                                                  double target,
                                                  Eigen::Index taken);

[[nodiscard]] double sampleVariance(const Eigen::VectorXd& draws);

/// Iterations CG needs for relative K-norm error `tolerance` at condition
/// number `kappa`: ceil(sqrt(kappa) log(2 / tolerance) / 2).
[[nodiscard]] double conjugateGradientIterations(double kappa,
                                                 double tolerance);

/// Fully reorthogonalised Lanczos of a symmetric matrix. The basis runs to
/// the order, restarting in the orthogonal complement when a start vector
/// is deficient, so the tridiagonal's eigenvalues are the eigenvalues of K.
/// `seed` columns are added into the first start vector: that is the
/// preconditioner subspace recycled into the Krylov space. The temporary
/// matrix is the caller's; this function does not factor it.
struct ReorthogonalizedQuadrature {
    double log_determinant = std::numeric_limits<double>::quiet_NaN();
    /// Conjugacy residual of the completed basis. Zero truncation error
    /// once the basis spans the order; this is the roundoff that remains.
    double residual = std::numeric_limits<double>::infinity();
    bool complete = false;
    Eigen::Index steps = 0;
    Eigen::VectorXd solution;
    /// Z = sqrt(n) V and W = sqrt(n) K^{-1} V for the eigenvector basis V.
    /// The average of w_j^T M z_j is then tr(K^{-1} M).
    Eigen::MatrixXd probes;
    Eigen::MatrixXd solutions;
    double flops = 0.0;
};

[[nodiscard]] ReorthogonalizedQuadrature reorthogonalizedLanczos(
    const Eigen::MatrixXd& K, const Eigen::MatrixXd& seed,
    const Eigen::VectorXd& y, std::uint64_t seed_bits);

/// Lanczos basis of K from one start vector, kept with full
/// reorthogonalisation so that the cached quadratic forms c^T Q T^{-1} Q^T c
/// are lower bounds on c^T K^{-1} c with a computable gap.
class LanczosVarianceCache {
public:
    LanczosVarianceCache(const SymmetricOperator& K,
                         const Eigen::VectorXd& start);

    struct Quadratic {
        Eigen::VectorXd value;        ///< c^T Q T^{-1} Q^T c per column
        Eigen::VectorXd error_bound;  ///< bound on c^T K^{-1} c - value
        bool within_tolerance = false;
        double flops = 0.0;
    };

    /// Extend the basis until every column's bound is below `tolerance` or
    /// the next step would exceed `flop_budget`. `lambda_min` is a lower
    /// bound on the smallest eigenvalue of K (the noise floor).
    [[nodiscard]] Quadratic quadraticDiagonal(const Eigen::MatrixXd& C,
                                              double tolerance,
                                              double lambda_min,
                                              double flop_budget);

    [[nodiscard]] Eigen::Index steps() const noexcept
    {
        return static_cast<Eigen::Index>(alpha_.size());
    }

private:
    bool extend();
    [[nodiscard]] Quadratic evaluate(const Eigen::MatrixXd& C,
                                     double lambda_min) const;

    const SymmetricOperator& K_;
    Eigen::MatrixXd Q_;
    std::vector<double> alpha_;
    std::vector<double> beta_;
    Eigen::VectorXd next_;
    double next_norm_ = 0.0;
    double flops_ = 0.0;
    bool exhausted_ = false;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_KRYLOV_H_
