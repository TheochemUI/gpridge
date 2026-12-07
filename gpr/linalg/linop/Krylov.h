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
#include <vector>

#include "Operator.h"
#include "Preconditioner.h"

namespace gpr::linalg::linop {

struct BatchSolveSettings {
    /// Absolute residual 2-norm each column must reach.
    Eigen::VectorXd tolerance;
    /// Operations after which the solve gives up unconverged.
    double flop_budget = 0.0;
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
    /// False after a residual restart. The CG coefficients of that process
    /// are discarded, so a log determinant quadrature must not use them.
    bool lanczos_intact = true;
};

/// Preconditioned CG on K X = B, all columns advanced by one block apply per
/// iteration until each meets its tolerance or the budget is spent. A column
/// meets the tolerance only when the 2-norm of B minus K X does. The vector
/// carried by the recurrence is not that residual.
[[nodiscard]] BatchSolve batchConjugateGradients(
    const SymmetricOperator& K, const LinearPreconditioner& P,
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

/// Hutchinson++ variance-reduced trace estimator (Meyer, Musco, Musco &
/// Woodruff, SOSA 2021): O(1 / num_queries^2) variance on fast-decaying
/// spectra using three BLAS-3 block applies of `A`.
struct TraceEstimate {
    double trace = 0.0;
    double flops = 0.0;
    Eigen::Index queries = 0;
};

[[nodiscard]] TraceEstimate hutchinsonPlusPlusTrace(
    const SymmetricOperator& A, Eigen::Index num_queries,
    std::uint64_t seed = 0x48757463ULL);

/// Preconditioned Stochastic Lanczos Quadrature log-determinant estimate for
/// SPD K using ANY LinearPreconditioner P with finite logDeterminant():
///   log|K| = log|P| + E[ v^T log(P^{-1/2} K P^{-1/2}) v ]
/// estimated by running preconditioned Lanczos (m_steps) on `num_probes`
/// independent Rademacher/Gaussian probes.
struct LogDetEstimate {
    double logdet = 0.0;
    double std_error = 0.0;
    double flops = 0.0;
    Eigen::Index probes = 0;
};

[[nodiscard]] LogDetEstimate stochasticLanczosLogDet(
    const SymmetricOperator& K, const LinearPreconditioner& P,
    Eigen::Index num_probes = 16, Eigen::Index lanczos_steps = 20,
    std::uint64_t seed = 0x534c514cULL);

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
