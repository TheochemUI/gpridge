// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CovarianceSolver.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../BackendContext.h"
#include "gpr/linalg/SafeMath.h"

namespace gpr::linalg::linop {

namespace {

bool sameEntries(const EigenMatrix& a, const EigenMatrix& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.size() == 0 || std::memcmp(a.data(), b.data(),
                                         static_cast<std::size_t>(a.size()) *
                                             sizeof(double)) == 0);
}

// probe_solutions_ and probe_preconditioned_ are the two published probe
// matrices, each n by probes doubles: 16 n bytes per probe. The ceiling
// is the integer quotient 4096 * 4096 / n. At that count the two matrices
// use at most two dense factors of the auto-dispatch floor, order 4096:
// 2 * 4096 * 4096 * 8 bytes, which is 256 MiB. That 256 MiB is the storage
// of those two matrices. It is not a bound on the rest of the solve.
Eigen::Index forcedProbeCeiling(Eigen::Index order)
{
    constexpr std::int64_t kAutoDispatchOrder = 4096;
    if (order <= 0) return 0;
    const std::int64_t probes = (kAutoDispatchOrder * kAutoDispatchOrder) /
                                static_cast<std::int64_t>(order);
    return static_cast<Eigen::Index>(probes);
}

}  // namespace

Eigen::VectorXd CovarianceSolver::posteriorVarianceDiagonal(
    const EigenMatrix& B, const Eigen::VectorXd& prior) const
{
    if (prior.size() != B.cols())
        throw std::invalid_argument(
            "posterior prior and cross covariance disagree");
    return prior - quadraticDiagonal(B);
}

const EigenMatrix* DenseResultCache::inverse(const EigenMatrix& factor) const
{
    return factor.size() != 0 && inverse_valid_ &&
                   sameEntries(factor, inverse_factor_)
               ? &inverse_
               : nullptr;
}

void DenseResultCache::storeInverse(const EigenMatrix& factor,
                                    const EigenMatrix& inverse)
{
    ++inverse_evaluations_;
    if (factor.size() == 0) {
        inverse_valid_ = false;
        return;
    }
    inverse_factor_ = factor;
    inverse_ = inverse;
    inverse_valid_ = true;
}

void DenseResultCache::clear()
{
    inverse_factor_.resize(0, 0);
    inverse_.resize(0, 0);
    inverse_valid_ = false;
}

DenseCholeskySolver::DenseCholeskySolver(
    BackendContext& backend, const EigenMatrix& factor, DenseResultCache* cache,
    std::shared_ptr<const KokkosFactor> resident)
    : backend_(backend),
      factor_(factor),
      cache_(cache),
      resident_(std::move(resident))
{
}

bool DenseCholeskySolver::factorize(BackendContext& backend,
                                    const EigenMatrix& covariance,
                                    const Eigen::VectorXd& rank_one,
                                    EigenMatrix& factor)
{
    return backend.cholesky(covariance, factor) &&
           backend.cholesky_rank_update(factor, rank_one);
}

Eigen::VectorXd DenseCholeskySolver::whiten(const Eigen::VectorXd& y) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) {
        const EigenMatrix rhs = y;
        return resident_->forward(rhs).col(0);
    }
#endif
    return backend_.forward_solve(factor_, y);
}

EigenMatrix DenseCholeskySolver::whitenColumns(const EigenMatrix& B) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) return resident_->forward(B);
#endif
    return backend_.forward_solve_mat(factor_, B);
}

EigenMatrix DenseCholeskySolver::unwhitenColumns(const EigenMatrix& B) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) return resident_->backward(B);
#endif
    return backend_.back_solve_mat(factor_, B);
}

EigenMatrix DenseCholeskySolver::solveColumns(const EigenMatrix& B) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) return resident_->solve(B);
#endif
    return backend_.solve_covariance_mat(factor_, B);
}

Eigen::VectorXd DenseCholeskySolver::unwhiten(const Eigen::VectorXd& b) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) {
        const EigenMatrix rhs = b;
        return resident_->backward(rhs).col(0);
    }
#endif
    return backend_.back_solve(factor_, b);
}

double DenseCholeskySolver::halfLogDeterminant() const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) return resident_->halfLogDeterminant();
#endif
    return backend_.log_det_cholesky(factor_);
}

EigenMatrix DenseCholeskySolver::inverse() const
{
    const auto build_inverse = [&]() {
#ifdef GPR_LINALG_KOKKOS
        if (resident_) return resident_->inverse();
#endif
        return backend_.cholesky_inverse(factor_);
    };
    if (cache_ == nullptr) return build_inverse();
    if (const EigenMatrix* hit = cache_->inverse(factor_)) return *hit;
    EigenMatrix result = build_inverse();
    cache_->storeInverse(factor_, result);
    return result;
}

Eigen::Index DenseCholeskySolver::order() const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) return resident_->order();
#endif
#ifdef GPR_LINALG_SCALAPACK
    if (factor_.size() == 0) return backend_.distributed().cached_n();
#endif
    return factor_.rows();
}

Eigen::VectorXd DenseCholeskySolver::solve(const Eigen::VectorXd& y) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) {
        const EigenMatrix rhs = y;
        return resident_->solve(rhs).col(0);
    }
#endif
    return backend_.solve_covariance(factor_, y);
}

double DenseCholeskySolver::logDeterminant() const
{
    return 2.0 * halfLogDeterminant();
}

double DenseCholeskySolver::inverseQuadratic(const Eigen::VectorXd& y) const
{
    const Eigen::VectorXd b = whiten(y);
    return b.dot(b);
}

Eigen::VectorXd DenseCholeskySolver::quadraticDiagonal(
    const EigenMatrix& B) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_) return resident_->squaredNorms(B);
#endif
    return backend_.forward_solve_mat_colwise_squared_norm(factor_, B);
}

Eigen::VectorXd DenseCholeskySolver::posteriorVarianceDiagonal(
    const EigenMatrix& B, const Eigen::VectorXd& prior) const
{
#ifdef GPR_LINALG_KOKKOS
    // Use the same resident factor for the mean and the variance.
    if (resident_)
        return diagonalFromWhitened(resident_->forward(B), prior);
#endif
    return backend_.bordered_cholesky_diagonal(factor_, B, prior);
}

Eigen::VectorXd DenseCholeskySolver::diagonalFromWhitened(
    const EigenMatrix& solved, const Eigen::VectorXd& prior) const
{
#ifdef GPR_LINALG_KOKKOS
    if (resident_)
        return borderedCholeskyDiagonalWith(
            prior, solved, [&] { return resident_->schurRelativeError(); });
#endif
#ifdef GPR_LINALG_SCALAPACK
    if (factor_.size() == 0 && backend_.distributed().has_cached_L() &&
        backend_.distributed().cached_n() == solved.rows())
        return borderedCholeskyDiagonalWith(
            prior, solved, [&] { return schurRelativeError(); },
            [&](Eigen::Index col, double pivot, double signal) {
                return cachedSchurQueryBound(solved.col(col), pivot, signal,
                                             backend_.distributed());
            });
#endif
    return borderedCholeskyDiagonal(prior, solved, factor_);
}

double DenseCholeskySolver::schurRelativeError() const
{
    const double compensated =
        static_cast<double>(kStablePosteriorVarianceRoundoffUlps) *
        std::numeric_limits<double>::epsilon();
#ifdef GPR_LINALG_KOKKOS
    if (resident_) return resident_->schurRelativeError();
#endif
    if (factor_.size() != 0) return denseCholeskySchurRelativeError(factor_);
#ifdef GPR_LINALG_SCALAPACK
    if (backend_.distributed().has_cached_L())
        return backend_.cached_factor_schur_relative_error(
            static_cast<int>(order()));
#endif
    return compensated;
}

KrylovCovarianceSolver::KrylovCovarianceSolver(
    std::shared_ptr<const SymmetricOperator> covariance,
    Eigen::VectorXd added_diagonal)
    : covariance_(std::move(covariance)),
      added_diagonal_(std::move(added_diagonal))
{
    if (!covariance_ || added_diagonal_.size() != covariance_->order() ||
        added_diagonal_.size() == 0 || !(added_diagonal_.array() > 0.0).all() ||
        !added_diagonal_.allFinite())
        throw std::invalid_argument(
            "Krylov covariance solver needs a positive added diagonal");
    noise_floor_ = added_diagonal_.minCoeff();
}

double KrylovCovarianceSolver::residualTolerance(double objective_tolerance,
                                                 double noise_floor)
{
    // sqrt(a * b) overflows to infinity when the product does, even if the
    // mathematical result is finite (1e200 * 1e200). An infinite tolerance
    // makes every finite residual look converged.
    if (!(objective_tolerance > 0.0) || !(noise_floor > 0.0) ||
        !std::isfinite(objective_tolerance) || !std::isfinite(noise_floor))
        return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(objective_tolerance) * std::sqrt(noise_floor);
}

bool KrylovCovarianceSolver::prepare(const Eigen::VectorXd& y,
                                     Eigen::Index rank,
                                     const KrylovTolerances& tolerances,
                                     double flop_budget, std::uint64_t seed)
{
    const Eigen::Index n = order();
    if (y.size() != n || !(tolerances.objective > 0.0))
        throw std::invalid_argument("invalid Krylov objective request");
    variance_cache_.reset();
    // Published only after every column is certified and its Lanczos
    // coefficients still belong to that solve. A failed prepare must not
    // leave solve() able to return the previous weights.
    y_.resize(0);
    alpha_.resize(0);
    flops_ = 0.0;
    const auto kernel = std::make_shared<ShiftedOperator>(
        covariance_, Eigen::VectorXd(-added_diagonal_));
    if (preconditioner_kind_ == KrylovPreconditionerKind::RandomizedNystrom) {
        double nys_flops = 0.0;
        preconditioner_ = randomizedNystromPreconditioner(
            *kernel, added_diagonal_, rank, seed ^ 0x4e757374ULL, &nys_flops);
        flops_ += nys_flops;
    } else {
        const PartialCholesky pivots = partialPivotedCholesky(
            *kernel, [&](Eigen::Index r, double, double spent) {
                return r < rank && spent < flop_budget;
            });
        flops_ += pivots.flops;
        preconditioner_ =
            PivotedCholeskyPreconditioner(pivots.factor, added_diagonal_);
    }
    if (!preconditioner_.valid()) return false;
    const double logdet_p = preconditioner_.logDeterminant();
    const double residual =
        residualTolerance(tolerances.objective, noise_floor_);
    residual_ = residual;

    probe_solutions_.resize(n, 0);
    probe_preconditioned_.resize(n, 0);
    logdet_draws_.resize(0);
    Eigen::VectorXd trace_draws(0);
    Eigen::VectorXd spread_draws(0);
    // Two draws are the fewest from which a sample variance follows.
    Eigen::Index wanted = 2;
    bool first = true;
    std::uint64_t batch = 0;
    while (probes() < wanted) {
        const Eigen::Index extra = wanted - probes();
        const Eigen::MatrixXd Z = preconditioner_.sample(standardNormalProbes(
            n + preconditioner_.rank(), extra, seed + batch++));
        const Eigen::Index offset = first ? 1 : 0;
        Eigen::MatrixXd B(n, offset + extra);
        if (first) B.col(0) = y;
        B.rightCols(extra) = Z;
        BatchSolveSettings settings;
        settings.tolerance = Eigen::VectorXd::Constant(B.cols(), residual);
        settings.flop_budget = flop_budget - flops_;
        const BatchSolve solved =
            batchConjugateGradients(*covariance_, preconditioner_, B, settings);
        flops_ += solved.flops;
        // A restarted column's CG coefficients are not the process that
        // produced X, so the log determinant quadrature would not be the
        // probe's quadratic form. Decline and let the dense factor answer.
        if (!solved.converged || !solved.lanczos_intact) return false;
        if (first) alpha_ = solved.X.col(0);
        first = false;
        const Eigen::MatrixXd Zp = preconditioner_.solve(Z);
        flops_ += preconditioner_.solveFlops(extra);
        const Eigen::Index old = probes();
        probe_solutions_.conservativeResize(n, old + extra);
        probe_preconditioned_.conservativeResize(n, old + extra);
        probe_solutions_.rightCols(extra) = solved.X.rightCols(extra);
        probe_preconditioned_.rightCols(extra) = Zp;
        logdet_draws_.conservativeResize(old + extra);
        trace_draws.conservativeResize(old + extra);
        spread_draws.conservativeResize(old + extra);
        for (Eigen::Index j = 0; j < extra; ++j) {
            const double q = lanczosLogQuadrature(solved, offset + j);
            const double q2 = lanczosSquaredLogQuadrature(solved, offset + j);
            if (!std::isfinite(q) || !std::isfinite(q2)) return false;
            logdet_draws_(old + j) = logdet_p + q;
            spread_draws(old + j) = q2;
            trace_draws(old + j) = solved.X.col(offset + j).dot(Zp.col(j));
        }
        // The objective carries half the log determinant. One Gaussian draw
        // of v^T log(A) v has variance 2 |log A|_F^2.
        Eigen::Index needed = probesForStandardError(
            2.0 * spread_draws.mean(), 2.0 * tolerances.objective, probes());
        // The trace draws have no such closed form; their sample variance
        // is read only once the log det has asked for its probes.
        if (needed == probes() && tolerances.gradient > 0.0 &&
            tolerances.inverse_trace_weight > 0.0)
            needed = std::max(needed, probesForStandardError(
                                          sampleVariance(trace_draws),
                                          tolerances.gradient /
                                              tolerances.inverse_trace_weight,
                                          probes()));
        // Index::max means the variance is not finite or the count does not
        // fit. That forecast cannot be stored, so every caller declines.
        if (needed == std::numeric_limits<Eigen::Index>::max()) return false;
        // A finite budget returns false when the forecast exceeds
        // max(4 n, 4096). A forced solve passes +infinity and declines a
        // forecast for its size only when the forecast exceeds both that
        // cap and forcedProbeCeiling. At that ceiling the two published
        // probe matrices use at most 256 MiB. That figure is those two
        // matrices, not the memory of the solve. Above order 2048 the
        // ceiling is below the cap, so the forced path keeps the cap.
        const bool forced =
            flop_budget == std::numeric_limits<double>::infinity();
        if (needed > std::max<Eigen::Index>(n * 4, 4096) &&
            (!forced || needed > forcedProbeCeiling(n)))
            return false;
        if (needed > probes()) {
            const double per_probe =
                solved.flops / static_cast<double>(B.cols());
            if (flops_ + per_probe * static_cast<double>(needed - probes()) >
                flop_budget)
                return false;
        }
        wanted = needed;
    }
    y_ = y;
    return true;
}

Eigen::Index KrylovCovarianceSolver::order() const
{
    return covariance_->order();
}

Eigen::VectorXd KrylovCovarianceSolver::solve(const Eigen::VectorXd& y) const
{
    if (y.size() == y_.size() && y == y_) return alpha_;
    const BatchSolve solved = solveColumns(y, residual_);
    if (!solved.converged)
        throw std::runtime_error("Krylov solve missed its residual tolerance");
    return solved.X.col(0);
}

double KrylovCovarianceSolver::logDeterminant() const
{
    return logdet_draws_.size() > 0 ? logdet_draws_.mean()
                                    : std::numeric_limits<double>::quiet_NaN();
}

double KrylovCovarianceSolver::inverseQuadratic(const Eigen::VectorXd& y) const
{
    return gpr::safemath::dot2(y, solve(y));
}

double KrylovCovarianceSolver::traceInverse() const
{
    if (probes() == 0) return std::numeric_limits<double>::quiet_NaN();
    return (probe_solutions_.array() * probe_preconditioned_.array()).sum() /
           static_cast<double>(probes());
}

Eigen::VectorXd KrylovCovarianceSolver::quadraticDiagonal(
    const EigenMatrix& B) const
{
    if (!(variance_tolerance_ > 0.0))
        throw std::logic_error("Krylov variance needs a tolerance");
    if (!variance_cache_) variance_cache_.emplace(*covariance_, y_);
    const double n = static_cast<double>(order());
    // Past the operations of a factor and substitutions, the cache cannot
    // win; the columns are then solved directly to the same bound.
    const double budget =
        n * n * n / 3.0 + n * n * static_cast<double>(B.cols());
    const auto cached = variance_cache_->quadraticDiagonal(
        B, variance_tolerance_, noise_floor_, budget);
    if (cached.within_tolerance) return cached.value;
    // Same overflow-safe residual as residualTolerance. sqrt of the
    // product is infinite for large finite arguments and then every
    // finite residual looks converged.
    const BatchSolve solved =
        solveColumns(B, residualTolerance(variance_tolerance_, noise_floor_));
    if (!solved.converged)
        throw std::runtime_error(
            "Krylov variance solve missed its residual tolerance");
    Eigen::VectorXd quad(solved.X.cols());
    for (Eigen::Index j = 0; j < solved.X.cols(); ++j)
        quad(j) = gpr::safemath::dot2(B.col(j), solved.X.col(j));
    return quad;
}

BatchSolve KrylovCovarianceSolver::solveColumns(const Eigen::MatrixXd& B,
                                                double residual) const
{
    const Eigen::Index n = order(), m = B.cols();
    BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(m, residual);
    const double per = covariance_->applyFlops(m) +
                       preconditioner_.solveFlops(m) +
                       10.0 * static_cast<double>(n) * static_cast<double>(m);
    // n CG iterations, plus one explicit product so the last iteration can
    // be certified without spending a sibling column's step.
    settings.flop_budget = preconditioner_.solveFlops(m) +
                           static_cast<double>(n) * per +
                           covariance_->applyFlops(m);
    return batchConjugateGradients(*covariance_, preconditioner_, B, settings);
}

}  // namespace gpr::linalg::linop
