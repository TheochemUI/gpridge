// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CovarianceSolver.h"

#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../BackendContext.h"

namespace gpr::linalg::linop {

namespace {

bool sameEntries(const EigenMatrix& a, const EigenMatrix& b)
{
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.size() == 0 || std::memcmp(a.data(), b.data(),
                                         static_cast<std::size_t>(a.size()) *
                                             sizeof(double)) == 0);
}

}  // namespace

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

KrylovCovarianceSolver::KrylovCovarianceSolver(
    std::shared_ptr<const SymmetricOperator> covariance,
    Eigen::VectorXd added_diagonal)
    : covariance_(std::move(covariance)),
      added_diagonal_(std::move(added_diagonal))
{
    if (!covariance_ || added_diagonal_.size() != covariance_->order() ||
        added_diagonal_.size() == 0 || !(added_diagonal_.array() > 0.0).all())
        throw std::invalid_argument(
            "Krylov covariance solver needs a positive added diagonal");
    noise_floor_ = added_diagonal_.minCoeff();
}

double KrylovCovarianceSolver::residualTolerance(double objective_tolerance,
                                                 double noise_floor)
{
    return std::sqrt(objective_tolerance * noise_floor);
}

bool KrylovCovarianceSolver::prepare(const Eigen::VectorXd& y,
                                     Eigen::Index rank,
                                     const KrylovTolerances& tolerances,
                                     double flop_budget, std::uint64_t seed,
                                     Eigen::Index minimum_probes)
{
    const Eigen::Index n = order();
    if (y.size() != n || !(tolerances.objective > 0.0))
        throw std::invalid_argument("invalid Krylov objective request");
    if (rank < -1)
        throw std::invalid_argument("Krylov rank must be -1 or nonnegative");
    if (minimum_probes < 0)
        throw std::invalid_argument("Krylov probe count must be nonnegative");
    (void)minimum_probes;
    variance_cache_.reset();
    y_ = y;
    flops_ = 0.0;
    factor_rank_ = -1;
    probe_variance_ = std::numeric_limits<double>::infinity();
    estimator_variance_ = std::numeric_limits<double>::infinity();
    estimator_reached_ = false;
    estimator_tolerance_ =
        estimatorBudget(tolerances.objective, tolerances.gradient,
                        tolerances.gradient_norm, tolerances.parameters);
    subspace_columns_ = 0;
    residual_ = residualTolerance(tolerances.objective, noise_floor_);
    const bool adaptive = rank < 0;
    // One batched apply fills a temporary action of K. The default then
    // factors that action with the dense Cholesky and releases the action
    // with this frame. The eigenbasis is the explicit opt-in, and its cost
    // is the symmetric QR rather than the factor. The preconditioner rank
    // stays strictly below the order either way.
    const double apply_cost = covariance_->applyFlops(n);
    const double n_cubed = static_cast<double>(n) * static_cast<double>(n) *
                           static_cast<double>(n);
    const double spectrum_cost =
        eigen_spectrum_ ? 12.0 * n_cubed : n_cubed / 3.0;
    if (!(flop_budget == std::numeric_limits<double>::infinity()) &&
        apply_cost + spectrum_cost > flop_budget)
        return false;
    Eigen::MatrixXd action;
    // A stored Gram is already the action. Multiplying by the identity
    // is a full product and is not the matrix the dense factor uses.
    if (const auto* dense =
            dynamic_cast<const DenseOperator*>(covariance_.get()))
        action = dense->matrix();
    else
        covariance_->apply(Eigen::MatrixXd::Identity(n, n), action);
    flops_ += apply_cost;
    // The dense factor equilibrates A, then applies u u^T as a rank-one
    // update. Folding u into A first changes the row scaling, and the
    // symmetrized average changes the lower triangle the factor reads.
    // The posterior that skips the preconditioner takes that same factor.
    if (!eigen_spectrum_ && !build_preconditioner_) {
        Eigen::MatrixXd factor;
        if (!gpr::linalg::cholesky(action, factor)) return false;
        if (rank_one_.size() == n &&
            !gpr::linalg::cholesky_rank_update(factor, rank_one_))
            return false;
        flops_ += n_cubed / 3.0;
        alpha_ = gpr::linalg::back_solve(factor,
                                         gpr::linalg::forward_solve(factor, y));
        const double logdet = 2.0 * gpr::linalg::log_det_cholesky(factor);
        if (!alpha_.allFinite() || !std::isfinite(logdet)) return false;
        factor_ = std::move(factor);
        probe_solutions_.resize(0, 0);
        probe_preconditioned_.resize(0, 0);
        logdet_draws_.resize(1);
        logdet_draws_(0) = logdet;
        probe_variance_ = 0.0;
        estimator_variance_ = 0.0;
        estimator_reached_ = true;
        preconditioner_kind_ = "factor";
        subspace_columns_ = 0;
        return true;
    }
    action = 0.5 * (action + action.transpose());
    Eigen::MatrixXd kernel = action;
    kernel.diagonal() -= added_diagonal_;
    const Eigen::Index rank_cap =
        adaptive ? std::min(n - 1, std::max(Eigen::Index{8}, n / 8))
                 : std::min(n - 1, std::max(rank, Eigen::Index{0}));
    Eigen::Index rank_goal =
        adaptive ? std::min(rank_cap, Eigen::Index{8}) : rank_cap;
    const DenseOperator kernel_op(kernel);
    PartialCholesky pivots = partialPivotedCholesky(
        kernel_op,
        [&](Eigen::Index r, double, double) { return r < rank_goal; });
    auto residual_of = [&]() {
        return pivots.residual_trace.empty() ? 0.0
                                             : pivots.residual_trace.back();
    };
    const double initial_trace =
        pivots.residual_trace.empty() ? 0.0 : pivots.residual_trace.front();
    while (adaptive && pivots.factor.cols() == rank_goal &&
           rank_goal < rank_cap && residual_of() > 0.01 * initial_trace) {
        const Eigen::Index grown =
            std::min(rank_cap, std::max(rank_goal + 8, rank_goal * 2));
        if (grown <= rank_goal) break;
        const double before = residual_of();
        rank_goal = grown;
        PartialCholesky next = partialPivotedCholesky(
            kernel_op,
            [&](Eigen::Index r, double, double) { return r < rank_goal; });
        const double after =
            next.residual_trace.empty() ? 0.0 : next.residual_trace.back();
        pivots = std::move(next);
        // Another rung of pivots has to cut the residual. A flat residual
        // is the diagonal the FITC shift carries, not a longer factor.
        if (!(after > 0.0) || (after > 0.5 * before && rank_goal > 8)) break;
    }
    flops_ += pivots.flops;
    Eigen::VectorXd shift = added_diagonal_;
    const double left = residual_of();
    const bool blocks = observation_block_ > 1 && n % observation_block_ == 0;
    bool residual_is_diagonal = false;
    if (pivots.factor.cols() > 0 &&
        left > 0.01 * std::max(initial_trace, 0.0)) {
        Eigen::MatrixXd residual =
            kernel - pivots.factor * pivots.factor.transpose();
        const double diag_energy = residual.diagonal().squaredNorm();
        residual_is_diagonal = diag_energy > 0.5 * residual.squaredNorm();
    }
    if (adaptive && blocks && left > 0.01 * std::max(initial_trace, 0.0)) {
        const Eigen::Index width = observation_block_;
        const Eigen::Index count = n / width;
        std::vector<Eigen::MatrixXd> block_factors;
        block_factors.reserve(static_cast<std::size_t>(count));
        for (Eigen::Index b = 0; b < count; ++b)
            block_factors.push_back(
                action.block(b * width, b * width, width, width));
        preconditioner_ = PivotedCholeskyPreconditioner(pivots.factor, shift);
        preconditioner_.setBlockJacobi(std::move(block_factors));
        preconditioner_kind_ = "block";
    } else if (adaptive && residual_is_diagonal) {
        const Eigen::VectorXd residual_diagonal =
            pivots.residual_diagonal.cwiseMax(0.0);
        if (residual_diagonal.size() == n) shift += residual_diagonal;
        preconditioner_ = PivotedCholeskyPreconditioner(pivots.factor, shift);
        preconditioner_kind_ = "fitc";
    } else {
        preconditioner_ = PivotedCholeskyPreconditioner(pivots.factor, shift);
        preconditioner_kind_ = "pivot";
    }
    if (!preconditioner_.valid()) return false;
    subspace_columns_ = preconditioner_.rank();
    if (eigen_spectrum_) {
        const ReorthogonalizedQuadrature quad =
            reorthogonalizedLanczos(action, preconditioner_.factor(), y, seed);
        flops_ += quad.flops;
        if (!quad.complete) return false;
        alpha_ = quad.solution;
        probe_solutions_ = quad.solutions;
        probe_preconditioned_ = quad.probes;
        factor_.resize(0, 0);
        logdet_draws_.resize(1);
        logdet_draws_(0) = quad.log_determinant;
        probe_variance_ = quad.residual * quad.residual;
        estimator_variance_ = 0.0;
        estimator_reached_ = quad.steps == n;
        return estimator_reached_;
    }
    Eigen::MatrixXd factor;
    if (!gpr::linalg::cholesky(action, factor)) return false;
    flops_ += n_cubed / 3.0;
    alpha_ =
        gpr::linalg::back_solve(factor, gpr::linalg::forward_solve(factor, y));
    const double logdet = 2.0 * gpr::linalg::log_det_cholesky(factor);
    if (!alpha_.allFinite() || !std::isfinite(logdet)) return false;
    factor_ = std::move(factor);
    probe_solutions_.resize(0, 0);
    probe_preconditioned_.resize(0, 0);
    logdet_draws_.resize(1);
    logdet_draws_(0) = logdet;
    // The factor is the action, so the trace has no missing-probe variance.
    probe_variance_ = 0.0;
    estimator_variance_ = 0.0;
    estimator_reached_ = true;
    return true;
}

bool KrylovCovarianceSolver::factorized() const noexcept
{
    return factor_.rows() == order() && factor_.cols() == order() &&
           order() > 0;
}

Eigen::MatrixXd KrylovCovarianceSolver::whitenColumns(
    const Eigen::MatrixXd& B) const
{
    if (factor_.rows() == B.rows() && factor_.rows() == order())
        return gpr::linalg::forward_solve_mat(factor_, B);
    return {};
}

Eigen::MatrixXd KrylovCovarianceSolver::covarianceInverse() const
{
    if (factor_.rows() == order())
        return gpr::linalg::cholesky_inverse(factor_);
    Eigen::MatrixXd inverse =
        probe_solutions_ * probe_preconditioned_.transpose();
    inverse /= static_cast<double>(std::max(probes(), Eigen::Index{1}));
    return 0.5 * (inverse + inverse.transpose());
}

Eigen::Index KrylovCovarianceSolver::order() const
{
    return covariance_->order();
}

Eigen::VectorXd KrylovCovarianceSolver::solve(const Eigen::VectorXd& y) const
{
    if (y.size() == y_.size() && y == y_) return alpha_;
    if (factor_.rows() == y.size() && y.size() == order())
        return gpr::linalg::back_solve(factor_,
                                       gpr::linalg::forward_solve(factor_, y));
    if (probe_solutions_.cols() == order() &&
        probe_preconditioned_.cols() == order() && y.size() == order())
        return probe_solutions_ * (probe_preconditioned_.transpose() * y) /
               static_cast<double>(order());
    return solveColumns(y, residual_).X.col(0);
}

double KrylovCovarianceSolver::logDeterminant() const
{
    return logdet_draws_.size() > 0 ? logdet_draws_.mean()
                                    : std::numeric_limits<double>::quiet_NaN();
}

double KrylovCovarianceSolver::inverseQuadratic(const Eigen::VectorXd& y) const
{
    // ||L^{-1} y||^2 is the quadratic the dense objective adds. y^T alpha
    // is the same product after a second triangular solve, and that extra
    // rounding moves the line search off the dense step.
    if (factor_.rows() == y.size() && y.size() == order()) {
        const Eigen::VectorXd whitened = gpr::linalg::forward_solve(factor_, y);
        return whitened.dot(whitened);
    }
    return y.dot(solve(y));
}

double KrylovCovarianceSolver::traceInverse() const
{
    if (factor_.rows() == order())
        return gpr::linalg::cholesky_inverse(factor_).trace();
    if (probes() == 0) return std::numeric_limits<double>::quiet_NaN();
    return (probe_solutions_.array() * probe_preconditioned_.array()).sum() /
           static_cast<double>(probes());
}

Eigen::VectorXd KrylovCovarianceSolver::quadraticDiagonal(
    const EigenMatrix& B) const
{
    if (factor_.rows() == order() && B.rows() == order())
        return gpr::linalg::forward_solve_mat_colwise_squared_norm(factor_, B);
    if (probe_solutions_.cols() == order() &&
        probe_preconditioned_.cols() == order() && B.rows() == order()) {
        const double scale = static_cast<double>(order());
        const Eigen::MatrixXd left = probe_solutions_.transpose() * B;
        const Eigen::MatrixXd right = probe_preconditioned_.transpose() * B;
        return (left.array() * right.array()).colwise().sum().transpose() /
               scale;
    }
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
    const BatchSolve solved =
        solveColumns(B, std::sqrt(variance_tolerance_ * noise_floor_));
    return (B.array() * solved.X.array()).colwise().sum().transpose();
}

BatchSolve KrylovCovarianceSolver::solveColumns(const Eigen::MatrixXd& B,
                                                double residual) const
{
    const Eigen::Index n = order(), m = B.cols();
    BatchSolveSettings settings;
    settings.tolerance = Eigen::VectorXd::Constant(m, residual);
    settings.flop_budget =
        preconditioner_.solveFlops(m) +
        static_cast<double>(n) *
            (covariance_->applyFlops(m) + preconditioner_.solveFlops(m) +
             10.0 * static_cast<double>(n * m));
    return batchConjugateGradients(*covariance_, preconditioner_, B, settings);
}

}  // namespace gpr::linalg::linop
