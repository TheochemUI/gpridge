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

void KrylovCovarianceSolver::notePeak(std::uint64_t transient) const noexcept
{
    peak_bytes_ = std::max(peak_bytes_, covariance_->residentBytes() +
                                            resident_bytes_ + transient);
}

namespace {

std::uint64_t matrixBytes(Eigen::Index rows, Eigen::Index cols) noexcept
{
    return static_cast<std::uint64_t>(std::max(rows, Eigen::Index{0})) *
           static_cast<std::uint64_t>(std::max(cols, Eigen::Index{0})) *
           sizeof(double);
}

std::uint64_t preconditionerBytes(const PivotedCholeskyPreconditioner& P,
                                  Eigen::Index block) noexcept
{
    const Eigen::Index n = P.order();
    const Eigen::Index r = P.rank();
    // Factor, shift, inverse shift, capacitance, and block-Jacobi factors
    // when that base is set.
    return matrixBytes(n, r) + 2 * matrixBytes(n, 1) + matrixBytes(r, r) +
           (P.blockJacobi() && block > 0 ? matrixBytes(n, block) : 0);
}

}  // namespace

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
    if (rank >= n)
        throw std::invalid_argument(
            "Krylov rank must stay below the training order");
    variance_cache_.reset();
    y_ = y;
    flops_ = 0.0;
    alpha_.resize(0);
    probe_solutions_.resize(n, 0);
    probe_preconditioned_.resize(n, 0);
    logdet_draws_.resize(0);
    probe_variance_ = std::numeric_limits<double>::infinity();
    estimator_variance_ = std::numeric_limits<double>::infinity();
    estimator_reached_ = false;
    // The objective carries half the log determinant, so a log-det standard
    // error of twice the objective tolerance is that tolerance on the
    // objective.
    estimator_tolerance_ = 2.0 * tolerances.objective;
    subspace_columns_ = 0;
    resident_bytes_ = matrixBytes(n, 1);
    peak_bytes_ = 0;
    notePeak(0);
    const bool adaptive = rank < 0;
    // Tens of probes. A rank that would finish the factor is refused:
    // completing it is the dense Cholesky, and that switch is the caller's
    // explicit option, not this solver's. The default factor is a short
    // pivoted Cholesky, P = F F^T + diag(s). When that estimate misses the
    // tolerance, the next rung is the FITC diagonal of the pivot residual,
    // and the one after that is block Jacobi on the residual's observation
    // blocks. None of them stores K or finishes the factor. A requested
    // probe floor above the ceiling raises the ceiling with it.
    const Eigen::Index probe_ceiling =
        std::max(Eigen::Index{32}, minimum_probes);
    constexpr Eigen::Index kRankCeiling = 32;
    const Eigen::Index rank_limit =
        adaptive ? std::min(std::max(n - 1, Eigen::Index{0}), kRankCeiling)
                 : std::min(n, rank);
    Eigen::Index rank_goal =
        adaptive ? std::min(rank_limit, Eigen::Index{8}) : std::min(n, rank);
    const auto kernel = std::make_shared<ShiftedOperator>(
        covariance_, Eigen::VectorXd(-added_diagonal_));
    const std::uint64_t kernel_bytes = matrixBytes(n, 1);
    const double logdet_target = estimator_tolerance_;
    const bool trace_weighted =
        tolerances.gradient > 0.0 && tolerances.inverse_trace_weight > 0.0;
    // Pivot, then FITC, then residual block Jacobi. Explicit ranks stay on
    // the pivot rung: a caller who asked for a diagonal or a fixed rank
    // gets that factor, not a quieter substitute.
    enum class Strength { Pivot, Fitc, Block };
    Strength strength = Strength::Pivot;
    auto advance = [&]() -> bool {
        if (!adaptive) return false;
        if (strength == Strength::Pivot) {
            strength = Strength::Fitc;
            return true;
        }
        if (strength == Strength::Fitc && observation_block_ > 1 &&
            n % observation_block_ == 0) {
            strength = Strength::Block;
            return true;
        }
        return false;
    };
    const Eigen::Index block_width =
        observation_block_ > 1 && n % observation_block_ == 0
            ? observation_block_
            : 0;

    for (;;) {
        // The pivots, their column reads and the block copies that
        // setBlockJacobi factors, while the previous preconditioner is
        // still alive.
        std::uint64_t pivot_bytes = 0;
        const std::uint64_t previous =
            preconditionerBytes(preconditioner_, block_width);
        if (rank_goal == 0 && block_width > 0) {
            const Eigen::Index width = block_width;
            const Eigen::Index count = n / width;
            std::vector<Eigen::MatrixXd> blocks;
            blocks.reserve(static_cast<std::size_t>(count));
            for (Eigen::Index b = 0; b < count; ++b) {
                Eigen::MatrixXd block(width, width);
                for (Eigen::Index j = 0; j < width; ++j) {
                    block.col(j) = covariance_->column(b * width + j)
                                       .segment(b * width, width);
                    flops_ += covariance_->applyFlops(1);
                }
                blocks.push_back(std::move(block));
            }
            pivot_bytes = 2 * matrixBytes(n, width) + matrixBytes(n, 1) +
                          covariance_->applyWorkspaceBytes(1);
            notePeak(previous + pivot_bytes);
            preconditioner_ = PivotedCholeskyPreconditioner(
                Eigen::MatrixXd(n, 0), added_diagonal_);
            preconditioner_.setBlockJacobi(std::move(blocks));
            preconditioner_kind_ = "block";
        } else {
            const PartialCholesky pivots = partialPivotedCholesky(
                *kernel, [&](Eigen::Index r, double, double spent) {
                    return r < rank_goal && flops_ + spent < flop_budget;
                });
            flops_ += pivots.flops;
            const Eigen::Index r = pivots.factor.cols();
            // Columns, the factor they are copied into, the residual
            // diagonal, one column read and the shifted kernel's diagonal.
            pivot_bytes = 2 * matrixBytes(n, r) + 3 * matrixBytes(n, 1) +
                          kernel_bytes + covariance_->applyWorkspaceBytes(1);
            notePeak(previous + pivot_bytes);
            // FITC puts the pivot residual on the diagonal, so P and K
            // share a diagonal. The block rung instead keeps that residual
            // inside the observation blocks, and does not add it twice.
            Eigen::VectorXd shift = added_diagonal_;
            if (strength == Strength::Fitc) {
                const Eigen::VectorXd residual =
                    pivots.residual_diagonal.cwiseMax(0.0);
                if (residual.size() == n && residual.allFinite())
                    shift += residual;
            }
            preconditioner_ =
                PivotedCholeskyPreconditioner(pivots.factor, shift);
            preconditioner_kind_ =
                strength == Strength::Fitc ? "fitc" : "pivot";
            if (strength == Strength::Block && block_width > 0) {
                const Eigen::Index width = block_width;
                const Eigen::Index count = n / width;
                const Eigen::MatrixXd& factor = pivots.factor;
                std::vector<Eigen::MatrixXd> blocks;
                blocks.reserve(static_cast<std::size_t>(count));
                for (Eigen::Index b = 0; b < count; ++b) {
                    Eigen::MatrixXd block(width, width);
                    for (Eigen::Index j = 0; j < width; ++j) {
                        const Eigen::Index column_index = b * width + j;
                        Eigen::VectorXd column = kernel->column(column_index);
                        if (factor.cols() != 0)
                            column.noalias() -=
                                factor * factor.row(column_index).transpose();
                        block.col(j) = column.segment(b * width, width);
                        block(j, j) += added_diagonal_(column_index);
                        if (!(block(j, j) > 0.0))
                            block(j, j) = added_diagonal_(column_index);
                        flops_ += kernel->applyFlops(1);
                    }
                    blocks.push_back(std::move(block));
                }
                notePeak(previous + pivot_bytes +
                         preconditionerBytes(preconditioner_, 0) +
                         2 * matrixBytes(n, width));
                preconditioner_.setBlockJacobi(std::move(blocks));
                preconditioner_kind_ = "block";
            }
        }
        // A short pivot factor grows the rank. It never finishes as a
        // factorization of the whole order.
        auto grow_rank = [&]() -> bool {
            if (!adaptive || preconditioner_.rank() != rank_goal ||
                preconditioner_.rank() >= rank_limit)
                return false;
            const Eigen::Index have = preconditioner_.rank();
            const Eigen::Index next =
                std::min(rank_limit, std::max(have + 8, have * 2));
            if (next <= have) return false;
            rank_goal = next;
            return true;
        };
        if (!preconditioner_.valid()) {
            if (grow_rank()) continue;
            if (advance()) continue;
            return false;
        }
        const std::uint64_t precondition_bytes =
            preconditionerBytes(preconditioner_, block_width);
        const double logdet_p = preconditioner_.logDeterminant();
        const double residual =
            residualTolerance(tolerances.objective, noise_floor_);
        residual_ = residual;

        // Hutch++ (Meyer, Musco, Musco, Woodruff). The subspace is the
        // pivoted factor, orthonormal in the Euclidean metric. Residual
        // probes are the same draws with that subspace removed, and the
        // log-det probes are a second fixed stream in the preconditioner
        // metric. Scaling by sqrt(m) and sqrt(m/l) makes the existing
        // average of the stored dots the Hutch++ estimator.
        Eigen::Index residual_probes =
            std::max(minimum_probes, Eigen::Index{2});
        bool grow = false;
        while (!grow) {
            const Eigen::Index k = preconditioner_.rank();
            const Eigen::Index l = residual_probes;
            const Eigen::Index m = k + l;
            Eigen::MatrixXd Q;
            if (k > 0) {
                Eigen::HouseholderQR<Eigen::MatrixXd> qr(
                    preconditioner_.factor());
                Q = Eigen::MatrixXd(qr.householderQ() *
                                    Eigen::MatrixXd::Identity(n, k));
            }
            const Eigen::MatrixXd G = standardNormalProbes(n, l, seed);
            Eigen::MatrixXd R = G;
            if (k > 0) R.noalias() -= Q * (Q.transpose() * G);
            const Eigen::MatrixXd Zlog = preconditioner_.sample(
                standardNormalProbes(n + k, l, seed + 0x9E3779B97F4A7C15ULL));
            const double scale_q = std::sqrt(static_cast<double>(m));
            const double scale_r =
                std::sqrt(static_cast<double>(m) / static_cast<double>(l));
            Eigen::MatrixXd B(n, 1 + m + l);
            B.col(0) = y;
            if (k > 0) B.middleCols(1, k) = Q * scale_q;
            B.middleCols(1 + k, l) = R * scale_r;
            B.rightCols(l) = Zlog;
            BatchSolveSettings settings;
            settings.tolerance = Eigen::VectorXd::Constant(B.cols(), residual);
            settings.flop_budget = flop_budget - flops_;
            // A few dozen steps on the pivot rung. The stronger rungs get
            // a longer basis because their residual is what CG is chewing
            // on, and the cap still stays far below the order.
            settings.max_iterations = strength == Strength::Pivot ? 48 : 96;
            const BatchSolve solved = batchConjugateGradients(
                *covariance_, preconditioner_, B, settings);
            flops_ += solved.flops;
            // Q (and its Householder factor), G, R, the draws Zlog came
            // from and Zlog, B, the CG blocks and the operator's apply, then
            // the probe copies kept below, all alive at once.
            const std::uint64_t draw_bytes =
                2 * matrixBytes(n, k) + matrixBytes(n, l) * 3 +
                matrixBytes(n + k, l) + matrixBytes(n, B.cols());
            notePeak(precondition_bytes + pivot_bytes + draw_bytes +
                     solved.workspace_bytes +
                     covariance_->applyWorkspaceBytes(B.cols()) +
                     2 * matrixBytes(n, m) + matrixBytes(n, 1));
            if (!solved.converged) {
                if (solved.budget_exhausted) return false;
                if (grow_rank()) {
                    grow = true;
                    break;
                }
                if (advance()) {
                    grow = true;
                    break;
                }
                return false;
            }
            alpha_ = solved.X.col(0);
            probe_solutions_ = solved.X.middleCols(1, m);
            probe_preconditioned_ = B.middleCols(1, m);
            subspace_columns_ = k;
            resident_bytes_ = precondition_bytes + 2 * matrixBytes(n, m) +
                              2 * matrixBytes(n, 1);
            logdet_draws_.resize(l);
            Eigen::VectorXd spread(l);
            Eigen::VectorXd residual_trace(l);
            bool quadrature_failed = false;
            for (Eigen::Index j = 0; j < l; ++j) {
                const double q = lanczosLogQuadrature(solved, 1 + m + j);
                const double q2 =
                    lanczosSquaredLogQuadrature(solved, 1 + m + j);
                if (!std::isfinite(q) || !std::isfinite(q2)) {
                    quadrature_failed = true;
                    break;
                }
                logdet_draws_(j) = logdet_p + q;
                spread(j) = q2;
                residual_trace(j) = probe_solutions_.col(k + j).dot(
                                        probe_preconditioned_.col(k + j)) *
                                    static_cast<double>(l) /
                                    static_cast<double>(m);
            }
            if (quadrature_failed) {
                logdet_draws_.resize(0);
                if (advance()) {
                    grow = true;
                    break;
                }
                return false;
            }
            // One draw of v^T log(P^{-1/2} K P^{-1/2}) v has variance
            // 2 |log(P^{-1/2} K P^{-1/2})|_F^2, which q2 estimates.
            probe_variance_ = 2.0 * spread.mean();
            estimator_variance_ =
                probe_variance_ /
                static_cast<double>(std::max(l, Eigen::Index{1}));
            const double trace_variance = sampleVariance(residual_trace);
            Eigen::Index needed =
                probesForStandardError(probe_variance_, logdet_target, l);
            if (trace_weighted)
                needed = std::max(
                    needed,
                    probesForStandardError(
                        trace_variance,
                        tolerances.gradient / tolerances.inverse_trace_weight,
                        l));
            estimator_reached_ = needed <= l;
            if (estimator_reached_) return true;
            // A short estimate spends the next attempt on a stronger factor
            // before it draws the probe set the variance is asking for.
            // Growing stops at the rank cap, short of the order.
            if (adaptive && needed > probe_ceiling && grow_rank()) {
                grow = true;
                break;
            }
            if (adaptive && needed > probe_ceiling) {
                if (advance()) {
                    grow = true;
                    break;
                }
                return false;
            }
            const double per_probe =
                solved.flops / static_cast<double>(B.cols());
            if (flops_ + per_probe * static_cast<double>(needed - l) >
                flop_budget)
                return false;
            const double draw_rows =
                static_cast<double>(n + preconditioner_.rank());
            const double next_draw_bytes = draw_rows *
                                           static_cast<double>(needed) *
                                           static_cast<double>(sizeof(double));
            constexpr double kDrawCapBytes = 1024.0 * 1024.0 * 1024.0;
            if (!std::isfinite(next_draw_bytes) ||
                next_draw_bytes > kDrawCapBytes)
                return false;
            // An explicit rank may draw the probes the variance asks for.
            // That draw is still a matrix-free matvec; it is not a factor.
            if (needed > residual_probes) {
                residual_probes = needed;
                continue;
            }
            return false;
        }
    }
}

Eigen::Index KrylovCovarianceSolver::order() const
{
    return covariance_->order();
}

Eigen::VectorXd KrylovCovarianceSolver::solve(const Eigen::VectorXd& y) const
{
    if (y.size() == y_.size() && y == y_ && alpha_.size() == y.size())
        return alpha_;
    return solveColumns(y, residual_).X.col(0);
}

Eigen::MatrixXd KrylovCovarianceSolver::solveColumns(
    const Eigen::MatrixXd& B) const
{
    return solveColumns(B, residual_).X;
}

double KrylovCovarianceSolver::logDeterminant() const
{
    return logdet_draws_.size() > 0 ? logdet_draws_.mean()
                                    : std::numeric_limits<double>::quiet_NaN();
}

double KrylovCovarianceSolver::inverseQuadratic(const Eigen::VectorXd& y) const
{
    return y.dot(solve(y));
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
    // The cache's basis, its tridiagonal solve per column, and the
    // projected block.
    const Eigen::Index steps = variance_cache_->steps();
    notePeak(matrixBytes(order(), steps + 2) + matrixBytes(steps, B.cols()) +
             matrixBytes(order(), B.cols()) +
             covariance_->applyWorkspaceBytes(1));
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
    BatchSolve solved =
        batchConjugateGradients(*covariance_, preconditioner_, B, settings);
    notePeak(solved.workspace_bytes + covariance_->applyWorkspaceBytes(m) +
             matrixBytes(n, m));
    return solved;
}

}  // namespace gpr::linalg::linop
