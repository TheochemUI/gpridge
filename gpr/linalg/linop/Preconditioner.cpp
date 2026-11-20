// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Preconditioner.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "DeviceAlgebra.h"

namespace gpr::linalg::linop {

double pivotFlops(double column_flops, Eigen::Index order, Eigen::Index rank)
{
    return column_flops + 2.0 * static_cast<double>(order) *
                              static_cast<double>(rank + 1);
}

PartialCholesky partialPivotedCholesky(
    const SymmetricOperator& kernel,
    const std::function<bool(Eigen::Index, double, double)>& keep_going)
{
    const Eigen::Index n = kernel.order();
#if defined(GPR_LINALG_KOKKOS)
    PartialCholesky on_device;
    if (kokkosPartialPivotedCholesky(kernel, keep_going, on_device))
        return on_device;
#endif
    PartialCholesky result;
    result.residual_diagonal = kernel.diagonal();
    result.residual_trace.push_back(result.residual_diagonal.sum());
    const double column_flops = kernel.applyFlops(1);
    std::vector<Eigen::VectorXd> columns;
    while (static_cast<Eigen::Index>(columns.size()) < n) {
        const Eigen::Index rank = static_cast<Eigen::Index>(columns.size());
        Eigen::Index pivot = 0;
        const double d = result.residual_diagonal.maxCoeff(&pivot);
        if (!(d > 0.0) || !std::isfinite(d)) break;
        if (!keep_going(rank, result.residual_trace.back(), result.flops))
            break;
        Eigen::VectorXd l = kernel.column(pivot);
        for (Eigen::Index k = 0; k < rank; ++k)
            l.noalias() -= columns[static_cast<std::size_t>(k)](pivot) *
                           columns[static_cast<std::size_t>(k)];
        l /= std::sqrt(d);
        for (const Eigen::Index p : result.pivots) l(p) = 0.0;
        result.residual_diagonal.array() -= l.array().square();
        result.residual_diagonal(pivot) = 0.0;
        result.residual_diagonal = result.residual_diagonal.cwiseMax(0.0);
        result.pivots.push_back(pivot);
        columns.push_back(std::move(l));
        result.residual_trace.push_back(result.residual_diagonal.sum());
        result.flops += pivotFlops(column_flops, n, rank);
    }
    result.factor.resize(n, static_cast<Eigen::Index>(columns.size()));
    for (std::size_t k = 0; k < columns.size(); ++k)
        result.factor.col(static_cast<Eigen::Index>(k)) = columns[k];
    return result;
}

std::vector<double> schurResidualTraces(const Eigen::MatrixXd& L)
{
    const Eigen::Index n = L.rows();
    std::vector<double> traces(static_cast<std::size_t>(n + 1), 0.0);
    long double tail = 0.0L;
    for (Eigen::Index j = n - 1; j >= 0; --j) {
        tail += static_cast<long double>(
            L.col(j).tail(n - j).squaredNorm());
        traces[static_cast<std::size_t>(j)] = static_cast<double>(tail);
    }
    return traces;
}

PivotedCholeskyPreconditioner::PivotedCholeskyPreconditioner(
    Eigen::MatrixXd factor, Eigen::VectorXd shift)
    : factor_(std::move(factor)), shift_(std::move(shift))
{
    if (factor_.rows() != shift_.size() || !(shift_.array() > 0.0).all())
        throw std::invalid_argument(
            "pivoted-Cholesky preconditioner needs a positive shift");
    inv_shift_ = shift_.cwiseInverse();
    const Eigen::Index r = factor_.cols();
    // A rank of zero is the diagonal preconditioner P = diag(shift). An empty
    // factor has no capacitance matrix to factor.
    if (r == 0) {
        valid_ = true;
        return;
    }
    Eigen::MatrixXd capacitance = Eigen::MatrixXd::Identity(r, r);
    capacitance.noalias() +=
        factor_.transpose() * inv_shift_.asDiagonal() * factor_;
    capacitance_.compute(capacitance);
    valid_ = capacitance_.info() == Eigen::Success;
}

void PivotedCholeskyPreconditioner::setBlockJacobi(
    std::vector<Eigen::MatrixXd> blocks)
{
    block_factors_.clear();
    block_starts_.clear();
    block_logdet_ = 0.0;
    if (blocks.empty()) return;
    Eigen::Index cursor = 0;
    block_factors_.reserve(blocks.size());
    block_starts_.reserve(blocks.size());
    for (auto& block: blocks) {
        if (block.rows() != block.cols() || block.rows() <= 0)
            throw std::invalid_argument(
                "block-Jacobi blocks must be square and nonempty");
        block = 0.5 * (block + block.transpose());
        Eigen::LLT<Eigen::MatrixXd> llt(block);
        if (llt.info() != Eigen::Success) {
            block_factors_.clear();
            block_starts_.clear();
            block_logdet_ = 0.0;
            valid_ = false;
            return;
        }
        block_logdet_ += 2.0 * llt.matrixLLT().diagonal().array().log().sum();
        block_starts_.push_back(cursor);
        cursor += block.rows();
        block_factors_.push_back(std::move(llt));
    }
    if (cursor != shift_.size()) {
        block_factors_.clear();
        block_starts_.clear();
        block_logdet_ = 0.0;
        throw std::invalid_argument(
            "block-Jacobi blocks must partition the preconditioner order");
    }
    // The low-rank capacitance was built with the diagonal shift. Rebuild
    // it against the block inverse so Woodbury matches P = B + F F^T.
    const Eigen::Index r = factor_.cols();
    if (r == 0) return;
    Eigen::MatrixXd applied = applyBlock(factor_, true);
    Eigen::MatrixXd capacitance = Eigen::MatrixXd::Identity(r, r);
    capacitance.noalias() += factor_.transpose() * applied;
    capacitance_.compute(capacitance);
    valid_ = capacitance_.info() == Eigen::Success;
}

Eigen::MatrixXd PivotedCholeskyPreconditioner::applyBlock(
    const Eigen::MatrixXd& X, bool inverse) const
{
    Eigen::MatrixXd Y = Eigen::MatrixXd::Zero(X.rows(), X.cols());
    for (std::size_t b = 0; b < block_factors_.size(); ++b) {
        const Eigen::Index start = block_starts_[b];
        const Eigen::Index width = block_factors_[b].rows();
        const auto rows = X.middleRows(start, width);
        if (inverse)
            Y.middleRows(start, width) = block_factors_[b].solve(rows);
        else
            Y.middleRows(start, width) =
                block_factors_[b].reconstructedMatrix() * rows;
    }
    return Y;
}

Eigen::MatrixXd PivotedCholeskyPreconditioner::solve(
    const Eigen::MatrixXd& X) const
{
    Eigen::MatrixXd scaled = block_factors_.empty()
                                 ? Eigen::MatrixXd(inv_shift_.asDiagonal() * X)
                                 : applyBlock(X, true);
    if (factor_.cols() == 0) return scaled;
    const Eigen::MatrixXd inner =
        capacitance_.solve(factor_.transpose() * scaled);
    if (block_factors_.empty())
        scaled.noalias() -= inv_shift_.asDiagonal() * (factor_ * inner);
    else
        scaled.noalias() -= applyBlock(factor_ * inner, true);
    return scaled;
}

Eigen::MatrixXd PivotedCholeskyPreconditioner::apply(
    const Eigen::MatrixXd& X) const
{
    Eigen::MatrixXd Y = block_factors_.empty()
                            ? Eigen::MatrixXd(shift_.asDiagonal() * X)
                            : applyBlock(X, false);
    if (factor_.cols() != 0)
        Y.noalias() += factor_ * (factor_.transpose() * X);
    return Y;
}

double PivotedCholeskyPreconditioner::logDeterminant() const
{
    double logdet =
        block_factors_.empty() ? shift_.array().log().sum() : block_logdet_;
    if (factor_.cols() != 0)
        logdet += 2.0 * capacitance_.matrixLLT()
                            .diagonal()
                            .array()
                            .log()
                            .sum();
    return logdet;
}

Eigen::MatrixXd PivotedCholeskyPreconditioner::sample(
    const Eigen::MatrixXd& G) const
{
    const Eigen::Index n = order(), r = rank();
    if (G.rows() != n + r)
        throw std::invalid_argument("preconditioner sample needs n + r rows");
    Eigen::MatrixXd Z(n, G.cols());
    if (block_factors_.empty()) {
        Z = shift_.cwiseSqrt().asDiagonal() * G.topRows(n);
    } else {
        Z.setZero();
        for (std::size_t b = 0; b < block_factors_.size(); ++b) {
            const Eigen::Index start = block_starts_[b];
            const Eigen::Index width = block_factors_[b].rows();
            Z.middleRows(start, width) =
                block_factors_[b].matrixL() * G.middleRows(start, width);
        }
    }
    if (r != 0) Z.noalias() += factor_ * G.bottomRows(r);
    return Z;
}

double PivotedCholeskyPreconditioner::solveFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    const double r = static_cast<double>(rank());
    return static_cast<double>(rhs) * (4.0 * n * r + 2.0 * r * r + 2.0 * n);
}

}  // namespace gpr::linalg::linop
