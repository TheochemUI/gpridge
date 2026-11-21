// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Operator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "DeviceAlgebra.h"

namespace gpr::linalg::linop {

DenseOperator::DenseOperator(const Eigen::MatrixXd& matrix) : matrix_(&matrix)
{
    if (matrix.rows() != matrix.cols())
        throw std::invalid_argument("DenseOperator requires a square matrix");
}

DenseOperator::DenseOperator(Eigen::MatrixXd&& matrix)
    : owned_(std::move(matrix)), matrix_(&owned_)
{
    if (matrix_->rows() != matrix_->cols())
        throw std::invalid_argument("DenseOperator requires a square matrix");
}

Eigen::Index DenseOperator::order() const
{
    return matrix_->rows();
}

void DenseOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error("Kokkos DenseOperator has no host fallback");
#else
    Y.noalias() = (*matrix_) * X;
#endif
}

Eigen::VectorXd DenseOperator::diagonal() const
{
    return matrix_->diagonal();
}

Eigen::VectorXd DenseOperator::column(Eigen::Index j) const
{
    return matrix_->col(j);
}

double DenseOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(matrix_->rows());
    return 2.0 * n * n * static_cast<double>(rhs);
}

ShiftedOperator::ShiftedOperator(std::shared_ptr<const SymmetricOperator> base,
                                 Eigen::VectorXd added_diagonal,
                                 Eigen::VectorXd rank_one)
    : base_(std::move(base)),
      added_diagonal_(std::move(added_diagonal)),
      rank_one_(std::move(rank_one))
{
    if (!base_ || added_diagonal_.size() != base_->order() ||
        (rank_one_.size() != 0 && rank_one_.size() != base_->order()))
        throw std::invalid_argument("ShiftedOperator dimension mismatch");
}

Eigen::Index ShiftedOperator::order() const
{
    return base_->order();
}

void ShiftedOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error("Kokkos ShiftedOperator has no host fallback");
#else
    base_->apply(X, Y);
    Y.noalias() += added_diagonal_.asDiagonal() * X;
    if (rank_one_.size() != 0)
        Y.noalias() += rank_one_ * (rank_one_.transpose() * X);
#endif
}

Eigen::VectorXd ShiftedOperator::diagonal() const
{
    Eigen::VectorXd d = base_->diagonal() + added_diagonal_;
    if (rank_one_.size() != 0) d.array() += rank_one_.array().square();
    return d;
}

Eigen::VectorXd ShiftedOperator::column(Eigen::Index j) const
{
    Eigen::VectorXd c = base_->column(j);
    c(j) += added_diagonal_(j);
    if (rank_one_.size() != 0) c.noalias() += rank_one_(j) * rank_one_;
    return c;
}

PermutedOperator::PermutedOperator(
    std::shared_ptr<const SymmetricOperator> base,
    std::vector<Eigen::Index> permutation)
    : base_(std::move(base)), permutation_(std::move(permutation))
{
    if (!base_ ||
        static_cast<Eigen::Index>(permutation_.size()) != base_->order())
        throw std::invalid_argument("permuted operator dimension mismatch");
    std::vector<char> seen(permutation_.size(), 0);
    for (const Eigen::Index source: permutation_) {
        if (source < 0 ||
            source >= static_cast<Eigen::Index>(permutation_.size()) ||
            seen[static_cast<std::size_t>(source)] != 0)
            throw std::invalid_argument(
                "permuted operator is not a permutation");
        seen[static_cast<std::size_t>(source)] = 1;
    }
}

Eigen::Index PermutedOperator::order() const
{
    return base_->order();
}

void PermutedOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
    if (X.rows() != order())
        throw std::invalid_argument(
            "permuted operator apply has the wrong rows");
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error("Kokkos PermutedOperator has no host fallback");
#else
    const Eigen::Index n = order();
    Eigen::MatrixXd original(n, X.cols());
    for (Eigen::Index i = 0; i < n; ++i)
        original.row(permutation_[static_cast<std::size_t>(i)]) = X.row(i);
    Eigen::MatrixXd image;
    base_->apply(original, image);
    Y.resize(n, X.cols());
    for (Eigen::Index i = 0; i < n; ++i)
        Y.row(i) = image.row(permutation_[static_cast<std::size_t>(i)]);
#endif
}

Eigen::VectorXd PermutedOperator::diagonal() const
{
    const Eigen::VectorXd base = base_->diagonal();
    Eigen::VectorXd out(order());
    for (Eigen::Index i = 0; i < order(); ++i)
        out(i) = base(permutation_[static_cast<std::size_t>(i)]);
    return out;
}

Eigen::VectorXd PermutedOperator::column(Eigen::Index j) const
{
    const Eigen::VectorXd base =
        base_->column(permutation_[static_cast<std::size_t>(j)]);
    Eigen::VectorXd out(order());
    for (Eigen::Index i = 0; i < order(); ++i)
        out(i) = base(permutation_[static_cast<std::size_t>(i)]);
    return out;
}

double PermutedOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    return base_->applyFlops(rhs) + 2.0 * n * static_cast<double>(rhs);
}

double ShiftedOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    const double terms = rank_one_.size() != 0 ? 5.0 : 1.0;
    return base_->applyFlops(rhs) + terms * n * static_cast<double>(rhs);
}

CallbackOperator::CallbackOperator(Eigen::Index order, Apply apply,
                                   Eigen::VectorXd diagonal, Column column,
                                   double flops_per_column,
                                   std::uint64_t resident_bytes,
                                   std::uint64_t workspace_bytes_per_column)
    : order_(order),
      apply_(std::move(apply)),
      diagonal_(std::move(diagonal)),
      column_(std::move(column)),
      flops_per_column_(flops_per_column),
      resident_bytes_(resident_bytes),
      workspace_bytes_per_column_(workspace_bytes_per_column)
{
    if (order_ < 0 || diagonal_.size() != order_ || !apply_ || !column_ ||
        !(flops_per_column_ >= 0.0))
        throw std::invalid_argument("invalid CallbackOperator");
}

Eigen::Index CallbackOperator::order() const
{
    return order_;
}

void CallbackOperator::apply(const Eigen::MatrixXd& X,
                             Eigen::MatrixXd& Y) const
{
#if defined(GPR_LINALG_KOKKOS)
    (void)X;
    (void)Y;
    throw std::logic_error(
        "CallbackOperator has no host fallback on the Kokkos backend");
#else
    apply_(X, Y);
#endif
}

Eigen::VectorXd CallbackOperator::diagonal() const
{
    return diagonal_;
}

Eigen::VectorXd CallbackOperator::column(Eigen::Index j) const
{
#if defined(GPR_LINALG_KOKKOS)
    (void)j;
    throw std::logic_error(
        "CallbackOperator has no host fallback on the Kokkos backend");
#else
    return column_(j);
#endif
}

double CallbackOperator::applyFlops(Eigen::Index rhs) const
{
    return flops_per_column_ * static_cast<double>(rhs);
}

namespace {

void requireTile(Eigen::Index order, Eigen::Index row, Eigen::Index column,
                 Eigen::Index rows, Eigen::Index cols)
{
    if (row < 0 || column < 0 || rows < 0 || cols < 0 || row > order - rows ||
        column > order - cols)
        throw std::invalid_argument("operator tile is outside the matrix");
}

void requireApply(const Eigen::MatrixXd& X, Eigen::Index order)
{
    if (X.rows() != order)
        throw std::invalid_argument("operator apply has the wrong row count");
}

Eigen::Index tileRowsFor(Eigen::Index order, std::uint64_t tile_bytes,
                         std::uint64_t streams)
{
    if (order <= 0) return 0;
    const std::uint64_t width =
        static_cast<std::uint64_t>(order) * sizeof(double) * streams;
    std::uint64_t rows = width == 0 ? 1 : tile_bytes / width;
    if (rows < 1) rows = 1;
    if (rows > static_cast<std::uint64_t>(order))
        rows = static_cast<std::uint64_t>(order);
    return static_cast<Eigen::Index>(rows);
}

std::uint64_t doubles(Eigen::Index count) noexcept
{
    return static_cast<std::uint64_t>(std::max(count, Eigen::Index{0})) *
           sizeof(double);
}

}  // namespace

void SymmetricOperator::writeTile(Eigen::Index row, Eigen::Index column,
                                  Eigen::Index rows, Eigen::Index cols,
                                  Eigen::MatrixXd& tile) const
{
    requireTile(order(), row, column, rows, cols);
    tile.resize(rows, cols);
    for (Eigen::Index c = 0; c < cols; ++c)
        tile.col(c) = this->column(column + c).segment(row, rows);
}

void DenseOperator::writeTile(Eigen::Index row, Eigen::Index column,
                              Eigen::Index rows, Eigen::Index cols,
                              Eigen::MatrixXd& tile) const
{
    requireTile(order(), row, column, rows, cols);
    tile = matrix_->block(row, column, rows, cols);
}

void ShiftedOperator::writeTile(Eigen::Index row, Eigen::Index column,
                                Eigen::Index rows, Eigen::Index cols,
                                Eigen::MatrixXd& tile) const
{
    requireTile(order(), row, column, rows, cols);
    base_->writeTile(row, column, rows, cols, tile);
    for (Eigen::Index c = 0; c < cols; ++c) {
        const Eigen::Index j = column + c;
        if (j >= row && j < row + rows) tile(j - row, c) += added_diagonal_(j);
    }
    if (rank_one_.size() != 0) {
        tile.noalias() += rank_one_.segment(row, rows) *
                          rank_one_.segment(column, cols).transpose();
    }
}

SumOperator::SumOperator(
    std::vector<std::shared_ptr<const SymmetricOperator>> terms)
    : terms_(std::move(terms))
{
    if (terms_.empty() || !terms_.front())
        throw std::invalid_argument("SumOperator needs at least one term");
    const Eigen::Index n = terms_.front()->order();
    for (const auto& term: terms_)
        if (!term || term->order() != n)
            throw std::invalid_argument("SumOperator term order mismatch");
}

Eigen::Index SumOperator::order() const
{
    return terms_.front()->order();
}

void SumOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
    requireApply(X, order());
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error("Kokkos SumOperator has no host fallback");
#else
    terms_.front()->apply(X, Y);
    Eigen::MatrixXd extra;
    for (std::size_t i = 1; i < terms_.size(); ++i) {
        terms_[i]->apply(X, extra);
        Y.noalias() += extra;
    }
#endif
}

Eigen::VectorXd SumOperator::diagonal() const
{
    Eigen::VectorXd d = terms_.front()->diagonal();
    for (std::size_t i = 1; i < terms_.size(); ++i)
        d.noalias() += terms_[i]->diagonal();
    return d;
}

Eigen::VectorXd SumOperator::column(Eigen::Index j) const
{
    Eigen::VectorXd c = terms_.front()->column(j);
    for (std::size_t i = 1; i < terms_.size(); ++i)
        c.noalias() += terms_[i]->column(j);
    return c;
}

double SumOperator::applyFlops(Eigen::Index rhs) const
{
    double flops = 0.0;
    for (const auto& term: terms_)
        flops += term->applyFlops(rhs);
    return flops;
}

void SumOperator::writeTile(Eigen::Index row, Eigen::Index column,
                            Eigen::Index rows, Eigen::Index cols,
                            Eigen::MatrixXd& tile) const
{
    terms_.front()->writeTile(row, column, rows, cols, tile);
    Eigen::MatrixXd extra;
    for (std::size_t i = 1; i < terms_.size(); ++i) {
        terms_[i]->writeTile(row, column, rows, cols, extra);
        tile.noalias() += extra;
    }
}

ScaleOperator::ScaleOperator(double scale,
                             std::shared_ptr<const SymmetricOperator> base)
    : scale_(scale), base_(std::move(base))
{
    if (!base_ || !std::isfinite(scale_))
        throw std::invalid_argument("ScaleOperator needs a finite scale");
}

Eigen::Index ScaleOperator::order() const
{
    return base_->order();
}

void ScaleOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
    requireApply(X, order());
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error("Kokkos ScaleOperator has no host fallback");
#else
    base_->apply(X, Y);
    Y *= scale_;
#endif
}

Eigen::VectorXd ScaleOperator::diagonal() const
{
    return scale_ * base_->diagonal();
}

Eigen::VectorXd ScaleOperator::column(Eigen::Index j) const
{
    return scale_ * base_->column(j);
}

double ScaleOperator::applyFlops(Eigen::Index rhs) const
{
    return base_->applyFlops(rhs) +
           static_cast<double>(order()) * static_cast<double>(rhs);
}

void ScaleOperator::writeTile(Eigen::Index row, Eigen::Index column,
                              Eigen::Index rows, Eigen::Index cols,
                              Eigen::MatrixXd& tile) const
{
    base_->writeTile(row, column, rows, cols, tile);
    tile *= scale_;
}

HadamardOperator::HadamardOperator(
    std::shared_ptr<const SymmetricOperator> left,
    std::shared_ptr<const SymmetricOperator> right, std::uint64_t tile_bytes)
    : left_(std::move(left)), right_(std::move(right)), tile_bytes_(tile_bytes)
{
    if (!left_ || !right_ || left_->order() != right_->order() ||
        tile_bytes_ == 0)
        throw std::invalid_argument("HadamardOperator dimension mismatch");
}

Eigen::Index HadamardOperator::order() const
{
    return left_->order();
}

void HadamardOperator::writeTile(Eigen::Index row, Eigen::Index column,
                                 Eigen::Index rows, Eigen::Index cols,
                                 Eigen::MatrixXd& tile) const
{
    requireTile(order(), row, column, rows, cols);
    Eigen::MatrixXd other;
    left_->writeTile(row, column, rows, cols, tile);
    right_->writeTile(row, column, rows, cols, other);
    tile.array() *= other.array();
}

void HadamardOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
    requireApply(X, order());
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error("Kokkos HadamardOperator has no host fallback");
#else
    const Eigen::Index n = order();
    Y.setZero(n, X.cols());
    const Eigen::Index tile = tileRowsFor(n, tile_bytes_, 2);
    Eigen::MatrixXd block;
    for (Eigen::Index i0 = 0; i0 < n; i0 += tile) {
        const Eigen::Index rows = std::min(tile, n - i0);
        for (Eigen::Index j0 = 0; j0 < n; j0 += tile) {
            const Eigen::Index cols = std::min(tile, n - j0);
            writeTile(i0, j0, rows, cols, block);
            Y.middleRows(i0, rows).noalias() += block * X.middleRows(j0, cols);
        }
    }
#endif
}

Eigen::VectorXd HadamardOperator::diagonal() const
{
    return left_->diagonal().cwiseProduct(right_->diagonal());
}

Eigen::VectorXd HadamardOperator::column(Eigen::Index j) const
{
    Eigen::MatrixXd tile;
    writeTile(0, j, order(), 1, tile);
    return tile.col(0);
}

double HadamardOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    return left_->applyFlops(rhs) + right_->applyFlops(rhs) +
           n * n * static_cast<double>(rhs);
}

KroneckerOperator::KroneckerOperator(
    std::shared_ptr<const SymmetricOperator> left,
    std::shared_ptr<const SymmetricOperator> right)
    : left_(std::move(left)), right_(std::move(right))
{
    if (!left_ || !right_ || left_->order() <= 0 || right_->order() <= 0)
        throw std::invalid_argument("KroneckerOperator needs both factors");
    const auto bytes = static_cast<unsigned long long>(left_->order()) *
                       static_cast<unsigned long long>(right_->order());
    if (bytes > static_cast<unsigned long long>(
                    std::numeric_limits<Eigen::Index>::max()))
        throw std::invalid_argument("KroneckerOperator order overflows");
}

Eigen::Index KroneckerOperator::order() const
{
    return left_->order() * right_->order();
}

void KroneckerOperator::apply(const Eigen::MatrixXd& X,
                              Eigen::MatrixXd& Y) const
{
    requireApply(X, order());
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error("Kokkos KroneckerOperator has no host fallback");
#else
    const Eigen::Index n = left_->order();
    const Eigen::Index m = right_->order();
    Y.resize(order(), X.cols());
    for (Eigen::Index rhs = 0; rhs < X.cols(); ++rhs) {
        Eigen::Map<const Eigen::MatrixXd> block(X.col(rhs).data(), m, n);
        Eigen::MatrixXd bx;
        right_->apply(block, bx);
        Eigen::MatrixXd axt;
        left_->apply(bx.transpose(), axt);
        const Eigen::MatrixXd result = axt.transpose();
        Y.col(rhs) = Eigen::Map<const Eigen::VectorXd>(result.data(), order());
    }
#endif
}

Eigen::VectorXd KroneckerOperator::diagonal() const
{
    const Eigen::VectorXd da = left_->diagonal();
    const Eigen::VectorXd db = right_->diagonal();
    const Eigen::Index n = da.size();
    const Eigen::Index m = db.size();
    Eigen::VectorXd d(n * m);
    for (Eigen::Index q = 0; q < n; ++q)
        d.segment(q * m, m) = da(q) * db;
    return d;
}

Eigen::VectorXd KroneckerOperator::column(Eigen::Index j) const
{
    const Eigen::Index m = right_->order();
    if (j < 0 || j >= order())
        throw std::invalid_argument("KroneckerOperator column is outside");
    const Eigen::Index q = j / m;
    const Eigen::Index p = j - q * m;
    const Eigen::VectorXd a = left_->column(q);
    const Eigen::VectorXd b = right_->column(p);
    Eigen::MatrixXd block = b * a.transpose();
    return Eigen::Map<Eigen::VectorXd>(block.data(), order());
}

double KroneckerOperator::applyFlops(Eigen::Index rhs) const
{
    // One product applies B to left.order() columns and A to right.order().
    return static_cast<double>(rhs) * (right_->applyFlops(left_->order()) +
                                       left_->applyFlops(right_->order()));
}

std::uint64_t DenseOperator::residentBytes() const noexcept
{
    return doubles(matrix_->size());
}

std::uint64_t DenseOperator::applyWorkspaceBytes(Eigen::Index) const noexcept
{
    return 0;
}

std::uint64_t ShiftedOperator::residentBytes() const noexcept
{
    return base_->residentBytes() + doubles(added_diagonal_.size()) +
           doubles(rank_one_.size());
}

std::uint64_t ShiftedOperator::applyWorkspaceBytes(
    Eigen::Index rhs) const noexcept
{
    return base_->applyWorkspaceBytes(rhs) +
           (rank_one_.size() != 0 ? doubles(rhs) : 0);
}

std::uint64_t PermutedOperator::residentBytes() const noexcept
{
    return base_->residentBytes() +
           static_cast<std::uint64_t>(permutation_.size()) *
               sizeof(Eigen::Index);
}

std::uint64_t PermutedOperator::applyWorkspaceBytes(
    Eigen::Index rhs) const noexcept
{
    return 2 * doubles(order() * rhs) + base_->applyWorkspaceBytes(rhs);
}

std::uint64_t CallbackOperator::residentBytes() const noexcept
{
    return doubles(diagonal_.size()) + resident_bytes_;
}

std::uint64_t CallbackOperator::applyWorkspaceBytes(
    Eigen::Index rhs) const noexcept
{
    return workspace_bytes_per_column_ *
           static_cast<std::uint64_t>(std::max(rhs, Eigen::Index{0}));
}

std::uint64_t SumOperator::residentBytes() const noexcept
{
    std::uint64_t bytes = 0;
    for (const auto& term: terms_)
        bytes += term->residentBytes();
    return bytes;
}

std::uint64_t SumOperator::applyWorkspaceBytes(Eigen::Index rhs) const noexcept
{
    std::uint64_t term = 0;
    for (const auto& t: terms_)
        term = std::max(term, t->applyWorkspaceBytes(rhs));
    return term + (terms_.size() > 1 ? doubles(order() * rhs) : 0);
}

std::uint64_t ScaleOperator::residentBytes() const noexcept
{
    return base_->residentBytes();
}

std::uint64_t ScaleOperator::applyWorkspaceBytes(
    Eigen::Index rhs) const noexcept
{
    return base_->applyWorkspaceBytes(rhs);
}

std::uint64_t HadamardOperator::residentBytes() const noexcept
{
    return left_->residentBytes() + right_->residentBytes();
}

std::uint64_t HadamardOperator::applyWorkspaceBytes(Eigen::Index) const noexcept
{
    // Two tiles, and the columns a term without its own writeTile reads.
    const Eigen::Index n = order();
    const Eigen::Index tile = tileRowsFor(n, tile_bytes_, 2);
    return 2 * doubles(tile * tile) + 2 * doubles(n) +
           left_->applyWorkspaceBytes(1) + right_->applyWorkspaceBytes(1);
}

std::uint64_t KroneckerOperator::residentBytes() const noexcept
{
    return left_->residentBytes() + right_->residentBytes();
}

std::uint64_t KroneckerOperator::applyWorkspaceBytes(
    Eigen::Index) const noexcept
{
    const Eigen::Index n = left_->order();
    const Eigen::Index m = right_->order();
    return 3 * doubles(n * m) + std::max(right_->applyWorkspaceBytes(n),
                                         left_->applyWorkspaceBytes(m));
}

}  // namespace gpr::linalg::linop
