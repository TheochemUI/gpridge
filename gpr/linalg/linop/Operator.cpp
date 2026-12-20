// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Operator.h"

#include <stdexcept>
#include <utility>

namespace gpr::linalg::linop {

DenseOperator::DenseOperator(const Eigen::MatrixXd& matrix) : matrix_(matrix)
{
    if (matrix.rows() != matrix.cols())
        throw std::invalid_argument("DenseOperator requires a square matrix");
}

Eigen::Index DenseOperator::order() const
{
    return matrix_.rows();
}

void DenseOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
    if (X.rows() != matrix_.rows())
        throw std::invalid_argument("DenseOperator apply dimension mismatch");
    Y.noalias() = matrix_ * X;
}

Eigen::VectorXd DenseOperator::diagonal() const
{
    return matrix_.diagonal();
}

Eigen::VectorXd DenseOperator::column(Eigen::Index j) const
{
    if (j < 0 || j >= matrix_.cols())
        throw std::invalid_argument("DenseOperator column index out of range");
    return matrix_.col(j);
}

double DenseOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(matrix_.rows());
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
    if (X.rows() != order())
        throw std::invalid_argument("ShiftedOperator apply dimension mismatch");
    base_->apply(X, Y);
    Y.noalias() += added_diagonal_.asDiagonal() * X;
    if (rank_one_.size() != 0)
        Y.noalias() += rank_one_ * (rank_one_.transpose() * X);
}

Eigen::VectorXd ShiftedOperator::diagonal() const
{
    Eigen::VectorXd d = base_->diagonal() + added_diagonal_;
    if (rank_one_.size() != 0) d.array() += rank_one_.array().square();
    return d;
}

Eigen::VectorXd ShiftedOperator::column(Eigen::Index j) const
{
    if (j < 0 || j >= order())
        throw std::invalid_argument(
            "ShiftedOperator column index out of range");
    Eigen::VectorXd c = base_->column(j);
    c(j) += added_diagonal_(j);
    if (rank_one_.size() != 0) c.noalias() += rank_one_(j) * rank_one_;
    return c;
}

double ShiftedOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    const double terms = rank_one_.size() != 0 ? 5.0 : 1.0;
    return base_->applyFlops(rhs) + terms * n * static_cast<double>(rhs);
}

CallbackOperator::CallbackOperator(Eigen::Index order, Apply apply,
                                   Eigen::VectorXd diagonal, Column column,
                                   double flops_per_column)
    : order_(order),
      apply_(std::move(apply)),
      diagonal_(std::move(diagonal)),
      column_(std::move(column)),
      flops_per_column_(flops_per_column)
{
    if (order_ < 0 || diagonal_.size() != order_ || !apply_ || !column_ ||
        !(flops_per_column_ >= 0.0))
        throw std::invalid_argument("invalid CallbackOperator");
}

Eigen::Index CallbackOperator::order() const
{
    return order_;
}

void CallbackOperator::apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const
{
    if (X.rows() != order_)
        throw std::invalid_argument(
            "CallbackOperator apply dimension mismatch");
    apply_(X, Y);
    if (Y.rows() != order_ || Y.cols() != X.cols())
        throw std::invalid_argument(
            "CallbackOperator apply wrote the wrong shape");
}

Eigen::VectorXd CallbackOperator::diagonal() const
{
    return diagonal_;
}

Eigen::VectorXd CallbackOperator::column(Eigen::Index j) const
{
    if (j < 0 || j >= order_)
        throw std::invalid_argument(
            "CallbackOperator column index out of range");
    Eigen::VectorXd column = column_(j);
    if (column.size() != order_)
        throw std::invalid_argument(
            "CallbackOperator column has the wrong length");
    return column;
}

double CallbackOperator::applyFlops(Eigen::Index rhs) const
{
    return flops_per_column_ * static_cast<double>(rhs);
}

}  // namespace gpr::linalg::linop
