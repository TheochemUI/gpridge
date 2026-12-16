// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Lazy symmetric positive semi-definite operators for the training Gram.
//
// An operator exposes its action on a block of vectors, its diagonal, single
// columns (what a pivoted Cholesky reads) and a floating-point operation
// count for one action, so that a solver can be chosen from estimated cost
// rather than from the matrix order. Nothing here materialises the matrix
// unless the operator already wraps one.

#ifndef GPR_LINALG_LINOP_OPERATOR_H_
#define GPR_LINALG_LINOP_OPERATOR_H_

#include <Eigen/Core>
#include <functional>
#include <memory>

namespace gpr::linalg::linop {

class SymmetricOperator {
public:
    virtual ~SymmetricOperator() = default;

    [[nodiscard]] virtual Eigen::Index order() const = 0;
    /// Y = A X, X with order() rows and any number of columns.
    virtual void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const = 0;
    [[nodiscard]] virtual Eigen::VectorXd diagonal() const = 0;
    [[nodiscard]] virtual Eigen::VectorXd column(Eigen::Index j) const = 0;
    /// Floating-point operations of one apply to `rhs` columns.
    [[nodiscard]] virtual double applyFlops(Eigen::Index rhs) const = 0;

    [[nodiscard]] Eigen::MatrixXd apply(const Eigen::MatrixXd& X) const
    {
        Eigen::MatrixXd Y;
        apply(X, Y);
        return Y;
    }
};

/// A materialised symmetric matrix; the referenced storage must outlive it.
class DenseOperator final : public SymmetricOperator {
public:
    explicit DenseOperator(const Eigen::MatrixXd& matrix);

    [[nodiscard]] Eigen::Index order() const override;
    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;

private:
    const Eigen::MatrixXd& matrix_;
};

/// A + diag(d) + u u^T. The likelihood noise, jitter and the constant
/// kernel enter the training Gram in this form.
class ShiftedOperator final : public SymmetricOperator {
public:
    ShiftedOperator(std::shared_ptr<const SymmetricOperator> base,
                    Eigen::VectorXd added_diagonal,
                    Eigen::VectorXd rank_one = {});

    [[nodiscard]] Eigen::Index order() const override;
    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;

    [[nodiscard]] const SymmetricOperator& base() const noexcept
    {
        return *base_;
    }
    [[nodiscard]] const Eigen::VectorXd& addedDiagonal() const noexcept
    {
        return added_diagonal_;
    }
    [[nodiscard]] const Eigen::VectorXd& rankOne() const noexcept
    {
        return rank_one_;
    }

private:
    std::shared_ptr<const SymmetricOperator> base_;
    Eigen::VectorXd added_diagonal_;
    Eigen::VectorXd rank_one_;
};

/// An operator given by its pieces, for structured actions owned elsewhere
/// (the derivative Gram applies kernel contractions without the tensor).
class CallbackOperator final : public SymmetricOperator {
public:
    using Apply = std::function<void(const Eigen::MatrixXd&, Eigen::MatrixXd&)>;
    using Column = std::function<Eigen::VectorXd(Eigen::Index)>;

    CallbackOperator(Eigen::Index order, Apply apply, Eigen::VectorXd diagonal,
                     Column column, double flops_per_column);

    [[nodiscard]] Eigen::Index order() const override;
    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;

private:
    Eigen::Index order_;
    Apply apply_;
    Eigen::VectorXd diagonal_;
    Column column_;
    double flops_per_column_;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_OPERATOR_H_
