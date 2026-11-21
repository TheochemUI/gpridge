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
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace gpr::linalg::linop {

/// @brief Bytes a tiled product may spend on one Gram block. The row count of
/// the block is derived from this budget and the matrix order, so a matvec
/// never chooses a tile by a bare integer.
inline constexpr std::uint64_t kDefaultTileBytes = 1ull << 20;

class SymmetricOperator {
public:
    virtual ~SymmetricOperator() = default;

    [[nodiscard]] virtual Eigen::Index order() const = 0;
    /// Y = A X, X with order() rows and any number of columns.
    /// Every operator here is symmetric, so Y = A^T X is the same call.
    virtual void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const = 0;
    [[nodiscard]] virtual Eigen::VectorXd diagonal() const = 0;
    [[nodiscard]] virtual Eigen::VectorXd column(Eigen::Index j) const = 0;
    /// Floating-point operations of one apply to `rhs` columns.
    [[nodiscard]] virtual double applyFlops(Eigen::Index rhs) const = 0;
    /// @brief Bytes the operator keeps allocated between applies, the
    /// storage of the operands it references included.
    [[nodiscard]] virtual std::uint64_t residentBytes() const noexcept = 0;
    /// @brief Peak bytes one apply to `rhs` columns allocates besides the
    /// caller's X and Y.
    [[nodiscard]] virtual std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept = 0;
    /// @brief Block A(row:row+rows, column:column+cols). The default reads
    /// columns.
    virtual void writeTile(Eigen::Index row, Eigen::Index column,
                           Eigen::Index rows, Eigen::Index cols,
                           Eigen::MatrixXd& tile) const;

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
    /// @brief The referenced matrix must outlive this operator.
    explicit DenseOperator(const Eigen::MatrixXd& matrix);
    /// Takes ownership, so a temporary Gram stays valid for the solve.
    explicit DenseOperator(Eigen::MatrixXd&& matrix);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;
    void writeTile(Eigen::Index row, Eigen::Index column, Eigen::Index rows,
                   Eigen::Index cols, Eigen::MatrixXd& tile) const override;
    [[nodiscard]] const Eigen::MatrixXd& matrix() const noexcept
    {
        return *matrix_;
    }
    DenseOperator(const DenseOperator&) = delete;
    DenseOperator& operator=(const DenseOperator&) = delete;
    DenseOperator(DenseOperator&&) = delete;
    DenseOperator& operator=(DenseOperator&&) = delete;

private:
    Eigen::MatrixXd owned_;
    const Eigen::MatrixXd* matrix_ = nullptr;
};

/// A + diag(d) + u u^T. The likelihood noise, jitter and the constant
/// kernel enter the training Gram in this form.
class ShiftedOperator final : public SymmetricOperator {
public:
    ShiftedOperator(std::shared_ptr<const SymmetricOperator> base,
                    Eigen::VectorXd added_diagonal,
                    Eigen::VectorXd rank_one = {});

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;
    void writeTile(Eigen::Index row, Eigen::Index column, Eigen::Index rows,
                   Eigen::Index cols, Eigen::MatrixXd& tile) const override;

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

/// @brief P A P^T. `permutation[i]` is the base-row gathered into factor-row i,
/// the observation-tiled order the training factor uses.
class PermutedOperator final : public SymmetricOperator {
public:
    PermutedOperator(std::shared_ptr<const SymmetricOperator> base,
                     std::vector<Eigen::Index> permutation);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;

    [[nodiscard]] const SymmetricOperator& base() const noexcept
    {
        return *base_;
    }
    [[nodiscard]] const std::vector<Eigen::Index>& permutation() const noexcept
    {
        return permutation_;
    }

private:
    std::shared_ptr<const SymmetricOperator> base_;
    std::vector<Eigen::Index> permutation_;
};

/// An operator given by its pieces, for structured actions owned elsewhere
/// (the derivative Gram applies kernel contractions without the tensor).
class CallbackOperator final : public SymmetricOperator {
public:
    using Apply = std::function<void(const Eigen::MatrixXd&, Eigen::MatrixXd&)>;
    using Column = std::function<Eigen::VectorXd(Eigen::Index)>;

    /// @brief `resident_bytes` is what the callbacks keep between calls and
    /// `workspace_bytes_per_column` what one applied column allocates.
    CallbackOperator(Eigen::Index order, Apply apply, Eigen::VectorXd diagonal,
                     Column column, double flops_per_column,
                     std::uint64_t resident_bytes = 0,
                     std::uint64_t workspace_bytes_per_column = 0);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;

private:
    Eigen::Index order_;
    Apply apply_;
    Eigen::VectorXd diagonal_;
    Column column_;
    double flops_per_column_;
    std::uint64_t resident_bytes_;
    std::uint64_t workspace_bytes_per_column_;
};

/// @brief A + B + ..., each term the same order. The sum is not formed.
class SumOperator final : public SymmetricOperator {
public:
    explicit SumOperator(
        std::vector<std::shared_ptr<const SymmetricOperator>> terms);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;
    void writeTile(Eigen::Index row, Eigen::Index column, Eigen::Index rows,
                   Eigen::Index cols, Eigen::MatrixXd& tile) const override;
    [[nodiscard]] const std::vector<std::shared_ptr<const SymmetricOperator>>&
    terms() const noexcept
    {
        return terms_;
    }

private:
    std::vector<std::shared_ptr<const SymmetricOperator>> terms_;
};

/// @brief scale * A. A nonnegative scale keeps a positive semi-definite term
/// positive semi-definite; any finite scale is accepted.
class ScaleOperator final : public SymmetricOperator {
public:
    ScaleOperator(double scale, std::shared_ptr<const SymmetricOperator> base);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;
    void writeTile(Eigen::Index row, Eigen::Index column, Eigen::Index rows,
                   Eigen::Index cols, Eigen::MatrixXd& tile) const override;
    [[nodiscard]] double scale() const noexcept
    {
        return scale_;
    }
    [[nodiscard]] const SymmetricOperator& term() const noexcept
    {
        return *base_;
    }

private:
    double scale_;
    std::shared_ptr<const SymmetricOperator> base_;
};

/// @brief Entrywise product. The Schur product of positive semi-definite
/// operators stays positive semi-definite. The block is streamed at
/// `tile_bytes`.
class HadamardOperator final : public SymmetricOperator {
public:
    HadamardOperator(std::shared_ptr<const SymmetricOperator> left,
                     std::shared_ptr<const SymmetricOperator> right,
                     std::uint64_t tile_bytes = kDefaultTileBytes);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;
    void writeTile(Eigen::Index row, Eigen::Index column, Eigen::Index rows,
                   Eigen::Index cols, Eigen::MatrixXd& tile) const override;
    [[nodiscard]] const SymmetricOperator& left() const noexcept
    {
        return *left_;
    }
    [[nodiscard]] const SymmetricOperator& right() const noexcept
    {
        return *right_;
    }

private:
    std::shared_ptr<const SymmetricOperator> left_;
    std::shared_ptr<const SymmetricOperator> right_;
    std::uint64_t tile_bytes_;
};

/// @brief A ⊗ B, column-major: (A ⊗ B) vec(X) = vec(B X A) with X shaped
/// (B.order(), A.order()). Both factors are symmetric, so the product is.
class KroneckerOperator final : public SymmetricOperator {
public:
    KroneckerOperator(std::shared_ptr<const SymmetricOperator> left,
                      std::shared_ptr<const SymmetricOperator> right);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;
    [[nodiscard]] const SymmetricOperator& left() const noexcept
    {
        return *left_;
    }
    [[nodiscard]] const SymmetricOperator& right() const noexcept
    {
        return *right_;
    }

private:
    std::shared_ptr<const SymmetricOperator> left_;
    std::shared_ptr<const SymmetricOperator> right_;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_OPERATOR_H_
