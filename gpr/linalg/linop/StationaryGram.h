// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Implicit squared-exponential Gram. A matvec builds row tiles of the kernel
// and drops them; the n by n matrix is never stored. The energy-gradient
// layout is the blocked joint covariance of StationaryChartKernel at the
// identity Jacobian: energy i at index i, gradient component c of point i
// at (c + 1) * n + i.

#ifndef GPR_LINALG_LINOP_STATIONARY_GRAM_H_
#define GPR_LINALG_LINOP_STATIONARY_GRAM_H_

#include <cstdint>

#include "Operator.h"

namespace gpr::linalg::linop {

enum class GramKind { Scalar, EnergyGradient };

class StationaryGramOperator final : public SymmetricOperator {
public:
    /// @brief `points` has one geometry per row. `length` is the isotropic
    /// scale. `tile_bytes` bounds the kernel block a matvec may hold.
    StationaryGramOperator(Eigen::MatrixXd points, double variance,
                           double length, GramKind kind,
                           std::uint64_t tile_bytes = kDefaultTileBytes);
    /// @brief One positive length per coordinate. A single entry is broadcast.
    StationaryGramOperator(Eigen::MatrixXd points, double variance,
                           Eigen::VectorXd lengths, GramKind kind,
                           std::uint64_t tile_bytes = kDefaultTileBytes);

    using SymmetricOperator::apply;
    [[nodiscard]] Eigen::Index order() const override;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override;
    [[nodiscard]] Eigen::VectorXd diagonal() const override;
    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override;
    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override;
    void writeTile(Eigen::Index row, Eigen::Index column, Eigen::Index rows,
                   Eigen::Index cols, Eigen::MatrixXd& tile) const override;

    /// @brief The points, their squared norms and the lengths.
    [[nodiscard]] std::uint64_t residentBytes() const noexcept override;
    /// @brief One row tile and the exponential evaluated into it, at the
    /// larger of the planned tile and the largest tile formed so far.
    [[nodiscard]] std::uint64_t applyWorkspaceBytes(
        Eigen::Index rhs) const noexcept override;
    /// @brief Bytes the dense Gram would occupy, whether or not it is
    /// allocated.
    [[nodiscard]] std::uint64_t logicalGramBytes() const noexcept;
    [[nodiscard]] GramKind kind() const noexcept
    {
        return kind_;
    }
    [[nodiscard]] const Eigen::MatrixXd& points() const noexcept
    {
        return points_;
    }
    [[nodiscard]] double variance() const noexcept
    {
        return variance_;
    }
    [[nodiscard]] double length() const noexcept
    {
        return lengths_(0);
    }
    [[nodiscard]] const Eigen::VectorXd& lengths() const noexcept
    {
        return lengths_;
    }
    [[nodiscard]] bool isotropic() const noexcept
    {
        return (lengths_.array() == lengths_(0)).all();
    }
    [[nodiscard]] std::uint64_t tileBudget() const noexcept
    {
        return tile_bytes_;
    }

private:
    [[nodiscard]] Eigen::Index tileRows() const;
    [[nodiscard]] double jointEntry(Eigen::Index left,
                                    Eigen::Index right) const;

    [[nodiscard]] double inverseLengthSquared(Eigen::Index component) const;

    Eigen::MatrixXd points_;
    Eigen::VectorXd point_norm_;
    Eigen::VectorXd lengths_;
    double variance_;
    GramKind kind_;
    std::uint64_t tile_bytes_;
    mutable std::uint64_t tile_held_ = 0;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_STATIONARY_GRAM_H_
