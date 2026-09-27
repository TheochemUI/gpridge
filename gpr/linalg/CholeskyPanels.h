// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#ifndef GPR_LINALG_CHOLESKYPANELS_H_
#define GPR_LINALG_CHOLESKYPANELS_H_

#include <Eigen/Core>
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gpr::linalg {

/// Lower Cholesky columns stored in panels, without the unused upper blocks.
/// Solves use dense triangular diagonal blocks and matrix products below them.
class CholeskyPanels {
public:
    static constexpr Eigen::Index panel_columns = 64;

    CholeskyPanels() = default;

    explicit CholeskyPanels(std::vector<Eigen::MatrixXd> panels)
        : panels_(std::move(panels))
    {
        if (!panels_.empty()) order_ = panels_.front().rows();
        Eigen::Index first = 0;
        for (const auto& panel: panels_) {
            if (panel.rows() != order_ - first || panel.cols() <= 0 ||
                panel.cols() > panel.rows())
                throw std::invalid_argument("invalid Cholesky panel shape");
            first += panel.cols();
        }
        if (first != order_)
            throw std::invalid_argument("incomplete Cholesky panels");
    }

    static CholeskyPanels fromLower(const Eigen::MatrixXd& lower)
    {
        if (lower.rows() != lower.cols())
            throw std::invalid_argument("Cholesky factor must be square");
        std::vector<Eigen::MatrixXd> panels;
        for (Eigen::Index first = 0; first < lower.rows();
             first += panel_columns) {
            const Eigen::Index columns =
                std::min(panel_columns, lower.rows() - first);
            panels.emplace_back(
                lower.block(first, first, lower.rows() - first, columns));
        }
        return CholeskyPanels(std::move(panels));
    }

    [[nodiscard]] Eigen::Index rows() const noexcept
    {
        return order_;
    }

    [[nodiscard]] Eigen::Index storedElements() const noexcept
    {
        Eigen::Index count = 0;
        for (const auto& panel: panels_)
            count += panel.size();
        return count;
    }

    template <typename Derived>
    void forwardSolveInPlace(Eigen::MatrixBase<Derived>& right) const
    {
        if (right.rows() != order_)
            throw std::invalid_argument("invalid Cholesky solve dimensions");
        Eigen::Index first = 0;
        for (const auto& panel: panels_) {
            const Eigen::Index columns = panel.cols();
            const Eigen::Index trailing = panel.rows() - columns;
            auto current = right.derived().middleRows(first, columns);
            panel.topRows(columns).triangularView<Eigen::Lower>().solveInPlace(
                current);
            if (trailing > 0)
                right.derived().bottomRows(trailing).noalias() -=
                    panel.bottomRows(trailing) * current;
            first += columns;
        }
    }

    template <typename Derived>
    void solveInPlace(Eigen::MatrixBase<Derived>& right) const
    {
        forwardSolveInPlace(right);
        Eigen::Index first = order_;
        for (auto panel = panels_.rbegin(); panel != panels_.rend(); ++panel) {
            const Eigen::Index columns = panel->cols();
            const Eigen::Index trailing = panel->rows() - columns;
            first -= columns;
            auto current = right.derived().middleRows(first, columns);
            if (trailing > 0)
                current.noalias() -= panel->bottomRows(trailing).transpose() *
                                     right.derived().bottomRows(trailing);
            panel->topRows(columns)
                .transpose()
                .triangularView<Eigen::Upper>()
                .solveInPlace(current);
        }
    }

private:
    std::vector<Eigen::MatrixXd> panels_;
    Eigen::Index order_ = 0;
};

}  // namespace gpr::linalg

#endif
