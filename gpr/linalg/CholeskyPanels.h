// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#ifndef GPR_LINALG_CHOLESKYPANELS_H_
#define GPR_LINALG_CHOLESKYPANELS_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "TileParallel.h"

namespace gpr::linalg {

/// Lower Cholesky columns stored in panels, without the unused upper blocks.
/// Solves use dense triangular diagonal blocks and matrix products below them.
class CholeskyPanels {
public:
    static constexpr Eigen::Index panel_columns = 64;
    /// Rows per independent block of the trailing products. Block edges lie on
    /// multiples of this count of the factor's row index, so the products do
    /// not depend on the thread count.
    static constexpr Eigen::Index row_block = 512;

    CholeskyPanels() = default;

    explicit CholeskyPanels(Eigen::Index order,
                            Eigen::Index width = panel_columns)
        : CholeskyPanels(order, width, {})
    {
    }

private:
    friend class ScalapackPDPotrfInverse;
    using StorageAllocator =
        std::function<std::shared_ptr<double>(Eigen::Index)>;

    CholeskyPanels(Eigen::Index order, Eigen::Index width,
                   const StorageAllocator& allocate)
        : order_(order)
    {
        if (order < 0 || width <= 0)
            throw std::invalid_argument("invalid Cholesky panel shape");
        Eigen::Index entries = 0;
        for (Eigen::Index first = 0; first < order;) {
            const Eigen::Index rows = order - first;
            const Eigen::Index columns = std::min(width, rows);
            if (rows >
                (std::numeric_limits<Eigen::Index>::max() - entries) / columns)
                throw std::length_error("Cholesky panel storage is too large");
            panels_.push_back({first, columns, entries});
            entries += rows * columns;
            first += columns;
        }
        entries_ = entries;
        if (allocate) shared_values_ = allocate(entries);
        if (!shared_values_) values_.resize(entries);
    }

public:
    static CholeskyPanels fromLower(const Eigen::MatrixXd& lower)
    {
        if (lower.rows() != lower.cols())
            throw std::invalid_argument("Cholesky factor must be square");
        CholeskyPanels result(lower.rows());
        for (Eigen::Index i = 0; i < result.panelCount(); ++i) {
            const auto& part = result.panels_[i];
            result.panel(i) =
                lower.block(part.first, part.first, lower.rows() - part.first,
                            part.columns);
        }
        return result;
    }

    /// The dense lower factor, zero above the diagonal. O(n^2) storage, so
    /// for conditioning estimates and tests, not for solves.
    [[nodiscard]] Eigen::MatrixXd toLower() const
    {
        Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(order_, order_);
        for (Eigen::Index i = 0; i < panelCount(); ++i) {
            const auto& part = panels_[static_cast<std::size_t>(i)];
            lower.block(part.first, part.first, order_ - part.first,
                        part.columns) = panel(i);
        }
        return lower;
    }

    [[nodiscard]] Eigen::Index panelCount() const noexcept
    {
        return static_cast<Eigen::Index>(panels_.size());
    }

    [[nodiscard]] Eigen::Map<Eigen::MatrixXd> panel(Eigen::Index index)
    {
        const auto& part = panels_.at(static_cast<std::size_t>(index));
        if (shared_values_ && shared_read_only_) {
            values_ = Eigen::Map<const Eigen::VectorXd>(shared_values_.get(),
                                                        entries_);
            shared_values_.reset();
            shared_read_only_ = false;
        }
        double* data = shared_values_ ? shared_values_.get() : values_.data();
        return {data + part.offset, order_ - part.first, part.columns};
    }

    [[nodiscard]] Eigen::Map<const Eigen::MatrixXd> panel(
        Eigen::Index index) const
    {
        const auto& part = panels_.at(static_cast<std::size_t>(index));
        const double* data =
            shared_values_ ? shared_values_.get() : values_.data();
        return {data + part.offset, order_ - part.first, part.columns};
    }

    [[nodiscard]] Eigen::Index rows() const noexcept
    {
        return order_;
    }

    [[nodiscard]] Eigen::Index storedElements() const noexcept
    {
        return entries_;
    }

    /// Immutable factor storage shared by MPI ranks on the same host.
    [[nodiscard]] bool hasSharedStorage() const noexcept
    {
        return shared_values_ != nullptr;
    }

    template <typename Derived>
    void forwardSolveInPlace(Eigen::MatrixBase<Derived>& right) const
    {
        if (right.rows() != order_)
            throw std::invalid_argument("invalid Cholesky solve dimensions");
        // Eigen's triangular solve always forms coeffRef(0, 0), which binds
        // a null reference when a panel or the right-hand side is empty,
        // and a later panel's middleRows would offset that null pointer.
        if (order_ == 0 || right.cols() == 0) return;
        Eigen::Index first = 0;
        for (Eigen::Index i = 0; i < panelCount(); ++i) {
            const auto block = panel(i);
            const Eigen::Index columns = block.cols();
            const Eigen::Index trailing = block.rows() - columns;
            for (Eigen::Index col = 0; col < columns; ++col) {
                for (Eigen::Index row = col; row < block.rows(); ++row) {
                    const double value = block(row, col);
                    if (!std::isfinite(value) || (row == col && !(value > 0.0)))
                        throw std::runtime_error(
                            "Cholesky panel is not a positive finite factor");
                }
            }
            auto current = right.derived().middleRows(first, columns);
            block.topRows(columns).triangularView<Eigen::Lower>().solveInPlace(
                current);
            if (trailing > 0) {
                // Disjoint row blocks of the update run on the tile threads.
                const Eigen::Index begin = first + columns;
                const Eigen::Index chunks = blockCount(begin);
                parallelFor(static_cast<long>(chunks), [&](long c) {
                    Eigen::Index r0, r1;
                    blockRange(begin, c, r0, r1);
                    right.derived().middleRows(r0, r1 - r0).noalias() -=
                        block.middleRows(r0 - first, r1 - r0) * current;
                });
            }
            first += columns;
        }
    }

    template <typename Derived>
    void solveInPlace(Eigen::MatrixBase<Derived>& right) const
    {
        forwardSolveInPlace(right);
        if (order_ == 0 || right.cols() == 0) return;
        Eigen::Index first = order_;
        std::vector<Eigen::MatrixXd> partial;
        for (Eigen::Index i = panelCount(); i > 0;) {
            const auto block = panel(--i);
            const Eigen::Index columns = block.cols();
            const Eigen::Index trailing = block.rows() - columns;
            first -= columns;
            auto current = right.derived().middleRows(first, columns);
            if (trailing > 0) {
                // The sum over the trailing rows splits into row blocks whose
                // products are taken independently and subtracted in
                // ascending block order.
                const Eigen::Index begin = first + columns;
                const Eigen::Index chunks = blockCount(begin);
                if (static_cast<Eigen::Index>(partial.size()) < chunks)
                    partial.resize(static_cast<std::size_t>(chunks));
                parallelFor(static_cast<long>(chunks), [&](long c) {
                    Eigen::Index r0, r1;
                    blockRange(begin, c, r0, r1);
                    partial[static_cast<std::size_t>(c)].noalias() =
                        block.middleRows(r0 - first, r1 - r0).transpose() *
                        right.derived().middleRows(r0, r1 - r0);
                });
                for (Eigen::Index c = 0; c < chunks; ++c)
                    current -= partial[static_cast<std::size_t>(c)];
            }
            block.topRows(columns)
                .transpose()
                .triangularView<Eigen::Upper>()
                .solveInPlace(current);
        }
    }

private:
    /// Blocks of rows [begin, order_) cut at multiples of row_block.
    Eigen::Index blockCount(Eigen::Index begin) const noexcept
    {
        return (order_ - 1) / row_block - begin / row_block + 1;
    }
    void blockRange(Eigen::Index begin, Eigen::Index c, Eigen::Index& r0,
                    Eigen::Index& r1) const noexcept
    {
        r0 = std::max(begin, (begin / row_block + c) * row_block);
        r1 = std::min(order_, (begin / row_block + c + 1) * row_block);
    }

    struct Panel {
        Eigen::Index first;
        Eigen::Index columns;
        Eigen::Index offset;
    };
    std::vector<Panel> panels_;
    // One allocation keeps retired factors from fragmenting the process heap.
    Eigen::VectorXd values_;
    std::shared_ptr<double> shared_values_;
    Eigen::Index entries_ = 0;
    bool shared_read_only_ = false;
    Eigen::Index order_ = 0;
};

}  // namespace gpr::linalg

#endif
