// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr::optim {

/// Numerical stagnation in stored Cartesian coordinates. Each component has
/// a binary64 roundoff allowance; acquisition distances and force tolerances
/// do not define geometry identity.
template <class Left, class Right>
[[nodiscard]] bool coordinatesCoincideAtRoundoff(
    const Eigen::MatrixBase<Left>& left,
    const Eigen::MatrixBase<Right>& right) noexcept
{
    if (left.rows() != right.rows() || left.cols() != right.cols() ||
        left.size() == 0 || !left.allFinite() || !right.allFinite())
        return false;
    constexpr double allowance = 8.0 * std::numeric_limits<double>::epsilon();
    for (Eigen::Index row = 0; row < left.rows(); ++row) {
        for (Eigen::Index column = 0; column < left.cols(); ++column) {
            const double a = left(row, column);
            const double b = right(row, column);
            const double scale = std::max({1.0, std::abs(a), std::abs(b)});
            if (std::abs(a - b) > allowance * scale) return false;
        }
    }
    return true;
}

}  // namespace gpr::optim
