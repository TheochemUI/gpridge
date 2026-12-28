// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file CholeskyReductions.h
 * @brief Sums of logarithms of Cholesky pivots.
 */

#ifndef GPR_LINALG_CHOLESKY_REDUCTIONS_H_
#define GPR_LINALG_CHOLESKY_REDUCTIONS_H_

#include <Eigen/Core>

#include "../numerics/PortableMath.h"
#include "ExactSum.h"

namespace gpr::linalg {

/// @brief Round the sum of the binary64 logarithms once, in any pivot order.
template <typename Derived>
[[nodiscard]] inline double sumLogPivots(
    const Eigen::MatrixBase<Derived>& pivots)
{
    ExactAccumulator<1> sum;
    for (Eigen::Index i = 0; i < pivots.size(); ++i)
        sum.add(numerics::log(pivots(i)));
    return sum.value();
}

/// @brief Return the sum of the natural logarithms of the Cholesky pivots.
template <typename Derived>
[[nodiscard]] inline double sumLogDiagonal(const Eigen::MatrixBase<Derived>& L)
{
    return sumLogPivots(L.diagonal());
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_CHOLESKY_REDUCTIONS_H_
