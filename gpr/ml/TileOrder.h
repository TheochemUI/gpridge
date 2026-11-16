// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_TILEORDER_H_
#define GPR_ML_TILEORDER_H_

#include <Eigen/Core>

#include <cstddef>
#include <string>
#include <vector>

namespace gpr {

/// Order in which configurations occupy the observation tiles of the
/// training Gram. Natural keeps insertion order.
enum class TileOrderCurve { Natural, Hilbert, Morton, Peano };

[[nodiscard]] const char* tileOrderCurveName(TileOrderCurve curve) noexcept;
/// Returns false and leaves @p curve unchanged for an unknown name.
[[nodiscard]] bool parseTileOrderCurve(const std::string& name,
                                       TileOrderCurve& curve);

/// order[k] is the row of @p points visited k-th along @p curve. Rows are
/// points in any dimension, already in the units of the kernel metric, so
/// one unit is one correlation length. The grid cell is that unit; the
/// depth is the fewest binary (Hilbert, Morton) or ternary (Peano) digits
/// that cover the largest span. Equal keys keep the smaller row first.
[[nodiscard]] std::vector<Eigen::Index> spaceFillingOrder(
    const Eigen::MatrixXd& points, TileOrderCurve curve);

}  // namespace gpr

#endif  // GPR_ML_TILEORDER_H_
