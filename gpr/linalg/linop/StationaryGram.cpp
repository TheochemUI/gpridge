// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "StationaryGram.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "DeviceAlgebra.h"
#include "gpr/bo/StationaryKernel.h"

namespace gpr::linalg::linop {

namespace {

struct Channel {
    Eigen::Index point = 0;
    Eigen::Index component = -1;
};

Channel decode(Eigen::Index index, Eigen::Index points, GramKind kind)
{
    if (kind == GramKind::Scalar) return {index, -1};
    const Eigen::Index block = index / points;
    return {index - block * points, block - 1};
}

}  // namespace

StationaryGramOperator::StationaryGramOperator(Eigen::MatrixXd points,
                                               double variance, double length,
                                               GramKind kind,
                                               std::uint64_t tile_bytes)
    : StationaryGramOperator(std::move(points), variance,
                             Eigen::VectorXd::Constant(1, length), kind,
                             tile_bytes)
{
}

StationaryGramOperator::StationaryGramOperator(Eigen::MatrixXd points,
                                               double variance,
                                               Eigen::VectorXd lengths,
                                               GramKind kind,
                                               std::uint64_t tile_bytes)
    : points_(std::move(points)),
      lengths_(std::move(lengths)),
      variance_(variance),
      kind_(kind),
      tile_bytes_(tile_bytes)
{
    if (lengths_.size() == 1 && points_.cols() > 1)
        lengths_ = Eigen::VectorXd::Constant(points_.cols(), lengths_(0));
    if (points_.rows() <= 0 || points_.cols() <= 0 || !points_.allFinite() ||
        !(variance_ > 0.0) || lengths_.size() != points_.cols() ||
        !(lengths_.array() > 0.0).all() || !lengths_.allFinite() ||
        tile_bytes_ == 0)
        throw std::invalid_argument(
            "stationary Gram needs finite points, a positive variance, one "
            "positive length per coordinate, and a tile budget");
    point_norm_ = points_.rowwise().squaredNorm();
}

double StationaryGramOperator::inverseLengthSquared(
    Eigen::Index component) const
{
    const double length = lengths_(component);
    return 1.0 / (length * length);
}

Eigen::Index StationaryGramOperator::order() const
{
    if (kind_ == GramKind::Scalar) return points_.rows();
    return points_.rows() * (1 + points_.cols());
}

Eigen::Index StationaryGramOperator::tileRows() const
{
    const std::uint64_t width =
        static_cast<std::uint64_t>(order()) * sizeof(double);
    std::uint64_t rows = tile_bytes_ / width;
    if (rows < 1) rows = 1;
    if (rows > static_cast<std::uint64_t>(order()))
        rows = static_cast<std::uint64_t>(order());
    return static_cast<Eigen::Index>(rows);
}

double StationaryGramOperator::jointEntry(Eigen::Index left,
                                          Eigen::Index right) const
{
    // Identity-Jacobian case of StationaryChartKernel::entry. The radial and
    // its two derivatives stay in SquaredExponential.
    const Channel a = decode(left, points_.rows(), kind_);
    const Channel b = decode(right, points_.rows(), kind_);
    const Eigen::VectorXd delta = points_.row(a.point) - points_.row(b.point);
    double squared = 0.0;
    for (Eigen::Index c = 0; c < delta.size(); ++c)
        squared += delta(c) * delta(c) * inverseLengthSquared(c);
    const gpr::bo::SquaredExponential radial(variance_);
    const double value = radial(squared);
    const double slope = radial.derivative(squared);
    const double curvature = radial.secondDerivative(squared);
    const double left_delta = a.component < 0 ? 0.0 : delta(a.component);
    const double right_delta = b.component < 0 ? 0.0 : delta(b.component);
    const double tangent =
        a.component < 0 || b.component < 0 || a.component != b.component ? 0.0
                                                                         : 1.0;
    if (a.component < 0 && b.component < 0) return value;
    if (a.component < 0)
        return -2.0 * inverseLengthSquared(b.component) * right_delta * slope;
    if (b.component < 0)
        return 2.0 * inverseLengthSquared(a.component) * left_delta * slope;
    const double left_scale = inverseLengthSquared(a.component);
    const double right_scale = inverseLengthSquared(b.component);
    return -4.0 * left_scale * right_scale * left_delta * right_delta *
               curvature -
           2.0 * left_scale * tangent * slope;
}

void StationaryGramOperator::writeTile(Eigen::Index row, Eigen::Index column,
                                       Eigen::Index rows, Eigen::Index cols,
                                       Eigen::MatrixXd& tile) const
{
    if (row < 0 || column < 0 || rows < 0 || cols < 0 || row > order() - rows ||
        column > order() - cols)
        throw std::invalid_argument("stationary Gram tile is outside");
    tile.resize(rows, cols);
    if (rows == 0 || cols == 0) return;
#if defined(GPR_LINALG_KOKKOS)
    if (!kokkosFillStationaryTile(*this, row, column, rows, cols, tile))
        throw std::logic_error(
            "Kokkos StationaryGramOperator has no host fallback");
    tile_held_ = std::max(
        tile_held_, static_cast<std::uint64_t>(tile.size()) * sizeof(double));
    return;
#endif
    if (kind_ == GramKind::EnergyGradient) {
        for (Eigen::Index r = 0; r < rows; ++r)
            for (Eigen::Index c = 0; c < cols; ++c)
                tile(r, c) = jointEntry(row + r, column + c);
    } else {
        const double scale = inverseLengthSquared(0);
        const auto left = points_.middleRows(row, rows);
        const auto right = points_.middleRows(column, cols);
        if (!isotropic()) {
            tile.setZero();
            for (Eigen::Index c = 0; c < points_.cols(); ++c) {
                const double inv = inverseLengthSquared(c);
                for (Eigen::Index a = 0; a < rows; ++a)
                    for (Eigen::Index b = 0; b < cols; ++b) {
                        const double delta = left(a, c) - right(b, c);
                        tile(a, b) += inv * delta * delta;
                    }
            }
            tile = (variance_ * (-0.5 * tile.array()).exp()).matrix();
            tile_held_ =
                std::max(tile_held_, static_cast<std::uint64_t>(tile.size()) *
                                         sizeof(double));
            return;
        }
        tile.noalias() = left * right.transpose();
        tile *= -2.0;
        tile.colwise() += point_norm_.segment(row, rows);
        tile.rowwise() += point_norm_.segment(column, cols).transpose();
        tile *= scale;
        // SquaredExponential: variance * exp(-1/2 q), q = ||xi - xj||^2 / l^2.
        tile = (variance_ * (-0.5 * tile.array()).exp()).matrix();
    }
    tile_held_ = std::max(
        tile_held_, static_cast<std::uint64_t>(tile.size()) * sizeof(double));
}

void StationaryGramOperator::apply(const Eigen::MatrixXd& X,
                                   Eigen::MatrixXd& Y) const
{
    if (X.rows() != order())
        throw std::invalid_argument("stationary Gram apply has the wrong rows");
#if defined(GPR_LINALG_KOKKOS)
    if (!applyOnKokkosDevice(*this, X, Y))
        throw std::logic_error(
            "Kokkos StationaryGramOperator has no host fallback");
    return;
#endif
    const Eigen::Index n = order();
    Y.setZero(n, X.cols());
    const Eigen::Index tile = tileRows();
    Eigen::MatrixXd block;
    for (Eigen::Index i0 = 0; i0 < n; i0 += tile) {
        const Eigen::Index rows = std::min(tile, n - i0);
        writeTile(i0, 0, rows, n, block);
        Y.middleRows(i0, rows).noalias() = block * X;
    }
}

Eigen::VectorXd StationaryGramOperator::diagonal() const
{
    const Eigen::Index n = order();
    Eigen::VectorXd d(n);
    if (kind_ == GramKind::Scalar) {
        d.setConstant(variance_);
        return d;
    }
    const Eigen::Index points = points_.rows();
    d.head(points).setConstant(variance_);
    for (Eigen::Index c = 0; c < points_.cols(); ++c)
        d.segment((c + 1) * points, points)
            .setConstant(variance_ * inverseLengthSquared(c));
    return d;
}

Eigen::VectorXd StationaryGramOperator::column(Eigen::Index j) const
{
    Eigen::MatrixXd tile;
    writeTile(0, j, order(), 1, tile);
    return tile.col(0);
}

double StationaryGramOperator::applyFlops(Eigen::Index rhs) const
{
    const double n = static_cast<double>(order());
    const double dim = static_cast<double>(points_.cols());
    return static_cast<double>(rhs) * n * n * (2.0 * dim + 8.0);
}

std::uint64_t StationaryGramOperator::residentBytes() const noexcept
{
    return static_cast<std::uint64_t>(points_.size() + point_norm_.size() +
                                      lengths_.size()) *
           sizeof(double);
}

std::uint64_t StationaryGramOperator::applyWorkspaceBytes(
    Eigen::Index) const noexcept
{
    const std::uint64_t planned = static_cast<std::uint64_t>(tileRows()) *
                                  static_cast<std::uint64_t>(order()) *
                                  sizeof(double);
    return 2 * std::max(tile_held_, planned);
}

std::uint64_t StationaryGramOperator::logicalGramBytes() const noexcept
{
    const auto n = static_cast<std::uint64_t>(order());
    return n * n * sizeof(double);
}

}  // namespace gpr::linalg::linop
