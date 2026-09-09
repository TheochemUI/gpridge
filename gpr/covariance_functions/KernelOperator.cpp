// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "KernelOperator.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace gpr {

namespace {

void requireFiniteSquare(const Eigen::MatrixXd& matrix, const char* name)
{
    if (matrix.rows() != matrix.cols() || matrix.rows() <= 0 ||
        !matrix.allFinite()) {
        throw std::invalid_argument(std::string(name) +
                                    " has invalid shape or values");
    }
}

Eigen::Index channelOffset(Eigen::Index channel, Eigen::Index n_points)
{
    return channel < 0 ? Eigen::Index{0} : n_points + channel * n_points;
}

void requireMatchingShape(const Eigen::MatrixXd& left,
                          const Eigen::MatrixXd& right, const char* name)
{
    if (left.rows() != right.rows() || left.cols() != right.cols()) {
        throw std::invalid_argument(std::string(name) +
                                    " have mismatched shape");
    }
}

}  // namespace

Eigen::MatrixXd KernelOperator::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    if (left_positions.cols() != right_positions.cols() ||
        left_positions.cols() <= 0 || !left_positions.allFinite() ||
        !right_positions.allFinite()) {
        throw std::invalid_argument(
            "kernel operator positions have invalid shape or values");
    }
    const Eigen::Index n_left = left_positions.rows();
    const Eigen::Index n_right = right_positions.rows();
    const Eigen::Index dimensions = left_positions.cols();
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n_left * (dimensions + 1),
                                                   n_right * (dimensions + 1));
    for (Eigen::Index left_channel = -1; left_channel < dimensions;
         ++left_channel) {
        const Eigen::Index row0 = channelOffset(left_channel, n_left);
        for (Eigen::Index right_channel = -1; right_channel < dimensions;
             ++right_channel) {
            const Eigen::Index col0 = channelOffset(right_channel, n_right);
            result.block(row0, col0, n_left, n_right) = covarianceBlock(
                left_positions, right_positions, left_channel, right_channel);
        }
    }
    return result;
}

Eigen::MatrixXd KernelOperator::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return jointEnergyGradientCrossCovariance(positions, positions);
}

Sum::Sum(std::vector<std::shared_ptr<const KernelOperator>> summands)
    : summands_(std::move(summands))
{
    if (summands_.empty()) {
        throw std::invalid_argument("sum kernel requires at least one summand");
    }
    for (const auto& summand: summands_) {
        if (!summand) {
            throw std::invalid_argument("sum kernel rejects a null summand");
        }
    }
}

Eigen::MatrixXd Sum::covarianceBlock(const Eigen::MatrixXd& left_positions,
                                     const Eigen::MatrixXd& right_positions,
                                     Eigen::Index left_channel,
                                     Eigen::Index right_channel) const
{
    Eigen::MatrixXd result = summands_.front()->covarianceBlock(
        left_positions, right_positions, left_channel, right_channel);
    for (std::size_t i = 1; i < summands_.size(); ++i) {
        const Eigen::MatrixXd block = summands_[i]->covarianceBlock(
            left_positions, right_positions, left_channel, right_channel);
        requireMatchingShape(result, block, "sum kernel covariance blocks");
        result += block;
    }
    return result;
}

Eigen::MatrixXd Sum::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    Eigen::MatrixXd result =
        summands_.front()->jointEnergyGradientCrossCovariance(left_positions,
                                                              right_positions);
    for (std::size_t i = 1; i < summands_.size(); ++i) {
        const Eigen::MatrixXd term =
            summands_[i]->jointEnergyGradientCrossCovariance(left_positions,
                                                             right_positions);
        requireMatchingShape(result, term, "sum kernel joint covariances");
        result += term;
    }
    return result;
}

Pullback::Pullback(std::shared_ptr<const geometry::CoordinateChart> chart,
                   double magnitude_variance, double length_scale)
    : squared_exponential_(std::make_shared<ManifoldEnergyForceKernel>(
          std::move(chart), magnitude_variance, length_scale))
{
}

Pullback::Pullback(
    std::shared_ptr<const ManifoldEnergyForceKernel> squared_exponential)
    : squared_exponential_(std::move(squared_exponential))
{
    if (!squared_exponential_) {
        throw std::invalid_argument(
            "pullback requires a squared-exponential chart kernel");
    }
}

Eigen::MatrixXd Pullback::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    return squared_exponential_->covarianceBlock(
        left_positions, right_positions, left_channel, right_channel);
}

Eigen::MatrixXd Pullback::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    return squared_exponential_->jointEnergyGradientCrossCovariance(
        left_positions, right_positions);
}

Eigen::MatrixXd Pullback::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return squared_exponential_->jointEnergyGradientCovariance(positions);
}

Project::Project(std::shared_ptr<const geometry::InternalCoordinateChart> chart)
    : constrained_(std::move(chart))
{
}

Project::Project(ConstrainedChartCovariance constrained)
    : constrained_(std::move(constrained))
{
}

Eigen::MatrixXd Project::apply(const Eigen::MatrixXd& K_q) const
{
    return constrained_.projectLatent(K_q);
}

Eigen::MatrixXd Project::applyField(const Eigen::MatrixXd& K_q,
                                    Eigen::Index n_points) const
{
    return constrained_.projectLatentField(K_q, n_points);
}

double Project::ambientVariance(const Eigen::MatrixXd& K_q,
                                const Eigen::VectorXd& v) const
{
    return constrained_.ambientVariance(K_q, v);
}

Kronecker::Kronecker(Eigen::MatrixXd gram) : gram_(std::move(gram))
{
    requireFiniteSquare(gram_, "kronecker gram");
}

Kronecker Kronecker::identity(Eigen::Index dimension)
{
    if (dimension <= 0) {
        throw std::invalid_argument(
            "kronecker identity requires a positive dimension");
    }
    return Kronecker(Eigen::MatrixXd::Identity(dimension, dimension));
}

Eigen::MatrixXd Kronecker::apply(const Eigen::MatrixXd& scalar_kernel) const
{
    requireFiniteSquare(scalar_kernel, "kronecker scalar kernel");
    const Eigen::Index n = scalar_kernel.rows();
    const Eigen::Index m = gram_.rows();
    Eigen::MatrixXd result(n * m, n * m);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            result.block(i * m, j * m, m, m) = scalar_kernel(i, j) * gram_;
        }
    }
    return result;
}

GeodesicHeat::GeodesicHeat(
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel)
    : kernel_(std::move(kernel))
{
    if (!kernel_) {
        throw std::invalid_argument(
            "geodesic heat operator requires a heat kernel");
    }
}

Eigen::MatrixXd GeodesicHeat::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = kernel_->dimensions();
    if (left_positions.cols() < dimensions ||
        right_positions.cols() < dimensions) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    const Coord left = left_positions.leftCols(dimensions);
    const Coord right = right_positions.leftCols(dimensions);
    return kernel_->covarianceBlock(left, right, left_channel, right_channel);
}

Eigen::MatrixXd GeodesicHeat::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dimensions = kernel_->dimensions();
    if (left_positions.cols() < dimensions ||
        right_positions.cols() < dimensions) {
        throw std::invalid_argument(
            "geodesic heat covariance geometry dimension mismatch");
    }
    const Coord left = left_positions.leftCols(dimensions);
    const Coord right = right_positions.leftCols(dimensions);
    return kernel_->jointEnergyGradientCrossCovariance(left, right);
}

Eigen::MatrixXd GeodesicHeat::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    return jointEnergyGradientCrossCovariance(positions, positions);
}

}  // namespace gpr
