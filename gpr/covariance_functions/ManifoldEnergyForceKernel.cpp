// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ManifoldEnergyForceKernel.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace gpr {

namespace {

void requirePositiveFinite(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
}

}  // namespace

ManifoldEnergyForceKernel::ManifoldEnergyForceKernel(
    std::shared_ptr<const geometry::InternalCoordinateChart> chart,
    double magnitude_variance, double length_scale)
    : chart_(std::move(chart))
{
    if (!chart_ || !chart_->valid()) {
        throw std::invalid_argument(
            "manifold energy-force kernel requires a valid chart");
    }
    setMagnitudeVariance(magnitude_variance);
    setLengthScale(length_scale);
}

void ManifoldEnergyForceKernel::setMagnitudeVariance(double value)
{
    requirePositiveFinite(value, "kernel magnitude variance");
    magnitude_variance_ = value;
}

void ManifoldEnergyForceKernel::setLengthScale(double value)
{
    requirePositiveFinite(value, "kernel length scale");
    length_scale_ = value;
}

void ManifoldEnergyForceKernel::validateChannel(
    Eigen::Index channel, Eigen::Index dimensions) const
{
    if (channel < -1 || channel >= dimensions) {
        throw std::invalid_argument(
            "manifold covariance channel is outside the geometry dimension");
    }
}

std::vector<ManifoldEnergyForceKernel::ChartPoint>
ManifoldEnergyForceKernel::evaluatePoints(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    // assembleMatrixOfRepetitiveCoordinates and extractCoordinatesByIndex
    // append an index-tag column. Cartesian geometry is the leading
    // anchor-sized block.
    if (positions.cols() < dimensions) {
        throw std::invalid_argument(
            "manifold covariance positions have invalid shape or values");
    }
    const Eigen::MatrixXd cartesian = positions.leftCols(dimensions);
    if (!cartesian.allFinite()) {
        throw std::invalid_argument(
            "manifold covariance positions have invalid shape or values");
    }
    const Eigen::MatrixXd& tangent = chart_->tangentBasis();
    const Eigen::VectorXd& anchor = chart_->anchor();
    const Eigen::Index rank = chart_->rank();
    if (tangent.rows() != dimensions || tangent.cols() != rank ||
        anchor.size() != dimensions) {
        throw std::runtime_error(
            "internal coordinate chart evaluation is invalid");
    }
    std::vector<ChartPoint> points;
    points.reserve(static_cast<std::size_t>(cartesian.rows()));
    for (Eigen::Index row = 0; row < cartesian.rows(); ++row) {
        const Eigen::VectorXd x = cartesian.row(row).transpose();
        ChartPoint point{tangent.transpose() * (x - anchor),
                         tangent.transpose()};
        if (point.coordinates.size() != rank ||
            point.jacobian.rows() != rank ||
            point.jacobian.cols() != dimensions ||
            !point.coordinates.allFinite() || !point.jacobian.allFinite()) {
            throw std::runtime_error(
                "internal coordinate chart evaluation is invalid");
        }
        points.push_back(std::move(point));
    }
    return points;
}

double ManifoldEnergyForceKernel::covariance(
    const ChartPoint& left, const ChartPoint& right,
    Eigen::Index left_channel, Eigen::Index right_channel) const
{
    const Eigen::VectorXd delta = left.coordinates - right.coordinates;
    const double inverse_length2 = 1.0 / (length_scale_ * length_scale_);
    const double kernel = magnitude_variance_ *
                          std::exp(-0.5 * inverse_length2 *
                                   delta.squaredNorm());
    if (left_channel < 0 && right_channel < 0) return kernel;

    const double left_delta =
        left_channel < 0
            ? 0.0
            : left.jacobian.col(left_channel).dot(delta);
    const double right_delta =
        right_channel < 0
            ? 0.0
            : right.jacobian.col(right_channel).dot(delta);
    if (left_channel < 0) {
        return kernel * inverse_length2 * right_delta;
    }
    if (right_channel < 0) {
        return -kernel * inverse_length2 * left_delta;
    }

    const double tangent_inner =
        left.jacobian.col(left_channel)
            .dot(right.jacobian.col(right_channel));
    return kernel *
           (inverse_length2 * tangent_inner -
            inverse_length2 * inverse_length2 * left_delta * right_delta);
}

Eigen::MatrixXd ManifoldEnergyForceKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    validateChannel(left_channel, dimensions);
    validateChannel(right_channel, dimensions);
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    Eigen::MatrixXd block(left_positions.rows(), right_positions.rows());
    for (Eigen::Index i = 0; i < block.rows(); ++i) {
        for (Eigen::Index j = 0; j < block.cols(); ++j) {
            block(i, j) = covariance(
                left[static_cast<std::size_t>(i)],
                right[static_cast<std::size_t>(j)], left_channel,
                right_channel);
        }
    }
    return block;
}

Eigen::MatrixXd ManifoldEnergyForceKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto points = evaluatePoints(positions);
    return assembleJointEnergyGradientCovariance(points, points, dimensions);
}

Eigen::MatrixXd
ManifoldEnergyForceKernel::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    return assembleJointEnergyGradientCovariance(left, right, dimensions);
}

Eigen::MatrixXd
ManifoldEnergyForceKernel::assembleJointEnergyGradientCovariance(
    const std::vector<ChartPoint>& left,
    const std::vector<ChartPoint>& right, Eigen::Index dimensions) const
{
    const Eigen::Index n_left = static_cast<Eigen::Index>(left.size());
    const Eigen::Index n_right = static_cast<Eigen::Index>(right.size());
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(n_left * (dimensions + 1),
                              n_right * (dimensions + 1));
    const auto channelOffset = [](Eigen::Index channel, Eigen::Index n) {
        return channel < 0 ? Eigen::Index{0} : n + channel * n;
    };
    for (Eigen::Index left_channel = -1; left_channel < dimensions;
         ++left_channel) {
        const Eigen::Index row0 = channelOffset(left_channel, n_left);
        for (Eigen::Index right_channel = -1; right_channel < dimensions;
             ++right_channel) {
            const Eigen::Index col0 = channelOffset(right_channel, n_right);
            for (Eigen::Index i = 0; i < n_left; ++i) {
                for (Eigen::Index j = 0; j < n_right; ++j) {
                    result(row0 + i, col0 + j) = covariance(
                        left[static_cast<std::size_t>(i)],
                        right[static_cast<std::size_t>(j)], left_channel,
                        right_channel);
                }
            }
        }
    }
    return result;
}

Eigen::MatrixXd ManifoldEnergyForceKernel::jointEnergyForceCovariance(
    const Eigen::MatrixXd& positions) const
{
    Eigen::MatrixXd result = jointEnergyGradientCovariance(positions);
    const Eigen::Index n = positions.rows();
    const Eigen::Index energy_channels = n;
    if (result.rows() > energy_channels) {
        result.block(energy_channels, 0, result.rows() - energy_channels,
                     result.cols()) *= -1.0;
        result.block(0, energy_channels, result.rows(),
                     result.cols() - energy_channels) *= -1.0;
    }
    return result;
}

}  // namespace gpr
