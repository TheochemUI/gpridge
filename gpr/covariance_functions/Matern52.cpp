// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Matern52.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "RadialMeanHessian.h"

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

Matern52::Matern52(std::shared_ptr<const geometry::CoordinateChart> chart,
                   double magnitude_variance, double length_scale)
    : chart_(std::move(chart))
{
    if (!chart_ || !chart_->valid()) {
        throw std::invalid_argument("Matern 5/2 kernel requires a valid chart");
    }
    requirePositiveFinite(magnitude_variance, "kernel magnitude variance");
    requirePositiveFinite(length_scale, "kernel length scale");
    magnitude_variance_ = magnitude_variance;
    length_scale_ = length_scale;
}

std::vector<Matern52::ChartPoint> Matern52::evaluatePoints(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (positions.cols() != dimensions || !positions.allFinite()) {
        throw std::invalid_argument(
            "Matern 5/2 positions have invalid shape or values");
    }
    std::vector<ChartPoint> points;
    points.reserve(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd x = positions.row(row).transpose();
        ChartPoint point{chart_->coordinates(x), chart_->jacobian(x)};
        if (point.coordinates.size() != chart_->rank() ||
            point.jacobian.rows() != chart_->rank() ||
            point.jacobian.cols() != dimensions ||
            !point.coordinates.allFinite() || !point.jacobian.allFinite()) {
            throw std::runtime_error("Matern 5/2 chart evaluation is invalid");
        }
        points.push_back(std::move(point));
    }
    return points;
}

double Matern52::covariance(const ChartPoint& left, const ChartPoint& right,
                            Eigen::Index left_channel,
                            Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (left_channel < -1 || left_channel >= dimensions || right_channel < -1 ||
        right_channel >= dimensions) {
        throw std::invalid_argument(
            "Matern 5/2 channel is outside the geometry dimension");
    }
    const Eigen::VectorXd delta = left.coordinates - right.coordinates;
    const double radius = std::sqrt(delta.squaredNorm());
    const double rho = std::sqrt(5.0) / length_scale_;
    const double scaled = rho * radius;
    const double decay = std::exp(-scaled);
    // sf2 * (1 + sqrt(5) r/l + 5 r^2 / (3 l^2)) * exp(-sqrt(5) r/l).
    const double kernel =
        magnitude_variance_ * (1.0 + scaled + (scaled * scaled) / 3.0) * decay;
    if (left_channel < 0 && right_channel < 0) return kernel;

    const double phi =
        magnitude_variance_ * (rho * rho / 3.0) * (1.0 + scaled) * decay;
    const double left_delta =
        left_channel < 0 ? 0.0 : left.jacobian.col(left_channel).dot(delta);
    const double right_delta =
        right_channel < 0 ? 0.0 : right.jacobian.col(right_channel).dot(delta);
    if (left_channel < 0) return phi * right_delta;
    if (right_channel < 0) return -phi * left_delta;
    const double tangent =
        left.jacobian.col(left_channel).dot(right.jacobian.col(right_channel));
    const double outer =
        magnitude_variance_ * (rho * rho * rho * rho / 3.0) * decay;
    return phi * tangent - outer * left_delta * right_delta;
}

Eigen::VectorXd Matern52::energyDiagonal(const Eigen::MatrixXd& positions) const
{
    if (positions.cols() != chart_->anchor().size() || !positions.allFinite()) {
        throw std::invalid_argument(
            "Matern 5/2 positions have invalid shape or values");
    }
    return Eigen::VectorXd::Constant(positions.rows(), magnitude_variance_);
}

Eigen::MatrixXd Matern52::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    Eigen::MatrixXd block(left_positions.rows(), right_positions.rows());
    for (Eigen::Index i = 0; i < block.rows(); ++i) {
        for (Eigen::Index j = 0; j < block.cols(); ++j) {
            block(i, j) = covariance(left[static_cast<std::size_t>(i)],
                                     right[static_cast<std::size_t>(j)],
                                     left_channel, right_channel);
        }
    }
    return block;
}

KernelOperator::MeanHessianPreparation Matern52::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    return radial::affineMeanHessian(radial::AffineChartMeanHessian::make(
        radial::Profile::Matern52, magnitude_variance_, length_scale_, *chart_,
        training, weights));
}

KernelOperator::MeanHessianFunction Matern52::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    return radial::affineMeanHessianVector(radial::AffineChartMeanHessian::make(
        radial::Profile::Matern52, magnitude_variance_, length_scale_, *chart_,
        training, weights));
}

KernelOperator::MeanHessianMatrixFunction Matern52::prepareMeanHessianMatrix(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    return radial::affineMeanHessianMatrix(radial::AffineChartMeanHessian::make(
        radial::Profile::Matern52, magnitude_variance_, length_scale_, *chart_,
        training, weights));
}

bool Matern52::exactMeanHessian() const noexcept
{
    return dynamic_cast<const geometry::AffineCoordinateChart*>(chart_.get()) !=
           nullptr;
}

bool Matern52::meanHessianVector(const Coord& training,
                                 const Eigen::VectorXd& weights,
                                 const Eigen::VectorXd& position,
                                 const Eigen::VectorXd& direction,
                                 Eigen::VectorXd& action) const
{
    const auto fitted = prepareMeanHessianVector(training, weights);
    return fitted && fitted(position, direction, action);
}

std::shared_ptr<const KernelOperator> makeChartScalarKernel(
    std::shared_ptr<const geometry::CoordinateChart> chart,
    double magnitude_variance, double length_scale, ChartScalarKernel kernel)
{
    if (kernel == ChartScalarKernel::SquaredExponential) {
        return std::make_shared<Pullback>(std::move(chart), magnitude_variance,
                                          length_scale);
    }
    if (kernel == ChartScalarKernel::Matern52) {
        return std::make_shared<Matern52>(std::move(chart), magnitude_variance,
                                          length_scale);
    }
    throw std::invalid_argument("unknown chart scalar kernel");
}

}  // namespace gpr
