// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file StationaryChartKernel.h
 * @brief Joint energy-gradient blocks of one stationary radial on a chart.
 *
 * The scalar covariance is the radial of one squared chart distance.
 * Differentiating that scalar supplies every energy and gradient block.
 * Log-length derivatives stay on the squared-exponential chart kernel.
 */

#ifndef GPR_STATIONARYCHARTKERNEL_H_
#define GPR_STATIONARYCHARTKERNEL_H_

#include <Eigen/Dense>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "KernelOperator.h"

namespace gpr {

/// Value and both derivatives with respect to one squared distance.
template <typename Radial>
concept DifferentiableRadial = requires(const Radial& radial, double squared) {
    {
        radial(squared)
    } -> std::convertible_to<double>;
    {
        radial.derivative(squared)
    } -> std::convertible_to<double>;
    {
        radial.secondDerivative(squared)
    } -> std::convertible_to<double>;
};

/// Joint [E; G] covariance of one stationary radial pulled back by a chart.
///
/// q = ||z(x) - z(y)||^2 / l^2. Channel -1 is energy. A gradient channel is
/// one Cartesian component. This operator has no log-length derivative.
template <typename Radial>
    requires DifferentiableRadial<Radial>
class StationaryChartKernel final : public KernelOperator {
public:
    StationaryChartKernel(
        std::shared_ptr<const geometry::CoordinateChart> chart,
        double length_scale, Radial radial)
        : chart_(std::move(chart)),
          length_scale_(length_scale),
          radial_(std::move(radial))
    {
        if (!chart_ || !chart_->valid()) {
            throw std::invalid_argument(
                "chart kernel requires a valid coordinate chart");
        }
        if (!(length_scale_ > 0.0) || !std::isfinite(length_scale_)) {
            throw std::invalid_argument(
                "chart kernel length scale must be positive");
        }
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override
    {
        const Eigen::Index dimensions = chart_->anchor().size();
        requireChannel(left_channel, dimensions);
        requireChannel(right_channel, dimensions);
        const std::vector<ChartPoint> left = evaluate(left_positions);
        const std::vector<ChartPoint> right = evaluate(right_positions);
        Eigen::MatrixXd block(left_positions.rows(), right_positions.rows());
        for (Eigen::Index row = 0; row < block.rows(); ++row) {
            for (Eigen::Index col = 0; col < block.cols(); ++col) {
                block(row, col) = entry(left[static_cast<std::size_t>(row)],
                                        right[static_cast<std::size_t>(col)],
                                        left_channel, right_channel);
            }
        }
        return block;
    }

private:
    struct ChartPoint {
        Eigen::VectorXd coordinates;
        Eigen::MatrixXd jacobian;
    };

    void requireChannel(Eigen::Index channel, Eigen::Index dimensions) const
    {
        if (channel < -1 || channel >= dimensions) {
            throw std::invalid_argument(
                "chart kernel channel is outside the geometry dimension");
        }
    }

    [[nodiscard]] std::vector<ChartPoint> evaluate(
        const Eigen::MatrixXd& positions) const
    {
        const Eigen::Index dimensions = chart_->anchor().size();
        if (positions.cols() != dimensions || !positions.allFinite()) {
            throw std::invalid_argument(
                "chart kernel positions have invalid shape or values");
        }
        std::vector<ChartPoint> points;
        points.reserve(static_cast<std::size_t>(positions.rows()));
        for (Eigen::Index row = 0; row < positions.rows(); ++row) {
            const Eigen::VectorXd cartesian = positions.row(row).transpose();
            ChartPoint point{chart_->coordinates(cartesian),
                             chart_->jacobian(cartesian)};
            if (point.coordinates.size() != chart_->rank() ||
                point.jacobian.rows() != chart_->rank() ||
                point.jacobian.cols() != dimensions ||
                !point.coordinates.allFinite() || !point.jacobian.allFinite()) {
                throw std::runtime_error(
                    "chart kernel coordinate evaluation is invalid");
            }
            points.push_back(std::move(point));
        }
        return points;
    }

    /// EE = rho, EG = -2 a d_R rho', GE = 2 a d_L rho',
    /// GG = -4 a^2 d_L d_R rho'' - 2 a t rho'.
    /// a = 1/l^2, q = a ||delta||^2, d_L = J_L . delta, d_R = J_R . delta,
    /// and t = J_L . J_R. At q = 0 the curvature term is its limit. That
    /// limit is zero when rho'' diverges no faster than 1/sqrt(q).
    [[nodiscard]] double entry(const ChartPoint& left, const ChartPoint& right,
                               Eigen::Index left_channel,
                               Eigen::Index right_channel) const
    {
        const Eigen::VectorXd delta = left.coordinates - right.coordinates;
        const double inverse_length_squared =
            1.0 / (length_scale_ * length_scale_);
        const double squared_distance =
            inverse_length_squared * delta.squaredNorm();
        const double value = radial_(squared_distance);
        const double slope = radial_.derivative(squared_distance);
        const double curvature = radial_.secondDerivative(squared_distance);
        const double left_delta =
            left_channel < 0 ? 0.0 : left.jacobian.col(left_channel).dot(delta);
        const double right_delta =
            right_channel < 0 ? 0.0
                              : right.jacobian.col(right_channel).dot(delta);
        const double tangent =
            left_channel < 0 || right_channel < 0
                ? 0.0
                : left.jacobian.col(left_channel)
                      .dot(right.jacobian.col(right_channel));
        if (left_channel < 0 && right_channel < 0) {
            return value;
        }
        if (left_channel < 0) {
            return -2.0 * inverse_length_squared * right_delta * slope;
        }
        if (right_channel < 0) {
            return 2.0 * inverse_length_squared * left_delta * slope;
        }
        const double scale = inverse_length_squared;
        // q * phi''(q) vanishes for the radials this operator evaluates,
        // including a curvature that is infinite at zero separation. The
        // product with the two chart contractions is then zero.
        const bool removable = squared_distance == 0.0 && std::isinf(curvature);
        const double singular = removable ? 0.0
                                          : -4.0 * scale * scale * left_delta *
                                                right_delta * curvature;
        return singular - 2.0 * scale * tangent * slope;
    }

    std::shared_ptr<const geometry::CoordinateChart> chart_;
    double length_scale_;
    Radial radial_;
};

}  // namespace gpr

#endif  // GPR_STATIONARYCHARTKERNEL_H_
