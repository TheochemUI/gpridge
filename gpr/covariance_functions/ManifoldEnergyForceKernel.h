// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_MANIFOLDENERGYFORCEKERNEL_H_
#define GPR_MANIFOLDENERGYFORCEKERNEL_H_

#include <Eigen/Dense>
#include <memory>
#include <vector>

#include "../auxiliary/InternalCoordinates.h"

namespace gpr {

/// Squared-exponential on the frozen Cartesian tangent of a molecular chart.
///
/// Primitive internals are used once, at the anchor, to form the thin-SVD
/// basis N = V. The kernel itself is Cartesian:
///
///     z(x) = V^T (x - x0),    Dz = V^T.
///
/// It does not evaluate bonds, angles, or torsions at query geometries, so
/// a linear molecule cannot import Wilson-B singularities into the GP.
/// The scalar process E(x) = f(z(x)) still induces G(x) = V grad_z f, and
/// the joint [E; G] tensor stays one PSD object.
class ManifoldEnergyForceKernel {
public:
    ManifoldEnergyForceKernel(
        std::shared_ptr<const geometry::InternalCoordinateChart> chart,
        double magnitude_variance, double length_scale);

    [[nodiscard]] double magnitudeVariance() const noexcept
    {
        return magnitude_variance_;
    }
    [[nodiscard]] double lengthScale() const noexcept
    {
        return length_scale_;
    }
    [[nodiscard]] const geometry::InternalCoordinateChart& chart() const
    {
        return *chart_;
    }

    void setMagnitudeVariance(double value);
    void setLengthScale(double value);

    /// Covariance between one channel at each set of geometry rows.
    /// Channel -1 denotes energy; channel d in [0, D) denotes Cartesian
    /// gradient component d. This is the Observation storage convention,
    /// where physical force is F = -G.
    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const;

    /// Cross covariance in Observation order on each operand:
    /// [E; G_col0; ...; G_colD-1].
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const;

    /// Joint covariance in Observation order [E; G_col0; ...; G_colD-1].
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const;

    /// Joint covariance in physical order [E; F_col0; ...; F_colD-1].
    [[nodiscard]] Eigen::MatrixXd jointEnergyForceCovariance(
        const Eigen::MatrixXd& positions) const;

private:
    struct ChartPoint {
        Eigen::VectorXd coordinates;
        Eigen::MatrixXd jacobian;
    };

    [[nodiscard]] std::vector<ChartPoint> evaluatePoints(
        const Eigen::MatrixXd& positions) const;
    [[nodiscard]] double covariance(
        const ChartPoint& left, const ChartPoint& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const;
    [[nodiscard]] Eigen::MatrixXd assembleJointEnergyGradientCovariance(
        const std::vector<ChartPoint>& left,
        const std::vector<ChartPoint>& right,
        Eigen::Index dimensions) const;
    void validateChannel(Eigen::Index channel,
                         Eigen::Index dimensions) const;

    std::shared_ptr<const geometry::InternalCoordinateChart> chart_;
    double magnitude_variance_ = 0.0;
    double length_scale_ = 0.0;
};

}  // namespace gpr

#endif  // GPR_MANIFOLDENERGYFORCEKERNEL_H_
