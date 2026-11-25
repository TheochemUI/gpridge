// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_MATERN52_H_
#define GPR_MATERN52_H_

#include <memory>
#include <vector>

#include "KernelOperator.h"

namespace gpr {

/// Chart scalar kernel. SquaredExponential is the production default.
/// Matern52 is off unless a caller passes it explicitly.
enum class ChartScalarKernel { SquaredExponential, Matern52 };

inline constexpr ChartScalarKernel kDefaultChartScalarKernel =
    ChartScalarKernel::SquaredExponential;

/// Matérn 5/2 energy-gradient kernel on a fixed chart, beside Pullback(SE).
///
/// At chart distance r and length l the energy covariance is
/// sf2 * (1 + sqrt(5) r/l + 5 r^2 / (3 l^2)) * exp(-sqrt(5) r/l).
/// Zero separation returns the signal variance. Gradient channels are the
/// chart pull-back of that radial kernel. This type is not Sexpat.
class Matern52 : public KernelOperator {
public:
    Matern52(std::shared_ptr<const geometry::CoordinateChart> chart,
             double magnitude_variance, double length_scale);

    [[nodiscard]] double magnitudeVariance() const noexcept
    {
        return magnitude_variance_;
    }
    [[nodiscard]] double lengthScale() const noexcept
    {
        return length_scale_;
    }
    [[nodiscard]] const geometry::CoordinateChart& chart() const
    {
        return *chart_;
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    /// @brief Closed-form mean Hessian on an affine chart.
    ///
    /// Includes the limit w f1(0) I at a training centre. A curved chart
    /// has no exact chart curvature here, so this returns empty.
    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;
    /// @brief Hessian-vector product of the affine-chart mean Hessian.
    ///
    /// A curved chart returns an empty function.
    [[nodiscard]] MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;
    /// @brief Dense affine-chart mean Hessian.
    ///
    /// A curved chart returns an empty function.
    [[nodiscard]] MeanHessianMatrixFunction prepareMeanHessianMatrix(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;
    /// @brief Apply the affine-chart mean Hessian to one direction.
    ///
    /// Returns false on a curved chart.
    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;
    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override
    {
        return chart().providesDirectionalJacobian() ? MeanCurvature::Exact
                                                     : MeanCurvature::Unknown;
    }

private:
    struct ChartPoint {
        Eigen::VectorXd coordinates;
        Eigen::MatrixXd jacobian;
    };

    [[nodiscard]] std::vector<ChartPoint> evaluatePoints(
        const Eigen::MatrixXd& positions) const;
    [[nodiscard]] double covariance(const ChartPoint& left,
                                    const ChartPoint& right,
                                    Eigen::Index left_channel,
                                    Eigen::Index right_channel) const;

    std::shared_ptr<const geometry::CoordinateChart> chart_;
    double magnitude_variance_ = 0.0;
    double length_scale_ = 0.0;
};

/// Squared-exponential Pullback unless `kernel` is Matern52.
[[nodiscard]] std::shared_ptr<const KernelOperator> makeChartScalarKernel(
    std::shared_ptr<const geometry::CoordinateChart> chart,
    double magnitude_variance, double length_scale,
    ChartScalarKernel kernel = kDefaultChartScalarKernel);

}  // namespace gpr

#endif  // GPR_MATERN52_H_
