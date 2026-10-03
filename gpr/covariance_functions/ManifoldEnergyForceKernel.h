// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_MANIFOLDENERGYFORCEKERNEL_H_
#define GPR_MANIFOLDENERGYFORCEKERNEL_H_

#include <Eigen/Dense>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "../auxiliary/InternalCoordinates.h"

namespace gpr {
namespace linalg {
class LocalExecutor;
struct MpiContext;
}  // namespace linalg

/// Squared-exponential scalar energy kernel pulled back through a fixed
/// differentiable Cartesian or molecular internal-coordinate chart.
///
/// The scalar process E(x) = f(z(x)) induces Cartesian gradients through
/// G(x) = Dz(x)^T grad_z f. Consequently all energy, gradient, and physical
/// force channels belong to one positive-semidefinite differential-observation
/// tensor. The kernel has one intrinsic length scale; primitive bonds, angles,
/// and torsions do not receive separate hyperparameters.
class ManifoldEnergyForceKernel {
public:
    ManifoldEnergyForceKernel(
        std::shared_ptr<const geometry::CoordinateChart> chart,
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

    using JointCovarianceTileFunction =
        std::function<Eigen::MatrixXd(Eigen::Index, Eigen::Index)>;

    /// Own chart coordinates, Jacobians and kernel parameters for each row.
    /// Each call evaluates one geometry pair in [E; G] channel order.
    [[nodiscard]] JointCovarianceTileFunction prepareJointCovarianceTiles(
        const Eigen::MatrixXd& positions) const;

    /// Joint covariance in Observation order [E; G_col0; ...; G_colD-1].
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const;

    /// Assemble each geometry pair once within the supplied process group.
    /// Local workers own disjoint entries and join before MPI communication.
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution) const;

    /// Frobenius contraction with a rectangular joint covariance (or the
    /// selected hyperparameter derivative), without storing that covariance.
    /// Geometry pairs are partitioned across the supplied process group.
    [[nodiscard]] double contractJointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, const Eigen::MatrixXd& weight,
        const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution) const;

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
    /// Which quantity the kernel entries evaluate: the covariance, or its
    /// derivative with respect to a log hyperparameter. Hyperparameter
    /// derivatives commute with the chart pull-back, so every joint [E; G]
    /// entry differentiates through the same Jacobian sandwich; the
    /// derivative tensors are what a marginal-likelihood or LOO gradient
    /// needs to fit the composed kernel.
public:
    /// Value, first derivatives in log magnitude and log length scale, and
    /// the second derivative in log length scale (the second derivative in
    /// log magnitude is the value, the mixed one the log-length derivative).
    enum class Derivative {
        Value = 0,
        LogMagnitudeVariance = 1,
        LogLengthScale = 2,
        LogLengthScale2 = 3
    };
    void setDerivative(Derivative d) noexcept
    {
        derivative_ = d;
    }
    [[nodiscard]] Derivative derivative() const noexcept
    {
        return derivative_;
    }

    using JointContraction =
        std::function<double(Eigen::Index, const Eigen::MatrixXd&, Derivative)>;

    /// Retain chart coordinates and Jacobians for repeated row contractions.
    /// The callable owns its kernel parameters and geometry data. Its first
    /// argument selects a contiguous geometry range in every weight channel;
    /// the weight columns cover every prepared geometry.
    [[nodiscard]] JointContraction prepareJointContraction(
        const Eigen::MatrixXd& positions, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution) const;

    using JointWeightRows =
        std::function<Eigen::MatrixXd(Eigen::Index, Eigen::Index)>;

    /// Contract log magnitude and log length derivatives against joint weights.
    /// Each rank requests only its own geometry rows from weight_rows, in
    /// bounded batches. The callback is local and must not enter collectives.
    /// Its matrix contains every channel for the requested rows and every
    /// prepared geometry on the column axis, in Observation order.
    [[nodiscard]] Eigen::Vector2d contractJointLogHyperparameterDerivatives(
        const Eigen::MatrixXd& positions, const JointWeightRows& weight_rows,
        const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution) const;

    /// Contract a joint weight L R^T through its thin factors. Each callback
    /// returns one geometry's [E; G] rows and the same number of factor
    /// columns. Left geometries belong to one rank; right factors stream in
    /// bounded batches. Affine charts use their fixed Jacobian; other chart
    /// geometries retain the general joint-weight contraction.
    [[nodiscard]] Eigen::Vector2d contractJointLogHyperparameterDerivatives(
        const Eigen::MatrixXd& positions, const JointWeightRows& left_factors,
        const JointWeightRows& right_factors,
        const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution) const;

private:
    [[nodiscard]] double covariance(const ChartPoint& left,
                                    const ChartPoint& right,
                                    Eigen::Index left_channel,
                                    Eigen::Index right_channel) const;
    [[nodiscard]] static double covarianceEntry(
        double kernel, double inverse_length_squared, double scaled_distance,
        double left_delta, double right_delta, double tangent_inner,
        Eigen::Index left_channel, Eigen::Index right_channel,
        Derivative derivative);
    [[nodiscard]] Eigen::MatrixXd assembleJointEnergyGradientCovariance(
        std::span<const ChartPoint> left, std::span<const ChartPoint> right,
        Eigen::Index dimensions, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution) const;
    template <typename Entry>
    void visitJointEnergyGradientCovariance(
        std::span<const ChartPoint> left, std::span<const ChartPoint> right,
        Eigen::Index dimensions, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution, const Entry& entry) const;
    void validateChannel(Eigen::Index channel, Eigen::Index dimensions) const;

    std::shared_ptr<const geometry::CoordinateChart> chart_;
    Eigen::MatrixXd affine_metric_;
    double magnitude_variance_ = 0.0;
    double length_scale_ = 0.0;
    Derivative derivative_ = Derivative::Value;
};

}  // namespace gpr

#endif  // GPR_MANIFOLDENERGYFORCEKERNEL_H_
