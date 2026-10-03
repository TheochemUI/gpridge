// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_GEODESICHEATENERGYFORCEKERNEL_H_
#define GPR_GEODESICHEATENERGYFORCEKERNEL_H_

#include <Eigen/Dense>
#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace gpr {

/// Finite spectral heat kernel on a molecular reference path, extended
/// smoothly to Cartesian geometries through the atomistic inverse-distance
/// metric.
///
/// The reference-path graph discretizes its one-dimensional
/// Laplace-Beltrami operator with the path's metric arc lengths. Its constant
/// null mode is omitted because normalized query affinities turn it into a
/// constant energy feature with zero Cartesian Jacobian, duplicating the
/// ordinary GP constant covariance. All nonconstant graph eigenmodes are
/// retained. Query features are normalized atomistic-kernel affinities applied
/// to the nodal heat features, so they remain invariant to rigid motion and
/// regular at linear molecular geometries.
///
/// This class returns only the geodesic covariance component. Assembly
/// adds it to Sexpat or a chart pullback with a nonnegative weight.
/// Energy and Cartesian gradients are derivatives of that one summed scalar
/// kernel.
class GeodesicHeatEnergyForceKernel {
public:
    GeodesicHeatEnergyForceKernel(const Coord& reference_path,
                                  const AtomsConfiguration& atoms_configuration,
                                  const FieldMatrixd& atomistic_length_scale,
                                  double covariance_weight);

    /// Reweight this component while retaining its reference geometry and
    /// metric.
    [[nodiscard]] GeodesicHeatEnergyForceKernel withCovarianceWeight(
        double weight) const;

    /// Analytic Cartesian Hessian action of a joint energy-gradient expansion.
    [[nodiscard]] bool meanHessianVector(const Coord& training,
                                         const Eigen::VectorXd& weights,
                                         const Eigen::VectorXd& position,
                                         const Eigen::VectorXd& direction,
                                         Eigen::VectorXd& action) const;

    [[nodiscard]] double covarianceWeight() const noexcept
    {
        return covariance_weight_;
    }
    [[nodiscard]] Eigen::Index dimensions() const noexcept
    {
        return dimensions_;
    }
    [[nodiscard]] const Coord& referencePath() const noexcept
    {
        return reference_positions_;
    }
    [[nodiscard]] const FieldMatrixd& atomisticLengthScales() const noexcept
    {
        return atomistic_length_scale_;
    }

    /// Number of retained heat feature modes, i.e. the column count of the
    /// joint feature factor. The constant null mode is dropped, so this is one
    /// less than the retained reference-path size for a connected path.
    [[nodiscard]] Eigen::Index referenceSize() const noexcept
    {
        return reference_heat_features_.cols();
    }

    /// Channel -1 denotes energy; channel d in [0, D) denotes Cartesian
    /// gradient component d.
    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Coord& left_positions, const Coord& right_positions,
        Eigen::Index left_channel, Eigen::Index right_channel) const;

    /// Weighted heat feature norm at each geometry, without Cartesian
    /// Jacobians or an all-pairs covariance matrix.
    [[nodiscard]] Eigen::VectorXd energyDiagonal(const Coord& positions) const;

    /// Feature factor in Observation order [E; G_col0; ...; G_colD-1].
    /// Its Gram matrix is the joint covariance, including the configured
    /// nonnegative covariance weight.
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientFeatures(
        const Coord& positions) const;

    /// Joint covariance in Observation order [E; G_col0; ...; G_colD-1].
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Coord& positions) const;
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Coord& left_positions, const Coord& right_positions) const;

    /// Joint covariance in physical order [E; F_col0; ...; F_colD-1].
    [[nodiscard]] Eigen::MatrixXd jointEnergyForceCovariance(
        const Coord& positions) const;

private:
    struct FeatureEvaluation {
        Eigen::MatrixXd values;
        std::vector<Eigen::MatrixXd> jacobians;
    };

    void buildReferenceHeatFeatures(const Coord& reference_path);
    [[nodiscard]] FeatureEvaluation evaluateFeatures(
        const Coord& positions, bool with_jacobians = true) const;
    [[nodiscard]] Eigen::MatrixXd assembleJointEnergyGradientFeatures(
        const FeatureEvaluation& evaluation) const;
    [[nodiscard]] Eigen::MatrixXd assembleJointEnergyGradientCovariance(
        const FeatureEvaluation& left, const FeatureEvaluation& right) const;
    [[nodiscard]] const Eigen::MatrixXd& channelFeatures(
        const FeatureEvaluation& evaluation, Eigen::Index channel) const;
    void validateChannel(Eigen::Index channel) const;
    void validatePositions(const Coord& positions) const;

    AtomsConfiguration atoms_configuration_;
    FieldMatrixd atomistic_length_scale_;
    Coord reference_positions_;
    Eigen::MatrixXd reference_heat_features_;
    double covariance_weight_ = 0.0;
    Eigen::Index dimensions_ = 0;
};

}  // namespace gpr

#endif  // GPR_GEODESICHEATENERGYFORCEKERNEL_H_
