// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_GEODESICCOVARIANCEEVIDENCE_H_
#define GPR_GEODESICCOVARIANCEEVIDENCE_H_

#include <Eigen/Dense>

namespace gpr {

/// Exact type-II marginal-likelihood selection for the nonnegative amplitude
/// of an additive geodesic covariance component.
class GeodesicCovarianceEvidence final {
public:
    /// Select gamma >= 0 for K(gamma) = K_base + gamma K_geodesic.
    ///
    /// K_base contains the fitted atomistic covariance and likelihood noise.
    /// K_geodesic is the unit-weight joint energy-gradient covariance. Targets
    /// use the same standardized [E; G_col0; ...] order as both matrices.
    [[nodiscard]] static double selectWeight(
        const Eigen::MatrixXd& base_covariance,
        const Eigen::MatrixXd& unit_geodesic_covariance,
        const Eigen::VectorXd& standardized_targets);

    /// Select gamma from a factor H with K_geodesic = H H^T. Whitening H
    /// followed by an SVD preserves nonnegative component modes under an
    /// ill-conditioned base covariance and scales with the feature rank.
    [[nodiscard]] static double selectWeightFromFeatures(
        const Eigen::MatrixXd& base_covariance,
        const Eigen::MatrixXd& unit_geodesic_features,
        const Eigen::VectorXd& standardized_targets);
};

}  // namespace gpr

#endif  // GPR_GEODESICCOVARIANCEEVIDENCE_H_
