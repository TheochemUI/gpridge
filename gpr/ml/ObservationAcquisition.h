// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_OBSERVATIONACQUISITION_H_
#define GPR_ML_OBSERVATIONACQUISITION_H_

#include <Eigen/Core>

#include <optional>
#include <vector>

namespace gpr {

struct JointObservationVarianceReduction {
    double variance_reduction = 0.0;
    double target_variance = 0.0;
};

/// Integrated reduction from the candidate block, target cross block, and
/// target diagonal sum. No covariance between distinct targets is needed.
[[nodiscard]] std::optional<JointObservationVarianceReduction>
jointObservationVarianceReduction(
    Eigen::MatrixXd candidate_covariance,
    const Eigen::MatrixXd& target_candidate_covariance,
    double target_variance, double noise_variance);

/**
 * @brief Integrated variance reduction from one joint energy-force query.
 *
 * The covariance uses derivative-major Observation ordering: all query
 * energies, followed by each Cartesian gradient component for all queries.
 * Conditioning always uses the candidate's complete D+1 channel block.
 */
[[nodiscard]] std::optional<JointObservationVarianceReduction>
jointObservationVarianceReduction(
    const Eigen::MatrixXd& posterior_covariance, Eigen::Index query_count,
    Eigen::Index dimensions, Eigen::Index candidate_query,
    const std::vector<Eigen::Index>& target_queries, double noise_variance);

/**
 * @brief Integrated force-variance reduction from one joint energy-force query.
 *
 * The candidate conditions on its complete energy-and-gradient observation
 * block, while the target trace contains only Cartesian-gradient channels.
 * The resulting score therefore has force-variance units and can rank
 * acquisitions for a force-readiness decision without mixing physical units.
 */
[[nodiscard]] std::optional<JointObservationVarianceReduction>
jointObservationForceVarianceReduction(
    const Eigen::MatrixXd& posterior_covariance, Eigen::Index query_count,
    Eigen::Index dimensions, Eigen::Index candidate_query,
    const std::vector<Eigen::Index>& target_queries, double noise_variance);

}  // namespace gpr

#endif  // GPR_ML_OBSERVATIONACQUISITION_H_
