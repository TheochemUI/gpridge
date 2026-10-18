// SPDX-License-Identifier: MIT
#pragma once
#include "GaussianSegments.h"
#include "PotentialPath.h"

namespace gpr::quantum {
/** Complete a saddle curvature into a stable bath that annihilates reactionDirections.
 * Columns use mass coordinates and must span a negative-definite restriction.
 * The complementary Schur curvature must be positive semidefinite. Neither a
 * fitted physical bath nor a stationary-point index is inferred from this reference.
 */
Eigen::MatrixXd stationaryBathReference(
    const Eigen::MatrixXd& saddleCurvature,
    const Eigen::MatrixXd& reactionDirections);

/** Largest PSD bath bounded by the positive saddle curvature and annihilating
 * reactionDirections. The negative saddle eigenspace stays outside the bath.
 * Columns must be independent; a reaction span may contain positive directions.
 */
Eigen::MatrixXd boundedStationaryBathReference(
    const Eigen::MatrixXd& saddleCurvature,
    const Eigen::MatrixXd& reactionDirections);

struct HarmonicLinkEvaluation {
    double action{};
    Eigen::VectorXd leftGradient, rightGradient;
};

/** One fixed positive-semidefinite reference in mass coordinates.
 * The same symmetric split defines the mean action, endpoint derivatives,
 * fluctuation blocks and link normalization. Residual potentials still need
 * mesh convergence; the reference does not imply a physical bath or rate.
 */
class HarmonicReference {
public:
    HarmonicReference(Eigen::MatrixXd curvature, double duration);
    HarmonicReference(Eigen::MatrixXd curvature, double duration,ReferenceDiscretization discretization);
    HarmonicLinkEvaluation evaluate(
        const Eigen::VectorXd& left, const Eigen::VectorXd& right,
        const PotentialEvaluation& leftPotential,
        const PotentialEvaluation& rightPotential, double energyShift = 0) const;
    gaussian::Segment quadratic(const Eigen::MatrixXd& leftHessian,
                                const Eigen::MatrixXd& rightHessian) const;
    const gaussian::Segment& kernel() const { return kernel_; }
private:
    Eigen::MatrixXd curvature_;
    gaussian::Segment kernel_;
    bool fitted_{};
};
}
