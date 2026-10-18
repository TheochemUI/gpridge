// SPDX-License-Identifier: MIT
#pragma once
#include "GaussianSegments.h"
#include "PotentialPath.h"

namespace gpr::quantum {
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
};
}
