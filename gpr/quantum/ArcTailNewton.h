// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include "ArcTailAction.h"

namespace gpr::quantum {
struct ArcTailNewtonStep {
    std::vector<Eigen::VectorXd> displacement;
    Eigen::VectorXd multipliers;
    double durationDisplacement{};
    double durationSchurComplement{};
    double relativeEquationResidual{};
    double constraintResidual{};
};

// Joint Newton step for arc coordinates and duration at fixed total period.
// The supplied links must be this action's search or physical Hessian links.
// A singular restricted spatial kernel is a reported representation failure.
ArcTailNewtonStep solveArcTailNewton(
    const ArcTailEvaluation& evaluation,
    const std::vector<Eigen::MatrixXd>& orthonormalNormals,
    const Eigen::VectorXd& constraintCorrection);
}  // namespace gpr::quantum
