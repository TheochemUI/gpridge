// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include "PotentialPath.h"

namespace gpr::quantum {
struct CentralHessianColumnBatch {
    Eigen::Index column{};
    std::vector<double> separations;
    std::vector<Eigen::VectorXd> positivePositions, negativePositions, columns;
    std::vector<PotentialEvaluation> positive, negative;
};

/** Ordered physical-coordinate Hessian columns at several geometries.
 * Each positive/negative batch contains exactly the supplied centers, without
 * an extra affine endpoint. Columns divide by the actual representable
 * coordinate separation. The callback receives each complete column before
 * another is evaluated, allowing persistent native-force evidence.
 * Units follow the potential and coordinate inputs; no mass weighting,
 * symmetrization, stationarity or index qualification is applied.
 */
void evaluateCentralHessianColumns(
    const std::vector<Eigen::VectorXd>& centers,
    const std::vector<Eigen::Index>& columns, double step,
    const PathPotential& potential,
    const std::function<void(const CentralHessianColumnBatch&)>& retain);
}  // namespace gpr::quantum
