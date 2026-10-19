// SPDX-License-Identifier: MIT
#pragma once
#include "ArcTailNewton.h"
#include <functional>
#include <string>

namespace gpr::quantum {
struct ArcTailSearchOptions {
  double forceTolerance{1e-7},energyTolerance{1e-9},constraintTolerance{1e-10};
  double maximumStep{.1},maximumDurationFraction{.25};
  std::size_t maximumIterations{64},maximumBacktracks{12};
  bool requireFullStationarity{true};
};
struct ArcTailSearchResult {
  std::vector<Eigen::VectorXd> path;
  std::vector<PotentialEvaluation> native;
  ArcTailEvaluation evaluation;
  double arcDuration{},fullForce{},conditionalForce{},energyResidual{},constraintResidual{};
  std::size_t evaluations{},batchEvaluations{},searchHessianEvaluations{},acceptedSteps{};
  bool converged{},fullStationarityQualified{},conditionalStationarityQualified{};
  std::string failure;
};
struct ArcTailPotential {
  // Coordinates and gradients use the same mass metric as the positive well.
  // Energies are relative to its stationary minimum.
  std::function<std::vector<PotentialEvaluation>(const std::vector<Eigen::VectorXd>&)> evaluate;
  // Search curvature supplies Newton steps, never physical rate fluctuations.
  std::function<std::vector<Eigen::MatrixXd>(const std::vector<Eigen::VectorXd>&)> searchHessians;
};

// The cut and phase conditions are caller-supplied affine constraints.
// Duration is a matching variable; no extra Gaussian integration measure or
// physical rate is inferred from a stationary coordinate/time solution.
ArcTailSearchResult optimizeArcTail(
    const ArcTailAction& action, double totalPeriod,
    const std::vector<Eigen::VectorXd>& initial, double initialArcDuration,
    const std::vector<double>& arcWeights, const PathConstraints& constraints,
    const ArcTailPotential& potential,const ArcTailSearchOptions& options={},
    const std::function<void(const ArcTailSearchResult&)>& retain={});
}
