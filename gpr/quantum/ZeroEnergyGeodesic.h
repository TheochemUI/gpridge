// SPDX-License-Identifier: MIT
#pragma once
#include "PotentialPath.h"
#include <functional>
#include <string>

namespace gpr::quantum {
struct ZeroEnergyGeodesicEvaluation {
  std::vector<Eigen::VectorXd> residual;
  std::vector<Eigen::MatrixXd> lower,diagonal,upper;
  double forceResidual{},momentumResidual{},radiusResidual{},meshResidual{},turningEnergyResidual{};
  bool tailPointsOutward{},turningPointsInward{};
};
// The positive well root maps a mass displacement to its harmonic tail momentum.
// Native energies are relative to that well's minimum; only the outer endpoint
// may lie outside the forbidden region during the search.
ZeroEnergyGeodesicEvaluation evaluateZeroEnergyGeodesic(
    const Eigen::MatrixXd& positiveWellRoot,double radius,
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<PotentialEvaluation>& native,double meshStiffness=1.,
    const std::vector<Eigen::MatrixXd>& searchHessians={});
// Positive link weights prescribe a graded spatial mesh. The tangent and
// curvature use derivatives in this mesh parameter, including its speed.
ZeroEnergyGeodesicEvaluation evaluateZeroEnergyGeodesic(
    const Eigen::MatrixXd& positiveWellRoot,double radius,
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<PotentialEvaluation>& native,double meshStiffness,
    const std::vector<Eigen::MatrixXd>& searchHessians,
    const std::vector<double>& meshWeights);
std::vector<Eigen::VectorXd> solveZeroEnergyGeodesicStep(const ZeroEnergyGeodesicEvaluation& state);
struct ZeroEnergyGeodesicOptions {
  double forceTolerance{1e-6},momentumTolerance{1e-8},radiusTolerance{1e-10},meshTolerance{1e-9},energyTolerance{1e-9};
  double maximumStep{.1},meshStiffness{1.};
  std::size_t maximumIterations{64},maximumBacktracks{12};
  std::vector<double> meshWeights{};
};
struct ZeroEnergyGeodesicResult {
  std::vector<Eigen::VectorXd> path;
  std::vector<PotentialEvaluation> native;
  ZeroEnergyGeodesicEvaluation evaluation;
  std::size_t evaluations{},batchEvaluations{},searchHessianEvaluations{},acceptedSteps{},modelProposals{},rejectedModelProposals{};
  bool converged{};
  std::string failure;
};
struct ZeroEnergyGeodesicPotential {
  std::function<std::vector<PotentialEvaluation>(const std::vector<Eigen::VectorXd>&)> evaluate;
  std::function<std::vector<Eigen::MatrixXd>(const std::vector<Eigen::VectorXd>&)> searchHessians;
  // A surrogate supplies a target path from this owned native state. Empty
  // requests the native Newton step. Every nonempty proposal passes the same
  // native residual and turning-orientation checks as that Newton step.
  std::function<std::vector<Eigen::VectorXd>(const ZeroEnergyGeodesicResult&)> propose{};
};
ZeroEnergyGeodesicResult optimizeZeroEnergyGeodesic(
    const Eigen::MatrixXd& positiveWellRoot,double radius,
    const std::vector<Eigen::VectorXd>& initial,const ZeroEnergyGeodesicPotential& potential,
    const ZeroEnergyGeodesicOptions& options={},
    const std::function<void(const ZeroEnergyGeodesicResult&)>& retain={});
}
