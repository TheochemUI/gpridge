// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <functional>
#include <string>

#include "ArcTailNewton.h"

namespace gpr::quantum {
struct ArcTailSearchOptions {
    double forceTolerance{1e-7}, energyTolerance{1e-9},
        constraintTolerance{1e-10};
    double maximumStep{.1}, maximumDurationFraction{.25};
    std::size_t maximumIterations{64}, maximumBacktracks{12};
    bool requireFullStationarity{true};
    // Match the residual force-gradient action using physical Hessian actions.
    bool referenceForceGradient{true};
    double physicalHessianStep{1e-4};
    std::size_t maximumHessianRefinements{4};
    // Compiled native solvers read the preceding options prefix.
    bool indexOneSearch{false};
    bool reflectionEvenPath{false};
};
struct ArcTailForceGradientData {
    bool enabled{}, usedFiniteDifferences{};
    double duration{}, maximumForceDifference{};
    std::size_t physicalHessianActionRequests{};
    std::vector<Eigen::VectorXd> coordinates, residualGradients,
        residualResponses;
};
struct ArcTailSearchResult {
    std::vector<Eigen::VectorXd> path;
    std::vector<PotentialEvaluation> native;
    ArcTailEvaluation evaluation;
    double arcDuration{}, fullForce{}, conditionalForce{}, energyResidual{},
        constraintResidual{};
    std::size_t evaluations{}, batchEvaluations{}, searchHessianEvaluations{},
        acceptedSteps{};
    bool converged{}, fullStationarityQualified{},
        conditionalStationarityQualified{};
    std::string failure;
    ArcTailForceGradientData forceGradient;
    std::size_t physicalHessianActionEvaluations{};
};
struct ArcTailPotential {
    // Coordinates and gradients use the same mass metric as the positive well.
    // Energies are relative to its stationary minimum.
    std::function<std::vector<PotentialEvaluation>(
        const std::vector<Eigen::VectorXd>&)>
        evaluate;
    // Search curvature supplies Newton steps, never physical rate fluctuations.
    std::function<std::vector<Eigen::MatrixXd>(
        const std::vector<Eigen::VectorXd>&)>
        searchHessians;
    // Physical Hessian(V) actions in mass coordinates. An absent callback uses
    // owned native gradient differences; search curvature never certifies them.
    std::function<std::vector<Eigen::VectorXd>(
        const std::vector<Eigen::VectorXd>&,
        const std::vector<Eigen::VectorXd>&)>
        physicalHessianActions;
};

// The cut and phase conditions are caller-supplied affine constraints.
// Duration is a matching variable; no extra Gaussian integration measure or
// physical rate is inferred from a stationary coordinate/time solution.
// The selected action includes the bulk reference force-gradient correction
// by default. Native derivative probes share the returned evaluation counts.
ArcTailSearchResult optimizeArcTail(
    const ArcTailAction& action, const std::vector<Eigen::VectorXd>& initial,
    double initialArcDuration, const PathConstraints& constraints,
    const ArcTailPotential& potential, const ArcTailSearchOptions& options = {},
    const std::function<void(const ArcTailSearchResult&)>& retain = {});
}  // namespace gpr::quantum
