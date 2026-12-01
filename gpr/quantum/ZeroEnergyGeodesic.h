// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <string>

#include "PotentialPath.h"

namespace gpr::quantum {
// Coordinates belong to a continuous mass-weighted chart. This samples its
// polyline by arclength and returns geometry only; values need reevaluation.
inline std::vector<Eigen::VectorXd> regridGeodesicPath(
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<double>& weights = {})
{
    if (path.size() < 2 || path.front().size() < 1)
        throw std::invalid_argument(
            "A nonempty geodesic chart with two endpoints is required");
    const auto count = weights.empty() ? path.size() : weights.size() + 1;
    std::vector<double> arc(path.size(), 0), fraction(count, 0);
    for (std::size_t j = 0; j < path.size(); ++j) {
        if (path[j].size() != path.front().size() || !path[j].allFinite())
            throw std::invalid_argument(
                "Finite matching geodesic chart coordinates required");
        if (j) {
            const double length = (path[j] - path[j - 1]).norm();
            if (!(length > 0) || !std::isfinite(length))
                throw std::invalid_argument(
                    "Distinct finite geodesic chart nodes required");
            arc[j] = arc[j - 1] + length;
        }
    }
    if (!std::isfinite(arc.back()))
        throw std::invalid_argument("Finite geodesic arclength required");
    double scale = 1.;
    if (!weights.empty())
        scale = *std::max_element(weights.begin(), weights.end());
    for (std::size_t j = 1; j < count; ++j) {
        const double weight = weights.empty() ? 1. : weights[j - 1];
        if (!(weight > 0) || !std::isfinite(weight))
            throw std::invalid_argument(
                "Positive finite geodesic sampling weights required");
        fraction[j] = fraction[j - 1] + weight / scale;
        if (!(fraction[j] > fraction[j - 1]) || !std::isfinite(fraction[j]))
            throw std::invalid_argument(
                "Resolved positive geodesic sampling fractions required");
    }
    std::vector<Eigen::VectorXd> result(count);
    result.front() = path.front();
    result.back() = path.back();
    for (std::size_t j = 1; j + 1 < count; ++j) {
        const double target = arc.back() * (fraction[j] / fraction.back());
        const auto upper = std::upper_bound(arc.begin(), arc.end(), target);
        const auto right = std::min(
            path.size() - 1, static_cast<std::size_t>(upper - arc.begin()));
        const auto left = right - 1;
        const double t = (target - arc[left]) / (arc[right] - arc[left]);
        result[j] = (1 - t) * path[left] + t * path[right];
    }
    return result;
}
struct ZeroEnergyGeodesicEvaluation {
    std::vector<Eigen::VectorXd> residual;
    std::vector<Eigen::MatrixXd> lower, diagonal, upper;
    double forceResidual{}, momentumResidual{}, radiusResidual{},
        meshResidual{}, turningEnergyResidual{};
    bool tailPointsOutward{}, turningPointsInward{};
};
// The positive well root maps a mass displacement to its harmonic tail
// momentum. Native energies are relative to that well's minimum; only the outer
// endpoint may lie outside the forbidden region during the search.
ZeroEnergyGeodesicEvaluation evaluateZeroEnergyGeodesic(
    const Eigen::MatrixXd& positiveWellRoot, double radius,
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<PotentialEvaluation>& native, double meshStiffness = 1.,
    const std::vector<Eigen::MatrixXd>& searchHessians = {});
// Positive link weights prescribe a graded spatial mesh. The tangent and
// curvature use derivatives in this mesh parameter, including its speed.
ZeroEnergyGeodesicEvaluation evaluateZeroEnergyGeodesic(
    const Eigen::MatrixXd& positiveWellRoot, double radius,
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<PotentialEvaluation>& native, double meshStiffness,
    const std::vector<Eigen::MatrixXd>& searchHessians,
    const std::vector<double>& meshWeights);
std::vector<Eigen::VectorXd> solveZeroEnergyGeodesicStep(
    const ZeroEnergyGeodesicEvaluation& state);
struct ZeroEnergyGeodesicOptions {
    double forceTolerance{1e-6}, momentumTolerance{1e-8},
        radiusTolerance{1e-10}, meshTolerance{1e-9}, energyTolerance{1e-9};
    double maximumStep{.1}, meshStiffness{1.};
    std::size_t maximumIterations{64}, maximumBacktracks{12};
    std::vector<double> meshWeights{};
    bool restoreTurningEnergy{false};
};
struct ZeroEnergyGeodesicResult {
    std::vector<Eigen::VectorXd> path;
    std::vector<PotentialEvaluation> native;
    ZeroEnergyGeodesicEvaluation evaluation;
    std::size_t evaluations{}, batchEvaluations{}, searchHessianEvaluations{},
        acceptedSteps{}, modelProposals{}, rejectedModelProposals{};
    bool converged{};
    std::string failure;
};
struct ZeroEnergyGeodesicPotential {
    std::function<std::vector<PotentialEvaluation>(
        const std::vector<Eigen::VectorXd>&)>
        evaluate;
    std::function<std::vector<Eigen::MatrixXd>(
        const std::vector<Eigen::VectorXd>&)>
        searchHessians;
    // A surrogate supplies a target path from this owned native state. Empty
    // requests the native Newton step. Every nonempty proposal passes the same
    // native residual and turning-orientation checks as that Newton step.
    std::function<std::vector<Eigen::VectorXd>(const ZeroEnergyGeodesicResult&)>
        propose{};
};
ZeroEnergyGeodesicResult optimizeZeroEnergyGeodesic(
    const Eigen::MatrixXd& positiveWellRoot, double radius,
    const std::vector<Eigen::VectorXd>& initial,
    const ZeroEnergyGeodesicPotential& potential,
    const ZeroEnergyGeodesicOptions& options = {},
    const std::function<void(const ZeroEnergyGeodesicResult&)>& retain = {});
}  // namespace gpr::quantum
