// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <optional>

#include "PotentialPath.h"

namespace gpr::quantum {
struct AmplitudeContinuationOptions {
    PotentialPathOptions path;
    // A negative default selects the last constraint column.
    Eigen::Index amplitudeColumn{-1};
    double lowerFactor{1}, upperFactor{4};
    std::size_t maximumSamples{12};
};

struct AmplitudeSample {
    double coordinate{};
    std::optional<double> forceOverCoordinate;
    std::optional<double> phasePlaneForce;
    PotentialPathResult path;
};

struct AmplitudeContinuationResult {
    std::vector<AmplitudeSample> samples;
    std::size_t selected{};
    bool bracketed{}, converged{};
    bool phasePlaneStationarityQualified{};
    std::string failure;
    const PotentialPathResult& solution() const
    {
        return samples.at(selected).path;
    }
};

/** Follow conditional stationary paths on positive amplitude planes.
 * All other constraint coordinates remain fixed. The selected amplitude
 * column is Euclidean-unit in the full mass-weighted nodal space, as required
 * by optimizePotentialPath. The initial target supplies its coordinate scale.
 *
 * The outer root uses lambda(a)/a versus a^2. For a quartic reduced action
 * this relation is linear. Safeguarded secants retain an ascending sign
 * bracket away from zero; full potential callback gradients determine success.
 * Conditional stationarity alone cannot qualify the returned solution.
 * Neither fluctuation inertia nor a physical rate is inferred here.
 */
AmplitudeContinuationResult continuePotentialPathAmplitude(
    const std::vector<Eigen::VectorXd>& initial, const MassMetric& metric,
    const PathPotential& potential, const AffinePathBoundary& boundary,
    const PathConstraints& constraints,
    const AmplitudeContinuationOptions& options = {});

/** Find an amplitude-stationary member of a specified conditional phase family.
 * Only the supplied phase normal may retain a force coefficient. All remaining
 * mass-coordinate forces must meet path.forceTolerance. The returned converged
 * flag still means full stationarity; phasePlaneStationarityQualified records
 * the separate family condition. The caller supplies phase coverage and its
 * coarea Jacobian when integrating this family into a rate.
 */
AmplitudeContinuationResult continuePotentialPathAmplitudeInPhasePlane(
    const std::vector<Eigen::VectorXd>& initial, const MassMetric& metric,
    const PathPotential& potential, const AffinePathBoundary& boundary,
    const PathConstraints& constraints, Eigen::Index phaseColumn,
    const AmplitudeContinuationOptions& options = {});
}  // namespace gpr::quantum
