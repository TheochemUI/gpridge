// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>

#include "HarmonicTurningTail.h"
#include "JacobiAction.h"

namespace gpr::quantum {
struct ThermalJacobiPeriod {
    double energy{}, logEnergy{}, tailHalfDuration{}, oneWayArcTime{};
    double abbreviatedAction{}, canonicalAction{}, period{}, periodResidual{};
    double outerContourEnergyError{}, matchingEnergyError{},
        outerTurningDisplacement{}, cutMomentumResidual{};
    Eigen::VectorXd tailMomentum, outerTurningPoint;
};

// The final native chord carries a linear potential. Its endpoint moves to
// the contour V=E as E varies; holding that endpoint fixed breaks -dW/dE=tau.
inline JacobiPathEvaluation jacobiArcToTurningContour(
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<PotentialEvaluation>& native, double energy,
    Eigen::VectorXd* turningPoint = nullptr)
{
    if (path.size() < 3 || native.size() != path.size())
        throw std::invalid_argument(
            "Matching spatial arc nodes and energies required");
    const auto last = path.size() - 1;
    const double slope = native[last - 1].energy - native[last].energy;
    if (!(slope > 0) || !(native[last - 1].energy > energy) ||
        !std::isfinite(slope))
        throw std::domain_error(
            "A descending native outer turning chord is required");
    auto q = path;
    auto v = native;
    const double fraction = (native[last - 1].energy - energy) / slope;
    q.back() = path[last - 1] + fraction * (path[last] - path[last - 1]);
    v.back().energy = energy;
    if (turningPoint) *turningPoint = q.back();
    return evaluateJacobiPath(q, v, energy);
}

// A one-way anharmonic excursion and its return join an exact harmonic dwell.
// The low-energy branch solves 2*t_tail+2*t_arc(E)=beta*hbar in tail duration.
// Log energy survives underflow; no time beads sample the harmonic dwell.
// Spatial stationarity, native contour errors and fluctuations remain separate
// requirements for a physical rate.
inline ThermalJacobiPeriod matchThermalJacobiPeriod(
    const Eigen::MatrixXd& well, const std::vector<Eigen::VectorXd>& path,
    const std::vector<PotentialEvaluation>& native, double thermalPeriod,
    double hbar)
{
    if (path.size() < 3 || native.size() != path.size() ||
        !(thermalPeriod > 0) || !std::isfinite(thermalPeriod) || !(hbar > 0) ||
        !std::isfinite(hbar))
        throw std::invalid_argument(
            "Finite positive thermal scales and a matching spatial arc "
            "required");
    const HarmonicTurningTail tail(well);
    const auto& cut = path.front();
    if (cut.size() != well.rows() || !cut.allFinite())
        throw std::invalid_argument("Harmonic cut and spatial metric differ");
    const double cutEnergy = .5 * cut.dot(well * cut);
    double bound = cutEnergy;
    for (std::size_t j = 0; j + 1 < native.size(); ++j) {
        if (!(native[j].energy > 0) || !std::isfinite(native[j].energy))
            throw std::domain_error(
                "The measured spatial arc must enter the forbidden region");
        bound = std::min(bound, native[j].energy);
    }
    if (!(bound > 0) || !std::isfinite(bound))
        throw std::domain_error(
            "A positive harmonic matching energy is required");
    const double minimumTime = tail.halfDurationForLogEnergy(
        cut, std::log(bound) - std::log(2.), hbar);
    const double maximumTime = .5 * thermalPeriod;
    if (!(minimumTime < maximumTime))
        throw std::domain_error(
            "Thermal period is too short for this harmonic-cut branch");
    auto evaluate = [&](double t) {
        const auto harmonic = tail.evaluate(cut, t, hbar);
        Eigen::VectorXd turning;
        const auto arc =
            jacobiArcToTurningContour(path, native, harmonic.energy, &turning);
        ThermalJacobiPeriod out;
        out.energy = harmonic.energy;
        out.logEnergy = harmonic.logEnergy;
        out.tailHalfDuration = t;
        out.oneWayArcTime = arc.traversalTime;
        out.period = 2 * (t + arc.traversalTime);
        out.periodResidual = out.period - thermalPeriod;
        out.abbreviatedAction = 2 * arc.action + harmonic.abbreviatedAction;
        out.canonicalAction =
            out.abbreviatedAction + thermalPeriod * harmonic.energy;
        out.outerContourEnergyError =
            std::abs(native.back().energy - harmonic.energy);
        out.matchingEnergyError = std::abs(native.front().energy - cutEnergy);
        out.tailMomentum = harmonic.momentum;
        out.outerTurningPoint = turning;
        const Eigen::VectorXd tangent = (path[1] - path.front()).normalized();
        out.cutMomentumResidual =
            (harmonic.momentum -
             std::sqrt(2 * (native.front().energy - harmonic.energy)) * tangent)
                .norm();
        out.outerTurningDisplacement = (turning - path.back()).norm();
        return out;
    };
    double right = maximumTime, left = minimumTime;
    (void)evaluate(right);
    bool bracketed = false;
    for (unsigned j = 1; j <= 128; ++j) {
        const double candidate =
            maximumTime - (maximumTime - minimumTime) * (double(j) / 128.);
        const auto lower = evaluate(candidate);
        if (lower.periodResidual <= 0) {
            left = candidate;
            bracketed = true;
            break;
        }
        right = candidate;
    }
    if (!bracketed)
        throw std::domain_error(
            "No tail-dominated thermal period bracket on this spatial arc");
    for (unsigned iteration = 0; iteration < 100; ++iteration) {
        const double t = .5 * (left + right);
        auto state = evaluate(t);
        if (std::abs(state.periodResidual) <= 2e-13 * thermalPeriod)
            return state;
        if (state.periodResidual > 0)
            right = t;
        else
            left = t;
    }
    throw std::runtime_error(
        "Thermal spatial period matching does not converge");
}
}  // namespace gpr::quantum
