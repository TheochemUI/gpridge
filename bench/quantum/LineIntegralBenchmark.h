// SPDX-License-Identifier: MIT
#pragma once
#include "gpr/quantum/LineIntegralNEB.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gpr::quantum::bench {
// Resampling preserves the ordered physical path in its mass-coordinate metric.
// A point at a polyline corner remains on one of its adjacent segments.
inline std::vector<Eigen::VectorXd> massArcResample(
    const std::vector<Eigen::VectorXd>& path, std::size_t nodes)
{
    if (path.size() < 2 || nodes < 3 || path.front().size() < 1)
        throw std::invalid_argument("An ordered spatial path and at least three nodes are required");
    std::vector<double> length{0.};
    for (std::size_t j = 0; j < path.size(); ++j) {
        if (path[j].size() != path.front().size() || !path[j].allFinite())
            throw std::invalid_argument("Finite matching spatial coordinates required");
        if (j) {
            const double distance = (path[j] - path[j - 1]).norm();
            if (!(distance > 0) || !std::isfinite(distance))
                throw std::invalid_argument("Distinct adjacent spatial coordinates required");
            length.push_back(length.back() + distance);
        }
    }
    std::vector<Eigen::VectorXd> result;
    for (std::size_t j = 0; j < nodes; ++j) {
        if (j == 0) { result.push_back(path.front()); continue; }
        if (j + 1 == nodes) { result.push_back(path.back()); continue; }
        const double distance = length.back() * double(j) / double(nodes - 1);
        auto k = std::upper_bound(length.begin(), length.end(), distance) - length.begin() - 1;
        k = std::min<std::size_t>(k, path.size() - 2);
        const double fraction = (distance - length[k]) / (length[k + 1] - length[k]);
        result.push_back(path[k] + fraction * (path[k + 1] - path[k]));
    }
    return result;
}

struct RingGradientResidual {
    double cartesianNorm{}, maximumMassNorm{}, action{};
};
// U_N = sum_j [ V(x_j) + (x_(j+1)-x_j)^T M (x_(j+1)-x_j)/(2h^2) ].
// The paper's stopping norm is Cartesian over the full ring, not a maximum
// over mass-coordinate bead gradients or the beta_N-scaled action gradient.
inline RingGradientResidual nativeRingGradientResidual(
    const std::vector<Eigen::VectorXd>& path,
    const std::vector<PotentialEvaluation>& values,
    const Eigen::VectorXd& masses, double duration)
{
    if (path.size() < 4 || values.size() != path.size() ||
        masses.size() < 1 || !masses.allFinite() || !(masses.array() > 0).all() ||
        !(duration > 0) || !std::isfinite(duration))
        throw std::invalid_argument("Finite native full-ring values, positive masses and duration required");
    RingGradientResidual result;
    const double h = duration / path.size();
    const Eigen::VectorXd roots = masses.array().sqrt();
    double squared = 0;
    for (std::size_t j = 0; j < path.size(); ++j)
        if (path[j].size() != masses.size() || !path[j].allFinite() ||
            values[j].gradient.size() != masses.size() ||
            !values[j].gradient.allFinite() || !std::isfinite(values[j].energy))
            throw std::invalid_argument("Native full-ring dimensions and units must match");
    for (std::size_t j = 0; j < path.size(); ++j) {
        const auto next = (j + 1) % path.size(), previous = (j + path.size() - 1) % path.size();
        const Eigen::VectorXd curvature = 2 * path[j] - path[previous] - path[next];
        const Eigen::VectorXd gradient = values[j].gradient +
            (masses.array() * curvature.array() / (h * h)).matrix();
        squared += gradient.squaredNorm();
        result.maximumMassNorm = std::max(result.maximumMassNorm,
            gradient.cwiseQuotient(roots).norm());
        result.action += h * values[j].energy +
            .5 / h * (masses.array() * (path[next] - path[j]).array().square()).sum();
    }
    result.cartesianNorm = std::sqrt(squared);
    return result;
}

struct SpatialResiduals {
    double interiorMaximum{}, endpointMaximum{}, transverseSum{}, endpointEnergyError{};
    bool orientations{};
    bool satisfies(double interior = 1e-3, double endpoint = 1e-3,
                   double transverse = 5e-3) const
    {
        return orientations && interiorMaximum < interior &&
               endpointMaximum < endpoint && transverseSum < transverse;
    }
};
inline SpatialResiduals spatialResiduals(const LineIntegralNEBResult& path)
{
    if (path.path.size() < 3 || path.native.size() != path.path.size() ||
        path.state.force.size() != path.path.size())
        throw std::invalid_argument("Matching evaluated LI-NEB path required");
    SpatialResiduals result;
    result.endpointMaximum = std::max(path.state.force.front().norm(),
                                      path.state.force.back().norm());
    result.endpointEnergyError = path.state.endpointEnergyError;
    result.orientations = path.state.turningOrientationsQualified;
    for (std::size_t j = 1; j + 1 < path.path.size(); ++j) {
        const auto tangent = detail::lineIntegralUnitTangent(path.path, path.native, j);
        const auto& force = path.state.force[j];
        result.interiorMaximum = std::max(result.interiorMaximum, force.norm());
        result.transverseSum += (force - force.dot(tangent) * tangent).norm();
    }
    return result;
}

struct FixedSpatialQuadrature {
    double abbreviatedAction{}, period{}, temperature{}, energy{}, canonicalAction{};
    std::size_t nativeEnergyCalls{};
};
// Native energies refine the potential integral on the fixed spatial polyline.
// This is quadrature refinement; changing the spatial node count separately
// measures geometry error. Endpoint contour error must be qualified first.
inline FixedSpatialQuadrature refineSpatialQuadrature(
    const LineIntegralNEBResult& spatial, double energy,
    std::size_t subdivisions, double boltzmann,
    const std::function<double(const Eigen::VectorXd&)>& nativeEnergy,
    double endpointTolerance = 1e-9)
{
    if (!spatial.converged || !subdivisions || !nativeEnergy ||
        !(boltzmann > 0) || !std::isfinite(boltzmann) ||
        !(endpointTolerance > 0) || !std::isfinite(endpointTolerance) ||
        spatial.path.size() < 3 || spatial.native.size() != spatial.path.size())
        throw std::invalid_argument("A qualified spatial path and finite quadrature controls required");
    auto path = std::vector<Eigen::VectorXd>{};
    auto values = std::vector<PotentialEvaluation>{};
    FixedSpatialQuadrature result;
    result.energy = energy;
    for (std::size_t link = 0; link + 1 < spatial.path.size(); ++link) {
        for (std::size_t sample = 0; sample < subdivisions; ++sample) {
            const double fraction = double(sample) / subdivisions;
            path.push_back(spatial.path[link] +
                           fraction * (spatial.path[link + 1] - spatial.path[link]));
            if (sample == 0) values.push_back(spatial.native[link]);
            else {
                const double value = nativeEnergy(path.back());
                ++result.nativeEnergyCalls;
                values.push_back({value, Eigen::VectorXd::Zero(path.back().size())});
            }
        }
    }
    path.push_back(spatial.path.back());
    values.push_back(spatial.native.back());
    for (const auto j : {std::size_t(0), values.size() - 1}) {
        if (std::abs(values[j].energy - energy) > endpointTolerance)
            throw std::invalid_argument("Native turning endpoint does not meet contour tolerance");
        values[j].energy = energy;
    }
    const auto action = evaluateJacobiPath(path, values, energy);
    result.abbreviatedAction = 2 * action.action;
    result.period = 2 * action.traversalTime;
    result.temperature = 1 / (boltzmann * result.period);
    result.canonicalAction = result.abbreviatedAction + result.period * energy;
    return result;
}
} // namespace gpr::quantum::bench
