// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "gpr/quantum/GPLineIntegralNEB.h"

namespace gpr::quantum::bench {
// Resampling preserves the ordered physical path in its mass-coordinate metric.
// A point at a polyline corner remains on one of its adjacent segments.
inline std::vector<Eigen::VectorXd> massArcResample(
    const std::vector<Eigen::VectorXd>& path, std::size_t nodes)
{
    if (path.size() < 2 || nodes < 3 || path.front().size() < 1)
        throw std::invalid_argument(
            "An ordered spatial path and at least three nodes are required");
    std::vector<double> length{0.};
    for (std::size_t j = 0; j < path.size(); ++j) {
        if (path[j].size() != path.front().size() || !path[j].allFinite())
            throw std::invalid_argument(
                "Finite matching spatial coordinates required");
        if (j) {
            const double distance = (path[j] - path[j - 1]).norm();
            if (!(distance > 0) || !std::isfinite(distance))
                throw std::invalid_argument(
                    "Distinct adjacent spatial coordinates required");
            length.push_back(length.back() + distance);
        }
    }
    std::vector<Eigen::VectorXd> result;
    for (std::size_t j = 0; j < nodes; ++j) {
        if (j == 0) {
            result.push_back(path.front());
            continue;
        }
        if (j + 1 == nodes) {
            result.push_back(path.back());
            continue;
        }
        const double distance = length.back() * double(j) / double(nodes - 1);
        auto k = std::upper_bound(length.begin(), length.end(), distance) -
                 length.begin() - 1;
        k = std::min<std::size_t>(k, path.size() - 2);
        const double fraction =
            (distance - length[k]) / (length[k + 1] - length[k]);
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
    if (path.size() < 4 || values.size() != path.size() || masses.size() < 1 ||
        !masses.allFinite() || !(masses.array() > 0).all() || !(duration > 0) ||
        !std::isfinite(duration))
        throw std::invalid_argument(
            "Finite native full-ring values, positive masses and duration "
            "required");
    RingGradientResidual result;
    const double h = duration / path.size();
    const Eigen::VectorXd roots = masses.array().sqrt();
    double squared = 0;
    for (std::size_t j = 0; j < path.size(); ++j)
        if (path[j].size() != masses.size() || !path[j].allFinite() ||
            values[j].gradient.size() != masses.size() ||
            !values[j].gradient.allFinite() || !std::isfinite(values[j].energy))
            throw std::invalid_argument(
                "Native full-ring dimensions and units must match");
    for (std::size_t j = 0; j < path.size(); ++j) {
        const auto next = (j + 1) % path.size(),
                   previous = (j + path.size() - 1) % path.size();
        const Eigen::VectorXd curvature =
            2 * path[j] - path[previous] - path[next];
        const Eigen::VectorXd gradient =
            values[j].gradient +
            (masses.array() * curvature.array() / (h * h)).matrix();
        squared += gradient.squaredNorm();
        result.maximumMassNorm = std::max(result.maximumMassNorm,
                                          gradient.cwiseQuotient(roots).norm());
        result.action +=
            h * values[j].energy +
            .5 / h *
                (masses.array() * (path[next] - path[j]).array().square())
                    .sum();
    }
    result.cartesianNorm = std::sqrt(squared);
    return result;
}

struct SpatialResiduals {
    double interiorMaximum{}, endpointMaximum{}, transverseSum{},
        endpointEnergyError{};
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
    result.transverseSum = path.state.transverseForceSum;
    for (std::size_t j = 1; j + 1 < path.path.size(); ++j) {
        const auto& force = path.state.force[j];
        result.interiorMaximum = std::max(result.interiorMaximum, force.norm());
    }
    return result;
}

struct FixedSpatialQuadrature {
    double abbreviatedAction{}, period{}, temperature{}, energy{},
        canonicalAction{};
    std::size_t nativeEnergyCalls{};
};

template <class Model>
inline std::vector<std::size_t> selectiveEndpointTrustQueries(
    const std::vector<Eigen::VectorXd>& path, const Model& model,
    double trustRadius)
{
    if (path.size() < 3 || !(trustRadius > 0) || !std::isfinite(trustRadius))
        throw std::invalid_argument(
            "A finite band and positive native trust radius are required");
    std::vector<std::size_t> result;
    if constexpr (requires {
                      model.ownsNativeObservation(path.front());
                      model.nearestNativeDistance(path.front());
                  }) {
        for (const auto node: {std::size_t{0}, path.size() - 1})
            if (!model.ownsNativeObservation(path[node]) &&
                model.nearestNativeDistance(path[node]) > trustRadius)
                result.push_back(node);
    }
    return result;
}

inline constexpr double spatialPosteriorValidationSigma = 2.;

template <class Model>
GPLineIntegralNEBResult optimizeSelectiveSpatialGP(
    const std::vector<Eigen::VectorXd>& initial,
    const LineIntegralNEBBatch& native, Model& model,
    const GPLineIntegralNEBOptions& options, std::size_t maximumFitSites,
    const std::function<void(const GPLineIntegralNEBResult&)>& retain = {},
    double cartesianForceUncertaintyThreshold = 0.)
{
    if (initial.size() < 3 || !native || maximumFitSites < initial.size() ||
        !(options.maximumProposalDisplacement > 0) ||
        !(options.nativeTrustRadius > 0) ||
        !std::isfinite(options.nativeTrustRadius) ||
        !options.maximumOuterIterations || !options.innerIterations ||
        cartesianForceUncertaintyThreshold < 0. ||
        !std::isfinite(cartesianForceUncertaintyThreshold))
        throw std::invalid_argument(
            "Selective GP LI-NEB requires a feasible band and a history-sized "
            "model");
    const bool uncertaintyBatch = cartesianForceUncertaintyThreshold > 0.;
    GPLineIntegralNEBResult result;
    auto evaluateNative = [&](const std::vector<Eigen::VectorXd>& points) {
        auto values = native(points);
        if (values.size() != points.size())
            throw std::runtime_error(
                "Selective native batch returned a different number of values");
        result.native.evaluations += values.size();
        ++result.native.batchEvaluations;
        model.addNativeObservations(points, values);
        return values;
    };
    auto nativeState = [&](const std::vector<Eigen::VectorXd>& path,
                           const std::vector<PotentialEvaluation>& values,
                           const LineIntegralFIREState* optimizerState =
                               nullptr) {
        double spring = options.path.spring;
        double contour = options.path.contour;
        double contourRight = options.path.contourRight;
        if (options.path.jctcCompatible && optimizerState &&
            optimizerState->initialized &&
            optimizerState->constraintsInitialized) {
            spring = optimizerState->spring;
            contour = optimizerState->contourLeft;
            contourRight = optimizerState->contourRight;
        }
        return evaluateLineIntegralNEB(
            path, values, options.path.energy, spring, contour,
            options.path.hbar, options.path.action, options.path.jctcCompatible,
            contourRight, options.path.actionForceCutoff);
    };
    auto correctEndpoints = [&](std::vector<Eigen::VectorXd>& path,
                                std::vector<PotentialEvaluation>& values) {
        if (options.path.jctcCompatible) return;
        if (values.size() != path.size())
            throw std::runtime_error(
                "Selective endpoint values do not match the band");
        for (int correction = 0; correction < 12; ++correction) {
            std::vector<Eigen::VectorXd> probes;
            std::vector<std::size_t> indices;
            for (const auto j: {std::size_t{0}, path.size() - 1}) {
                const auto& value = values[j];
                const double residual = value.energy - options.path.energy;
                if (std::abs(residual) < .2 * options.path.energyTolerance)
                    continue;
                const double norm2 = value.gradient.squaredNorm();
                if (!(norm2 > 0) || !std::isfinite(norm2))
                    throw std::domain_error(
                        "Native turning contour has no finite normal");
                Eigen::VectorXd step = -residual / norm2 * value.gradient;
                if (step.norm() > options.maximumProposalDisplacement)
                    step *= options.maximumProposalDisplacement / step.norm();
                probes.push_back(path[j] + step);
                indices.push_back(j);
            }
            if (indices.empty()) break;
            const auto returned = evaluateNative(probes);
            for (std::size_t k = 0; k < indices.size(); ++k) {
                path[indices[k]] = probes[k];
                values[indices[k]] = returned[k];
            }
        }
    };
    auto validateBand = [&](std::vector<Eigen::VectorXd>& path,
                            const LineIntegralFIREState* optimizerState) {
        std::vector<PotentialEvaluation> values(path.size());
        std::vector<Eigen::VectorXd> missing;
        std::vector<std::size_t> missingIndices;
        for (std::size_t node = 0; node < path.size(); ++node) {
            if (!model.nativeObservation(path[node], values[node])) {
                missing.push_back(path[node]);
                missingIndices.push_back(node);
            }
        }
        if (!missing.empty()) {
            const auto returned = evaluateNative(missing);
            for (std::size_t index = 0; index < missingIndices.size(); ++index)
                values[missingIndices[index]] = returned[index];
        }
        correctEndpoints(path, values);
        ++result.fullBandValidations;
        result.native.converged = false;
        LineIntegralNEBState state;
        try {
            state = nativeState(path, values, optimizerState);
        } catch (const std::domain_error& error) {
            result.native.failure = error.what();
            return std::pair<bool, bool>{false, false};
        }
        result.native.path = path;
        result.native.native = std::move(values);
        result.native.state = std::move(state);
        const bool qualified =
            result.native.state.turningOrientationsQualified &&
            result.native.state.maximumForce < options.path.forceTolerance &&
            (options.path.jctcCompatible
                 ? result.native.state.transverseForceSum <
                       options.path.transverseForceSumTolerance
                 : result.native.state.endpointEnergyError <
                       options.path.energyTolerance);
        result.native.converged = qualified;
        result.native.failure.clear();
        return std::pair<bool, bool>{true, qualified};
    };

    std::vector<Eigen::VectorXd> path = initial;
    auto values = evaluateNative(path);
    correctEndpoints(path, values);
    result.native.path = path;
    result.native.native = values;
    result.native.state = nativeState(path, values);
    std::vector<Eigen::VectorXd> lastNativeFeasiblePath = path;
    std::vector<Eigen::VectorXd> nativeAnchors{path.front(), path.back()};
    std::vector<Eigen::VectorXd> required = nativeAnchors;
    LineIntegralFIREState fireState;
    model.fitArchivedBand(path, required, maximumFitSites);
    ++result.refits;

    for (std::size_t outer = 0; outer <= options.maximumOuterIterations;
         ++outer) {
        result.outerIterations = outer;
        const auto sourcePath = path;
        auto candidate = path;
        auto inner = options.path;
        inner.maximumIterations = options.innerIterations;
        inner.geometricPreconditioning = options.geometricSurrogateForces;
        auto surrogate = [&](const auto& points) {
            result.surrogateEvaluations += points.size();
            return model.evaluate(points);
        };
        auto trustRegionExit = [&](const std::vector<Eigen::VectorXd>& points) {
            if (options.stringMethod) return false;
            if constexpr (requires {
                              model.nearestNativeDistance(points.front());
                          }) {
                for (const auto& point: points)
                    if (!model.ownsNativeObservation(point) &&
                        model.nearestNativeDistance(point) >
                            options.nativeTrustRadius)
                        return true;
            }
            return false;
        };
        LineIntegralNEBResult predicted;
        try {
            predicted =
                options.stringMethod
                    ? optimizeLineIntegralString(sourcePath, surrogate, inner,
                                                 {}, &fireState)
                    : optimizeLineIntegralNEB(sourcePath, surrogate, inner, {},
                                              &fireState, trustRegionExit);
            candidate = predicted.path;
            if (predicted.trustRegionExit) ++result.innerTrustRegionExits;
        } catch (const std::domain_error&) {
            predicted.path = sourcePath;
            predicted.converged = false;
        }

        bool modelQualified = false;
        bool predictedPathFeasible = false;
        try {
            predicted.native = model.evaluate(candidate);
            result.surrogateEvaluations += predicted.native.size();
            predicted.state =
                nativeState(candidate, predicted.native, &fireState);
            predictedPathFeasible = true;
            modelQualified =
                predicted.state.turningOrientationsQualified &&
                predicted.state.maximumForce < options.path.forceTolerance &&
                (options.path.jctcCompatible
                     ? predicted.state.transverseForceSum <
                           options.path.transverseForceSumTolerance
                     : predicted.state.endpointEnergyError <
                           options.path.energyTolerance);
        } catch (const std::domain_error&) {
            modelQualified = false;
        }
        // Posterior risk directs native queries; every converged path still
        // requires exact native values at the complete band.
        if (predicted.native.size() != candidate.size()) {
            predicted.native = model.evaluate(candidate);
            result.surrogateEvaluations += predicted.native.size();
        }
        const auto variance = model.posteriorPointVariance(candidate);
        if (variance.size() != candidate.size())
            throw std::runtime_error(
                "Selective GP uncertainty does not match the proposed band");
        bool posteriorQualified = modelQualified;
        std::size_t selected = candidate.size();
        std::vector<std::size_t> selectedBatch;
        double largestScore = -1.;
        for (std::size_t node = 0; node < candidate.size(); ++node) {
            const double gradientSigma =
                std::sqrt(std::max(0., variance[node].massGradientTrace));
            const double energySigma =
                std::sqrt(std::max(0., variance[node].energy));
            double score = gradientSigma;
            if (node > 0 && node + 1 < candidate.size()) {
                const double excess =
                    predicted.native[node].energy - options.path.energy;
                if (!(excess > 0))
                    score = std::numeric_limits<double>::infinity();
                else {
                    const double left =
                        (candidate[node] - candidate[node - 1]).norm();
                    const double right =
                        (candidate[node + 1] - candidate[node]).norm();
                    const double xi = std::sqrt(2 * excess) / options.path.hbar;
                    const double sensitivity =
                        .5 * (left + right) /
                        (options.path.hbar * options.path.hbar * xi);
                    score =
                        sensitivity * (gradientSigma +
                                       predicted.native[node].gradient.norm() *
                                           energySigma / (2 * excess));
                }
                if (!uncertaintyBatch)
                    posteriorQualified =
                        posteriorQualified &&
                        predicted.state.force[node].norm() +
                                spatialPosteriorValidationSigma * score <
                            options.path.forceTolerance;
            } else {
                const std::size_t neighbour = node == 0 ? 1 : node - 1;
                const Eigen::VectorXd pull =
                    options.path.spring *
                    (candidate[neighbour] - candidate[node]);
                const double gradientNorm =
                    predicted.native[node].gradient.norm();
                const double gap =
                    predicted.native[node].energy - options.path.energy;
                if (!(gradientNorm > gradientSigma))
                    score = std::numeric_limits<double>::infinity();
                else {
                    const double normalChange =
                        2 * gradientSigma / (gradientNorm - gradientSigma);
                    score = (2 * pull.norm() +
                             options.path.contour * std::abs(gap)) *
                                normalChange +
                            options.path.contour * energySigma;
                }
                if (!uncertaintyBatch)
                    posteriorQualified =
                        posteriorQualified &&
                        predicted.state.force[node].norm() +
                                spatialPosteriorValidationSigma * score <
                            options.path.forceTolerance &&
                        std::abs(gap) +
                                spatialPosteriorValidationSigma * energySigma <
                            options.path.energyTolerance;
            }
            const double nativeDistance = [&] {
                if constexpr (requires {
                                  model.nearestNativeDistance(candidate[node]);
                              })
                    return model.nearestNativeDistance(candidate[node]);
                return std::numeric_limits<double>::infinity();
            }();
            if (model.ownsNativeObservation(candidate[node]) ||
                nativeDistance <= options.nativeTrustRadius)
                continue;
            if (uncertaintyBatch &&
                std::sqrt(std::max(0., variance[node].cartesianGradientTrace)) >
                    cartesianForceUncertaintyThreshold)
                selectedBatch.push_back(node);
            if (score > largestScore) {
                largestScore = score;
                selected = node;
            }
        }
        const bool hasBatchQueries = uncertaintyBatch && !selectedBatch.empty();
        if (hasBatchQueries) selected = selectedBatch.front();
        if (modelQualified && posteriorQualified && !hasBatchQueries) {
            path = candidate;
            const auto validation = validateBand(path, &fireState);
            if (validation.second) {
                result.native.converged = true;
                result.native.failure.clear();
                result.native.iterations = outer;
                if (retain) retain(result);
                return result;
            }
            if (!validation.first)
                path = lastNativeFeasiblePath;
            else {
                nativeAnchors = {path.front(), path.back()};
                lastNativeFeasiblePath = path;
            }
            candidate = path;
            required = path;
            model.fitArchivedBand(path, required, maximumFitSites);
            ++result.refits;
            if (retain) retain(result);
            continue;
        }
        if (outer == options.maximumOuterIterations) break;

        const auto endpointQueries = selectiveEndpointTrustQueries(
            candidate, model, options.nativeTrustRadius);
        if (selected == candidate.size() && !endpointQueries.empty())
            selected = endpointQueries.front();

        if (selected == candidate.size()) {
            if (modelQualified) {
                const auto validation = validateBand(candidate, &fireState);
                if (validation.second) {
                    path = candidate;
                    result.native.converged = true;
                    result.native.failure.clear();
                    result.native.iterations = outer;
                    if (retain) retain(result);
                    return result;
                }
                if (validation.first) {
                    path = candidate;
                    nativeAnchors = {path.front(), path.back()};
                    lastNativeFeasiblePath = path;
                } else {
                    path = lastNativeFeasiblePath;
                    candidate = path;
                }
                required = path;
                model.fitArchivedBand(path, required, maximumFitSites);
                ++result.refits;
            } else {
                path = candidate;
            }
            if (retain) retain(result);
            continue;
        }
        std::vector<std::size_t> queryNodes =
            hasBatchQueries ? selectedBatch
                            : std::vector<std::size_t>{selected};
        queryNodes.insert(queryNodes.end(), endpointQueries.begin(),
                          endpointQueries.end());
        std::sort(queryNodes.begin(), queryNodes.end());
        queryNodes.erase(std::unique(queryNodes.begin(), queryNodes.end()),
                         queryNodes.end());
        std::vector<Eigen::VectorXd> query;
        query.reserve(queryNodes.size());
        for (const auto node: queryNodes)
            query.push_back(candidate[node]);
        const auto queried = evaluateNative(query);
        required.clear();
        bool endpointMeasured = false;
        ++result.selectiveNativeQueries;
        bool queriedImageFeasible = true;
        for (std::size_t k = 0; k < query.size(); ++k) {
            const auto node = queryNodes[k];
            predicted.native[node] = queried[k];
            if (node != 0 && node + 1 != candidate.size())
                required.push_back(candidate[node]);
            endpointMeasured =
                endpointMeasured || node == 0 || node + 1 == candidate.size();
            queriedImageFeasible = queriedImageFeasible &&
                                   (node == 0 || node + 1 == candidate.size() ||
                                    queried[k].energy > options.path.energy);
        }
        if (endpointMeasured) {
            correctEndpoints(candidate, predicted.native);
            if (!options.path.jctcCompatible)
                queriedImageFeasible =
                    queriedImageFeasible &&
                    std::abs(predicted.native.front().energy -
                             options.path.energy) <=
                        options.path.energyTolerance &&
                    std::abs(predicted.native.back().energy -
                             options.path.energy) <=
                        options.path.energyTolerance;
        }
        if (model.ownsNativeObservation(candidate.front()))
            nativeAnchors.front() = candidate.front();
        if (model.ownsNativeObservation(candidate.back()))
            nativeAnchors.back() = candidate.back();
        required.insert(required.end(), nativeAnchors.begin(),
                        nativeAnchors.end());
        if (predictedPathFeasible && queriedImageFeasible) path = candidate;
        model.fitArchivedBand(candidate, required, maximumFitSites);
        ++result.refits;
        result.native.converged = false;
        if (retain) retain(result);
    }

    try {
        const auto validation = validateBand(path, &fireState);
        if (!validation.second) {
            if (result.native.failure.empty())
                result.native.failure =
                    "Selective GP LI-NEB did not meet native full-band force "
                    "and contour criteria";
        } else {
            result.native.converged = true;
            result.native.failure.clear();
        }
    } catch (const std::domain_error& error) {
        result.native.failure = error.what();
        result.native.converged = false;
    }
    result.native.iterations = result.outerIterations;
    if (retain) retain(result);
    return result;
}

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
        throw std::invalid_argument(
            "A qualified spatial path and finite quadrature controls required");
    auto path = std::vector<Eigen::VectorXd>{};
    auto values = std::vector<PotentialEvaluation>{};
    FixedSpatialQuadrature result;
    result.energy = energy;
    for (std::size_t link = 0; link + 1 < spatial.path.size(); ++link) {
        for (std::size_t sample = 0; sample < subdivisions; ++sample) {
            const double fraction = double(sample) / subdivisions;
            path.push_back(spatial.path[link] +
                           fraction *
                               (spatial.path[link + 1] - spatial.path[link]));
            if (sample == 0)
                values.push_back(spatial.native[link]);
            else {
                const double value = nativeEnergy(path.back());
                ++result.nativeEnergyCalls;
                values.push_back(
                    {value, Eigen::VectorXd::Zero(path.back().size())});
            }
        }
    }
    path.push_back(spatial.path.back());
    values.push_back(spatial.native.back());
    for (const auto j: {std::size_t(0), values.size() - 1}) {
        if (std::abs(values[j].energy - energy) > endpointTolerance)
            throw std::invalid_argument(
                "Native turning endpoint does not meet contour tolerance");
        values[j].energy = energy;
    }
    const auto action = evaluateJacobiPath(path, values, energy);
    result.abbreviatedAction = 2 * action.action;
    result.period = 2 * action.traversalTime;
    result.temperature = 1 / (boltzmann * result.period);
    result.canonicalAction = result.abbreviatedAction + result.period * energy;
    return result;
}

struct JacobiRingSeed {
    std::vector<Eigen::VectorXd> positions;
    double halfPeriod{}, period{}, temperature{};
    std::size_t nativeEnergyCalls{};
};

// Inverts the Euclidean-time integral of each linear-potential chord. The
// square-root formula remains finite at both turning endpoints and samples
// bead centers in the bond-centered reflection phase.
template <class NativeEnergy>
inline JacobiRingSeed sampleBondCenteredJacobiRing(
    const LineIntegralNEBResult& spatial, double energy, double boltzmann,
    std::size_t beads, std::size_t subdivisions, NativeEnergy&& nativeEnergy,
    double endpointTolerance = 1e-9)
{
    if (!spatial.converged || spatial.path.size() < 3 ||
        spatial.native.size() != spatial.path.size() || beads < 4 ||
        beads % 2 || !subdivisions || !(boltzmann > 0) ||
        !std::isfinite(boltzmann) || !std::isfinite(energy) ||
        !(endpointTolerance > 0) || !std::isfinite(endpointTolerance))
        throw std::invalid_argument(
            "A qualified Jacobi path and finite even-ring controls required");

    JacobiRingSeed result;
    std::vector<Eigen::VectorXd> path{spatial.path.front()};
    std::vector<double> potential{spatial.native.front().energy};
    for (std::size_t link = 0; link + 1 < spatial.path.size(); ++link) {
        const auto displacement = spatial.path[link + 1] - spatial.path[link];
        for (std::size_t sub = 1; sub <= subdivisions; ++sub) {
            const double fraction = double(sub) / double(subdivisions);
            path.push_back(spatial.path[link] + fraction * displacement);
            if (sub == subdivisions)
                potential.push_back(spatial.native[link + 1].energy);
            else {
                const double value = nativeEnergy(path.back());
                if (!std::isfinite(value))
                    throw std::runtime_error(
                        "Jacobi ring interpolation returned a nonfinite "
                        "energy");
                potential.push_back(value);
                ++result.nativeEnergyCalls;
            }
        }
    }
    if (std::abs(potential.front() - energy) > endpointTolerance ||
        std::abs(potential.back() - energy) > endpointTolerance)
        throw std::invalid_argument(
            "Jacobi ring seed endpoints do not meet the contour energy");
    potential.front() = energy;
    potential.back() = energy;

    const std::size_t links = path.size() - 1;
    std::vector<double> durations(links);
    for (std::size_t link = 0; link < links; ++link) {
        const double length = (path[link + 1] - path[link]).norm();
        const double y0 = potential[link] - energy;
        const double y1 = potential[link + 1] - energy;
        if (!(length > 0) || !std::isfinite(length) || y0 < 0 || y1 < 0 ||
            !(std::sqrt(y0) + std::sqrt(y1) > 0))
            throw std::domain_error(
                "Jacobi ring seed leaves the forbidden path or has a collapsed "
                "chord");
        durations[link] =
            std::sqrt(2.) * length / (std::sqrt(y0) + std::sqrt(y1));
    }

    result.halfPeriod = std::accumulate(durations.begin(), durations.end(), 0.);
    result.period = 2 * result.halfPeriod;
    result.temperature = 1 / (boltzmann * result.period);
    const std::size_t halfBeads = beads / 2;
    result.positions.resize(beads);
    std::size_t link = 0;
    double linkStartTime = 0;
    for (std::size_t bead = 0; bead < halfBeads; ++bead) {
        const double targetTime =
            result.halfPeriod * (double(bead) + .5) / double(halfBeads);
        while (link + 1 < links &&
               targetTime > linkStartTime + durations[link]) {
            linkStartTime += durations[link];
            ++link;
        }
        const double localTime = targetTime - linkStartTime;
        const double length = (path[link + 1] - path[link]).norm();
        const double y0 = potential[link] - energy;
        const double y1 = potential[link + 1] - energy;
        const double difference = y1 - y0;
        double fraction;
        if (std::abs(difference) <= 1e-14 * std::max({1., y0, y1})) {
            if (!(y0 > 0))
                throw std::domain_error(
                    "A zero-slope turning chord has no time coordinate");
            fraction = localTime * std::sqrt(2 * y0) / length;
        } else {
            const double root = std::sqrt(y0) + difference * localTime /
                                                    (std::sqrt(2.) * length);
            fraction = (root * root - y0) / difference;
        }
        fraction = std::clamp(fraction, 0., 1.);
        result.positions[bead] =
            path[link] + fraction * (path[link + 1] - path[link]);
        result.positions[beads - 1 - bead] = result.positions[bead];
    }
    return result;
}
}  // namespace gpr::quantum::bench
