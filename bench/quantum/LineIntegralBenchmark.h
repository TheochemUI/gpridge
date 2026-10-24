// SPDX-License-Identifier: MIT
#pragma once
#include "gpr/quantum/GPLineIntegralNEB.h"
#include <algorithm>
#include <cmath>
#include <limits>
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

template<class Model>
GPLineIntegralNEBResult optimizeSelectiveSpatialGP(
    const std::vector<Eigen::VectorXd>& initial,
    const LineIntegralNEBBatch& native, Model& model,
    const GPLineIntegralNEBOptions& options, std::size_t maximumFitSites,
    const std::function<void(const GPLineIntegralNEBResult&)>& retain={})
{
    if(initial.size()<3||!native||maximumFitSites<initial.size()||
       !(options.maximumProposalDisplacement>0)||
       !options.maximumOuterIterations||!options.innerIterations)
        throw std::invalid_argument("Selective GP LI-NEB requires a feasible band and a history-sized model");
    GPLineIntegralNEBResult result;
    auto evaluateNative=[&](const std::vector<Eigen::VectorXd>& points) {
        auto values=native(points);
        if(values.size()!=points.size())
            throw std::runtime_error("Selective native batch returned a different number of values");
        result.native.evaluations+=values.size();
        ++result.native.batchEvaluations;
        model.addNativeObservations(points,values);
        return values;
    };
    auto nativeState=[&](const std::vector<Eigen::VectorXd>& path,
                         const std::vector<PotentialEvaluation>& values) {
        return evaluateLineIntegralNEB(path,values,options.path.energy,
            options.path.spring,options.path.contour,options.path.hbar,options.path.action);
    };
    auto correctEndpoints=[&](std::vector<Eigen::VectorXd>& path,
                              std::vector<PotentialEvaluation>& values) {
        if(values.size()!=path.size())
            throw std::runtime_error("Selective endpoint values do not match the band");
        for(int correction=0;correction<12;++correction) {
            std::vector<Eigen::VectorXd> probes;
            std::vector<std::size_t> indices;
            for(const auto j:{std::size_t{0},path.size()-1}) {
                const auto& value=values[j];
                const double residual=value.energy-options.path.energy;
                if(std::abs(residual)<.2*options.path.energyTolerance)continue;
                const double norm2=value.gradient.squaredNorm();
                if(!(norm2>0)||!std::isfinite(norm2))
                    throw std::domain_error("Native turning contour has no finite normal");
                Eigen::VectorXd step=-residual/norm2*value.gradient;
                if(step.norm()>options.maximumProposalDisplacement)
                    step*=options.maximumProposalDisplacement/step.norm();
                probes.push_back(path[j]+step);
                indices.push_back(j);
            }
            if(indices.empty())break;
            const auto returned=evaluateNative(probes);
            for(std::size_t k=0;k<indices.size();++k) {
                path[indices[k]]=probes[k];
                values[indices[k]]=returned[k];
            }
        }
    };
    auto validateBand=[&](std::vector<Eigen::VectorXd>& path) {
        auto values=evaluateNative(path);
        correctEndpoints(path,values);
        ++result.fullBandValidations;
        result.native.converged=false;
        LineIntegralNEBState state;
        try { state=nativeState(path,values); }
        catch(const std::domain_error& error) {
            result.native.failure=error.what();
            return std::pair<bool,bool>{false,false};
        }
        result.native.path=path;
        result.native.native=std::move(values);
        result.native.state=std::move(state);
        const bool qualified=result.native.state.turningOrientationsQualified&&
            result.native.state.maximumForce<options.path.forceTolerance&&
            result.native.state.endpointEnergyError<options.path.energyTolerance;
        result.native.converged=qualified;
        result.native.failure.clear();
        return std::pair<bool,bool>{true,qualified};
    };

    std::vector<Eigen::VectorXd> path=initial;
    auto values=evaluateNative(path);
    correctEndpoints(path,values);
    result.native.path=path;
    result.native.native=values;
    result.native.state=nativeState(path,values);
    std::vector<Eigen::VectorXd> required{path.front(),path.back()};
    model.fitArchivedBand(path,required,maximumFitSites);
    ++result.refits;

    for(std::size_t outer=0;outer<=options.maximumOuterIterations;++outer) {
        result.outerIterations=outer;
        const auto sourcePath=path;
        auto candidate=path;
        auto inner=options.path;
        inner.maximumIterations=options.innerIterations;
        inner.geometricPreconditioning=options.geometricSurrogateForces;
        auto surrogate=[&](const auto& points) {
            result.surrogateEvaluations+=points.size();
            return model.evaluate(points);
        };
        LineIntegralNEBResult predicted;
        try {
            predicted=optimizeLineIntegralNEB(sourcePath,surrogate,inner);
            candidate=predicted.path;
        } catch(const std::domain_error&) {
            predicted.path=sourcePath;
            predicted.converged=false;
        }

        bool modelQualified=false;
        try {
            predicted.native=model.evaluate(candidate);
            result.surrogateEvaluations+=predicted.native.size();
            predicted.state=nativeState(candidate,predicted.native);
            modelQualified=predicted.state.turningOrientationsQualified&&
                predicted.state.maximumForce<options.path.forceTolerance&&
                predicted.state.endpointEnergyError<options.path.energyTolerance;
        } catch(const std::domain_error&) {
            modelQualified=false;
        }
        if(modelQualified) {
            path=candidate;
            const auto validation=validateBand(path);
            if(validation.second) {
                result.native.converged=true;
                result.native.failure.clear();
                result.native.iterations=outer;
                if(retain)retain(result);
                return result;
            }
            if(!validation.first)path=sourcePath;
            candidate=path;
            required=path;
            model.fitArchivedBand(path,required,maximumFitSites);
            ++result.refits;
            if(retain)retain(result);
            continue;
        }
        if(outer==options.maximumOuterIterations)break;

        if(predicted.native.size()!=candidate.size()) {
            predicted.native=model.evaluate(candidate);
            result.surrogateEvaluations+=predicted.native.size();
        }
        const auto variance=model.posteriorPointVariance(candidate);
        if(variance.size()!=candidate.size())
            throw std::runtime_error("Selective GP uncertainty does not match the proposed band");
        std::size_t selected=candidate.size();
        double largestScore=-1.;
        for(std::size_t node=0;node<candidate.size();++node) {
            if(model.ownsNativeObservation(candidate[node]))continue;
            const double gradientSigma=std::sqrt(std::max(0.,variance[node].massGradientTrace));
            double score=gradientSigma;
            if(node>0&&node+1<candidate.size()) {
                const double excess=predicted.native[node].energy-options.path.energy;
                if(!(excess>0))score=std::numeric_limits<double>::infinity();
                else {
                    const double left=(candidate[node]-candidate[node-1]).norm();
                    const double right=(candidate[node+1]-candidate[node]).norm();
                    const double xi=std::sqrt(2*excess)/options.path.hbar;
                    const double sensitivity=.5*(left+right)/
                        (options.path.hbar*options.path.hbar*xi);
                    const double energySigma=std::sqrt(std::max(0.,variance[node].energy));
                    score=sensitivity*(gradientSigma+
                        predicted.native[node].gradient.norm()*energySigma/(2*excess));
                }
            } else {
                score+=std::sqrt(std::max(0.,variance[node].energy));
            }
            if(score>largestScore){largestScore=score;selected=node;}
        }
        if(selected==candidate.size()) {
            const auto validation=validateBand(candidate);
            if(validation.second) {
                path=candidate;
                result.native.converged=true;
                result.native.failure.clear();
                result.native.iterations=outer;
                if(retain)retain(result);
                return result;
            }
            if(validation.first)path=candidate;
            else candidate=path;
            required=path;
            model.fitArchivedBand(path,required,maximumFitSites);
            ++result.refits;
            if(retain)retain(result);
            continue;
        }
        const std::vector<Eigen::VectorXd> query{candidate[selected]};
        evaluateNative(query);
        required={path.front(),path.back(),candidate[selected]};
        ++result.selectiveNativeQueries;
        model.fitArchivedBand(candidate,required,maximumFitSites);
        ++result.refits;
        result.native.converged=false;
        if(retain)retain(result);
    }

    try {
        const auto validation=validateBand(path);
        if(!validation.second) {
            if(result.native.failure.empty())
                result.native.failure="Selective GP LI-NEB did not meet native full-band force and contour criteria";
        } else {
            result.native.converged=true;
            result.native.failure.clear();
        }
    } catch(const std::domain_error& error) {
        result.native.failure=error.what();
        result.native.converged=false;
    }
    result.native.iterations=result.outerIterations;
    if(retain)retain(result);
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
