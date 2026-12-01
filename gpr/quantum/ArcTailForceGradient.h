// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include "ArcTailOptimizer.h"
#include "ReferenceForceGradient.h"

namespace gpr::quantum {
namespace arc_force_gradient_detail {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;

inline double effectiveStep(const ArcTailAction &action, std::size_t node,
                            double duration)
{
    const auto &weights = action.arcWeights();
    const double left = node ? weights[node - 1] : 0.;
    const double right = node < weights.size() ? weights[node] : 0.;
    return duration * std::sqrt((left * left * left + right * right * right) /
                                (left + right));
}

inline void requireValues(const std::vector<V> &points,
                          const std::vector<PotentialEvaluation> &values,
                          Eigen::Index dimension)
{
    if (points.size() != values.size())
        throw std::invalid_argument(
            "Native force-gradient batch shape differs");
    for (std::size_t j = 0; j < points.size(); ++j)
        if (points[j].size() != dimension || !points[j].allFinite() ||
            values[j].gradient.size() != dimension ||
            !values[j].gradient.allFinite() || !std::isfinite(values[j].energy))
            throw std::invalid_argument(
                "Finite matching native force-gradient values required");
}
}  // namespace arc_force_gradient_detail

// Native gradient differences pass through ownedEvaluate, which owns their
// observation and evaluation accounting. The physical callback supplies H_V*v;
// searchHessians is never used to establish this derivative.
template <class Action>
inline ArcTailForceGradientData prepareArcTailForceGradient(
    const Action &action, const std::vector<Eigen::VectorXd> &points,
    double duration, const std::vector<PotentialEvaluation> &native,
    const ArcTailPotential &potential, const ArcTailSearchOptions &options,
    const std::function<std::vector<PotentialEvaluation>(
        const std::vector<Eigen::VectorXd> &)> &ownedEvaluate)
{
    using namespace arc_force_gradient_detail;
    ArcTailForceGradientData data;
    if constexpr (requires { action.positiveQuadrature(); })
        if (action.positiveQuadrature() && options.referenceForceGradient)
            throw std::invalid_argument(
                "Positive primitive quadrature requires a separately specified "
                "force-gradient scheme");
    if (!options.referenceForceGradient) return data;
    const auto &well = action.wellCurvature();
    const auto dimension = well.rows();
    if (points.size() != action.arcWeights().size() + 1 ||
        !(duration > 0 && duration < action.period()) ||
        !std::isfinite(duration))
        throw std::invalid_argument(
            "Matching arc nodes and finite duration required");
    requireValues(points, native, dimension);
    data.enabled = true;
    data.duration = duration;
    data.coordinates = points;
    data.residualGradients.reserve(points.size());
    data.residualResponses.assign(points.size(), V::Zero(dimension));
    for (std::size_t j = 0; j < points.size(); ++j) {
        const V residual = native[j].gradient - well * points[j];
        if (!residual.allFinite())
            throw std::overflow_error("Nonfinite native residual gradient");
        data.residualGradients.push_back(residual);
    }
    if (potential.physicalHessianActions) {
        const auto response =
            potential.physicalHessianActions(points, data.residualGradients);
        if (response.size() != points.size())
            throw std::invalid_argument(
                "Physical Hessian-action batch shape differs");
        for (std::size_t j = 0; j < points.size(); ++j) {
            if (response[j].size() != dimension || !response[j].allFinite())
                throw std::invalid_argument(
                    "Finite matching physical Hessian actions required");
            data.residualResponses[j] =
                response[j] - well * data.residualGradients[j];
            if (!data.residualResponses[j].allFinite())
                throw std::overflow_error(
                    "Nonfinite physical residual Hessian action");
        }
        data.physicalHessianActionRequests = points.size();
        return data;
    }
    if (!ownedEvaluate || !(options.physicalHessianStep > 0) ||
        !std::isfinite(options.physicalHessianStep) ||
        options.maximumHessianRefinements == 0 ||
        !(options.forceTolerance > 0) || !std::isfinite(options.forceTolerance))
        throw std::invalid_argument(
            "Owned native differences need positive finite scales");

    std::vector<std::size_t> active;
    std::vector<double> norms(points.size(), 0.);
    for (std::size_t j = 0; j < points.size(); ++j) {
        norms[j] = data.residualGradients[j].norm();
        if (!std::isfinite(norms[j]))
            throw std::overflow_error("Nonfinite residual-gradient norm");
        if (norms[j] > 0) active.push_back(j);
    }
    if (active.empty()) return data;
    data.usedFiniteDifferences = true;
    auto difference = [&](double step) {
        std::vector<V> probes;
        probes.reserve(2 * active.size());
        for (const auto j: active) {
            const V displacement = step * data.residualGradients[j] / norms[j];
            probes.push_back(points[j] + displacement);
            probes.push_back(points[j] - displacement);
        }
        const auto measured = ownedEvaluate(probes);
        requireValues(probes, measured, dimension);
        std::vector<V> response(points.size(), V::Zero(dimension));
        for (std::size_t slot = 0; slot < active.size(); ++slot) {
            const auto j = active[slot];
            response[j] = norms[j] *
                              (measured[2 * slot].gradient -
                               measured[2 * slot + 1].gradient) /
                              (2 * step) -
                          well * data.residualGradients[j];
            if (!response[j].allFinite())
                throw std::overflow_error(
                    "Nonfinite native Hessian difference");
        }
        data.physicalHessianActionRequests += active.size();
        return response;
    };
    double step = options.physicalHessianStep;
    auto coarse = difference(step);
    for (std::size_t refinement = 0;
         refinement < options.maximumHessianRefinements; ++refinement) {
        step *= .5;
        const auto fine = difference(step);
        data.maximumForceDifference = 0.;
        for (const auto j: active) {
            const V correction = (fine[j] - coarse[j]) / 3.;
            data.residualResponses[j] = fine[j] + correction;
            if (!data.residualResponses[j].allFinite() ||
                !correction.allFinite())
                throw std::overflow_error(
                    "Nonfinite extrapolated native Hessian action");
            const double h = effectiveStep(action, j, duration);
            data.maximumForceDifference = std::max(
                data.maximumForceDifference, h * h * correction.norm() / 12.);
        }
        if (data.maximumForceDifference <= .1 * options.forceTolerance)
            return data;
        coarse = fine;
    }
    throw std::runtime_error(
        "Native residual Hessian action is unresolved at the force tolerance");
}

// This bulk correction requires independent mesh and endpoint checks for an
// open-cut arc. The corrected gradient uses physical Hessian actions. Optional
// curvature blocks and third-derivative contractions belong to the search
// model. They cannot establish a physical fluctuation prefactor.
template <class Action>
inline ArcTailEvaluation evaluateArcTailForceGradient(
    const Action &action, const std::vector<Eigen::VectorXd> &points,
    const std::vector<PotentialEvaluation> &native, double duration,
    const ArcTailForceGradientData &data,
    const std::vector<Eigen::MatrixXd> &searchHessians = {},
    const std::vector<Eigen::MatrixXd> &searchThirdContractions = {})
{
    using namespace arc_force_gradient_detail;
    if (!data.enabled) {
        auto out = action.evaluate(points, native, duration, searchHessians);
        out.fluctuationHessianPhysical = false;
        return out;
    }
    const auto n = points.size();
    const auto &well = action.wellCurvature();
    const auto dimension = well.rows();
    requireValues(points, native, dimension);
    if (data.coordinates.size() != n || data.residualGradients.size() != n ||
        data.residualResponses.size() != n || data.duration != duration ||
        n != action.arcWeights().size() + 1 ||
        (!searchHessians.empty() && searchHessians.size() != n) ||
        (!searchThirdContractions.empty() &&
         (searchThirdContractions.size() != n || searchHessians.empty())))
        throw std::invalid_argument(
            "Force-gradient data belongs to a different arc");
    auto dressed = native;
    auto curvature = searchHessians;
    std::vector<V> actionGradient(n, V::Zero(dimension));
    double actionCorrection = 0.;
    for (std::size_t j = 0; j < n; ++j) {
        if (data.coordinates[j].size() != dimension ||
            (data.coordinates[j].array() != points[j].array()).any() ||
            data.residualGradients[j].size() != dimension ||
            !data.residualGradients[j].allFinite() ||
            data.residualResponses[j].size() != dimension ||
            !data.residualResponses[j].allFinite())
            throw std::invalid_argument(
                "Force-gradient response or geometry differs");
        const V residual = native[j].gradient - well * points[j];
        if ((residual.array() != data.residualGradients[j].array()).any())
            throw std::invalid_argument(
                "Force-gradient data belongs to different native values");
        const double h = effectiveStep(action, j, duration);
        const auto correction = referenceForceGradient(
            data.residualGradients[j],
            [&data, j](const V &) -> V { return data.residualResponses[j]; },
            h);
        dressed[j].energy += correction.potentialCorrection;
        dressed[j].gradient += correction.gradientCorrection;
        const auto &weights = action.arcWeights();
        const double time = .5 * duration *
                            ((j ? weights[j - 1] : 0.) +
                             (j < weights.size() ? weights[j] : 0.));
        actionCorrection += time * correction.potentialCorrection;
        actionGradient[j] = time * correction.gradientCorrection;
        if (!curvature.empty()) {
            if (curvature[j].rows() != dimension ||
                curvature[j].cols() != dimension || !curvature[j].allFinite() ||
                (curvature[j] - curvature[j].transpose()).norm() >
                    1e-12 * std::max(1., curvature[j].norm()))
                throw std::invalid_argument(
                    "Finite symmetric search curvature required");
            const M residual = curvature[j] - well;
            curvature[j].noalias() += h * h / 12. * residual * residual;
            if (!searchThirdContractions.empty()) {
                const auto &third = searchThirdContractions[j];
                if (third.rows() != dimension || third.cols() != dimension ||
                    !third.allFinite() ||
                    (third - third.transpose()).norm() >
                        1e-12 * std::max(1., third.norm()))
                    throw std::invalid_argument(
                        "Finite symmetric search third contraction required");
                curvature[j] += h * h / 12. * third;
            }
        }
    }
    auto out = action.evaluate(points, dressed, duration, curvature);
    out.durationGradient += 2 * actionCorrection / duration;
    out.durationHessian += 6 * actionCorrection / (duration * duration);
    for (std::size_t j = 0; j < n; ++j)
        out.durationCrossGradient[j] += 2 * actionGradient[j] / duration;
    out.fluctuationHessianPhysical = false;
    if (!std::isfinite(out.durationGradient) ||
        !std::isfinite(out.durationHessian))
        throw std::overflow_error("Nonfinite corrected duration derivative");
    for (const auto &cross: out.durationCrossGradient)
        if (!cross.allFinite())
            throw std::overflow_error("Nonfinite corrected mixed derivative");
    return out;
}
}  // namespace gpr::quantum
