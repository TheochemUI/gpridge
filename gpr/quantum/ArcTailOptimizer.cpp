// SPDX-License-Identifier: MIT
#include "ArcTailOptimizer.h"

#include <algorithm>
#include <cmath>

#include "ArcTailForceGradient.h"

namespace gpr::quantum {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
}  // namespace
ArcTailSearchResult optimizeArcTail(
    const ArcTailAction& action, const std::vector<V>& initial, double duration,
    const PathConstraints& constraints, const ArcTailPotential& potential,
    const ArcTailSearchOptions& options,
    const std::function<void(const ArcTailSearchResult&)>& retain)
{
    auto require = [](bool value, const char* text) {
        if (!value) throw std::invalid_argument(text);
    };
    const double period = action.period();
    const auto& weights = action.arcWeights();
    const auto n = initial.size();
    const auto k = constraints.target.size();
    require(
        n >= 2 && weights.size() + 1 == n && constraints.normals.size() == n &&
            k > 0 && constraints.target.allFinite() &&
            bool(potential.evaluate) && bool(potential.searchHessians),
        "Arc search requires nodes, weights, affine constraints and callbacks");
    const auto d = initial.front().size();
    require(d > 0, "Arc search requires a nonempty mass metric");
    require(period > 0 && duration > 0 && duration < period &&
                std::isfinite(period) && std::isfinite(duration) &&
                options.forceTolerance > 0 &&
                std::isfinite(options.forceTolerance) &&
                options.energyTolerance > 0 &&
                std::isfinite(options.energyTolerance) &&
                options.constraintTolerance > 0 &&
                std::isfinite(options.constraintTolerance) &&
                options.maximumStep > 0 && std::isfinite(options.maximumStep) &&
                options.maximumDurationFraction > 0 &&
                options.maximumDurationFraction < 1 &&
                options.maximumBacktracks > 0,
            "Positive finite arc search scales required");
    M gram = M::Zero(k, k);
    double sum = 0;
    for (std::size_t j = 0; j < n; ++j) {
        require(initial[j].size() == d && initial[j].allFinite() &&
                    constraints.normals[j].rows() == d &&
                    constraints.normals[j].cols() == k &&
                    constraints.normals[j].allFinite(),
                "Arc search metric or normal dimensions differ");
        gram += constraints.normals[j].transpose() * constraints.normals[j];
    }
    for (double w: weights) {
        require(w > 0 && std::isfinite(w),
                "Positive finite arc time weights required");
        sum += w;
    }
    require(
        std::abs(sum - 1) < 1e-12 && (gram - M::Identity(k, k)).norm() < 1e-10,
        "Normalized arc weights and orthonormal constraints required");
    auto coordinate = [&](const std::vector<V>& points) {
        V value = V::Zero(k);
        for (std::size_t j = 0; j < n; ++j)
            value += constraints.normals[j].transpose() * points[j];
        return value;
    };
    auto enforce = [&](std::vector<V>& points) {
        const V correction = constraints.target - coordinate(points);
        for (std::size_t j = 0; j < n; ++j)
            points[j] += constraints.normals[j] * correction;
    };
    std::size_t evaluations = 0, batches = 0, hessians = 0, physicalActions = 0;
    auto ownedEvaluate = [&](const std::vector<V>& q) {
        auto values = potential.evaluate(q);
        ++batches;
        evaluations += q.size();
        return values;
    };
    auto measure = [&](const std::vector<V>& points, double u) {
        ArcTailSearchResult result;
        result.path = points;
        result.arcDuration = u;
        result.native = ownedEvaluate(points);
        result.forceGradient =
            prepareArcTailForceGradient(action, points, u, result.native,
                                        potential, options, ownedEvaluate);
        physicalActions += result.forceGradient.physicalHessianActionRequests;
        result.evaluation = evaluateArcTailForceGradient(
            action, points, result.native, u, result.forceGradient);
        V normal = V::Zero(k);
        for (std::size_t j = 0; j < n; ++j)
            normal += constraints.normals[j].transpose() *
                      result.evaluation.gradient[j];
        for (std::size_t j = 0; j < n; ++j) {
            const double time =
                u * .5 *
                ((j ? weights[j - 1] : 0) + (j + 1 < n ? weights[j] : 0));
            result.fullForce = std::max(
                result.fullForce, result.evaluation.gradient[j].norm() / time);
            result.conditionalForce = std::max(result.conditionalForce,
                                               (result.evaluation.gradient[j] -
                                                constraints.normals[j] * normal)
                                                       .norm() /
                                                   time);
        }
        result.energyResidual = std::abs(result.evaluation.durationGradient);
        result.constraintResidual =
            (coordinate(points) - constraints.target).norm();
        result.conditionalStationarityQualified =
            result.conditionalForce <= options.forceTolerance &&
            result.energyResidual <= options.energyTolerance &&
            result.constraintResidual <= options.constraintTolerance;
        result.fullStationarityQualified =
            result.conditionalStationarityQualified &&
            result.fullForce <= options.forceTolerance;
        result.converged = options.requireFullStationarity
                               ? result.fullStationarityQualified
                               : result.conditionalStationarityQualified;
        result.evaluations = evaluations;
        result.batchEvaluations = batches;
        result.searchHessianEvaluations = hessians;
        result.physicalHessianActionEvaluations = physicalActions;
        return result;
    };
    auto merit = [&](const ArcTailSearchResult& result,
                     double referenceDuration) {
        const double force = options.requireFullStationarity
                                 ? result.fullForce
                                 : result.conditionalForce;
        return std::hypot(
            std::hypot(force * result.arcDuration /
                           (referenceDuration * options.forceTolerance),
                       result.energyResidual / options.energyTolerance),
            result.constraintResidual / options.constraintTolerance);
    };
    auto points = initial;
    enforce(points);
    auto state = measure(points, duration);
    if (retain) retain(state);
    for (std::size_t iteration = 0;
         !state.converged && iteration < options.maximumIterations;
         ++iteration) {
        const auto curvature = potential.searchHessians(state.path);
        hessians += state.path.size();
        std::vector<M> thirdContractions;
        if (state.forceGradient.enabled) {
            require(options.physicalHessianStep > 0 &&
                        std::isfinite(options.physicalHessianStep),
                    "A finite positive search derivative step is required");
            const double epsilon = options.physicalHessianStep;
            thirdContractions.assign(n, M::Zero(d, d));
            std::vector<std::size_t> active;
            std::vector<double> norms(n, 0.);
            std::vector<V> probes;
            probes.reserve(2 * n);
            for (std::size_t j = 0; j < n; ++j) {
                norms[j] = state.forceGradient.residualGradients[j].norm();
                require(std::isfinite(norms[j]),
                        "Finite residual-gradient norms required");
                if (norms[j] == 0) continue;
                const V displacement =
                    epsilon * state.forceGradient.residualGradients[j] /
                    norms[j];
                active.push_back(j);
                probes.push_back(state.path[j] + displacement);
                probes.push_back(state.path[j] - displacement);
            }
            if (!probes.empty()) {
                const auto measured = potential.searchHessians(probes);
                hessians += probes.size();
                require(measured.size() == probes.size(),
                        "Search Hessian probe batch shape differs");
                for (const auto& value: measured)
                    require(value.rows() == d && value.cols() == d &&
                                value.allFinite() &&
                                (value - value.transpose()).norm() <=
                                    1e-12 * std::max(1., value.norm()),
                            "Finite symmetric search Hessian probes required");
                for (std::size_t slot = 0; slot < active.size(); ++slot) {
                    const auto j = active[slot];
                    const M response =
                        norms[j] *
                        (measured[2 * slot] - measured[2 * slot + 1]) /
                        (2 * epsilon);
                    thirdContractions[j] =
                        .5 * (response + response.transpose());
                    require(thirdContractions[j].allFinite(),
                            "Finite search third contraction required");
                }
            }
        }
        const auto quadratic = evaluateArcTailForceGradient(
            action, state.path, state.native, state.arcDuration,
            state.forceGradient, curvature, thirdContractions);
        ArcTailNewtonStep step;
        try {
            step =
                solveArcTailNewton(quadratic, constraints.normals,
                                   constraints.target - coordinate(state.path));
        } catch (const std::exception& error) {
            state.failure = error.what();
            break;
        }
        double maximum = 0;
        for (const auto& value: step.displacement)
            maximum = std::max(maximum, value.norm());
        double scale =
            maximum > options.maximumStep ? options.maximumStep / maximum : 1.;
        if (step.durationDisplacement != 0)
            scale = std::min(scale, options.maximumDurationFraction *
                                        std::min(state.arcDuration,
                                                 period - state.arcDuration) /
                                        std::abs(step.durationDisplacement));
        bool accepted = false;
        for (std::size_t trial = 0; trial < options.maximumBacktracks;
             ++trial, scale *= .5) {
            auto candidate = state.path;
            for (std::size_t j = 0; j < n; ++j)
                candidate[j] += scale * step.displacement[j];
            enforce(candidate);
            auto next =
                measure(candidate,
                        state.arcDuration + scale * step.durationDisplacement);
            if (merit(next, state.arcDuration) <
                merit(state, state.arcDuration)) {
                next.acceptedSteps = state.acceptedSteps + 1;
                state = std::move(next);
                accepted = true;
                if (retain) retain(state);
                break;
            }
        }
        if (!accepted) {
            state.failure =
                "Arc-tail native residual does not decrease along the joint "
                "step";
            break;
        }
    }
    if (!state.converged && state.failure.empty())
        state.failure = "Maximum arc-tail iterations reached";
    state.evaluations = evaluations;
    state.batchEvaluations = batches;
    state.searchHessianEvaluations = hessians;
    state.physicalHessianActionEvaluations = physicalActions;
    return state;
}
}  // namespace gpr::quantum
