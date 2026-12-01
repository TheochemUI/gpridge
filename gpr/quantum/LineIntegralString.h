// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "LineIntegralNEB.h"

namespace gpr::quantum {

inline std::vector<Eigen::VectorXd> reparameterizeLineIntegralString(
    const std::vector<Eigen::VectorXd>& path)
{
    if (path.size() < 3 || path.front().size() < 1)
        throw std::invalid_argument(
            "A line-integral string requires at least three nodes");
    std::vector<double> arc(path.size(), 0.);
    for (std::size_t j = 0; j < path.size(); ++j) {
        if (path[j].size() != path.front().size() || !path[j].allFinite())
            throw std::invalid_argument(
                "Finite matching line-integral string coordinates required");
        if (j) {
            const double length = (path[j] - path[j - 1]).norm();
            if (!(length > 0.) || !std::isfinite(length))
                throw std::invalid_argument(
                    "Distinct adjacent line-integral string nodes required");
            arc[j] = arc[j - 1] + length;
            if (!std::isfinite(arc[j]))
                throw std::overflow_error(
                    "Line-integral string length overflowed");
        }
    }
    const double total = arc.back();
    if (!(total > 0.) || !std::isfinite(total))
        throw std::invalid_argument(
            "A finite nonzero string length is required");
    std::vector<Eigen::VectorXd> result(path.size());
    result.front() = path.front();
    result.back() = path.back();
    std::size_t segment = 0;
    for (std::size_t j = 1; j + 1 < path.size(); ++j) {
        const double target = total * double(j) / double(path.size() - 1);
        while (segment + 1 < arc.size() - 1 && arc[segment + 1] < target)
            ++segment;
        const double fraction =
            (target - arc[segment]) / (arc[segment + 1] - arc[segment]);
        result[j] =
            path[segment] + fraction * (path[segment + 1] - path[segment]);
    }
    return result;
}

inline std::vector<Eigen::VectorXd> lineIntegralStringActionForces(
    const std::vector<Eigen::VectorXd>& q,
    const std::vector<PotentialEvaluation>& values, double energy, double hbar,
    LineIntegralAction action)
{
    const std::size_t n = q.size();
    std::vector<Eigen::VectorXd> force(n,
                                       Eigen::VectorXd::Zero(q.front().size()));
    if (action == LineIntegralAction::LinearPotential) {
        auto contourValues = values;
        contourValues.front().energy = energy;
        contourValues.back().energy = energy;
        const auto exact = evaluateJacobiPath(q, contourValues, energy);
        for (std::size_t j = 1; j + 1 < n; ++j)
            force[j] = -exact.gradient[j] / hbar;
        return force;
    }

    std::vector<double> xi(n, 0.), length(n - 1);
    for (std::size_t j = 1; j + 1 < n; ++j)
        xi[j] = std::sqrt(2. * (values[j].energy - energy)) / hbar;
    for (std::size_t j = 1; j < n; ++j)
        length[j - 1] = (q[j] - q[j - 1]).norm();
    for (std::size_t j = 1; j + 1 < n; ++j) {
        const Eigen::VectorXd left = (q[j] - q[j - 1]) / length[j - 1];
        const Eigen::VectorXd right = (q[j + 1] - q[j]) / length[j];
        force[j] = -.5 * (length[j - 1] + length[j]) / (hbar * hbar * xi[j]) *
                       values[j].gradient -
                   .5 * (xi[j] + xi[j - 1]) * left +
                   .5 * (xi[j + 1] + xi[j]) * right;
    }
    return force;
}

inline LineIntegralNEBState evaluateLineIntegralString(
    const std::vector<Eigen::VectorXd>& q,
    const std::vector<PotentialEvaluation>& values, double energy,
    double spring = 1., double contour = 10., double hbar = 1.,
    LineIntegralAction action = LineIntegralAction::MomentumTrapezoid)
{
    auto state = evaluateLineIntegralNEB(q, values, energy, spring, contour,
                                         hbar, action);
    const auto actionForce =
        lineIntegralStringActionForces(q, values, energy, hbar, action);
    state.maximumForce = 0.;
    for (std::size_t j = 1; j + 1 < q.size(); ++j) {
        const Eigen::VectorXd left = (q[j] - q[j - 1]).normalized();
        const Eigen::VectorXd right = (q[j + 1] - q[j]).normalized();
        Eigen::VectorXd tangent = left + right;
        const double tangentNorm = tangent.norm();
        if (!(tangentNorm > 1e-12) || !std::isfinite(tangentNorm))
            throw std::domain_error(
                "Line-integral string requires a resolved geometric tangent");
        tangent /= tangentNorm;
        state.force[j] = actionForce[j] - actionForce[j].dot(tangent) * tangent;
    }
    for (const std::size_t j: {std::size_t{0}, q.size() - 1}) {
        const auto neighbour = j == 0 ? std::size_t{1} : q.size() - 2;
        const Eigen::VectorXd gradient = values[j].gradient;
        const double norm = gradient.norm();
        if (!(norm > 0.) || !std::isfinite(norm))
            throw std::domain_error(
                "Line-integral string turning point requires a finite normal");
        const Eigen::VectorXd normal = gradient / norm;
        Eigen::VectorXd tangent = q[neighbour] - q[j];
        const double tangentNorm = tangent.norm();
        if (!(tangentNorm > 0.) || !std::isfinite(tangentNorm))
            throw std::domain_error(
                "Line-integral string endpoint requires a finite tangent");
        // A turning point meets the contour along its normal. The spring pull
        // towards the neighbour, projected onto the contour, vanishes only
        // there and keeps its size while the interior converges, so the
        // stopping test sees a misaligned endpoint.
        const Eigen::VectorXd pull = spring * (q[neighbour] - q[j]);
        state.force[j] = pull - pull.dot(normal) * normal -
                         contour * (values[j].energy - energy) * normal;
    }
    for (const auto& force: state.force) {
        if (!force.allFinite())
            throw std::runtime_error("Nonfinite line-integral string force");
        state.maximumForce = std::max(state.maximumForce, force.norm());
    }
    return state;
}

inline bool lineIntegralStringNeedsReparameterization(
    const std::vector<Eigen::VectorXd>& path)
{
    if (path.size() < 3)
        throw std::invalid_argument(
            "A line-integral string requires at least three nodes");
    double total = 0., largestDifference = 0., previous = 0.;
    for (std::size_t j = 1; j < path.size(); ++j) {
        if (path[j].size() != path.front().size() || !path[j].allFinite())
            throw std::invalid_argument(
                "Finite matching line-integral string coordinates required");
        const double length = (path[j] - path[j - 1]).norm();
        if (!(length > 0.) || !std::isfinite(length))
            throw std::invalid_argument(
                "Distinct adjacent line-integral string nodes required");
        total += length;
        if (!std::isfinite(total))
            throw std::overflow_error("Line-integral string length overflowed");
        if (j > 1)
            largestDifference =
                std::max(largestDifference, std::abs(length - previous));
        previous = length;
    }
    return largestDifference > total / (10. * double(path.size() - 1));
}

inline LineIntegralNEBResult optimizeLineIntegralString(
    const std::vector<Eigen::VectorXd>& initial,
    const LineIntegralNEBBatch& potential,
    const LineIntegralNEBOptions& options = {},
    const std::function<void(const LineIntegralNEBResult&)>& retain = {},
    LineIntegralFIREState* fireState = nullptr)
{
    if (!potential || initial.size() < 3 || !(options.timeStep > 0.) ||
        !(options.maximumTimeStep >= options.timeStep) ||
        !(options.maximumStep > 0.) || !(options.forceTolerance > 0.) ||
        !(options.energyTolerance > 0.) ||
        !(options.initialMixing >= 0. && options.initialMixing <= 1.) ||
        !(options.minimumTimeStep >= 0. &&
          options.minimumTimeStep <= options.timeStep) ||
        !std::isfinite(options.initialMixing) ||
        !std::isfinite(options.minimumTimeStep) ||
        !std::isfinite(options.maximumTimeStep) ||
        !std::isfinite(options.maximumStep) ||
        !std::isfinite(options.forceTolerance) ||
        !std::isfinite(options.energyTolerance))
        throw std::invalid_argument(
            "Finite positive LI-String search controls required");
    LineIntegralNEBResult result;
    result.path = initial;
    auto evaluate = [&](const auto& path) {
        ++result.batchEvaluations;
        result.evaluations += path.size();
        return potential(path);
    };
    auto state = [&](const auto& path, const auto& values) {
        return evaluateLineIntegralString(path, values, options.energy,
                                          options.spring, options.contour,
                                          options.hbar, options.action);
    };
    result.native = evaluate(result.path);
    result.state = state(result.path, result.native);
    auto force = result.state.force;
    std::vector<Eigen::VectorXd> velocity(
        initial.size(), Eigen::VectorXd::Zero(initial.front().size()));
    double dt = options.timeStep, alpha = options.initialMixing;
    std::size_t positive = 0;
    if (fireState && fireState->initialized) {
        if (fireState->velocity.size() != initial.size() ||
            !(fireState->timeStep > 0.) ||
            !std::isfinite(fireState->timeStep) ||
            !(fireState->mixing >= 0. && fireState->mixing <= 1.) ||
            !std::isfinite(fireState->mixing))
            throw std::invalid_argument(
                "Finite matching LI-String FIRE state required");
        for (std::size_t j = 0; j < initial.size(); ++j)
            if (fireState->velocity[j].size() != initial.front().size() ||
                !fireState->velocity[j].allFinite())
                throw std::invalid_argument(
                    "Matching finite LI-String FIRE velocities required");
        velocity = fireState->velocity;
        dt = std::min(fireState->timeStep, options.maximumTimeStep);
        if (options.minimumTimeStep > 0.)
            dt = std::max(dt, options.minimumTimeStep);
        alpha = fireState->mixing;
        positive = fireState->positiveSteps;
    }
    auto saveFireState = [&] {
        if (!fireState) return;
        fireState->velocity = velocity;
        fireState->timeStep = dt;
        fireState->mixing = alpha;
        fireState->positiveSteps = positive;
        fireState->initialized = true;
    };
    for (std::size_t iteration = 0; iteration <= options.maximumIterations;
         ++iteration) {
        result.iterations = iteration;
        if (retain) retain(result);
        if (result.state.maximumForce < options.forceTolerance &&
            result.state.endpointEnergyError < options.energyTolerance) {
            auto equalArc = reparameterizeLineIntegralString(result.path);
            double redistribution = 0.;
            double pathScale = 1.;
            for (std::size_t j = 0; j < equalArc.size(); ++j) {
                redistribution = std::max(
                    redistribution, (equalArc[j] - result.path[j]).norm());
                pathScale = std::max(pathScale, result.path[j].norm());
            }
            if (redistribution >
                64. * std::numeric_limits<double>::epsilon() * pathScale) {
                result.path = std::move(equalArc);
                result.native = evaluate(result.path);
                result.state = state(result.path, result.native);
                force = result.state.force;
                positive = 0;
                for (auto& v: velocity)
                    v.setZero();
                continue;
            }
            if (!result.state.turningOrientationsQualified) {
                result.failure =
                    "LI-String turning orientation does not enter the "
                    "forbidden region";
                saveFireState();
                return result;
            }
            result.converged = true;
            saveFireState();
            return result;
        }
        if (iteration == options.maximumIterations) break;
        std::vector<Eigen::VectorXd> step(initial.size()),
            trial(initial.size());
        double largest = 0.;
        for (std::size_t j = 0; j < trial.size(); ++j) {
            step[j] = dt * velocity[j] + .5 * dt * dt * force[j];
            largest = std::max(largest, step[j].norm());
        }
        const double scale =
            largest > options.maximumStep ? options.maximumStep / largest : 1.;
        double fraction = scale;
        bool accepted = false, reparameterized = false;
        std::vector<PotentialEvaluation> next;
        LineIntegralNEBState nextState;
        for (int backtrack = 0; backtrack < 24; ++backtrack) {
            for (std::size_t j = 0; j < trial.size(); ++j)
                trial[j] = result.path[j] + fraction * step[j];
            try {
                const bool needsReparameterization =
                    lineIntegralStringNeedsReparameterization(trial);
                if (needsReparameterization)
                    trial = reparameterizeLineIntegralString(trial);
                next = evaluate(trial);
                nextState = state(trial, next);
                reparameterized = needsReparameterization;
                accepted = true;
                break;
            } catch (const std::domain_error&) {
                fraction *= .5;
            }
        }
        if (!accepted) {
            result.failure =
                "No admissible LI-String step in the forbidden region";
            saveFireState();
            return result;
        }
        auto nextForce = nextState.force;
        double power = 0., vv = 0., ff = 0.;
        for (std::size_t j = 0; j < trial.size(); ++j) {
            velocity[j] += .5 * dt * (force[j] + nextForce[j]);
            power += velocity[j].dot(nextForce[j]);
            vv += velocity[j].squaredNorm();
            ff += nextForce[j].squaredNorm();
        }
        if (reparameterized) {
            positive = 0;
            alpha = .1;
            for (auto& v: velocity)
                v.setZero();
        } else if (power > 0. && fraction == scale) {
            ++positive;
            if (ff > 0.)
                for (std::size_t j = 0; j < trial.size(); ++j)
                    velocity[j] = (1. - alpha) * velocity[j] +
                                  alpha * std::sqrt(vv / ff) * nextForce[j];
            if (positive > 5) {
                dt = std::min(dt * 1.1, options.maximumTimeStep);
                alpha *= .99;
            }
        } else {
            positive = 0;
            dt = options.minimumTimeStep > 0.
                     ? std::max(options.minimumTimeStep, dt * .5)
                     : dt * .5;
            alpha = options.initialMixing;
            for (auto& v: velocity)
                v.setZero();
        }
        result.path = std::move(trial);
        result.native = std::move(next);
        result.state = std::move(nextState);
        force = std::move(nextForce);
        if (!(dt > std::numeric_limits<double>::epsilon())) {
            result.failure = "LI-String time step underflows";
            saveFireState();
            return result;
        }
    }
    result.failure = "LI-String iteration limit";
    saveFireState();
    return result;
}
}  // namespace gpr::quantum
