// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "JacobiAction.h"
#include "PotentialPath.h"

namespace gpr::quantum {
// Asgeirsson, Arnaldsson and Jonsson, JCP 148, 102334 (2018), Eqs. 10-22.
// Coordinates, gradients and spring constants use the mass-weighted metric.
struct LineIntegralNEBState {
    std::vector<Eigen::VectorXd> force;
    std::vector<Eigen::VectorXd> actionForce;
    double abbreviatedAction{}, maximumForce{}, endpointEnergyError{},
        transverseForceSum{};
    bool turningOrientationsQualified{};
};
namespace detail {
inline Eigen::VectorXd lineIntegralUnitTangent(
    const std::vector<Eigen::VectorXd>& q,
    const std::vector<PotentialEvaluation>& values, std::size_t j)
{
    const double lower = values[j - 1].energy, current = values[j].energy,
                 upper = values[j + 1].energy;
    Eigen::VectorXd tangent;
    if (upper > current && current > lower)
        tangent = q[j + 1] - q[j];
    else if (upper < current && current < lower)
        tangent = q[j] - q[j - 1];
    else {
        const double largest =
            std::max(std::abs(upper - current), std::abs(lower - current));
        const double smallest =
            std::min(std::abs(upper - current), std::abs(lower - current));
        if (largest == 0)
            tangent = q[j + 1] - q[j - 1];
        else if (upper > lower)
            tangent =
                (q[j + 1] - q[j]) + (smallest / largest) * (q[j] - q[j - 1]);
        else
            tangent =
                (smallest / largest) * (q[j + 1] - q[j]) + (q[j] - q[j - 1]);
    }
    const double norm = tangent.norm();
    if (!(norm > 0) || !std::isfinite(norm))
        throw std::domain_error("A finite nonzero LI-NEB tangent is required");
    return tangent / norm;
}
inline std::vector<Eigen::VectorXd> lineIntegralENOTangents(
    const std::vector<Eigen::VectorXd>& q,
    const std::vector<PotentialEvaluation>& values, std::size_t order = 3)
{
    const std::size_t n = q.size();
    order = std::min(order, n - 1);
    if (order < 1)
        return std::vector<Eigen::VectorXd>(
            n, Eigen::VectorXd::Zero(q.front().size()));
    std::vector<double> alpha(n, 0.);
    for (std::size_t i = 1; i < n; ++i)
        alpha[i] = alpha[i - 1] + (q[i] - q[i - 1]).norm();
    if (!(alpha.back() > 0) || !std::isfinite(alpha.back()))
        throw std::domain_error(
            "ENO tangent requires a finite nonzero path length");
    for (double& x: alpha)
        x /= alpha.back();
    std::vector<std::vector<Eigen::VectorXd>> dd(
        order + 1, std::vector<Eigen::VectorXd>(
                       n, Eigen::VectorXd::Zero(q.front().size())));
    dd[0] = q;
    for (std::size_t l = 1; l <= order; ++l)
        for (std::size_t i = 0; i + l < n; ++i) {
            const double spacing = alpha[i + l] - alpha[i];
            if (!(spacing > 0) || !std::isfinite(spacing))
                throw std::domain_error("ENO tangent spacing is not positive");
            dd[l][i] = (dd[l - 1][i + 1] - dd[l - 1][i]) / spacing;
        }
    std::vector<Eigen::VectorXd> intervalDerivative(
        n, Eigen::VectorXd::Zero(q.front().size()));
    for (std::size_t i = 0; i + 1 < n; ++i) {
        std::vector<Eigen::VectorXd> coefficient(
            order + 1, Eigen::VectorXd::Zero(q.front().size()));
        coefficient[0] = q[i] - alpha[i] * dd[1][i];
        coefficient[1] = dd[1][i];
        std::size_t k = i;
        for (std::size_t l = 2; l <= order; ++l) {
            const auto a = dd[l][k];
            Eigen::VectorXd c;
            std::size_t next = k;
            if (k == 0)
                c = a;
            else if (k + l > n - 1) {
                c = dd[l][k - 1];
                next = k - 1;
            } else {
                const auto b = dd[l][k - 1];
                if (a.norm() > b.norm()) {
                    c = b;
                    next = k - 1;
                } else
                    c = a;
            }
            std::vector<double> product{1.};
            for (std::size_t m = k; m < k + l; ++m) {
                std::vector<double> expanded(product.size() + 1, 0.);
                for (std::size_t p = 0; p < product.size(); ++p) {
                    expanded[p] -= alpha[m] * product[p];
                    expanded[p + 1] += product[p];
                }
                product = std::move(expanded);
            }
            for (std::size_t p = 0; p < product.size(); ++p)
                coefficient[p] += product[p] * c;
            k = next;
        }
        Eigen::VectorXd derivative = Eigen::VectorXd::Zero(q.front().size());
        double power = 1.;
        for (std::size_t p = 1; p < coefficient.size(); ++p) {
            derivative += double(p) * power * coefficient[p];
            power *= alpha[i];
        }
        intervalDerivative[i] = derivative;
    }
    intervalDerivative.back() = intervalDerivative[n - 2];
    auto tangent = intervalDerivative;
    for (std::size_t j = 1; j + 1 < n; ++j) {
        const auto d1 = intervalDerivative[j - 1], d2 = intervalDerivative[j];
        Eigen::VectorXd selected;
        const double before = values[j - 1].energy, current = values[j].energy,
                     after = values[j + 1].energy;
        if (after < current && current < before)
            selected = d1;
        else if (before <= current && current <= after)
            selected = d2;
        else {
            const double largest =
                std::max(std::abs(after - current), std::abs(before - current));
            const double smallest =
                std::min(std::abs(after - current), std::abs(before - current));
            if (largest == 0)
                selected = d1 + d2;
            else if (after >= before)
                selected = d2 * largest + d1 * smallest;
            else
                selected = d2 * smallest + d1 * largest;
        }
        const double norm = selected.norm();
        if (!(norm > 0) || !std::isfinite(norm))
            throw std::domain_error("ENO tangent is singular");
        tangent[j] = selected / norm;
    }
    return tangent;
}
}  // namespace detail
enum class LineIntegralAction { MomentumTrapezoid, LinearPotential };
inline LineIntegralNEBState evaluateLineIntegralNEB(
    const std::vector<Eigen::VectorXd>& q,
    const std::vector<PotentialEvaluation>& values, double energy,
    double spring = 1., double contour = 10., double hbar = 1.,
    LineIntegralAction action = LineIntegralAction::MomentumTrapezoid,
    bool jctcCompatible = false, double contourRight = 0.,
    double actionForceCutoff = 1e-4)
{
    if (action != LineIntegralAction::MomentumTrapezoid &&
        action != LineIntegralAction::LinearPotential)
        throw std::invalid_argument("Unknown LI-NEB action quadrature");
    if (jctcCompatible && action != LineIntegralAction::MomentumTrapezoid)
        throw std::invalid_argument(
            "JCTC LI-NEB requires momentum-trapezoid action");
    const std::size_t n = q.size();
    if (n < 3 || values.size() != n || q.front().size() < 1 ||
        !std::isfinite(energy) || !(spring > 0) || !(contour > 0) ||
        !(hbar > 0) || !std::isfinite(spring) || !std::isfinite(contour) ||
        !std::isfinite(hbar))
        throw std::invalid_argument(
            "Finite LI-NEB parameters and at least three matching images "
            "required");
    std::vector<double> xi(n), length(n - 1);
    for (std::size_t j = 0; j < n; ++j) {
        if (q[j].size() != q.front().size() ||
            values[j].gradient.size() != q.front().size() ||
            !q[j].allFinite() || !values[j].gradient.allFinite() ||
            !std::isfinite(values[j].energy))
            throw std::invalid_argument(
                "Finite matching mass-coordinate energies and gradients "
                "required");
        if (j && j + 1 < n && !jctcCompatible) {
            if (!(values[j].energy > energy))
                throw std::domain_error(
                    "Interior LI-NEB image leaves the forbidden region");
        }
        xi[j] = std::sqrt(2 * std::max(0., values[j].energy - energy)) / hbar;
        if (j) {
            length[j - 1] = (q[j] - q[j - 1]).norm();
            if (!(length[j - 1] > 0) || !std::isfinite(length[j - 1]))
                throw std::domain_error(
                    "Distinct finite adjacent LI-NEB images required");
        }
    }
    LineIntegralNEBState out;
    out.turningOrientationsQualified = true;
    out.force.resize(n);
    out.actionForce.assign(n, Eigen::VectorXd::Zero(q.front().size()));
    JacobiPathEvaluation exact;
    if (action == LineIntegralAction::LinearPotential) {
        auto contourValues = values;
        contourValues.front().energy = energy;
        contourValues.back().energy = energy;
        exact = evaluateJacobiPath(q, contourValues, energy);
        out.abbreviatedAction = exact.action;
    } else {
        for (std::size_t j = 0; j + 1 < n; ++j)
            out.abbreviatedAction +=
                .5 * hbar * (xi[j] + xi[j + 1]) * length[j];
    }
    const auto tangents = jctcCompatible
                              ? detail::lineIntegralENOTangents(q, values)
                              : std::vector<Eigen::VectorXd>{};
    for (std::size_t j = 1; j + 1 < n; ++j) {
        const Eigen::VectorXd left = (q[j] - q[j - 1]) / length[j - 1];
        const Eigen::VectorXd right = (q[j + 1] - q[j]) / length[j];
        const Eigen::VectorXd tangent =
            jctcCompatible ? tangents[j]
                           : detail::lineIntegralUnitTangent(q, values, j);
        Eigen::VectorXd actionForce;
        if (action == LineIntegralAction::LinearPotential)
            actionForce = -exact.gradient[j] / hbar;
        else {
            const double gap = values[j].energy - energy;
            Eigen::VectorXd potentialForce =
                Eigen::VectorXd::Zero(q.front().size());
            if (!jctcCompatible || gap >= actionForceCutoff) {
                if (!(xi[j] > 0) || !std::isfinite(xi[j]))
                    throw std::domain_error(
                        "LI-NEB momentum weight is not positive");
                potentialForce = -.5 * (length[j - 1] + length[j]) /
                                 (hbar * hbar * xi[j]) * values[j].gradient;
                if (!potentialForce.allFinite())
                    throw std::domain_error("Nonfinite LI-NEB action force");
            }
            actionForce = potentialForce - .5 * (xi[j] + xi[j - 1]) * left +
                          .5 * (xi[j + 1] + xi[j]) * right;
        }
        out.actionForce[j] = actionForce;
    }
    std::vector<Eigen::VectorXd> smoothed = out.actionForce;
    if (jctcCompatible) {
        std::vector<double> amplitude(n, 0.);
        for (std::size_t j = 1; j + 1 < n; ++j)
            amplitude[j] = out.actionForce[j].norm();
        for (std::size_t j = 1; j + 1 < n; ++j) {
            const std::size_t first = j > 1 ? j - 1 : 1,
                              last = std::min(j + 1, n - 2);
            double mean = 0.;
            for (std::size_t k = first; k <= last; ++k)
                mean += amplitude[k];
            mean /= double(last - first + 1);
            if (amplitude[j] > 0)
                smoothed[j] *= mean / amplitude[j];
            else
                smoothed[j].setZero();
            const Eigen::VectorXd tangent = tangents[j];
            const Eigen::VectorXd rawTransverse =
                out.actionForce[j] - out.actionForce[j].dot(tangent) * tangent;
            out.transverseForceSum += rawTransverse.norm();
            out.force[j] = smoothed[j] - smoothed[j].dot(tangent) * tangent +
                           spring * (length[j] - length[j - 1]) * tangent;
        }
    } else {
        for (std::size_t j = 1; j + 1 < n; ++j) {
            const Eigen::VectorXd tangent =
                detail::lineIntegralUnitTangent(q, values, j);
            const Eigen::VectorXd raw = out.actionForce[j];
            out.force[j] = raw - raw.dot(tangent) * tangent +
                           spring * (length[j] - length[j - 1]) * tangent;
            out.transverseForceSum += (raw - raw.dot(tangent) * tangent).norm();
        }
    }
    for (const std::size_t j: {std::size_t(0), n - 1}) {
        const double norm = values[j].gradient.norm();
        if (!(norm > 0))
            throw std::domain_error(
                "Turning contour requires a nonzero endpoint gradient");
        const Eigen::VectorXd normal = values[j].gradient / norm;
        const std::size_t adjacent = j == 0 ? 1 : n - 2;
        const Eigen::VectorXd direction =
            (q[adjacent] - q[j]) / (q[adjacent] - q[j]).norm();
        Eigen::VectorXd pull;
        if (jctcCompatible) {
            pull = direction * smoothed[adjacent].norm();
        } else
            pull = spring * (q[j == 0 ? 1 : n - 2] - q[j]);
        out.turningOrientationsQualified =
            out.turningOrientationsQualified && normal.dot(direction) > 0;
        // Knarr's contour endpoint uses force/|force|, hence this minus sign
        // with the positive energy gradient drives V towards E on either side.
        const double endpointContour =
            j == 0 || contourRight == 0. ? contour : contourRight;
        out.force[j] = pull - pull.dot(normal) * normal -
                       endpointContour * (values[j].energy - energy) * normal;
        out.endpointEnergyError = std::max(out.endpointEnergyError,
                                           std::abs(values[j].energy - energy));
    }
    for (const auto& f: out.force) {
        if (!f.allFinite()) throw std::domain_error("Nonfinite LI-NEB force");
        out.maximumForce = std::max(out.maximumForce, f.norm());
    }
    return out;
}

struct LineIntegralNEBOptions {
    double energy{}, hbar{1}, spring{1}, contour{10}, contourRight{};
    double actionForceCutoff{1e-4}, endpointEnergyConvergeValue{1e-3};
    double endpointGradientTolerance{1e-3}, transverseForceSumTolerance{5e-3};
    double springForceFloor{5e-3};
    double forceTolerance{1e-7}, energyTolerance{1e-9};
    double timeStep{.01}, maximumTimeStep{.1}, maximumStep{.05};
    double initialMixing{.1}, minimumTimeStep{};
    std::size_t constraintUpdateInterval{20};
    std::size_t maximumIterations{20000};
    bool geometricPreconditioning{false};
    bool jctcCompatible{false};
    LineIntegralAction action{LineIntegralAction::MomentumTrapezoid};
};
// This positive normal/tangent metric changes search dynamics while preserving
// the raw LI-NEB fixed points and all native convergence diagnostics.
inline std::vector<Eigen::VectorXd> lineIntegralSearchForces(
    const std::vector<Eigen::VectorXd>& q,
    const std::vector<PotentialEvaluation>& values,
    const LineIntegralNEBState& state, const LineIntegralNEBOptions& options)
{
    if (q.size() < 3 || values.size() != q.size() ||
        state.force.size() != q.size())
        throw std::invalid_argument(
            "Matching LI-NEB search force nodes required");
    const auto dimension = q.front().size();
    for (std::size_t j = 0; j < q.size(); ++j)
        if (dimension < 1 || q[j].size() != dimension ||
            state.force[j].size() != dimension || !q[j].allFinite() ||
            !state.force[j].allFinite() || !std::isfinite(values[j].energy))
            throw std::invalid_argument(
                "Finite matching LI-NEB search vectors required");
    auto result = state.force;
    if (!options.geometricPreconditioning) return result;
    if (!(options.hbar > 0) || !std::isfinite(options.hbar) ||
        !std::isfinite(options.energy))
        throw std::invalid_argument(
            "Finite positive LI-NEB search units required");
    for (std::size_t j = 1; j + 1 < q.size(); ++j) {
        const double length =
            .5 * ((q[j] - q[j - 1]).norm() + (q[j + 1] - q[j]).norm());
        const double gap = values[j].energy - options.energy;
        if (!(gap > 0) || !std::isfinite(gap) || !(length > 0) ||
            !std::isfinite(length))
            throw std::domain_error(
                "A resolved positive LI-NEB normal search scale is required");
        const double scale = options.hbar * std::sqrt(2 * gap) / length;
        if (!(scale > 0) || !std::isfinite(scale))
            throw std::domain_error(
                "A resolved positive LI-NEB normal search scale is required");
        const Eigen::VectorXd tangent =
            detail::lineIntegralUnitTangent(q, values, j);
        const Eigen::VectorXd parallel = tangent.dot(state.force[j]) * tangent;
        result[j] = scale * (state.force[j] - parallel) + parallel;
        if (!result[j].allFinite())
            throw std::domain_error(
                "Nonfinite geometrically conditioned LI-NEB search force");
    }
    return result;
}
struct LineIntegralNEBResult {
    std::vector<Eigen::VectorXd> path;
    std::vector<PotentialEvaluation> native;
    LineIntegralNEBState state;
    std::size_t iterations{}, evaluations{}, batchEvaluations{};
    bool converged{}, trustRegionExit{};
    std::string failure;
};
struct LineIntegralFIREState {
    std::vector<Eigen::VectorXd> velocity;
    double timeStep{}, mixing{}, spring{}, contourLeft{}, contourRight{};
    std::size_t positiveSteps{}, negativeSteps{}, steps{};
    bool initialized{}, constraintsInitialized{};
};
using LineIntegralNEBBatch = std::function<std::vector<PotentialEvaluation>(
    const std::vector<Eigen::VectorXd>&)>;
struct LineIntegralFeasibilityResult {
    std::size_t batchEvaluations{}, pointEvaluations{};
    bool feasible{};
};
// Native normal corrections restore trial interiors that cross V=E.
// Only moved points are evaluated; every retained value belongs to its node.
inline LineIntegralFeasibilityResult restoreLineIntegralInterior(
    std::vector<Eigen::VectorXd>& trial,
    std::vector<PotentialEvaluation>& values,
    const std::vector<PotentialEvaluation>& source,
    const LineIntegralNEBOptions& options, const LineIntegralNEBBatch& native,
    std::size_t maximumCorrections = 4)
{
    if (trial.size() < 3 || values.size() != trial.size() ||
        source.size() != trial.size() || !native ||
        !(options.maximumStep > 0) || !std::isfinite(options.maximumStep) ||
        !(options.energyTolerance > 0) ||
        !std::isfinite(options.energyTolerance) ||
        !std::isfinite(options.energy))
        throw std::invalid_argument(
            "Matching native LI-NEB trial, source and finite restoration "
            "controls required");
    LineIntegralFeasibilityResult result;
    for (std::size_t iteration = 0; iteration <= maximumCorrections;
         ++iteration) {
        std::vector<Eigen::VectorXd> probes;
        std::vector<std::size_t> indices;
        for (std::size_t j = 1; j + 1 < trial.size(); ++j) {
            if (!(source[j].energy > options.energy) ||
                !std::isfinite(source[j].energy) ||
                !std::isfinite(values[j].energy) ||
                values[j].gradient.size() != trial[j].size() ||
                !values[j].gradient.allFinite() || !trial[j].allFinite())
                throw std::invalid_argument(
                    "Finite native interiors and a feasible source required");
            if (values[j].energy > options.energy) continue;
            if (iteration == maximumCorrections) return result;
            const double norm2 = values[j].gradient.squaredNorm();
            if (!(norm2 > 0) || !std::isfinite(norm2)) return result;
            const double margin =
                std::max(4 * options.energyTolerance,
                         .1 * (source[j].energy - options.energy));
            Eigen::VectorXd step =
                ((options.energy + margin - values[j].energy) / norm2) *
                values[j].gradient;
            const double length = step.norm();
            if (!std::isfinite(length)) return result;
            if (length > options.maximumStep)
                step *= options.maximumStep / length;
            probes.push_back(trial[j] + step);
            indices.push_back(j);
        }
        if (indices.empty()) {
            result.feasible = true;
            return result;
        }
        const auto returned = native(probes);
        ++result.batchEvaluations;
        result.pointEvaluations += probes.size();
        if (returned.size() != probes.size())
            throw std::runtime_error(
                "Native interior correction batch shape differs");
        for (std::size_t k = 0; k < indices.size(); ++k)
            if (!std::isfinite(returned[k].energy) ||
                returned[k].gradient.size() != probes[k].size() ||
                !returned[k].gradient.allFinite())
                throw std::runtime_error(
                    "Native interior correction has no finite matching return");
        for (std::size_t k = 0; k < indices.size(); ++k) {
            trial[indices[k]] = probes[k];
            values[indices[k]] = returned[k];
        }
    }
    return result;
}
inline LineIntegralNEBResult optimizeLineIntegralNEB(
    const std::vector<Eigen::VectorXd>& initial,
    const LineIntegralNEBBatch& potential,
    const LineIntegralNEBOptions& options = {},
    const std::function<void(const LineIntegralNEBResult&)>& retain = {},
    LineIntegralFIREState* fireState = nullptr,
    const std::function<bool(const std::vector<Eigen::VectorXd>&)>& earlyStop =
        {})
{
    if (!potential || initial.size() < 3 || !(options.timeStep > 0) ||
        !(options.maximumTimeStep >= options.timeStep) ||
        !(options.maximumStep > 0) || !(options.forceTolerance > 0) ||
        !(options.energyTolerance > 0) ||
        !(options.initialMixing >= 0 && options.initialMixing <= 1) ||
        !(options.minimumTimeStep >= 0 &&
          options.minimumTimeStep <= options.timeStep) ||
        !std::isfinite(options.initialMixing) ||
        !std::isfinite(options.minimumTimeStep) ||
        !std::isfinite(options.maximumTimeStep) ||
        !std::isfinite(options.maximumStep) ||
        !std::isfinite(options.forceTolerance) ||
        !std::isfinite(options.energyTolerance) ||
        !(options.actionForceCutoff >= 0) ||
        !std::isfinite(options.actionForceCutoff) ||
        !(options.endpointEnergyConvergeValue > 0) ||
        !std::isfinite(options.endpointEnergyConvergeValue) ||
        !(options.endpointGradientTolerance > 0) ||
        !std::isfinite(options.endpointGradientTolerance) ||
        !(options.transverseForceSumTolerance > 0) ||
        !std::isfinite(options.transverseForceSumTolerance) ||
        !(options.springForceFloor > 0) ||
        !std::isfinite(options.springForceFloor) ||
        !options.constraintUpdateInterval)
        throw std::invalid_argument(
            "Finite positive LI-NEB search controls required");
    LineIntegralNEBResult result;
    result.path = initial;
    auto evaluate = [&](const auto& p) {
        ++result.batchEvaluations;
        result.evaluations += p.size();
        return potential(p);
    };
    LineIntegralNEBOptions active = options;
    auto state = [&](const auto& p, const auto& v) {
        return evaluateLineIntegralNEB(
            p, v, active.energy, active.spring, active.contour, active.hbar,
            active.action, active.jctcCompatible, active.contourRight,
            active.actionForceCutoff);
    };
    std::vector<Eigen::VectorXd> velocity(
        initial.size(), Eigen::VectorXd::Zero(initial.front().size()));
    double dt = options.timeStep, alpha = options.initialMixing;
    std::size_t positive = 0, negative = 0, totalSteps = 0;
    if (fireState && fireState->initialized) {
        if (fireState->velocity.size() != initial.size() ||
            !(fireState->timeStep > 0) || !std::isfinite(fireState->timeStep) ||
            !(fireState->mixing >= 0 && fireState->mixing <= 1) ||
            !std::isfinite(fireState->mixing))
            throw std::invalid_argument(
                "Finite matching LI-NEB FIRE state required");
        for (std::size_t j = 0; j < initial.size(); ++j)
            if (fireState->velocity[j].size() != initial.front().size() ||
                !fireState->velocity[j].allFinite())
                throw std::invalid_argument(
                    "Matching finite LI-NEB FIRE velocities required");
        velocity = fireState->velocity;
        dt = std::min(fireState->timeStep, options.maximumTimeStep);
        if (options.minimumTimeStep > 0)
            dt = std::max(dt, options.minimumTimeStep);
        alpha = fireState->mixing;
        positive = fireState->positiveSteps;
        negative = fireState->negativeSteps;
        totalSteps = fireState->steps;
        if (options.jctcCompatible && fireState->constraintsInitialized) {
            active.spring = fireState->spring;
            active.contour = fireState->contourLeft;
            active.contourRight = fireState->contourRight;
        }
    }
    auto saveFireState = [&] {
        if (!fireState) return;
        fireState->velocity = velocity;
        fireState->timeStep = dt;
        fireState->mixing = alpha;
        fireState->positiveSteps = positive;
        fireState->negativeSteps = negative;
        fireState->steps = totalSteps;
        fireState->spring = active.spring;
        fireState->contourLeft = active.contour;
        fireState->contourRight = active.contourRight;
        fireState->constraintsInitialized = options.jctcCompatible;
        fireState->initialized = true;
    };
    result.native = evaluate(result.path);
    result.state = state(result.path, result.native);
    auto adaptJctcConstraints = [&] {
        if (!options.jctcCompatible) return;
        double pathLength = 0.;
        for (std::size_t j = 1; j < result.path.size(); ++j)
            pathLength += (result.path[j] - result.path[j - 1]).norm();
        double averageActionForce = 0.;
        for (std::size_t j = 1; j + 1 < result.state.actionForce.size(); ++j)
            averageActionForce += result.state.actionForce[j].norm();
        averageActionForce /= double(result.state.actionForce.size() - 2);
        averageActionForce =
            std::max(averageActionForce, options.springForceFloor);
        active.spring = averageActionForce /
                        (pathLength / (10. * double(result.path.size())));
        auto endpointKappa = [&](std::size_t j) {
            const double maxForce =
                std::max(1e-3, result.native[j].gradient.cwiseAbs().maxCoeff());
            double kappa = .2 / (maxForce * dt * dt);
            if (std::abs(result.native[j].energy - options.energy) <
                options.endpointEnergyConvergeValue) {
                const double cap = .2 * options.endpointGradientTolerance /
                                   options.endpointEnergyConvergeValue;
                kappa = std::min(kappa, cap);
            }
            return kappa;
        };
        active.contour = endpointKappa(0);
        active.contourRight = endpointKappa(result.path.size() - 1);
    };
    auto searchForce = lineIntegralSearchForces(result.path, result.native,
                                                result.state, active);
    const bool storedConstraints = fireState && fireState->initialized &&
                                   fireState->constraintsInitialized &&
                                   options.jctcCompatible;
    if (!storedConstraints) adaptJctcConstraints();
    result.state = state(result.path, result.native);
    searchForce = lineIntegralSearchForces(result.path, result.native,
                                           result.state, active);
    for (std::size_t iteration = 0; iteration <= options.maximumIterations;
         ++iteration) {
        result.iterations = iteration;
        if (retain) retain(result);
        const bool forceCriteria =
            result.state.maximumForce < options.forceTolerance &&
            (!options.jctcCompatible ||
             result.state.transverseForceSum <
                 options.transverseForceSumTolerance);
        const bool contourCriteria =
            options.jctcCompatible ||
            result.state.endpointEnergyError < options.energyTolerance;
        if (earlyStop && earlyStop(result.path)) {
            result.trustRegionExit = true;
            result.failure = "LI-NEB native trust region exited";
            saveFireState();
            return result;
        }
        if (forceCriteria && contourCriteria) {
            if (!result.state.turningOrientationsQualified) {
                result.failure =
                    "LI-NEB turning orientation does not enter the forbidden "
                    "region";
                saveFireState();
                return result;
            }
            result.converged = true;
            saveFireState();
            return result;
        }
        if (iteration == options.maximumIterations) break;
        if (options.jctcCompatible && totalSteps > 0 &&
            totalSteps % options.constraintUpdateInterval == 0) {
            adaptJctcConstraints();
            result.state = state(result.path, result.native);
            searchForce = lineIntegralSearchForces(result.path, result.native,
                                                   result.state, active);
        }
        auto base = result.path;
        auto trial = base;
        std::vector<Eigen::VectorXd> step(initial.size());
        double scale = 1.;
        if (options.jctcCompatible) {
            double power = 0., velocitySquared = 0., forceSquared = 0.;
            for (std::size_t j = 0; j < trial.size(); ++j) {
                power += velocity[j].dot(searchForce[j]);
                velocitySquared += velocity[j].squaredNorm();
                forceSquared += searchForce[j].squaredNorm();
            }
            if (power > 0.) {
                ++positive;
                negative = 0;
                if (positive > 5) {
                    dt = std::min(dt * 1.1, options.maximumTimeStep);
                    alpha *= .99;
                }
            } else {
                positive = 0;
                ++negative;
                if (negative > 100) {
                    result.failure =
                        "LI-NEB FIRE exceeded the uphill-step limit";
                    saveFireState();
                    return result;
                }
                alpha = options.initialMixing;
                for (std::size_t j = 0; j < trial.size(); ++j) {
                    base[j] -= .5 * dt * velocity[j];
                    velocity[j].setZero();
                }
                dt = options.minimumTimeStep > 0
                         ? std::max(dt * .5, options.minimumTimeStep)
                         : dt * .5;
            }
            for (std::size_t j = 0; j < trial.size(); ++j)
                velocity[j] += dt * searchForce[j];
            if (power > 0. && forceSquared > 0.) {
                velocitySquared = 0.;
                for (const auto& v: velocity)
                    velocitySquared += v.squaredNorm();
                const double velocityNorm = std::sqrt(velocitySquared);
                const double forceNorm = std::sqrt(forceSquared);
                for (std::size_t j = 0; j < trial.size(); ++j)
                    velocity[j] =
                        (1. - alpha) * velocity[j] +
                        alpha * velocityNorm / forceNorm * searchForce[j];
            }
            double displacementSquared = 0.;
            bool finiteStep = true;
            for (std::size_t j = 0; j < trial.size(); ++j) {
                step[j] = dt * velocity[j];
                if (!step[j].allFinite())
                    finiteStep = false;
                else
                    displacementSquared += step[j].squaredNorm();
            }
            if (!finiteStep) {
                for (auto& v: velocity)
                    v.setZero();
                result.failure = "Nonfinite LI-NEB displacement";
                saveFireState();
                return result;
            }
            double displacementNorm;
            if (std::isfinite(displacementSquared))
                displacementNorm = std::sqrt(displacementSquared);
            else {
                double peak = 0.;
                for (const auto& s: step)
                    peak = std::max(peak, s.cwiseAbs().maxCoeff());
                double accum = 0.;
                if (peak > 0)
                    for (const auto& s: step)
                        accum += (s / peak).squaredNorm();
                displacementNorm = peak * std::sqrt(accum);
            }
            if (!std::isfinite(displacementNorm)) {
                for (auto& v: velocity)
                    v.setZero();
                result.failure = "Nonfinite LI-NEB displacement";
                saveFireState();
                return result;
            }
            if (displacementNorm > options.maximumStep)
                scale = options.maximumStep / displacementNorm;
        } else {
            double largest = 0.;
            for (std::size_t j = 0; j < trial.size(); ++j) {
                step[j] = dt * velocity[j] + .5 * dt * dt * searchForce[j];
                if (!step[j].allFinite()) {
                    for (auto& v: velocity)
                        v.setZero();
                    result.failure = "Nonfinite LI-NEB displacement";
                    saveFireState();
                    return result;
                }
                double length = step[j].norm();
                if (!std::isfinite(length)) {
                    const double peak = step[j].cwiseAbs().maxCoeff();
                    double accum = 0.;
                    if (peak > 0) accum = (step[j] / peak).squaredNorm();
                    length = peak * std::sqrt(accum);
                }
                if (!std::isfinite(length)) {
                    for (auto& v: velocity)
                        v.setZero();
                    result.failure = "Nonfinite LI-NEB displacement";
                    saveFireState();
                    return result;
                }
                largest = std::max(largest, length);
            }
            scale = largest > options.maximumStep
                        ? options.maximumStep / largest
                        : 1.;
        }
        std::vector<PotentialEvaluation> next;
        LineIntegralNEBState nextState;
        bool accepted = false;
        double fraction = scale;
        const int maximumBacktracks = options.jctcCompatible ? 1 : 24;
        for (int backtrack = 0; backtrack < maximumBacktracks; ++backtrack) {
            for (std::size_t j = 0; j < trial.size(); ++j)
                trial[j] = base[j] + fraction * step[j];
            next = evaluate(trial);
            try {
                nextState = state(trial, next);
                accepted = true;
                break;
            } catch (const std::domain_error&) {
                fraction *= .5;
            }
        }
        if (!accepted) {
            if (options.jctcCompatible)
                for (auto& v: velocity)
                    v.setZero();
            result.failure =
                "No admissible LI-NEB step in the forbidden region";
            saveFireState();
            return result;
        }
        auto nextSearchForce =
            lineIntegralSearchForces(trial, next, nextState, active);
        if (!options.jctcCompatible) {
            double power = 0., vv = 0., ff = 0.;
            for (std::size_t j = 0; j < trial.size(); ++j) {
                velocity[j] += .5 * dt * (searchForce[j] + nextSearchForce[j]);
                power += velocity[j].dot(nextSearchForce[j]);
                vv += velocity[j].squaredNorm();
                ff += nextSearchForce[j].squaredNorm();
            }
            if (power > 0 && fraction == scale) {
                ++positive;
                if (ff > 0)
                    for (std::size_t j = 0; j < trial.size(); ++j)
                        velocity[j] =
                            (1 - alpha) * velocity[j] +
                            alpha * std::sqrt(vv / ff) * nextSearchForce[j];
                if (positive > 5) {
                    dt = std::min(dt * 1.1, options.maximumTimeStep);
                    alpha *= .99;
                }
            } else {
                positive = 0;
                dt = options.minimumTimeStep > 0
                         ? std::max(options.minimumTimeStep, dt * .5)
                         : dt * .5;
                alpha = options.initialMixing;
                for (auto& v: velocity)
                    v.setZero();
            }
        }
        result.path = std::move(trial);
        result.native = std::move(next);
        result.state = std::move(nextState);
        searchForce = std::move(nextSearchForce);
        ++totalSteps;
        if (!(dt > std::numeric_limits<double>::epsilon())) {
            result.failure = "LI-NEB time step underflows";
            saveFireState();
            return result;
        }
    }
    result.failure = "LI-NEB iteration limit";
    saveFireState();
    return result;
}

struct LineIntegralOrbit {
    double abbreviatedAction{}, period{}, temperature{}, euclideanAction{};
    std::vector<Eigen::VectorXd> ring;
};
// Linear-potential links integrate both action and imaginary time exactly.
// The two turning energies are checked, then projected to E within tolerance.
inline LineIntegralOrbit lineIntegralOrbit(const LineIntegralNEBResult& result,
                                           double energy, std::size_t beads,
                                           double hbar = 1.,
                                           double boltzmann = 1.,
                                           double tolerance = 1e-8)
{
    if (!result.converged || beads < 4 || beads % 2 || !(hbar > 0) ||
        !(boltzmann > 0) || !std::isfinite(hbar) || !std::isfinite(boltzmann) ||
        !(tolerance > 0) || !std::isfinite(tolerance) ||
        !std::isfinite(energy) || result.path.size() < 3 ||
        result.native.size() != result.path.size())
        throw std::invalid_argument(
            "Qualified LI-NEB path, positive constants and even bead count "
            "required");
    auto values = result.native;
    for (auto j: {std::size_t(0), values.size() - 1}) {
        if (std::abs(values[j].energy - energy) > tolerance)
            throw std::domain_error("LI-NEB turning energy is not qualified");
        const auto neighbour = j == 0 ? std::size_t(1) : values.size() - 2;
        if (result.path[j].size() < 1 ||
            result.path[neighbour].size() != result.path[j].size() ||
            values[j].gradient.size() != result.path[j].size() ||
            !values[j].gradient.allFinite() || !result.path[j].allFinite() ||
            !result.path[neighbour].allFinite())
            throw std::invalid_argument(
                "Finite matching LI-NEB turning coordinates and gradients "
                "required");
        if (!(values[j].gradient.dot(result.path[neighbour] - result.path[j]) >
              0))
            throw std::domain_error(
                "LI-NEB turning orientation does not enter the forbidden "
                "region");
        values[j].energy = energy;
    }
    std::vector<double> cumulative{0.};
    LineIntegralOrbit out;
    const Eigen::Index dimension = result.path.front().size();
    for (std::size_t j = 0; j < values.size(); ++j) {
        if (result.path[j].size() != dimension || !result.path[j].allFinite() ||
            !std::isfinite(values[j].energy) || values[j].energy < energy)
            throw std::domain_error(
                "LI-NEB orbit image is below the turning energy");
    }
    for (std::size_t j = 0; j + 1 < values.size(); ++j) {
        const auto link = jacobiSegment(result.path[j], result.path[j + 1],
                                        values[j], values[j + 1], energy);
        if (!(link.traversalTime >= 0) || !std::isfinite(link.traversalTime) ||
            !std::isfinite(link.action))
            throw std::domain_error(
                "LI-NEB orbit link time or action is not finite");
        cumulative.push_back(cumulative.back() + link.traversalTime);
        out.abbreviatedAction += 2 * link.action;
    }
    out.period = 2 * cumulative.back();
    if (!(out.period > 0) || !std::isfinite(out.period) ||
        !std::isfinite(out.abbreviatedAction))
        throw std::domain_error(
            "LI-NEB orbit period is not finite and positive");
    out.temperature = hbar / (boltzmann * out.period);
    out.euclideanAction = out.abbreviatedAction + energy * out.period;
    if (!std::isfinite(out.temperature) || !std::isfinite(out.euclideanAction))
        throw std::runtime_error("Nonfinite LI-NEB orbit");
    for (std::size_t bead = 0; bead < beads; ++bead) {
        const double t =
            out.period * double(std::min(bead, beads - bead)) / double(beads);
        if (!std::isfinite(t))
            throw std::domain_error("LI-NEB orbit bead time is not finite");
        const auto upper =
            std::upper_bound(cumulative.begin(), cumulative.end(), t);
        if (upper == cumulative.begin())
            throw std::domain_error("LI-NEB orbit bead time precedes the path");
        std::size_t j =
            static_cast<std::size_t>(upper - cumulative.begin()) - 1;
        if (j > values.size() - 2) j = values.size() - 2;
        const double span = cumulative[j + 1] - cumulative[j];
        if (!(span > 0) || !std::isfinite(span))
            throw std::domain_error(
                "LI-NEB orbit link duration is not positive");
        const double u = std::clamp((t - cumulative[j]) / span, 0., 1.);
        const double below = values[j].energy - energy;
        const double above = values[j + 1].energy - energy;
        if (!(below >= 0) || !(above >= 0) || !std::isfinite(below) ||
            !std::isfinite(above))
            throw std::domain_error(
                "LI-NEB orbit image is below the turning energy");
        const double a = std::sqrt(below), b = std::sqrt(above);
        const double weight = a + b;
        if (!(weight > 0) || !std::isfinite(weight))
            throw std::domain_error("LI-NEB orbit segment has no momentum");
        const double fraction = u * (2 * a + (b - a) * u) / weight;
        Eigen::VectorXd beadPosition =
            (1 - fraction) * result.path[j] + fraction * result.path[j + 1];
        if (!std::isfinite(fraction) || !beadPosition.allFinite())
            throw std::runtime_error("Nonfinite LI-NEB orbit bead");
        out.ring.push_back(std::move(beadPosition));
    }
    return out;
}
}  // namespace gpr::quantum
