// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <cmath>
#include <functional>
#include <limits>
#include <string>

#include "PotentialPath.h"

namespace gpr::quantum {
struct JacobiTurningPoint {
    Eigen::VectorXd point;
    PotentialEvaluation native;
    double parameter{}, energyResidual{}, bracketWidth{};
    std::size_t evaluations{};
    bool converged{};
    std::string failure;
};

// The callback measures every requested point in one fixed mass-coordinate
// chart. A turning-energy root along a supplied line does not certify path
// stationarity or a physical tunnelling rate.
inline JacobiTurningPoint findJacobiTurningPoint(
    const Eigen::VectorXd& left, const Eigen::VectorXd& right, double energy,
    const std::function<PotentialEvaluation(const Eigen::VectorXd&)>& evaluate,
    double energyTolerance = 1e-9, std::size_t maximumEvaluations = 64)
{
    if (left.size() < 1 || right.size() != left.size() || !left.allFinite() ||
        !right.allFinite())
        throw std::invalid_argument(
            "Matching finite turning-point coordinates required");
    const Eigen::VectorXd direction = right - left;
    if (!(direction.norm() > 0) || !std::isfinite(direction.norm()) ||
        !direction.allFinite() || !std::isfinite(energy) ||
        !(energyTolerance > 0) || !std::isfinite(energyTolerance) ||
        maximumEvaluations < 2 || !evaluate)
        throw std::invalid_argument(
            "Finite distinct turning bracket, energy scale and native callback "
            "required");
    JacobiTurningPoint out;
    struct Point {
        double t{}, f{}, slope{};
        PotentialEvaluation native;
    };
    auto measure = [&](double t) {
        const Eigen::VectorXd q = left + t * direction;
        auto native = evaluate(q);
        ++out.evaluations;
        if (!std::isfinite(native.energy) ||
            native.gradient.size() != left.size() ||
            !native.gradient.allFinite())
            throw std::runtime_error(
                "Turning-point callback returned invalid native energy or "
                "gradient");
        return Point{t, native.energy - energy, native.gradient.dot(direction),
                     std::move(native)};
    };
    auto a = measure(0.), b = measure(1.);
    auto best = std::abs(a.f) <= std::abs(b.f) ? a : b;
    if (std::abs(best.f) > energyTolerance &&
        std::signbit(a.f) == std::signbit(b.f))
        throw std::invalid_argument(
            "Measured endpoint energies do not bracket the turning energy");
    double previousStep = 1.;
    while (std::abs(best.f) > energyTolerance &&
           out.evaluations < maximumEvaluations) {
        const double width = b.t - a.t;
        double next = best.t - best.f / best.slope;
        const double margin = 16 * std::numeric_limits<double>::epsilon() *
                              std::max(1., std::abs(best.t));
        if (!std::isfinite(next) || next <= a.t + margin ||
            next >= b.t - margin || std::abs(next - best.t) > .5 * previousStep)
            next = .5 * (a.t + b.t);
        if (!(next > a.t && next < b.t)) {
            out.failure =
                "Turning-energy bracket is unresolved at floating-point "
                "precision";
            break;
        }
        previousStep = width;
        auto point = measure(next);
        if (std::signbit(point.f) == std::signbit(a.f))
            a = point;
        else
            b = point;
        best = std::abs(a.f) <= std::abs(b.f) ? a : b;
    }
    out.parameter = best.t;
    out.point = left + best.t * direction;
    out.native = best.native;
    out.energyResidual = std::abs(best.f);
    out.bracketWidth = (b.t - a.t) * direction.norm();
    out.converged = out.energyResidual <= energyTolerance;
    if (!out.converged && out.failure.empty())
        out.failure = "Maximum native turning-point evaluations reached";
    return out;
}
}  // namespace gpr::quantum
