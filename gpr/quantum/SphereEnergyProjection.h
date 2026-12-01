// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

#include "PotentialPath.h"

namespace gpr::quantum {
struct SphereEnergyProjection {
    Eigen::VectorXd point;
    PotentialEvaluation value;
    std::size_t evaluations{};
    bool converged{};
};

// The last geodesic link retains its length while its endpoint reaches V=E.
// The tangent Newton direction has dV/dalpha = -(V-E). All earlier links,
// their mesh ratios and the harmonic matching cut retain their coordinates.
template <class Evaluate>
SphereEnergyProjection projectSphereEnergy(const Eigen::VectorXd& center,
                                           const Eigen::VectorXd& point,
                                           const PotentialEvaluation& value,
                                           double energy, double tolerance,
                                           const Evaluate& evaluate,
                                           std::size_t maximumIterations = 8,
                                           std::size_t maximumBacktracks = 12)
{
    using V = Eigen::VectorXd;
    const auto d = point.size();
    auto valid = [&](const PotentialEvaluation& v) {
        return std::isfinite(v.energy) && v.gradient.size() == d &&
               v.gradient.allFinite();
    };
    if (d == 0 || center.size() != d || !point.allFinite() ||
        !center.allFinite() || !valid(value) || !std::isfinite(energy) ||
        !(tolerance > 0) || !std::isfinite(tolerance) || maximumBacktracks == 0)
        throw std::invalid_argument(
            "Finite sphere coordinates, native gradient and positive energy "
            "tolerance required");
    const double length = (point - center).norm();
    if (!(length > 0) || !std::isfinite(length))
        throw std::invalid_argument(
            "A resolved final geodesic link is required");
    SphereEnergyProjection result{point, value, 0,
                                  std::abs(value.energy - energy) <= tolerance};
    for (std::size_t iteration = 0;
         !result.converged && iteration < maximumIterations; ++iteration) {
        const V radius = result.point - center, tangent = radius.normalized();
        const V normal = result.value.gradient -
                         tangent.dot(result.value.gradient) * tangent;
        const double squared = normal.squaredNorm();
        const double eps = std::numeric_limits<double>::epsilon();
        if (!(squared > eps * eps * result.value.gradient.squaredNorm()))
            return result;
        const V step = -(result.value.energy - energy) / squared * normal;
        if (!step.allFinite()) return result;
        bool accepted = false;
        double scale = 1.;
        for (std::size_t backtrack = 0; backtrack < maximumBacktracks;
             ++backtrack, scale *= .5) {
            const V raw = radius + scale * step;
            if (!(raw.norm() > 0) || !raw.allFinite()) continue;
            const V trial = center + length * raw.normalized();
            if ((trial.array() == result.point.array()).all()) continue;
            PotentialEvaluation measured;
            try {
                ++result.evaluations;
                measured = evaluate(trial);
            } catch (const std::domain_error&) {
                continue;
            }
            if (!valid(measured))
                throw std::runtime_error(
                    "Sphere projection received invalid native values");
            if (std::abs(measured.energy - energy) <
                std::abs(result.value.energy - energy)) {
                result.point = trial;
                result.value = std::move(measured);
                result.converged =
                    std::abs(result.value.energy - energy) <= tolerance;
                accepted = true;
                break;
            }
        }
        if (!accepted) return result;
    }
    return result;
}
}  // namespace gpr::quantum
