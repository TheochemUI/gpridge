// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "HarmonicReference.h"

namespace gpr::quantum {
struct JacobiSegment {
    double action{}, traversalTime{}, leftPotentialDerivative{},
        rightPotentialDerivative{};
    Eigen::VectorXd leftGradient, rightGradient;
};

// Mass coordinates make the line element Euclidean. The potential is linear
// on each spatial link; its square root is integrated exactly, including a
// single zero-momentum endpoint. Both endpoint potentials use one energy
// origin.
inline JacobiSegment jacobiSegment(const Eigen::VectorXd& left,
                                   const Eigen::VectorXd& right,
                                   const PotentialEvaluation& vl,
                                   const PotentialEvaluation& vr, double energy)
{
    const auto d = left.size();
    if (d < 1 || right.size() != d || vl.gradient.size() != d ||
        vr.gradient.size() != d || !left.allFinite() || !right.allFinite() ||
        !vl.gradient.allFinite() || !vr.gradient.allFinite() ||
        !std::isfinite(vl.energy) || !std::isfinite(vr.energy) ||
        !std::isfinite(energy))
        throw std::invalid_argument(
            "Finite matching mass-coordinate Jacobi endpoints required");
    const double a = vl.energy - energy, b = vr.energy - energy;
    if (a < 0 || b < 0 || !std::isfinite(a) || !std::isfinite(b))
        throw std::invalid_argument(
            "Jacobi endpoints must lie in the classically forbidden region");
    const Eigen::VectorXd delta = right - left;
    const double length = delta.norm(), p = std::sqrt(a), q = std::sqrt(b),
                 scale = std::max(p, q);
    if (!(length > 0) || !std::isfinite(length) || !(scale > 0))
        throw std::invalid_argument(
            "Nonzero Jacobi link and at least one positive endpoint potential "
            "required");
    const double x = p / scale, y = q / scale, sum = x + y,
                 c = std::sqrt(2.) / 3.;
    const double integral = 2 * c * scale * (x * x + x * y + y * y) / sum;
    const double da = c * (x + 2 * y) / (scale * sum * sum),
                 db = c * (2 * x + y) / (scale * sum * sum);
    JacobiSegment out;
    out.action = length * integral;
    out.leftPotentialDerivative = length * da;
    out.rightPotentialDerivative = length * db;
    out.traversalTime = length * std::sqrt(2.) / (scale * sum);
    out.leftGradient = -integral * (delta / length) +
                       out.leftPotentialDerivative * vl.gradient;
    out.rightGradient = integral * (delta / length) +
                        out.rightPotentialDerivative * vr.gradient;
    if (!std::isfinite(out.action) || !std::isfinite(out.traversalTime) ||
        !out.leftGradient.allFinite() || !out.rightGradient.allFinite())
        throw std::runtime_error(
            "Nonfinite Jacobi action or endpoint derivative");
    return out;
}

struct JacobiPathEvaluation {
    double action{}, traversalTime{};
    std::vector<Eigen::VectorXd> gradient;
};
inline JacobiPathEvaluation evaluateJacobiPath(
    const std::vector<Eigen::VectorXd>& points,
    const std::vector<PotentialEvaluation>& native, double energy)
{
    if (points.size() < 2 || native.size() != points.size())
        throw std::invalid_argument(
            "Matching Jacobi path nodes and native values required");
    JacobiPathEvaluation out;
    out.gradient.assign(points.size(),
                        Eigen::VectorXd::Zero(points.front().size()));
    for (std::size_t j = 0; j + 1 < points.size(); ++j) {
        const auto link = jacobiSegment(points[j], points[j + 1], native[j],
                                        native[j + 1], energy);
        out.action += link.action;
        out.traversalTime += link.traversalTime;
        out.gradient[j] += link.leftGradient;
        out.gradient[j + 1] += link.rightGradient;
    }
    return out;
}
}  // namespace gpr::quantum
