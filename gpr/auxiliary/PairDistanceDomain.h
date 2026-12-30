// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "CutoffNeighbors.h"
#include "Distance.h"
#include "MinImage.h"

namespace gpr::geometry {

/// Shortest pair distance under the minimum image, the metric every contact
/// floor, step cap and limiter in the band shares. One routine keeps a floor
/// set from the endpoints and a floor enforced on a step in the same rounding.
/// At least one atom of each pair lies before moving_count, when specified.
inline double minimumPairDistance(const Eigen::VectorXd& positions,
                                  const std::array<double, 9>& cell,
                                  Eigen::Index moving_count = -1)
{
    if (positions.size() % 3 != 0 || !positions.allFinite()) return 0.0;
    const Eigen::Index count = positions.size() / 3;
    if (count < 2) return std::numeric_limits<double>::infinity();
    if (moving_count < 0) moving_count = count;
    moving_count = std::min(moving_count, count);
    const PairBox box(cell);
    double minimum = std::numeric_limits<double>::infinity();
    for (Eigen::Index left = 0; left < moving_count; ++left)
        for (Eigen::Index right = left + 1; right < count; ++right)
            minimum = std::min(
                minimum, std::sqrt(box.dist2(positions.segment<3>(3 * left),
                                             positions.segment<3>(3 * right))));
    return minimum;
}

/// Minimum distance capped at the contact radius. linkcell supplies candidates.
/// MinImage owns their distances. Frozen atoms follow the moving coordinates,
/// and frozen-frozen contacts do not constrain the moving domain.
inline double minimumContactDistance(const Eigen::VectorXd& positions,
                                     const std::array<double, 9>& cell,
                                     double cutoff,
                                     Eigen::Index moving_count = -1)
{
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument(
            "neighbor cutoff must be finite and positive");
    if (positions.size() % 3 != 0 || !positions.allFinite()) return 0.0;
    const Eigen::Index count = positions.size() / 3;
    if (moving_count < 0) moving_count = count;
    const PairBox box(cell);
    double minimum = cutoff;
    const Eigen::Index moving = std::min(moving_count, count);
    if (count <= 64) {
        for (Eigen::Index i = 0; i < moving; ++i)
            for (Eigen::Index j = i + 1; j < count; ++j)
                minimum = std::min(
                    minimum, std::sqrt(box.dist2(positions.segment<3>(3 * i),
                                                 positions.segment<3>(3 * j))));
        return minimum;
    }
    const std::array<bool, 3> periodic{box.periodic(), box.periodic(),
                                       box.periodic()};
    for (const auto& pair:
         cutoffNeighbors(positions.data(), count, cell, periodic, cutoff)) {
        if (pair.first == pair.second ||
            std::min(pair.first, pair.second) >=
                static_cast<std::size_t>(moving_count))
            continue;
        minimum = std::min(
            minimum,
            std::sqrt(box.dist2(positions.segment<3>(3 * pair.first),
                                positions.segment<3>(3 * pair.second))));
    }
    return minimum;
}

/// Keep a proposed Cartesian geometry inside a fixed contact domain.
/// A seed outside the domain may increase its minimum distance; it cannot
/// compress further. Feasible proposals, including outward motion at the
/// boundary, pass through. The lower bracket always holds a feasible point.
template <class Distance>
Eigen::VectorXd limitPairDistanceStep(const Eigen::VectorXd& positions,
                                      const Eigen::VectorXd& proposed,
                                      double floor, Distance&& distance)
{
    if (!(floor > 0.0)) return proposed;
    if (positions.size() != proposed.size() || !positions.allFinite())
        return positions;
    if (!proposed.allFinite()) return positions;
    floor = std::min(floor, distance(positions));
    if (distance(proposed) >= floor) return proposed;
    double lo = 0.0, hi = 1.0;
    Eigen::VectorXd accepted = positions;
    const Eigen::VectorXd step = proposed - positions;
    for (int i = 0; i < std::numeric_limits<double>::digits; ++i) {
        const double mid = std::midpoint(lo, hi);
        if (mid == lo || mid == hi) break;
        Eigen::VectorXd trial = positions + mid * step;
        if (trial.allFinite() && distance(trial) >= floor) {
            lo = mid;
            accepted = std::move(trial);
        } else {
            hi = mid;
        }
    }
    return accepted;
}

}  // namespace gpr::geometry
