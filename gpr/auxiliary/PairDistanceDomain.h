// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "MinImage.h"

namespace gpr::geometry {

inline double minimumPairDistance(const Eigen::VectorXd& positions,
                                  const PairBox& box)
{
    if (positions.size() % 3 != 0 || !positions.allFinite()) return 0.0;
    double squared = std::numeric_limits<double>::infinity();
    for (Eigen::Index i = 0; i + 3 < positions.size(); i += 3)
        for (Eigen::Index j = i + 3; j < positions.size(); j += 3)
            squared = std::min(squared, box.dist2(positions.segment<3>(i),
                                                positions.segment<3>(j)));
    return std::sqrt(squared);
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
