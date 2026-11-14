// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_MAP_PRIOR_BARRIER_H_
#define GPR_ML_MAP_PRIOR_BARRIER_H_

#include <cmath>
#include <limits>

namespace funcmin {
namespace detail {

inline bool isLogBarrierInterior(double gap) noexcept
{
    return std::isfinite(gap) && gap > 0.0;
}

inline bool addLogBarrierPenalty(double gap, double gap_derivative,
                                 double strength, double& energy,
                                 double* gradient_component)
{
    if (!isLogBarrierInterior(gap) || !std::isfinite(gap_derivative) ||
        !std::isfinite(strength))
        return false;
    energy -= strength * std::log(gap);
    if (gradient_component != nullptr) {
        *gradient_component -= strength * gap_derivative / gap;
        return std::isfinite(*gradient_component);
    }
    return std::isfinite(energy);
}

inline double logBarrierDirectionalCurvature(double gap,
                                             double gap_directional_derivative,
                                             double strength)
{
    if (!isLogBarrierInterior(gap) ||
        !std::isfinite(gap_directional_derivative) ||
        !std::isfinite(strength)) {
        return std::numeric_limits<double>::infinity();
    }
    return strength * gap_directional_derivative * gap_directional_derivative /
           (gap * gap);
}

}  // namespace detail
}  // namespace funcmin

#endif  // GPR_ML_MAP_PRIOR_BARRIER_H_
