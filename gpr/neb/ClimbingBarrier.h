// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_CLIMBING_BARRIER_H_
#define GPR_NEB_CLIMBING_BARRIER_H_

#include <algorithm>
#include <cmath>

#include "NEBPath.h"

namespace gpr::neb::detail {

/// Climbing inverts the parallel true force and drops the spring. That step
/// is for a barrier, so the image has to lie strictly above both endpoints.
/// A monotonic band, or one that only ties the higher endpoint, keeps the
/// spring on every interior image.
static inline bool interiorAboveHigherEndpoint(const NEBPath& path, int index)
{
    const int n = path.numImages();
    if (index <= 0 || index >= n - 1) return false;
    const double energy = path.image(index).energy;
    const double left = path.image(0).energy;
    const double right = path.image(n - 1).energy;
    if (!std::isfinite(energy) || !std::isfinite(left) || !std::isfinite(right))
        return false;
    return energy > std::max(left, right);
}

/// The band has no interior barrier: both endpoints and the highest finite
/// interior energy are finite, and that energy is not strictly above both
/// endpoints. A non-finite endpoint, or a band with no finite interior
/// energy, is not known to be barrier-free, so a climbing-only stop that
/// finds no climber must keep searching then.
static inline bool bandHasNoInteriorBarrier(const NEBPath& path)
{
    const int n = path.numImages();
    const int hi = path.highestEnergyImageIndex();
    if (hi <= 0 || hi >= n - 1) return false;
    if (!std::isfinite(path.image(0).energy) ||
        !std::isfinite(path.image(n - 1).energy) ||
        !std::isfinite(path.image(hi).energy))
        return false;
    return !interiorAboveHigherEndpoint(path, hi);
}

}  // namespace gpr::neb::detail

#endif  // GPR_NEB_CLIMBING_BARRIER_H_
