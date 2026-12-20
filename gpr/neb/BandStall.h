// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_BAND_STALL_H_
#define GPR_NEB_BAND_STALL_H_

#include <algorithm>
#include <limits>
#include <vector>

#include "NEBPath.h"

namespace gpr::neb {

/// What to do when the max band force stops falling.
enum class BandStallAction { Continue, Restore, Stop };

/// Lowest-energy certified climb and the quiet-force counter.
///
/// A certified climb is an oracle-measured image that is the highest on
/// its band. The one kept is the lowest such energy, the lower saddle.
struct BandForceStall {
    double best_force = std::numeric_limits<double>::infinity();
    int quiet = 0;
    int restores = 0;
    bool have = false;
    int image = -1;
    double energy = std::numeric_limits<double>::infinity();
    std::vector<Image> band;
};

/// Outers the max force may sit still before the climb is stalled.
///
/// The window is the longer of two band sizes. Every ordered pair of
/// images is one step, since the worst force can sit on any image and
/// be handed to any other. A polished subspace that is longer than that
/// waits one step per polished coordinate instead.
inline int bandStallWindow(int n_images, int polished_dofs) noexcept
{
    const int images = n_images > 1 ? n_images : 1;
    const int pairs = images * (images - 1);
    const int polished = polished_dofs > 0 ? polished_dofs : 0;
    return std::max(pairs, std::max(polished, 1));
}

/// Remember `image` when it is the highest on the band and lower than the
/// climb already kept. The whole band is stored so a later restore climbs
/// that image in the geometry that certified it.
inline void noteLowestCertifiedClimb(BandForceStall& stall, const NEBPath& path,
                                     int image)
{
    if (image <= 0 || image >= path.numImages() - 1) return;
    const Image& img = path.image(image);
    const Image& prev = path.image(image - 1);
    const Image& next = path.image(image + 1);
    if (!img.evaluated || !prev.evaluated || !next.evaluated) return;
    if (!std::isfinite(img.energy) || !std::isfinite(prev.energy) ||
        !std::isfinite(next.energy))
        return;
    // A certified climb is a measured local maximum, not a placeholder zero
    // left on an image the oracle has not touched.
    if (!(img.energy > prev.energy && img.energy > next.energy)) return;
    if (stall.have && !(img.energy < stall.energy)) return;
    stall.have = true;
    stall.image = image;
    stall.energy = img.energy;
    stall.band.clear();
    stall.band.reserve(static_cast<std::size_t>(path.numImages()));
    for (int i = 0; i < path.numImages(); ++i)
        stall.band.push_back(path.image(i));
}

/// `max_force` is the max NEB force on the band. Progress is a drop of one
/// force tolerance. A quiet window with a certified climb restores it once;
/// a second quiet window stops on that climb instead of wandering. Stop
/// leaves the certified climb in place. When that climb's force is still
/// above the tolerance the band driver sets the session stagnation
/// handoff so the dimer, not another capped band step, continues it.
inline BandStallAction observeMaxBandForce(BandForceStall& stall,
                                           double max_force,
                                           double force_tolerance, int window)
{
    if (!(force_tolerance > 0.0) || !std::isfinite(force_tolerance) ||
        window < 1) {
        return BandStallAction::Continue;
    }
    // A drop of one tolerance is progress. A non-finite force is not.
    if (std::isfinite(max_force) &&
        stall.best_force - max_force >= force_tolerance) {
        stall.best_force = max_force;
        stall.quiet = 0;
        return BandStallAction::Continue;
    }
    if (++stall.quiet < window || !stall.have) return BandStallAction::Continue;
    stall.quiet = 0;
    if (stall.restores >= 1) return BandStallAction::Stop;
    ++stall.restores;
    return BandStallAction::Restore;
}

/// Restore the certified band and recompute its forces. enableClimbingImage
/// then marks the highest interior image only when that energy is finite
/// and strictly above both endpoints. A monotonic band keeps every spring.
inline void restoreCertifiedClimb(NEBPath& path, const BandForceStall& stall)
{
    if (!stall.have) return;
    const int n =
        std::min(path.numImages(), static_cast<int>(stall.band.size()));
    for (int i = 0; i < n; ++i)
        path.image(i) = stall.band[static_cast<std::size_t>(i)];
    path.computeNEBForces();
    path.enableClimbingImage();
}

}  // namespace gpr::neb

#endif  // GPR_NEB_BAND_STALL_H_
