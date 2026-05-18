// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "TrustGuard.h"

#include <stdexcept>

namespace gpr {
namespace neb {

int rejectUntrustedStep(NEBPath& path,
                        const std::vector<Eigen::VectorXd>& accepted_positions,
                        const gpr::TrustRadius& trust,
                        double trust_threshold)
{
    if (static_cast<int>(accepted_positions.size()) != path.numImages()) {
        throw std::invalid_argument(
            "rejectUntrustedStep requires one accepted position per image");
    }

    // Per-image trust rejection: revert ONLY the images that walked
    // off the trusted training-set neighbourhood; the rest of the
    // chain keeps the quickMin step. The previous whole-chain
    // revert (one offender -> revert all images) froze hard cells
    // (baker_01_hcn, baker_03_h2co) at inner=0 for 70+ outer iters
    // because some image was always far from training. With per-
    // image revert the chain can partially relax while the picker
    // still gets a hint (worst offender returned) for the next
    // oracle target.
    int worst_offending = -1;
    double worst_d = trust_threshold;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const double d = trust.distanceToTraining(path.image(i).positions);
        if (d > trust_threshold) {
            path.image(i).positions = accepted_positions[i];
            if (d > worst_d) {
                worst_d = d;
                worst_offending = i;
            }
        }
    }
    return worst_offending;
}

}  // namespace neb
}  // namespace gpr
