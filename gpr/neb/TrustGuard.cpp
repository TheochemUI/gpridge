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

    // Per-image trust rejection: only revert images that walked off
    // the trusted training-set neighbourhood, leave the rest of the
    // chain free to keep relaxing. The previous all-or-nothing
    // revert (one offender -> whole chain reverted) froze the chain
    // for ~N_intermediate outer iters on hard cells (baker_01_hcn:
    // inner=0 for 70+ iters because every quickMin step had some
    // image far from training, so the chain never moved).
    //
    // The worst single offender is returned for the OIE picker to
    // redirect the next oracle there -- the picker still benefits
    // from the trust signal as a guided-exploration hint.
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
