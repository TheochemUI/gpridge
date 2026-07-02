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

    int offending = -1;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const double d = trust.distanceToTraining(path.image(i).positions);
        if (d > trust_threshold) {
            offending = i;
            break;
        }
    }

    if (offending > 0) {
        for (int i = 1; i < path.numImages() - 1; ++i) {
            path.image(i).positions = accepted_positions[i];
        }
    }
    return offending;
}

}  // namespace neb
}  // namespace gpr
