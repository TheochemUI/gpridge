// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#ifndef GPR_ML_GP_QUADRATICEVIDENCE_H_
#define GPR_ML_GP_QUADRATICEVIDENCE_H_

#include <cmath>
#include <limits>

namespace gpr::detail {

enum class EvidenceScreen { Reject = -1, Unresolved = 0, Pass = 1 };

inline EvidenceScreen screenQuadraticEvidence(double gradient, double lower,
                                               double upper, double cost)
{
    const auto gain = [gradient](double curvature) {
        return curvature > 0.0 ? gradient * gradient / (2.0 * curvature)
                               : std::numeric_limits<double>::infinity();
    };
    if (lower > 0.0 && gain(lower) > cost) return EvidenceScreen::Pass;
    if (upper > 0.0 && gain(upper) < cost) return EvidenceScreen::Reject;
    return EvidenceScreen::Unresolved;
}

}  // namespace gpr::detail

#endif  // GPR_ML_GP_QUADRATICEVIDENCE_H_
