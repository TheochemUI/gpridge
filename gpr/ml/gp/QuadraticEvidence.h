// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#ifndef GPR_ML_GP_QUADRATICEVIDENCE_H_
#define GPR_ML_GP_QUADRATICEVIDENCE_H_

#include <cmath>

namespace gpr::detail {

enum class EvidenceScreen { Reject = -1, Unresolved = 0, Pass = 1 };

inline double quadraticEvidenceGain(double gradient, double curvature,
                                    double lower_step, double upper_step)
{
    return curvature > 0.0 ? gradient * gradient / (2.0 * curvature) : 0.0;
}

inline EvidenceScreen screenQuadraticEvidence(double gradient, double lower,
                                               double upper, double cost,
                                               double lower_step,
                                               double upper_step)
{
    if (!std::isfinite(gradient) || !std::isfinite(lower) ||
        !std::isfinite(upper) || !std::isfinite(cost) || lower <= 0.0 ||
        upper < lower || cost < 0.0)
        return EvidenceScreen::Unresolved;
    const auto gain = [=](double curvature) {
        return quadraticEvidenceGain(gradient, curvature, lower_step, upper_step);
    };
    // Quadratic improvement g^2/(2h) decreases with positive curvature h.
    // Only a gain interval wholly on one side of the cost is decisive.
    if (gain(upper) > cost) return EvidenceScreen::Pass;
    if (gain(lower) < cost) return EvidenceScreen::Reject;
    return EvidenceScreen::Unresolved;
}

}  // namespace gpr::detail

#endif  // GPR_ML_GP_QUADRATICEVIDENCE_H_
