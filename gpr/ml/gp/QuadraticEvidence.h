// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#ifndef GPR_ML_GP_QUADRATICEVIDENCE_H_
#define GPR_ML_GP_QUADRATICEVIDENCE_H_

#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr::detail {

enum class EvidenceScreen { Reject = -1, Unresolved = 0, Pass = 1 };

inline double quadraticEvidenceGain(double gradient, double curvature,
                                    double lower_step, double upper_step)
{
    if (!std::isfinite(gradient) || !std::isfinite(curvature) ||
        !std::isfinite(lower_step) || !std::isfinite(upper_step) ||
        lower_step > 0.0 || upper_step < 0.0)
        return std::numeric_limits<double>::quiet_NaN();
    const auto decrease = [=](double step) {
        return -std::fma(0.5 * curvature * step, step, gradient * step);
    };
    double gain = std::max({0.0, decrease(lower_step), decrease(upper_step)});
    if (curvature > 0.0) {
        const double step =
            std::clamp(-gradient / curvature, lower_step, upper_step);
        gain = std::max(gain, decrease(step));
    }
    return gain;
}

inline EvidenceScreen screenQuadraticEvidence(double gradient, double lower,
                                              double upper, double cost,
                                              double lower_step,
                                              double upper_step)
{
    if (!std::isfinite(gradient) || !std::isfinite(lower) ||
        !std::isfinite(upper) || !std::isfinite(cost) || upper < lower ||
        cost < 0.0)
        return EvidenceScreen::Unresolved;
    const auto gain = [=](double curvature) {
        return quadraticEvidenceGain(gradient, curvature, lower_step,
                                     upper_step);
    };
    // Increasing curvature increases the quadratic at every feasible step,
    // so its best achievable decrease is nonincreasing in curvature.
    if (gain(upper) > cost) return EvidenceScreen::Pass;
    if (gain(lower) < cost) return EvidenceScreen::Reject;
    return EvidenceScreen::Unresolved;
}

}  // namespace gpr::detail

#endif  // GPR_ML_GP_QUADRATICEVIDENCE_H_
