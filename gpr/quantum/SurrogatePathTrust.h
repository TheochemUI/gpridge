// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "gpr/quantum/PotentialPath.h"

namespace gpr::quantum {
// Reflected full gradients repeat each half-ring residual twice. This merit
// therefore equals the squared norm of the stacked half-ring residual.
inline double surrogatePathResidualMerit(const PotentialPathResult& result)
{
    const auto& gradient = result.fullGradient;
    if (gradient.empty() || gradient.size() % 2 || gradient.front().size() == 0)
        throw std::invalid_argument(
            "Nonempty even reflected residuals required");
    const auto dimension = gradient.front().size();
    double merit = 0;
    for (const auto& value: gradient) {
        if (value.size() != dimension || !value.allFinite())
            throw std::invalid_argument(
                "Finite matching reflected residual dimensions required");
        merit += .5 * value.squaredNorm();
    }
    if (!std::isfinite(merit))
        throw std::invalid_argument("Finite reflected residual merit required");
    return merit;
}

struct SurrogatePathTrustDecision {
    bool accepted{}, agreementDefined{};
    double actualReduction{}, predictedReduction{}, agreementRatio{},
        nextRadius{};
};

// Acceptance certifies native merit descent and feasibility. Force tolerances
// and stationarity qualification remain properties of the caller's assessment.
inline SurrogatePathTrustDecision assessSurrogatePathTrust(
    double nativeCurrentMerit, double nativeTrialMerit,
    double modelCurrentMerit, double modelTrialMerit, double radius,
    double maximumRadius, bool boundary, bool feasible)
{
    for (double merit: {nativeCurrentMerit, nativeTrialMerit, modelCurrentMerit,
                        modelTrialMerit})
        if (!(merit >= 0) || !std::isfinite(merit))
            throw std::invalid_argument(
                "Finite nonnegative trust merits required");
    if (!(radius > 0) || !std::isfinite(radius) || !(maximumRadius >= radius) ||
        !std::isfinite(maximumRadius))
        throw std::invalid_argument(
            "Finite positive trust radius within its maximum required");
    SurrogatePathTrustDecision decision;
    decision.actualReduction = nativeCurrentMerit - nativeTrialMerit;
    decision.predictedReduction = modelCurrentMerit - modelTrialMerit;
    decision.accepted = feasible && decision.actualReduction > 0;
    decision.agreementDefined = decision.predictedReduction > 0;
    if (decision.agreementDefined)
        decision.agreementRatio =
            decision.actualReduction / decision.predictedReduction;
    decision.nextRadius = radius;
    if (!decision.accepted ||
        (decision.agreementDefined && decision.agreementRatio < .25))
        decision.nextRadius = .5 * radius;
    else if (decision.agreementDefined && decision.agreementRatio > .75 &&
             boundary)
        decision.nextRadius =
            radius > maximumRadius / 2 ? maximumRadius : 2 * radius;
    return decision;
}

inline SurrogatePathTrustDecision assessSurrogatePathTrust(
    const PotentialPathResult& nativeCurrent,
    const PotentialPathResult& nativeTrial,
    const PotentialPathResult& modelCurrent,
    const PotentialPathResult& modelTrial, double radius, double maximumRadius,
    bool boundary, bool feasible)
{
    const double nc = surrogatePathResidualMerit(nativeCurrent),
                 nt = surrogatePathResidualMerit(nativeTrial),
                 mc = surrogatePathResidualMerit(modelCurrent),
                 mt = surrogatePathResidualMerit(modelTrial);
    for (const auto* result: {&nativeTrial, &modelCurrent, &modelTrial})
        if (result->fullGradient.size() != nativeCurrent.fullGradient.size() ||
            result->fullGradient.front().size() !=
                nativeCurrent.fullGradient.front().size())
            throw std::invalid_argument(
                "Matching native and model reflected residual shapes required");
    return assessSurrogatePathTrust(nc, nt, mc, mt, radius, maximumRadius,
                                    boundary, feasible);
}
}  // namespace gpr::quantum
