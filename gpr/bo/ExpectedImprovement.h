// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file ExpectedImprovement.h
 * @brief Scalar expected improvement, shared by path acquisition and
 * parameter search.
 */

#ifndef GPR_BO_EXPECTED_IMPROVEMENT_H_
#define GPR_BO_EXPECTED_IMPROVEMENT_H_

#include <cmath>
#include <limits>

#include "gpr/linalg/SafeMath.h"

namespace gpr {
namespace bo {

/**
 * @brief Jones expected improvement for a maximizer.
 *
 * EI = (mu - mu_best) Phi(z) + sigma phi(z), with
 * z = (mu - mu_best) / sigma. The score is zero when sigma is not
 * positive, an input is not finite, or z is below -40. A non-finite
 * positive improvement returns +infinity.
 */
inline double expectedImprovementScore(double mu, double mu_best, double sigma)
{
    if (!(sigma > 0.0) || !std::isfinite(sigma) || !std::isfinite(mu) ||
        !std::isfinite(mu_best)) {
        return 0.0;
    }
    const double diff = mu - mu_best;
    if (!std::isfinite(diff)) return diff > 0.0 ? diff : 0.0;
    const double z = diff / sigma;
    if (!std::isfinite(z)) return z > 0.0 ? diff : 0.0;
    if (!(z > -40.0)) return 0.0;
    const double phi =
        std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
    const double Phi = 0.5 * gpr::safemath::erfcCertified(-z / std::sqrt(2.0));
    const double ei = diff * Phi + sigma * phi;
    return (std::isfinite(ei) && ei > 0.0) ? ei : 0.0;
}

/**
 * @brief Expected improvement for a minimizer.
 *
 * The maximizer score on negated values. best is the smallest loss seen
 * so far.
 */
inline double expectedImprovementForMinimum(double mu, double best,
                                            double sigma)
{
    return expectedImprovementScore(-mu, -best, sigma);
}

/**
 * @brief Probability that a normal constraint value is feasible.
 *
 * P(c <= threshold) for c normal with mean mu and standard deviation
 * sigma, which is Phi((threshold - mu) / sigma). A zero sigma gives one
 * when mu is at most the threshold and zero otherwise. A non-finite input
 * or a negative sigma gives zero.
 */
inline double probabilityOfFeasibility(double mu, double sigma,
                                       double threshold = 0.0)
{
    if (!(sigma >= 0.0) || !std::isfinite(sigma) || !std::isfinite(mu) ||
        !std::isfinite(threshold)) {
        return 0.0;
    }
    if (sigma == 0.0) return mu <= threshold ? 1.0 : 0.0;
    const double z = (threshold - mu) / sigma;
    if (!std::isfinite(z)) return z > 0.0 ? 1.0 : 0.0;
    return 0.5 * gpr::safemath::erfcCertified(-z / std::sqrt(2.0));
}

/**
 * @brief Constrained expected improvement for a minimizer.
 *
 * Expected improvement of the loss times the probability that an
 * independent constraint model is feasible: Gardner et al. (2014) and
 * Gelbart, Snoek and Adams (2014). The constraint is feasible at or
 * below zero.
 */
inline double constrainedExpectedImprovementForMinimum(double mu, double best,
                                                       double sigma,
                                                       double constraint_mu,
                                                       double constraint_sigma)
{
    return expectedImprovementForMinimum(mu, best, sigma) *
           probabilityOfFeasibility(constraint_mu, constraint_sigma);
}

/**
 * @brief Lower confidence bound for a minimizer, mu - kappa * sigma.
 *
 * A non-finite input returns +infinity so a minimizer skips the point.
 */
inline double lowerConfidenceBound(double mu, double sigma, double kappa)
{
    if (!(sigma >= 0.0) || !std::isfinite(sigma) || !std::isfinite(mu) ||
        !(kappa >= 0.0) || !std::isfinite(kappa)) {
        return std::numeric_limits<double>::infinity();
    }
    return mu - kappa * sigma;
}

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_EXPECTED_IMPROVEMENT_H_
