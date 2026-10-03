// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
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

namespace gpr {
namespace bo {

/**
 * @brief Jones expected improvement for a maximizer.
 *
 * EI = (mu - mu_best) Phi(z) + sigma phi(z), with
 * z = (mu - mu_best) / sigma. The score is zero when sigma is not
 * positive or the inputs are not finite.
 */
inline double expectedImprovementScore(double mu, double mu_best, double sigma)
{
    if (!(sigma > 0.0) || !std::isfinite(sigma) || !std::isfinite(mu) ||
        !std::isfinite(mu_best)) {
        return 0.0;
    }
    const double z = (mu - mu_best) / sigma;
    const double phi = std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);
    const double Phi = 0.5 * std::erfc(-z / std::sqrt(2.0));
    const double ei = (mu - mu_best) * Phi + sigma * phi;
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
