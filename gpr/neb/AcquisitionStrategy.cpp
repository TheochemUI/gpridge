// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "AcquisitionStrategy.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr {
namespace neb {

namespace {

double nonNegativeFinite(double value)
{
    return std::isfinite(value) && value > 0.0 ? value : 0.0;
}

double jointVarianceTrace(const ObservationVariance& variance)
{
    double trace = nonNegativeFinite(variance.energy);
    for (Eigen::Index d = 0; d < variance.gradient.size(); ++d) {
        trace += nonNegativeFinite(variance.gradient(d));
    }
    return trace;
}

double forceVarianceTrace(const ObservationVariance& variance)
{
    double trace = 0.0;
    for (Eigen::Index d = 0; d < variance.gradient.size(); ++d) {
        trace += nonNegativeFinite(variance.gradient(d));
    }
    return trace;
}

}  // namespace

double perpendicularSigma(const Eigen::VectorXd& gradient_variance,
                          const Eigen::VectorXd& tangent)
{
    // sigma_perp = sqrt(sum_d sigma_d^2 * (1 - tau_d^2))
    double sum = 0.0;
    for (Eigen::Index d = 0; d < gradient_variance.size(); ++d) {
        double tau_d = (d < tangent.size()) ? tangent(d) : 0.0;
        const double perpendicular_weight =
            std::max(0.0, 1.0 - tau_d * tau_d);
        sum += nonNegativeFinite(gradient_variance(d)) * perpendicular_weight;
    }
    return std::sqrt(std::max(0.0, sum));
}

int selectNextImage(const std::vector<Eigen::VectorXd>& neb_forces,
                    const std::vector<ObservationVariance>& variances,
                    const std::vector<Eigen::VectorXd>& tangents,
                    const std::vector<bool>& evaluated,
                    AcquisitionType strategy, double kappa, std::mt19937* rng)
{
    int n = static_cast<int>(neb_forces.size());
    int best_idx = -1;
    double best_score = -std::numeric_limits<double>::infinity();

    for (int i = 0; i < n; ++i) {
        if (evaluated[i]) continue;

        double score = 0.0;
        double f_norm = neb_forces[i].norm();
        const double joint_variance = jointVarianceTrace(variances[i]);
        const double force_sigma =
            perpendicularSigma(variances[i].gradient, tangents[i]);

        switch (strategy) {
            case AcquisitionType::MaxVariance:
                score = forceVarianceTrace(variances[i]);
                break;

            case AcquisitionType::PriorityCascade:
            case AcquisitionType::TPE:
            case AcquisitionType::PSBAX:
            case AcquisitionType::IMSPE:
                // PriorityCascade and TPE are chain-level selectors whose
                // full logic lives in GPNEB.cpp; reached through this
                // per-image helper they fall back to variance-greedy
                // scoring over every channel in the acquired observation.
                // Full chain IMSPE, TPE, and PS-BAX use posterior covariance
                // in GPNEB.cpp.
                // DOI: 10.1214/ss/1177012413; 10.1023/A:1008306431147.
                score = joint_variance;
                break;

            case AcquisitionType::ExpectedImprovement:
                // EI resolves saddle energy, but its variance is a projection
                // of the same joint posterior used by every acquisition.
                score = nonNegativeFinite(variances[i].energy);
                break;

            case AcquisitionType::MaxForce:
                score = f_norm;
                break;

            case AcquisitionType::UCB: {
                score = f_norm + kappa * force_sigma;
                break;
            }

            case AcquisitionType::ThompsonSampling: {
                // Sample force from GP posterior
                if (rng && force_sigma > 0.0) {
                    std::normal_distribution<double> dist(f_norm, force_sigma);
                    score = dist(*rng);
                } else {
                    score = f_norm;
                }
                break;
            }
        }

        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    // Fallback: pick first unevaluated
    if (best_idx < 0) {
        for (int i = 0; i < n; ++i) {
            if (!evaluated[i]) {
                best_idx = i;
                break;
            }
        }
    }

    return best_idx;
}

std::vector<int> expandToTriplet(int center, int n_total)
{
    std::vector<int> triplet;
    int lo = std::max(1, center - 1);
    int hi = std::min(n_total - 2, center + 1);
    for (int i = lo; i <= hi; ++i) {
        triplet.push_back(i);
    }
    return triplet;
}

}  // namespace neb
}  // namespace gpr
