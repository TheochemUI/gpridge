// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "AcquisitionStrategy.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr {
namespace neb {

double perpendicularSigma(const Eigen::VectorXd& gradient_variance,
                          const Eigen::VectorXd& tangent)
{
    // sigma_perp = sqrt(sum_d sigma_d^2 * (1 - tau_d^2))
    double sum = 0.0;
    for (Eigen::Index d = 0; d < gradient_variance.size(); ++d) {
        double tau_d = (d < tangent.size()) ? tangent(d) : 0.0;
        sum += std::max(0.0, gradient_variance(d)) * (1.0 - tau_d * tau_d);
    }
    return std::sqrt(std::max(0.0, sum));
}

int selectNextImage(const std::vector<Eigen::VectorXd>& neb_forces,
                    const std::vector<double>& variances,
                    const std::vector<Eigen::VectorXd>& /*tangents*/,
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

        switch (strategy) {
            case AcquisitionType::MaxVariance:
                score = variances[i];
                break;

            case AcquisitionType::PriorityCascade:
            case AcquisitionType::TPE:
            case AcquisitionType::PSBAX:
            case AcquisitionType::IMSPE:
            case AcquisitionType::ExpectedImprovement:
                // PriorityCascade and TPE are chain-level selectors whose
                // full logic lives in GPNEB.cpp; reached through this
                // per-image helper they fall back to variance-greedy
                // scoring, identical to the marginal IMSPE/EI ranking.
                // This helper only receives marginal variances. Under the
                // diagonal posterior model, IMSPE gain is v^2/(v+s_n^2)
                // and neutral-mean EI is sigma/sqrt(2*pi), so both rank
                // candidates by variance. Full chain IMSPE/EI uses the
                // posterior covariance and energy means in GPNEB.cpp.
                // DOI: 10.1214/ss/1177012413; 10.1023/A:1008306431147.
                score = std::max(0.0, variances[i]);
                break;

            case AcquisitionType::MaxForce:
                score = f_norm;
                break;

            case AcquisitionType::UCB: {
                // sigma_perp from gradient variance (approximate as scalar)
                double sigma = std::sqrt(std::max(0.0, variances[i]));
                score = f_norm + kappa * sigma;
                break;
            }

            case AcquisitionType::ThompsonSampling: {
                // Sample force from GP posterior
                double sigma = std::sqrt(std::max(0.0, variances[i]));
                if (rng && sigma > 0.0) {
                    std::normal_distribution<double> dist(f_norm, sigma);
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
