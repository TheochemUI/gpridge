// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "ScaleFreeTrustRegion.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace gpr {

double medianPairwiseDistance(const EigenMatrix& R_train)
{
    const int n = static_cast<int>(R_train.rows());
    if (n < 2) return 0.0;  // no inter-sample spread

    std::vector<double> pair_dists;
    pair_dists.reserve(static_cast<std::size_t>(n) * (n - 1) / 2);
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double d = (R_train.row(i) - R_train.row(j)).norm();
            if (std::isfinite(d)) pair_dists.push_back(d);
        }
    }
    if (pair_dists.empty()) return 0.0;

    const std::size_t m = pair_dists.size();
    const std::size_t mid = m / 2;
    std::nth_element(pair_dists.begin(), pair_dists.begin() + mid,
                     pair_dists.end());
    double median = pair_dists[mid];
    if (m % 2 == 0) {
        const double lo =
            *std::max_element(pair_dists.begin(), pair_dists.begin() + mid);
        median = 0.5 * (lo + median);
    }
    return median;
}

void ScaleFreeTrustRegion::raiseCeiling(double ceiling)
{
    if (!(std::isfinite(ceiling) && ceiling > 0.0)) return;
    if (!std::isfinite(cfg_.radius_ceiling) || ceiling > cfg_.radius_ceiling)
        cfg_.radius_ceiling = ceiling;
}

void ScaleFreeTrustRegion::initFromTrainingSpread(double median_pairwise_spread)
{
    spread_ =
        (std::isfinite(median_pairwise_spread) && median_pairwise_spread > 0.0)
            ? median_pairwise_spread
            : 0.0;
    const double raw = cfg_.tau * spread_;
    radius_ = std::min(cfg_.radius_ceiling, std::max(cfg_.radius_floor, raw));
}

double ScaleFreeTrustRegion::updateRadiusFromRhoValue(double rho)
{
    if (!std::isfinite(rho)) {
        radius_ = std::max(cfg_.radius_floor, cfg_.shrink_factor * radius_);
        return radius_;
    }
    if (rho > cfg_.rho_grow) {
        radius_ = std::min(cfg_.radius_ceiling, cfg_.grow_factor * radius_);
    } else if (rho < cfg_.rho_shrink) {
        radius_ = std::max(cfg_.radius_floor, cfg_.shrink_factor * radius_);
    }
    return radius_;
}

double ScaleFreeTrustRegion::updateRadiusFromRho(double actual_change,
                                                 double predicted_change)
{
    if (!std::isfinite(predicted_change) ||
        std::abs(predicted_change) <= cfg_.radius_floor) {
        return updateRadiusFromRhoValue(0.0);
    }
    return updateRadiusFromRhoValue(actual_change / predicted_change);
}

bool ScaleFreeTrustRegion::stepWithinVarianceFloor(
    double predicted_sigma, double max_grad_component) const
{
    if (!std::isfinite(predicted_sigma) || predicted_sigma < 0.0) return false;
    const double scale =
        cfg_.variance_floor_kappa * std::abs(max_grad_component);
    return predicted_sigma <= scale;
}

SaddleCertificate certifyFinalSaddle(
    double true_pes_saddle_force, double conv_tol,
    const std::vector<double>& per_image_variance, double variance_envelope)
{
    SaddleCertificate cert;
    cert.force_ok = std::isfinite(true_pes_saddle_force) &&
                    true_pes_saddle_force < conv_tol;

    bool var_ok = !per_image_variance.empty();
    for (const double v: per_image_variance) {
        const double vv =
            std::isfinite(v) ? std::max(0.0, v) : variance_envelope + 1.0;
        if (vv > variance_envelope) {
            var_ok = false;
            break;
        }
    }
    cert.variance_ok = var_ok;
    cert.certified = cert.force_ok && cert.variance_ok;
    return cert;
}

}  // namespace gpr
