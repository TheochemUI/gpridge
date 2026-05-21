// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "TrustRadius.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "../auxiliary/Distance.h"

namespace gpr {

void TrustRadius::setTrainingData(const EigenMatrix& R_train)
{
    R_train_ = R_train;
}

void TrustRadius::setAtomsConfiguration(const AtomsConfiguration& atoms_config)
{
    atoms_config_ = atoms_config;
    has_atoms_config_ = true;
}

void TrustRadius::setDistanceMetric(DistanceMetricType metric)
{
    metric_ = metric;
    use_atomic_metric_ = true;
}

double TrustRadius::distanceToTraining(const Eigen::VectorXd& x_new) const
{
    const int n = static_cast<int>(R_train_.rows());
    if (n == 0) {
        return std::numeric_limits<double>::infinity();
    }

    if (use_atomic_metric_) {
        if (!has_atoms_config_) {
            return std::numeric_limits<double>::infinity();
        }

        Coord query(1, x_new.size());
        query.row(0) = x_new.transpose();

        FieldMatrixd dist;
        aux::Distance distance;
        switch (metric_) {
            case DistanceMetricType::MAX_1D_LOG:
                distance.dist_max1Dlog(query, R_train_, atoms_config_, dist);
                break;
            case DistanceMetricType::RMSD:
                distance.dist_rmsd(query, R_train_, atoms_config_, dist);
                break;
            case DistanceMetricType::EMD:
                distance.dist_emd(query, R_train_, atoms_config_, dist);
                break;
        }
        if (dist.size() == 0) {
            return std::numeric_limits<double>::infinity();
        }
        return dist.minCoeff();
    }

    double min_dist = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        double d = (R_train_.row(i).transpose() - x_new).norm();
        if (d < min_dist) {
            min_dist = d;
        }
    }
    return min_dist;
}

std::vector<int> TrustRadius::kNearestIndices(const Eigen::VectorXd& x_new,
                                              int k) const
{
    const int n = static_cast<int>(R_train_.rows());
    std::vector<int> result;
    if (n == 0 || k <= 0) {
        return result;
    }

    std::vector<double> dists(static_cast<size_t>(n),
                              std::numeric_limits<double>::infinity());
    bool dists_filled = false;

    if (use_atomic_metric_ && has_atoms_config_) {
        Coord query(1, x_new.size());
        query.row(0) = x_new.transpose();

        FieldMatrixd dist;
        aux::Distance distance;
        switch (metric_) {
            case DistanceMetricType::MAX_1D_LOG:
                distance.dist_max1Dlog(query, R_train_, atoms_config_, dist);
                break;
            case DistanceMetricType::RMSD:
                distance.dist_rmsd(query, R_train_, atoms_config_, dist);
                break;
            case DistanceMetricType::EMD:
                distance.dist_emd(query, R_train_, atoms_config_, dist);
                break;
        }
        if (static_cast<int>(dist.size()) == n) {
            for (int i = 0; i < n; ++i) {
                dists[static_cast<size_t>(i)] = *(dist.data() + i);
            }
            dists_filled = true;
        }
    }

    if (!dists_filled) {
        // No atomic metric, or the distance backend returned no rows:
        // rank by the Euclidean vector norm, mirroring distanceToTraining.
        for (int i = 0; i < n; ++i) {
            dists[static_cast<size_t>(i)] =
                (R_train_.row(i).transpose() - x_new).norm();
        }
    }

    result.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        result[static_cast<size_t>(i)] = i;
    }
    const int kk = std::min(k, n);
    std::partial_sort(result.begin(), result.begin() + kk, result.end(),
                      [&](int a, int b) {
                          return dists[static_cast<size_t>(a)] <
                                 dists[static_cast<size_t>(b)];
                      });
    result.resize(static_cast<size_t>(kk));
    // Sort ascending by index so the result is a stable set: callers
    // compare it against a cached selection to decide whether the
    // neighbourhood membership actually turned over.
    std::sort(result.begin(), result.end());
    return result;
}

bool TrustRadius::isWithinTrust(const Eigen::VectorXd& x_new,
                                double radius) const
{
    return distanceToTraining(x_new) <= radius;
}

Eigen::VectorXd TrustRadius::clipToTrust(const Eigen::VectorXd& x_new,
                                         const Eigen::VectorXd& x_ref,
                                         double radius) const
{
    Eigen::VectorXd displacement = x_new - x_ref;
    double dist = displacement.norm();

    if (dist <= radius) {
        return x_new;
    }

    // Scale back to 95% of the trust radius boundary (matches Rust 0.95 factor)
    double scale = radius / dist * 0.95;
    return x_ref + scale * displacement;
}

}  // namespace gpr
