// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "TrustRadius.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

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

double TrustRadius::emdLipschitzRate(const Eigen::VectorXd& step) const
{
    const gpr::FieldMatrixIdx& types = atoms_config_.atoms_mov.type;
    const Eigen::Index num_atoms = step.size() / 3;
    if (step.size() % 3 != 0 || types.size() != num_atoms || num_atoms == 0) {
        // Type index does not line up with the step size: fall back to the
        // whole-vector norm, a valid (looser) upper bound of the per-type
        // averaged rate.
        return step.norm();
    }

    std::map<gpr::Index_t, double> sum_by_type;
    std::map<gpr::Index_t, int> count_by_type;
    for (Eigen::Index i = 0; i < num_atoms; ++i) {
        const double atom_step = step.segment(3 * i, 3).norm();
        // std::max keeps the finite value when the other is NaN.
        if (!std::isfinite(atom_step)) {
            return std::numeric_limits<double>::infinity();
        }
        const gpr::Index_t type = types(0, i);
        sum_by_type[type] += atom_step;
        count_by_type[type] += 1;
    }

    double rate = 0.0;
    for (const auto& [type, sum]: sum_by_type) {
        rate = std::max(rate, sum / count_by_type[type]);
    }
    return rate;
}

double TrustRadius::certifiedLineStep(const Eigen::VectorXd& x_from,
                                      const Eigen::VectorXd& x_to,
                                      double radius) const
{
    if (!(radius >= 0.0) || !std::isfinite(radius)) return 0.0;
    if (x_from.size() != x_to.size() || x_from.size() == 0) return 0.0;

    if (use_atomic_metric_ && has_atoms_config_ &&
        metric_ != DistanceMetricType::EMD) {
        // The Lipschitz rate above is derived for EMD (and the plain
        // Euclidean fallback); RMSD/MAX_1D_LOG are not covered, so refuse
        // to certify rather than ship an unverified bound.
        return 0.0;
    }

    const double d_from = distanceToTraining(x_from);
    if (!std::isfinite(d_from)) return 0.0;

    const Eigen::VectorXd step = x_to - x_from;
    // std::clamp keeps NaN. std::max keeps the finite value when the
    // other is NaN.
    if (step.hasNaN()) return 0.0;

    const double rate = (use_atomic_metric_ && has_atoms_config_)
                            ? emdLipschitzRate(step)
                            : step.norm();
    if (rate <= 0.0) {
        return d_from <= radius ? 1.0 : 0.0;
    }
    return std::clamp((radius - d_from) / rate, 0.0, 1.0);
}

bool TrustRadius::isWithinTrust(const Eigen::VectorXd& x_new,
                                double radius) const
{
    return distanceToTraining(x_new) <= radius;
}

bool TrustRadius::projectLineToTrustBoundary(const Eigen::VectorXd& x_current,
                                             const Eigen::VectorXd& x_trial,
                                             double radius,
                                             Eigen::VectorXd& x_projected) const
{
    x_projected = x_trial;
    if (!(radius >= 0.0) || !std::isfinite(radius)) return false;
    if (x_current.size() != x_trial.size()) {
        x_projected = x_current;
        return false;
    }

    const double trial_distance = distanceToTraining(x_trial);
    if (!std::isfinite(trial_distance) || trial_distance <= radius) {
        return false;
    }

    const double current_distance = distanceToTraining(x_current);
    if (!std::isfinite(current_distance) || current_distance > radius) {
        x_projected = x_current;
        return false;
    }

    const Eigen::VectorXd step = x_trial - x_current;
    if (step.squaredNorm() == 0.0) {
        x_projected = x_current;
        return false;
    }

    auto project_by_bisection = [&](const double upper_alpha) {
        double lo = 0.0;
        double hi = upper_alpha;
        for (int iter = 0; iter < std::numeric_limits<double>::digits; ++iter) {
            const double alpha = 0.5 * (lo + hi);
            const Eigen::VectorXd candidate = x_current + alpha * step;
            const double candidate_distance = distanceToTraining(candidate);
            if (std::isfinite(candidate_distance) &&
                candidate_distance <= radius) {
                lo = alpha;
            } else {
                hi = alpha;
            }
        }
        x_projected = x_current + lo * step;
    };

    const bool rate_established =
        !use_atomic_metric_ ||
        (has_atoms_config_ && metric_ == DistanceMetricType::EMD);
    if (rate_established) {
        double alpha = certifiedLineStep(x_current, x_trial, radius);
        if (alpha > 0.0) alpha = std::nextafter(alpha, 0.0);
        x_projected = x_current + alpha * step;
        const double projected_distance = distanceToTraining(x_projected);
        if (!std::isfinite(projected_distance) || projected_distance > radius) {
            project_by_bisection(alpha);
        }
        return true;
    }

    // RMSD/MAX_1D_LOG: no closed-form Lipschitz rate is established for
    // these metrics, so fall back to bisection. The count is tied to the
    // mantissa width of double precision and is therefore deterministic
    // without a tunable tolerance.
    project_by_bisection(1.0);
    return true;
}

}  // namespace gpr
