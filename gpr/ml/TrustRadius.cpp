// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "TrustRadius.h"

#include <cmath>
#include <limits>

namespace gpr {

void TrustRadius::setTrainingData(const EigenMatrix& R_train)
{
    R_train_ = R_train;
}

double TrustRadius::distanceToTraining(const Eigen::VectorXd& x_new) const
{
    const int n = static_cast<int>(R_train_.rows());
    if (n == 0) {
        return std::numeric_limits<double>::infinity();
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
