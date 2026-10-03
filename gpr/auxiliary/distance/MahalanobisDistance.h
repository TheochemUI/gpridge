// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_DISTANCE_MAHALANOBISDISTANCE_H_
#define GPR_AUXILIARY_DISTANCE_MAHALANOBISDISTANCE_H_

#include <cmath>
#include <stdexcept>

#include <Eigen/Cholesky>

#include "DistanceBase.h"

namespace aux::distance {

/// Example distance, not a DistanceMetricType and not the minimizer cutoff.
/// d(x, y) = sqrt((x - y)^T Sigma^{-1} (x - y)) on flattened configuration
/// rows. An identity covariance is Euclidean distance. It does not replace EMD.
class MahalanobisDistance : public DistanceBase {
public:
    explicit MahalanobisDistance(const Eigen::MatrixXd& covariance)
        : covariance_(covariance), factor_(covariance)
    {
        if (covariance_.rows() < 1 || covariance_.cols() != covariance_.rows())
            throw std::invalid_argument(
                "Mahalanobis covariance must be square and non-empty");
        if (factor_.info() != Eigen::Success)
            throw std::invalid_argument(
                "Mahalanobis covariance must be symmetric positive definite");
    }

    void distance(const gpr::Coord& x1, const gpr::Coord& x2,
                  const gpr::AtomsConfiguration& /*conf_info*/,
                  gpr::FieldMatrixd& dist) const override
    {
        if (x1.cols() != covariance_.rows() || x2.cols() != covariance_.rows())
            throw std::invalid_argument(
                "Mahalanobis rows must match the covariance dimension");
        dist.resize(x1.rows(), x2.rows());
        for (Eigen::Index n = 0; n < x1.rows(); ++n) {
            for (Eigen::Index m = 0; m < x2.rows(); ++m) {
                const Eigen::VectorXd delta =
                    x1.row(n).transpose() - x2.row(m).transpose();
                const Eigen::VectorXd solved = factor_.solve(delta);
                const double quad = delta.dot(solved);
                dist(n, m) = std::sqrt(quad > 0.0 ? quad : 0.0);
            }
        }
    }

private:
    Eigen::MatrixXd covariance_;
    Eigen::LLT<Eigen::MatrixXd> factor_;
};

}  // namespace aux::distance

#endif
