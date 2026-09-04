// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ConstrainedChartCovariance.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace gpr {

ConstrainedChartCovariance::ConstrainedChartCovariance(
    std::shared_ptr<const geometry::InternalCoordinateChart> chart)
    : chart_(std::move(chart))
{
    if (!chart_ || !chart_->valid()) {
        throw std::invalid_argument(
            "constrained chart covariance requires a valid tangent chart");
    }
    if (tangentBasis().rows() != ambientDimension() ||
        tangentBasis().cols() != latentDimension()) {
        throw std::invalid_argument(
            "constrained chart covariance tangent basis has invalid shape");
    }
}

void ConstrainedChartCovariance::requireLatentGram(
    const Eigen::MatrixXd& K_q, Eigen::Index expected_rows) const
{
    if (K_q.rows() != expected_rows || K_q.cols() != expected_rows ||
        !K_q.allFinite()) {
        throw std::invalid_argument(
            "constrained latent covariance K_q has invalid shape or values");
    }
}

Eigen::MatrixXd ConstrainedChartCovariance::projectLatent(
    const Eigen::MatrixXd& K_q) const
{
    requireLatentGram(K_q, latentDimension());
    const Eigen::MatrixXd& N = tangentBasis();
    return N * K_q * N.transpose();
}

Eigen::MatrixXd ConstrainedChartCovariance::projectLatentField(
    const Eigen::MatrixXd& K_q, Eigen::Index n_points) const
{
    if (n_points <= 0) {
        throw std::invalid_argument(
            "constrained latent field requires a positive point count");
    }
    const Eigen::Index rank = latentDimension();
    requireLatentGram(K_q, n_points * rank);
    const Eigen::Index dimensions = ambientDimension();
    const Eigen::MatrixXd& N = tangentBasis();
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(n_points * dimensions, n_points * dimensions);
    for (Eigen::Index i = 0; i < n_points; ++i) {
        for (Eigen::Index j = 0; j < n_points; ++j) {
            const Eigen::MatrixXd block =
                N * K_q.block(i * rank, j * rank, rank, rank) * N.transpose();
            result.block(i * dimensions, j * dimensions, dimensions,
                         dimensions) = block;
        }
    }
    return result;
}

Eigen::MatrixXd ConstrainedChartCovariance::kroneckerAmbient(
    const Eigen::MatrixXd& scalar_kernel) const
{
    if (scalar_kernel.rows() != scalar_kernel.cols() ||
        scalar_kernel.rows() <= 0 || !scalar_kernel.allFinite()) {
        throw std::invalid_argument(
            "constrained scalar kernel has invalid shape or values");
    }
    const Eigen::Index n_points = scalar_kernel.rows();
    const Eigen::Index rank = latentDimension();
    Eigen::MatrixXd K_q =
        Eigen::MatrixXd::Zero(n_points * rank, n_points * rank);
    for (Eigen::Index i = 0; i < n_points; ++i) {
        for (Eigen::Index j = 0; j < n_points; ++j) {
            K_q.block(i * rank, j * rank, rank, rank) =
                scalar_kernel(i, j) * Eigen::MatrixXd::Identity(rank, rank);
        }
    }
    return projectLatentField(K_q, n_points);
}

Eigen::MatrixXd ConstrainedChartCovariance::isotropicAmbient(
    double latent_kernel) const
{
    if (!std::isfinite(latent_kernel)) {
        throw std::invalid_argument(
            "constrained isotropic kernel value must be finite");
    }
    return projectLatent(
        latent_kernel *
        Eigen::MatrixXd::Identity(latentDimension(), latentDimension()));
}

double ConstrainedChartCovariance::ambientVariance(
    const Eigen::MatrixXd& K_q, const Eigen::VectorXd& v) const
{
    requireLatentGram(K_q, latentDimension());
    if (v.size() != ambientDimension() || !v.allFinite()) {
        throw std::invalid_argument(
            "constrained ambient direction has invalid shape or values");
    }
    const Eigen::VectorXd reduced = tangentBasis().transpose() * v;
    return reduced.dot(K_q * reduced);
}

Eigen::VectorXd ConstrainedChartCovariance::liftLatent(
    const Eigen::VectorXd& q) const
{
    if (q.size() != latentDimension() || !q.allFinite()) {
        throw std::invalid_argument(
            "constrained latent vector has invalid shape or values");
    }
    return tangentBasis() * q;
}

}  // namespace gpr
