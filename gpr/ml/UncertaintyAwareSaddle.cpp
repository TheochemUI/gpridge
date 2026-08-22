// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include "gpr/ml/UncertaintyAwareSaddle.h"

#include <Eigen/Cholesky>
#include <cmath>
#include <stdexcept>

namespace gpr {
namespace uasaddle {

namespace {

/// Sigma^{-1} d through a Cholesky solve. Refuses a covariance that is not
/// positive definite rather than returning a direction built from a failed
/// factorization.
Eigen::VectorXd solveCovariance(const Eigen::MatrixXd& covariance,
                                const Eigen::VectorXd& d)
{
    const Eigen::LLT<Eigen::MatrixXd> llt(covariance);
    if (llt.info() != Eigen::Success) {
        throw std::invalid_argument(
            "uncertainty-aware saddle: force covariance is not positive "
            "definite");
    }
    return llt.solve(d);
}

void checkShapes(const Eigen::VectorXd& tangent,
                 const Eigen::MatrixXd& covariance)
{
    const Eigen::Index n = tangent.size();
    if (n == 0 || covariance.rows() != n || covariance.cols() != n) {
        throw std::invalid_argument(
            "uncertainty-aware saddle: tangent and covariance disagree");
    }
    if (!tangent.allFinite() || !covariance.allFinite()) {
        throw std::invalid_argument(
            "uncertainty-aware saddle: non-finite input");
    }
}

}  // namespace

Eigen::MatrixXd obliqueNormalProjector(const Eigen::VectorXd& tangent,
                                       const Eigen::MatrixXd& force_covariance)
{
    checkShapes(tangent, force_covariance);
    const Eigen::VectorXd w = solveCovariance(force_covariance, tangent);
    const double denom = tangent.dot(w);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        throw std::invalid_argument(
            "uncertainty-aware saddle: tangent has no Sigma^{-1} norm");
    }
    const Eigen::Index n = tangent.size();
    return Eigen::MatrixXd::Identity(n, n) - (tangent * w.transpose()) / denom;
}

Eigen::VectorXd projectPerpendicular(const Eigen::VectorXd& force,
                                     const Eigen::VectorXd& tangent,
                                     const Eigen::MatrixXd& force_covariance)
{
    checkShapes(tangent, force_covariance);
    if (force.size() != tangent.size() || !force.allFinite()) {
        throw std::invalid_argument(
            "uncertainty-aware saddle: force does not match the tangent");
    }
    const Eigen::VectorXd w = solveCovariance(force_covariance, tangent);
    const double denom = tangent.dot(w);
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        throw std::invalid_argument(
            "uncertainty-aware saddle: tangent has no Sigma^{-1} norm");
    }
    // P F = F - tau (w . F) / (tau . w), with w = Sigma^{-1} tau.
    return force - tangent * (w.dot(force) / denom);
}

Eigen::VectorXd projectPerpendicularIsotropic(const Eigen::VectorXd& force,
                                              const Eigen::VectorXd& tangent)
{
    const double nrm2 = tangent.squaredNorm();
    if (!(nrm2 > 0.0)) return force;
    return force - tangent * (tangent.dot(force) / nrm2);
}

Eigen::VectorXd covarianceWeightedRotationForce(
    const Eigen::VectorXd& force_one, const Eigen::VectorXd& force_two,
    const Eigen::VectorXd& axis, const Eigen::MatrixXd& force_covariance)
{
    checkShapes(axis, force_covariance);
    if (force_one.size() != axis.size() || force_two.size() != axis.size()) {
        throw std::invalid_argument(
            "uncertainty-aware saddle: dimer forces do not match the axis");
    }
    const Eigen::VectorXd difference = force_one - force_two;
    return -2.0 * projectPerpendicular(difference, axis, force_covariance);
}

double directionalUncertainty(const Eigen::VectorXd& direction,
                              const Eigen::MatrixXd& force_covariance)
{
    checkShapes(direction, force_covariance);
    const double nrm = direction.norm();
    if (!(nrm > 0.0)) return 0.0;
    const double q = direction.dot(force_covariance * direction);
    return std::sqrt(std::max(0.0, q)) / nrm;
}

}  // namespace uasaddle
}  // namespace gpr
