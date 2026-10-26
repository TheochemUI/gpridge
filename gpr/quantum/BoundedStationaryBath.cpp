// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "HarmonicReference.h"

namespace gpr::quantum {
Eigen::MatrixXd boundedStationaryBathReference(
    const Eigen::MatrixXd& hessian, const Eigen::MatrixXd& directions)
{
    const auto d = hessian.rows(), k = directions.cols();
    if (!d || hessian.cols() != d || !k || k > d || directions.rows() != d ||
        !hessian.allFinite() || !directions.allFinite() ||
        (hessian - hessian.transpose()).norm() >
            1e-12 * std::max(1., hessian.norm()))
        throw std::invalid_argument(
            "Finite symmetric curvature and matching reaction span required");
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(directions);
    if (qr.rank() != k)
        throw std::invalid_argument("Independent reaction directions required");
    const Eigen::MatrixXd w =
        qr.householderQ() * Eigen::MatrixXd::Identity(d, k);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(
        .5 * (hessian + hessian.transpose()));
    if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite())
        throw std::runtime_error("Bounded bath eigensolve failed");
    const double tol =
        128 * std::numeric_limits<double>::epsilon() * d * hessian.norm();
    const Eigen::Index positive = (eig.eigenvalues().array() > tol).count();
    if (!positive) return Eigen::MatrixXd::Zero(d, d);
    const Eigen::MatrixXd c =
        eig.eigenvectors().rightCols(positive) *
        eig.eigenvalues().tail(positive).cwiseSqrt().asDiagonal();
    const Eigen::MatrixXd t = c.transpose() * w;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(t, Eigen::ComputeFullU);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("Reaction-span bath projection failed");
    const double threshold = 128 * std::numeric_limits<double>::epsilon() * d *
                             std::sqrt(hessian.norm());
    const Eigen::Index removed =
        (svd.singularValues().array() > threshold).count();
    const Eigen::MatrixXd b = c * svd.matrixU().rightCols(positive - removed);
    const Eigen::MatrixXd result = b * b.transpose();
    if (!result.allFinite())
        throw std::overflow_error("Nonfinite bounded bath curvature");
    return result;
}
}  // namespace gpr::quantum
