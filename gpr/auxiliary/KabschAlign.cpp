// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "IRAAlign.h"

namespace aux {

Eigen::VectorXd kabschAlignProductToReactant(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions)
{
    const Eigen::Index n = reactant_positions.size();
    if (n == 0 || n != product_positions.size() || n % 3 != 0) {
        return product_positions;
    }
    const int nat = static_cast<int>(n / 3);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> react(
        reactant_positions.data(), 3, nat);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> prod(
        product_positions.data(), 3, nat);

    const Eigen::Vector3d react_centroid = react.rowwise().mean();
    const Eigen::Vector3d prod_centroid = prod.rowwise().mean();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> react_c =
        react.colwise() - react_centroid;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> prod_c =
        prod.colwise() - prod_centroid;

    // Covariance of the centred clouds; the SVD gives the rotation that
    // minimises sum_i || R (prod_i - prod_c) - (react_i - react_c) ||^2.
    const Eigen::Matrix3d covariance = prod_c * react_c.transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
    // Reflection guard: force a proper rotation (det = +1) rather than a
    // roto-reflection, which would mirror the structure.
    d(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0.0
                  ? -1.0
                  : 1.0;
    const Eigen::Matrix3d rotation =
        svd.matrixV() * d * svd.matrixU().transpose();

    Eigen::VectorXd aligned(n);
    Eigen::Map<Eigen::Matrix<double, 3, Eigen::Dynamic>> out(aligned.data(), 3,
                                                             nat);
    out = (rotation * prod_c).colwise() + react_centroid;
    return aligned;
}

}  // namespace aux
