// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <rgmin.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "../ml/RgminAbi.h"
#include "IRAAlign.h"
#include "LebedevLaikov.h"

namespace aux {

namespace {

// rgmin's Horn quaternion alignment with unit masses and no periodic axis:
// mobile is rotated about its centroid and placed on the reference
// centroid, and rmsd is sqrt(sum_i |R m_i - r_i|^2 / n_atoms).
bool rigidAlign(const Eigen::VectorXd& reference, Eigen::VectorXd& mobile,
                double& rmsd)
{
    const Eigen::Index n = reference.size();
    if (n == 0 || n != mobile.size() || n % 3 != 0) return false;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    return rgmin_rigid_align(mobile.data(), reference.data(),
                             static_cast<std::size_t>(n), nullptr, 0, 0, 0, 0,
                             &rmsd) == RGMIN_SUCCESS;
}

}  // namespace

namespace detail {

OracleOrientation kabschOrientation(const Eigen::VectorXd& reference,
                                    const Eigen::VectorXd& positions)
{
    OracleOrientation out;
    out.positions = positions;
    const Eigen::Index n = positions.size();
    if (n == 0 || n != reference.size() || n % 3 != 0 ||
        !reference.allFinite() || !positions.allFinite())
        return out;
    // The library writes the aligned positions and does not return the
    // rotation. The force pullback needs that rotation, so it is read
    // back from the point map the library produced.
    Eigen::VectorXd aligned = positions;
    double rmsd = 0.0;
    if (!rigidAlign(reference, aligned, rmsd)) return out;
    const int nat = static_cast<int>(n / 3);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> prod(
        positions.data(), 3, nat);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> placed(
        aligned.data(), 3, nat);
    const Eigen::Vector3d prod_centroid = prod.rowwise().mean();
    const Eigen::Vector3d placed_centroid = placed.rowwise().mean();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> prod_c =
        prod.colwise() - prod_centroid;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> placed_c =
        placed.colwise() - placed_centroid;
    const Eigen::Matrix3d covariance = prod_c * placed_c.transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d proper = Eigen::Matrix3d::Identity();
    proper(2, 2) =
        (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0.0 ? -1.0
                                                                        : 1.0;
    const Eigen::Matrix3d rotation =
        svd.matrixV() * proper * svd.matrixU().transpose();
    const Eigen::Vector3d translation =
        placed_centroid - rotation * prod_centroid;
    double dev = 0.0;
    for (Eigen::Index i = 0; i < n; ++i)
        dev = std::max(dev, std::fabs(aligned[i] - positions[i]));
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const double ident = (row == col) ? 1.0 : 0.0;
            dev = std::max(dev, std::fabs(rotation(row, col) - ident));
        }
        dev = std::max(dev, std::fabs(translation[row]));
    }
    // An alignment inside this gate is the identity frame, so the caller
    // coordinates stay bit-equal.
    if (dev < 1.0e-9) return out;
    out.positions = std::move(aligned);
    out.rotation = rotation;
    out.translation = translation;
    out.passthrough = false;
    return out;
}

}  // namespace detail

Eigen::VectorXd kabschAlignProductToReactant(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions)
{
    Eigen::VectorXd aligned = product_positions;
    double rmsd = 0.0;
    if (!rigidAlign(reactant_positions, aligned, rmsd))
        return product_positions;
    return aligned;
}

double rigidAlignedRmsd(const Eigen::VectorXd& reference,
                        const Eigen::VectorXd& mobile)
{
    Eigen::VectorXd aligned = mobile;
    double rmsd = std::numeric_limits<double>::quiet_NaN();
    if (!reference.allFinite() || !mobile.allFinite() ||
        !rigidAlign(reference, aligned, rmsd))
        return std::numeric_limits<double>::quiet_NaN();
    return rmsd;
}

}  // namespace aux
