// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <rgmin.h>

#include <cmath>
#include <cstddef>
#include <limits>

#include "../ml/RgminAbi.h"
#include "IRAAlign.h"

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
