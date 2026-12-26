// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>

namespace gpr::optim {

/// @brief Expand one mass factor per atom to the packed x, y, z coordinates.
template <typename Derived>
inline Eigen::VectorXd cartesianMasses(const Eigen::MatrixBase<Derived>& masses)
{
    static_assert(Derived::IsVectorAtCompileTime);
    Eigen::VectorXd values(3 * masses.size());
    for (Eigen::Index atom = 0; atom < masses.size(); ++atom)
        values.segment<3>(3 * atom).setConstant(masses(atom));
    return values;
}

/// @brief Form the diagonal of sqrt(M), taking one square root per atom.
inline Eigen::VectorXd cartesianMassRoots(const Eigen::VectorXd& masses)
{
    return cartesianMasses(masses.cwiseSqrt());
}

}  // namespace gpr::optim
