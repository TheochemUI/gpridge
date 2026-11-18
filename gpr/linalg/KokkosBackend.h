// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include "../../backend/Macros.h"

namespace gpr::linalg {

/// Dense operations execute in the installed Kokkos execution space.
/// GPU inputs and results cross the host interface as Eigen matrices.
bool cholesky(const EigenMatrix& covariance, EigenMatrix& factor);
Eigen::VectorXd forward_solve(const EigenMatrix& factor,
                              const Eigen::VectorXd& rhs);
Eigen::VectorXd back_solve(const EigenMatrix& factor,
                           const Eigen::VectorXd& rhs);
EigenMatrix forward_solve_mat(const EigenMatrix& factor,
                              const EigenMatrix& rhs);
EigenMatrix back_solve_mat(const EigenMatrix& factor, const EigenMatrix& rhs);
Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& factor, const EigenMatrix& rhs);
EigenMatrix cholesky_inverse(const EigenMatrix& factor);
double trace_product(const EigenMatrix& first, const EigenMatrix& second);
double log_det_cholesky(const EigenMatrix& factor);

namespace detail {
inline int kokkosSolverExtent(std::size_t extent)
{
    if (extent > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error(
            "Kokkos factor exceeds the solver integer range");
    return static_cast<int>(extent);
}
}  // namespace detail
}  // namespace gpr::linalg
