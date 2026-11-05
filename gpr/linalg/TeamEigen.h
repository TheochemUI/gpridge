// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <Eigen/Core>

namespace gpr::linalg {

/// Ascending eigenpairs of a symmetric matrix.
///
/// With OpenBLAS this is LAPACK dsyevd on one BLAS thread. The OpenMP team
/// does not enter the product, so a team of one and a larger team write the
/// same pairs. Without OpenBLAS, Eigen's symmetric eigensolver is used.
/// Returns false when the order is not square or the solver fails.
bool teamDivideConquerEigen(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                            Eigen::MatrixXd& evecs);

}  // namespace gpr::linalg
