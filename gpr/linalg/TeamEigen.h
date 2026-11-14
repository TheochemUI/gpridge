// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>

namespace gpr::linalg {

/// Ascending eigenpairs of a symmetric matrix.
///
/// With OpenBLAS this reduces the matrix by a blocked Householder
/// tridiagonalization. The trailing update runs on the OpenMP team in fixed
/// row tiles, and each tile is one BLAS product. A team of one walks the
/// same tiles, so the pairs do not follow the team size. Without OpenBLAS,
/// Eigen's symmetric eigensolver is used. Returns false when the order is
/// not square or a LAPACK call fails.
bool teamDivideConquerEigen(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                            Eigen::MatrixXd& evecs);

/// Covariance eigensolve used by the stable basis: LAPACK dsyevr (MRRR),
/// range all, lower triangle, on the OpenBLAS team already configured.
bool covarianceDsyevr(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                      Eigen::MatrixXd& evecs);

}  // namespace gpr::linalg
