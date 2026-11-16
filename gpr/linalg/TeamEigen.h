// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>

namespace gpr::linalg {

/// Ascending eigenpairs of a symmetric matrix.
///
/// Eigen's blocked Householder tridiagonalization, compiled without a BLAS
/// kernel. The pairs do not follow the OpenBLAS microkernel or the thread
/// count. Returns false when the order is not square or the solver fails.
bool teamDivideConquerEigen(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                            Eigen::MatrixXd& evecs);

/// Covariance eigensolve used by the stable basis. Eigen's symmetric
/// eigensolver, range all, lower triangle. The pairs do not follow the
/// OpenBLAS microkernel.
bool covarianceDsyevr(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                      Eigen::MatrixXd& evecs);

}  // namespace gpr::linalg
