// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "TeamEigen.h"

#include <Eigen/Eigenvalues>
#include <limits>

#include "CanonicalEigen.h"

namespace gpr::linalg {

bool covarianceEigenpairs(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                          Eigen::MatrixXd& evecs)
{
    if (sym.rows() != sym.cols()) return false;
    if (sym.rows() > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return false;
    const int n = static_cast<int>(sym.rows());
    if (n == 0) {
        evals.resize(0);
        evecs.resize(0, 0);
        return true;
    }
    // Eigen's blocked tridiagonalization, compiled without a BLAS kernel.
    // The pairs do not follow OPENBLAS_CORETYPE.
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
        sym.selfadjointView<Eigen::Lower>());
    if (solver.info() != Eigen::Success) return false;
    evals = solver.eigenvalues();
    evecs = solver.eigenvectors();
    canonicalizeEigenpairs(evals, evecs);
    return true;
}

}  // namespace gpr::linalg
