// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>

namespace gpr::linalg {

/// @brief Ascending covariance eigenpairs from the symmetric lower triangle.
///
/// The solver uses Eigen without BLAS and canonicalizes signs and ties before
/// returning the columns to a GP update. A nonsquare or failed solve returns
/// false and leaves both outputs unchanged.
bool covarianceEigenpairs(const Eigen::MatrixXd& sym, Eigen::VectorXd& evals,
                          Eigen::MatrixXd& evecs);

}  // namespace gpr::linalg

