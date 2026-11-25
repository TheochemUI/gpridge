// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#ifdef EIGEN_DONT_VECTORIZE
#error "This fixture must instantiate vectorized Eigen code."
#endif

namespace {

struct InstantiateVectorizedEigen {
    InstantiateVectorizedEigen()
    {
        Eigen::MatrixXd matrix = Eigen::MatrixXd::Identity(8, 8);
        matrix(0, 1) = matrix(1, 0) = 0.25;
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);
        volatile double sum =
            (matrix * matrix).sum() + solver.eigenvalues().sum();
        (void)sum;
    }
};

InstantiateVectorizedEigen instantiate_vectorized_eigen;

}  // namespace
