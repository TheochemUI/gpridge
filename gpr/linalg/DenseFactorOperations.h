// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
#define GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_

#include "../../backend/Macros.h"
#include "CholeskyReductions.h"
#include "DenseFactorTrace.h"
#include "ExactSchur.h"
#include "TeamFactor.h"

namespace gpr::linalg {

// Solve in physical units with the same kernels for every worker budget.
inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    return hostSolveVector(L, true, b);
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    return hostSolveVector(L, false, b);
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    return hostSolveMatrix(L, true, B);
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    return hostSolveMatrix(L, false, B);
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return columnSquaredNormsExact(X);
}

inline Eigen::VectorXd bordered_cholesky_diagonal(const EigenMatrix& L,
                                                  const EigenMatrix& B,
                                                  const Eigen::VectorXd& prior)
{
    return borderedCholeskyDiagonal(prior, forward_solve_mat(L, B), L);
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    return hostCholeskyInverse(L);
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    return hostTraceProduct(A, B);
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    return sumLogDiagonal(L);
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
