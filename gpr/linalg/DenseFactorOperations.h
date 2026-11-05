// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#ifndef GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
#define GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_

#include "../../backend/Macros.h"
#if defined(USE_OPENMP)
#include "TeamFactor.h"
#endif

namespace gpr::linalg {

// Every operation uses the supplied physical factor. Factorization workspaces
// have no role in solving a system or forming its inverse.
// Under OpenMP the substitutions are the fixed-order team kernels: one
// right-hand side per thread, and a single side splits independent rows.
// The operation order on each entry matches a team of one.
inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
#if defined(USE_OPENMP)
    Eigen::VectorXd x = b;
    teamSolveLower(L, true, x);
    return x;
#else
    return L.triangularView<Eigen::Lower>().solve(b);
#endif
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
#if defined(USE_OPENMP)
    Eigen::VectorXd x = b;
    teamSolveLower(L, false, x);
    return x;
#else
    return L.transpose().triangularView<Eigen::Upper>().solve(b);
#endif
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
#if defined(USE_OPENMP)
    EigenMatrix X = B;
    teamSolveLower(L, true, X);
    return X;
#else
    return L.triangularView<Eigen::Lower>().solve(B);
#endif
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
#if defined(USE_OPENMP)
    EigenMatrix X = B;
    teamSolveLower(L, false, X);
    return X;
#else
    return L.transpose().triangularView<Eigen::Upper>().solve(B);
#endif
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return X.colwise().squaredNorm().transpose();
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    EigenMatrix L_inv = L.triangularView<Eigen::Lower>().solve(
        EigenMatrix::Identity(L.rows(), L.cols()));
    EigenMatrix invC;
    invC.noalias() = L_inv.transpose() * L_inv;
    return invC;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    return A.cwiseProduct(B).sum();
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    return L.diagonal().array().log().sum();
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
