// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/**
 * @file EigenBackend.h
 * @brief Default linalg backend — header-only Eigen implementations.
 *
 * Each function wraps the Eigen expression-template code that was previously
 * inline in GaussianProcessRegression.cpp.  When @c use_openblas is enabled,
 * Eigen internally delegates the heavy operations to BLAS/LAPACK, so this
 * backend composes transparently with OpenBLAS/MKL.
 *
 * All functions are @c inline — the compiler produces identical code to what
 * existed before the abstraction layer was introduced.
 */

#ifndef GPR_LINALG_EIGENBACKEND_H_
#define GPR_LINALG_EIGENBACKEND_H_

#include <Eigen/Cholesky>

#include "CovarianceEquilibration.h"

namespace gpr {
namespace linalg {

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    Eigen::LLT<EigenMatrix> llt;
    llt.compute(EigenMatrix::NullaryExpr(
        C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
            return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
        }));
    // Only Success means a usable factor. Testing != NumericalIssue also
    // accepted NoConvergence and InvalidInput, and the other backends all
    // test their LAPACK/cuSOLVER info against 0. Leave L untouched on
    // failure so a caller that ignores the result cannot pick up a partial
    // factor.
    if (llt.info() != Eigen::Success) return false;
    L = llt.matrixL();
    scaling.restoreFactor(L);
    return true;
}

inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    return L.triangularView<Eigen::Lower>().solve(b);
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    return L.transpose().triangularView<Eigen::Upper>().solve(b);
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    return L.triangularView<Eigen::Lower>().solve(B);
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    return L.transpose().triangularView<Eigen::Upper>().solve(B);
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

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_EIGENBACKEND_H_
