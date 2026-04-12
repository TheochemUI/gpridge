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

namespace gpr {
namespace linalg {

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    Eigen::LLT<EigenMatrix> llt;
    llt.compute(C);
    L = llt.matrixL();
    return llt.info() != Eigen::NumericalIssue;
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

/**
 * @brief Compute tr(C^{-1} B) via Cholesky factor without forming C^{-1}.
 *
 * Given C = L L^T, evaluates tr(C^{-1} B) as tr(Y) where Y = L^{-T} L^{-1} B.
 * This avoids the O(n^2) memory and O(n^3) cost of explicitly inverting C.
 */
inline double trace_cholesky_solve(const EigenMatrix& L, const EigenMatrix& B)
{
    EigenMatrix X = L.triangularView<Eigen::Lower>().solve(B);
    L.transpose().triangularView<Eigen::Upper>().solveInPlace(X);
    return X.diagonal().sum();
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    return L.diagonal().array().log().sum();
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_EIGENBACKEND_H_
