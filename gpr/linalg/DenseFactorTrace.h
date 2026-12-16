// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_FACTOR_TRACE_H_
#define GPR_LINALG_DENSE_FACTOR_TRACE_H_

#include <limits>

#include "../../backend/Macros.h"

namespace gpr::linalg {

// Eigen's blas header declares dtrsm_ when EIGEN_USE_BLAS is set, and
// that declaration is the one the BLAS path calls. The default build
// leaves the macro unset and solves with Eigen's triangular view. That
// default is the reference trajectory.

#if defined(EIGEN_USE_BLAS)
/// tr(K^{-1} A) for a dense factor K = L L^T already in hand.
///
/// Two rank-local triangular solves through dtrsm_. traceInverseProduct
/// calls this for the hyperparameter gradient when eigen_use_blas is on.
/// The factor stays on this rank. Under ScaLAPACK and SLATE,
/// forward_solve_mat scatters its factor into DistributedState::cache_L
/// and runs a collective, so a rank-local LLT, such as one SVGD particle,
/// stays on this function.
inline double trace_solve_product(const EigenMatrix& L, const EigenMatrix& A)
{
    if (L.rows() != L.cols() || A.rows() != L.rows() || A.cols() != L.cols())
        return std::numeric_limits<double>::quiet_NaN();
    if (L.rows() == 0) return 0.0;
    EigenMatrix solved = A;
    const int n = static_cast<int>(L.rows());
    const double alpha = 1.0;
    char side = 'L';
    char lower = 'L';
    char no_trans = 'N';
    char trans = 'T';
    char diag = 'N';
    dtrsm_(&side, &lower, &no_trans, &diag, &n, &n, &alpha, L.data(), &n,
           solved.data(), &n);
    dtrsm_(&side, &lower, &trans, &diag, &n, &n, &alpha, L.data(), &n,
           solved.data(), &n);
    return solved.trace();
}
#else
/// tr(K^{-1} A) for a dense factor K = L L^T already in hand.
///
/// Eigen's triangular solve on this rank. traceInverseProduct calls this
/// for the hyperparameter gradient. The default build is this path.
/// The factor stays on this rank. Under ScaLAPACK and SLATE,
/// forward_solve_mat scatters its factor into DistributedState::cache_L
/// and runs a collective, so a rank-local LLT, such as one SVGD particle,
/// stays on this function.
inline double trace_solve_product(const EigenMatrix& L, const EigenMatrix& A)
{
    if (L.rows() != L.cols() || A.rows() != L.rows() || A.cols() != L.cols())
        return std::numeric_limits<double>::quiet_NaN();
    if (L.rows() == 0) return 0.0;
    const EigenMatrix solved =
        L.transpose().triangularView<Eigen::Upper>().solve(
            L.triangularView<Eigen::Lower>().solve(A));
    return solved.trace();
}
#endif

/// tr(K^{-1}) = ||L^{-1}||_F^2 for a dense factor already in hand.
/// Same rank-local rule as trace_solve_product.
inline double dense_factor_inverse_trace(const EigenMatrix& L)
{
    if (L.rows() != L.cols()) return std::numeric_limits<double>::quiet_NaN();
    if (L.rows() == 0) return 0.0;
    return L.triangularView<Eigen::Lower>()
        .solve(EigenMatrix::Identity(L.rows(), L.cols()))
        .squaredNorm();
}

/// K^{-1} = L^{-T} L^{-1} for a dense factor K = L L^T already in hand.
/// Same rank-local rule as trace_solve_product: never enters a distributed
/// backend cache or collective.
inline EigenMatrix dense_factor_inverse(const EigenMatrix& L)
{
    if (L.rows() != L.cols()) return EigenMatrix();
    const Eigen::Index n = L.rows();
    if (n == 0) return EigenMatrix();
    const EigenMatrix L_inv =
        L.triangularView<Eigen::Lower>().solve(EigenMatrix::Identity(n, n));
    EigenMatrix inv(n, n);
    inv.noalias() = L_inv.transpose() * L_inv;
    return inv;
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_DENSE_FACTOR_TRACE_H_
