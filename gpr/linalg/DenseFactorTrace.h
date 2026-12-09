// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_FACTOR_TRACE_H_
#define GPR_LINALG_DENSE_FACTOR_TRACE_H_

#include <limits>

#include "../../backend/Macros.h"

namespace gpr::linalg {

/// tr(K^{-1} A) for a dense factor K = L L^T already in hand.
///
/// The solve is Eigen's triangular solve on that matrix. It is not the
/// backend solve: under ScaLAPACK and SLATE, forward_solve_mat scatters
/// its factor into DistributedState::cache_L and runs a collective.
/// A rank-local LLT, such as one SVGD particle, must not enter that path.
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
