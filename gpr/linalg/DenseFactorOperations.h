// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
#define GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_

#include <cmath>
#include <limits>
#include <stdexcept>

#include "../../backend/Macros.h"
#include "CholeskyReductions.h"
#include "DenseFactorTrace.h"
#include "ExactSchur.h"
#include "TeamFactor.h"

namespace gpr::linalg {

namespace detail {

inline void checkDenseFactor(const EigenMatrix& lower)
{
    if (lower.rows() != lower.cols())
        throw std::invalid_argument("expected a square triangular factor");
}

inline void checkCholeskyPivots(const EigenMatrix& lower)
{
    checkDenseFactor(lower);
    for (Eigen::Index i = 0; i < lower.rows(); ++i) {
        const double pivot = lower(i, i);
        if (!(pivot > 0.0) || !std::isfinite(pivot))
            throw std::runtime_error(
                "expected a positive finite Cholesky pivot");
    }
}

template <class Rhs>
inline Rhs denseSolve(const EigenMatrix& lower, bool forward, const Rhs& rhs)
{
    checkDenseFactor(lower);
    if (rhs.rows() != lower.rows())
        throw std::invalid_argument("right-hand side does not match factor");
    if (rhs.size() == 0) return rhs;
#ifdef GPR_LINALG_STDPAR
    if (lower.rows() > std::numeric_limits<int>::max() ||
        rhs.cols() > std::numeric_limits<int>::max())
        throw std::overflow_error("triangular solve exceeds BLAS dimensions");
    Rhs values = rhs;
    blasSolve(lower, forward, values);
    return values;
#else
#ifdef GPR_LINALG_CUSOLVER
    if (DenseDeviceDispatch::solve(lower.rows(), rhs.cols())) {
        if (lower.rows() > std::numeric_limits<int>::max() ||
            rhs.cols() > std::numeric_limits<int>::max())
            throw std::overflow_error(
                "triangular solve exceeds CUDA dimensions");
        return deviceTriangularSolve(lower, forward, rhs);
    }
#endif
    if constexpr (Rhs::IsVectorAtCompileTime)
        return hostSolveVector(lower, forward, rhs);
    else
        return hostSolveMatrix(lower, forward, rhs);
#endif
}

}  // namespace detail

inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    return detail::denseSolve(L, true, b);
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    return detail::denseSolve(L, false, b);
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    return detail::denseSolve(L, true, B);
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    return detail::denseSolve(L, false, B);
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
    detail::checkCholeskyPivots(L);
    if (L.size() == 0) return L;
#ifdef GPR_LINALG_STDPAR
    if (L.rows() > std::numeric_limits<int>::max())
        throw std::overflow_error("inverse exceeds LAPACK dimensions");
    return detail::lapackInverse(L);
#else
#ifdef GPR_LINALG_CUSOLVER
    if (DenseDeviceDispatch::factor(L.rows())) {
        if (L.rows() > std::numeric_limits<int>::max())
            throw std::overflow_error("inverse exceeds CUDA dimensions");
        return detail::deviceInverse(L);
    }
#endif
    return hostCholeskyInverse(L);
#endif
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    return hostTraceProduct(A, B);
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    detail::checkCholeskyPivots(L);
    return sumLogDiagonal(L);
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
