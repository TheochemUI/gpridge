// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file StdParBackend.h
 * @brief Direct CBLAS/LAPACKE backend with C++17 parallel algorithms.
 *
 * Bypasses Eigen expression templates entirely for the 7 hot-path
 * operations, calling CBLAS and LAPACKE routines directly on the raw
 * column-major data pointers inside @c EigenMatrix.
 *
 * The @c trace_product function uses @c std::transform_reduce with
 * @c std::execution::par_unseq to demonstrate C++17 parallel STL usage.
 * The remaining operations (Cholesky, triangular solves, inverse) are
 * inherently dense linear algebra and delegate to LAPACKE/CBLAS, which
 * are already internally threaded when backed by OpenBLAS or MKL.
 *
 * @par Dependencies
 * - CBLAS + LAPACKE (e.g. OpenBLAS, or system BLAS/LAPACK)
 * - TBB (required by GCC's libstdc++ for @c std::execution::par_unseq)
 *
 * @par Meson usage
 * @code
 * meson setup builddir -Dlinalg_backend=stdpar
 * @endcode
 */

#ifndef GPR_LINALG_STDPARBACKEND_H_
#define GPR_LINALG_STDPARBACKEND_H_

#include <cblas.h>
#include <lapacke.h>

#include <algorithm>
#include <cmath>
#include <execution>
#include <numeric>

#include "CovarianceEquilibration.h"
#include "ExactSchur.h"
#include "ExactSum.h"
#include "LocalExecutor.h"

namespace gpr {
namespace linalg {

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    const int n = static_cast<int>(C.rows());
    EigenMatrix factor = C;  // dpotrf works in-place
    scaling.scaleLower(factor);
    int info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', n, factor.data(), n);
    // Leave the caller's L untouched on failure; dpotrf has already
    // overwritten part of `factor` by the time it reports non-zero info.
    if (info != 0) return false;
    scaling.restoreFactor(factor);
    L = std::move(factor);
    // Zero upper triangle (dpotrf leaves original values there)
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            L(i, j) = 0.0;
    return true;
}

inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
    Eigen::VectorXd x = b;
    const int n = static_cast<int>(L.rows());
    // Solve L x = b  (Lower, NoTrans, NonUnit)
    cblas_dtrsv(CblasColMajor, CblasLower, CblasNoTrans, CblasNonUnit, n,
                L.data(), n, x.data(), 1);
    return x;
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
    Eigen::VectorXd x = b;
    const int n = static_cast<int>(L.rows());
    // Solve L^T x = b  (Lower, Trans, NonUnit)
    cblas_dtrsv(CblasColMajor, CblasLower, CblasTrans, CblasNonUnit, n,
                L.data(), n, x.data(), 1);
    return x;
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    EigenMatrix X = B;
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    // Solve L X = B  (Left, Lower, NoTrans, NonUnit)
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans,
                CblasNonUnit, m, n, 1.0, L.data(), m, X.data(), m);
    return X;
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
    EigenMatrix X = B;
    const int m = static_cast<int>(L.rows());
    const int n = static_cast<int>(B.cols());
    // Solve L^T X = B  (Left, Lower, Trans, NonUnit)
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit,
                m, n, 1.0, L.data(), m, X.data(), m);
    return X;
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return X.colwise().squaredNorm().transpose();
}

inline Eigen::VectorXd bordered_cholesky_diagonal(const EigenMatrix& L,
                                                  const EigenMatrix& B,
                                                  const Eigen::VectorXd& prior)
{
    return borderedCholeskyDiagonal(prior, forward_solve_mat(L, B), L);
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
    const int n = static_cast<int>(L.rows());
    EigenMatrix invC = L;
    // dpotri computes the inverse from the Cholesky factor in-place.
    // It fills only the lower triangle.
    int info = LAPACKE_dpotri(LAPACK_COL_MAJOR, 'L', n, invC.data(), n);
    (void)info;
    // Symmetrise: copy lower triangle to upper
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            invC(i, j) = invC(j, i);
    return invC;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    const auto n = static_cast<std::size_t>(A.size());
    if (n == 0) return 0.0;
    constexpr std::size_t kChunk = 256;
    const std::size_t n_chunks = (n + kChunk - 1) / kChunk;
    std::vector<ExactAccumulator<2>> chunks(n_chunks);
    const double* a_ptr = A.data();
    const double* b_ptr = B.data();
    LocalExecutor{}.forEach(
        n_chunks,
        [&](std::size_t c) {
            const std::size_t begin = c * kChunk;
            const std::size_t end = std::min(n, begin + kChunk);
            ExactAccumulator<2> acc;
            for (std::size_t i = begin; i < end; ++i)
                acc.addProduct(a_ptr[i], b_ptr[i]);
            chunks[c] = acc;
        },
        LocalExecutor::Grain::Coarse);
    ExactAccumulator<2> total;
    for (std::size_t c = 0; c < n_chunks; ++c)
        total.merge(chunks[c]);
    return total.value();
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    const int n = static_cast<int>(L.rows());
    const int stride = n + 1;  // diagonal stride in ColMajor
    double sum = 0.0;
    for (int i = 0; i < n; ++i)
        sum += std::log(L.data()[i * stride]);
    return sum;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_STDPARBACKEND_H_
