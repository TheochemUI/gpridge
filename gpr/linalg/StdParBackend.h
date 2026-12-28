// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file StdParBackend.h
 * @brief CBLAS and LAPACKE operations on column-major Eigen storage.
 *
 * The shared Frobenius reduction retains product residuals, including
 * when the large terms of a Hessian trace cancel.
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

#include <limits>
#include <stdexcept>
#include <utility>

#include "CovarianceEquilibration.h"

namespace gpr::linalg {

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols() || C.rows() > std::numeric_limits<int>::max())
        return false;
    if (C.rows() == 0) {
        L.resize(0, 0);
        return true;
    }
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

namespace detail {

template <class Rhs>
inline void blasSolve(const EigenMatrix& lower, bool forward, Rhs& values)
{
    const int n = static_cast<int>(lower.rows());
    const auto trans = forward ? CblasNoTrans : CblasTrans;
    if constexpr (Rhs::IsVectorAtCompileTime) {
        cblas_dtrsv(CblasColMajor, CblasLower, trans, CblasNonUnit, n,
                    lower.data(), n, values.data(), 1);
    } else {
        cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, trans, CblasNonUnit,
                    n, static_cast<int>(values.cols()), 1.0, lower.data(), n,
                    values.data(), n);
    }
}

inline EigenMatrix lapackInverse(EigenMatrix inverse)
{
    const int n = static_cast<int>(inverse.rows());
    const int info =
        LAPACKE_dpotri(LAPACK_COL_MAJOR, 'L', n, inverse.data(), n);
    if (info != 0)
        throw std::runtime_error("cholesky_inverse: LAPACK potri failed");
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < j; ++i)
            inverse(i, j) = inverse(j, i);
    return inverse;
}

}  // namespace detail
}  // namespace gpr::linalg

#include "DenseFactorOperations.h"

#endif  // GPR_LINALG_STDPARBACKEND_H_
