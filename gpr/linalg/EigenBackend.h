// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file EigenBackend.h
 * @brief Default linalg backend — header-only Eigen implementations.
 *
 * Eigen evaluates dense operations with its own blocked kernels. The GP
 * factor and the triangular solves do not call a BLAS kernel. Cholesky uses
 * power-of-two row units and returns the factor in physical covariance units.
 *
 * All functions are @c inline so callers can compose Eigen expressions.
 */

#ifndef GPR_LINALG_EIGENBACKEND_H_
#define GPR_LINALG_EIGENBACKEND_H_

#include <Eigen/Cholesky>

#include "CovarianceEquilibration.h"
#include "LinalgThreads.h"
#include "TeamFactor.h"
#include "TrainingCholesky.h"

namespace gpr {
namespace linalg {

#ifdef GPR_HAVE_OPENBLAS
extern "C" void dpotrf_(const char*, const int*, double*, const int*, int*);
#endif

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
#ifdef GPR_HAVE_OPENBLAS
    if (fullGramUsesLibraryFactor()) {
        EigenMatrix lower = EigenMatrix::NullaryExpr(
            C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
                return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
            });
        char uplo = 'L';
        int n = static_cast<int>(lower.rows());
        int lda = static_cast<int>(lower.outerStride());
        int info = 0;
        dpotrf_(&uplo, &n, lower.data(), &lda, &info);
        if (info != 0) return false;
        scaling.restoreFactor(lower);
        L = std::move(lower);
        return true;
    }
#endif
    if (trainingCholeskySelected(C.rows())) {
        EigenMatrix lower = EigenMatrix::NullaryExpr(
            C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
                return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
            });
        if (!trainingCholeskyLower(lower)) return false;
        scaling.restoreFactor(lower);
        L = std::move(lower);
        return true;
    }
#if defined(USE_OPENMP)
    // The library serial flag selects Eigen's factor so a scaling note
    // can time that path beside the panel factor. With the flag clear,
    // dpotrf runs on the affinity team.
    if (!librarySerialKernels()) {
        EigenMatrix lower = EigenMatrix::NullaryExpr(
            C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
                return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
            });
        if (!teamCholeskyLower(lower)) return false;
        scaling.restoreFactor(lower);
        L = std::move(lower);
        return true;
    }
#endif
    Eigen::LLT<EigenMatrix> llt;
    llt.compute(EigenMatrix::NullaryExpr(
        C.rows(), C.cols(), [&](Eigen::Index i, Eigen::Index j) {
            return i >= j ? scaling.covariance(C(i, j), i, j) : 0.0;
        }));
    // Only Success means a usable factor. Leave L untouched on failure
    // so the output cannot expose a partial factor.
    if (llt.info() != Eigen::Success) return false;
    L = llt.matrixL();
    scaling.restoreFactor(L);
    return true;
}

}  // namespace linalg
}  // namespace gpr

#include "DenseFactorOperations.h"

#endif  // GPR_LINALG_EIGENBACKEND_H_
