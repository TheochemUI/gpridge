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

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    KernelWall wall(KernelWall::Kind::Factor);
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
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
    // The panel factor is a different rounding from Eigen's LLT, including
    // at one thread. Oracle counts were measured on LLT, so the panel
    // factor runs only for a team larger than one.
    if (teamPanelKernels()) {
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
