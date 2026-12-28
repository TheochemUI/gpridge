// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file EigenBackend.h
 * @brief Equilibrated dense factors for the Eigen backend.
 *
 * The host panel kernels solve in physical covariance units. A configured
 * device product can update the trailing blocks of the factor.
 *
 * All functions are @c inline so callers can compose Eigen expressions.
 */

#ifndef GPR_LINALG_EIGENBACKEND_H_
#define GPR_LINALG_EIGENBACKEND_H_

#include "CovarianceEquilibration.h"
#include "TeamFactor.h"

namespace gpr {
namespace linalg {

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    return hostCholesky(C, scaling, L);
}

}  // namespace linalg
}  // namespace gpr

#include "DenseFactorOperations.h"

#endif  // GPR_LINALG_EIGENBACKEND_H_
