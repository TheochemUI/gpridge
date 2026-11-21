// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_CHOLMODBACKEND_H_
#define GPR_LINALG_CHOLMODBACKEND_H_

#include <cholmod.h>

#include <cmath>
#include <limits>
#include <utility>

#include "../../backend/Macros.h"
#include "CovarianceEquilibration.h"
#include "TeamFactor.h"

namespace gpr::linalg {
namespace detail {

// Numeric extraction consumes the CHOLMOD factor. All CHOLMOD objects belong
// to one call; only the physical dense lower triangle leaves this workspace.
struct CholmodWorkspace {
    cholmod_common common{};
    cholmod_sparse* covariance = nullptr;
    cholmod_factor* factor = nullptr;
    cholmod_sparse* lower = nullptr;
    bool started;

    CholmodWorkspace() : started(cholmod_l_start(&common) != 0) { }
    CholmodWorkspace(const CholmodWorkspace&) = delete;
    CholmodWorkspace& operator=(const CholmodWorkspace&) = delete;
    ~CholmodWorkspace()
    {
        if (!started) return;
        if (lower) cholmod_l_free_sparse(&lower, &common);
        if (factor) cholmod_l_free_factor(&factor, &common);
        if (covariance) cholmod_l_free_sparse(&covariance, &common);
        cholmod_l_finish(&common);
    }
};

}  // namespace detail

inline bool cholesky(const EigenMatrix& C, EigenMatrix& L)
{
    if (C.rows() != C.cols()) return false;
    KernelWall wall(KernelWall::Kind::Factor);
    CovarianceEquilibration scaling;
    if (!scaling.compute(C.diagonal())) return false;
    const auto n = static_cast<std::size_t>(C.rows());
    const auto max_index =
        static_cast<std::size_t>(std::numeric_limits<SuiteSparse_long>::max());
    if (n >= max_index) return false;
    if (n == 0) {
        L.resize(0, 0);
        return true;
    }

    std::size_t entries = 0;
    for (Eigen::Index column = 0; column < C.cols(); ++column) {
        for (Eigen::Index row = column; row < C.rows(); ++row) {
            const double value =
                scaling.covariance(C(row, column), row, column);
            if (!std::isfinite(value)) return false;
            if (C(row, column) != 0.0 && ++entries > max_index) return false;
        }
    }

    detail::CholmodWorkspace workspace;
    if (!workspace.started) return false;
    auto& common = workspace.common;
    common.print = 0;
    // The supernodal factor runs dense supernodes through dpotrf, dsyrk and
    // dgemm on the OpenBLAS kernel the CPU selects, so a dense covariance
    // of order 64 already factored to different bits per OPENBLAS_CORETYPE.
    // The simplicial up-looking factor calls no BLAS.
    common.supernodal = CHOLMOD_SIMPLICIAL;
    common.nmethods = 1;
    common.method[0].ordering = CHOLMOD_NATURAL;
    common.postorder = 0;
    common.final_asis = 0;
    common.final_ll = 1;
    common.final_pack = 1;
    common.final_monotonic = 1;
    workspace.covariance = cholmod_l_allocate_sparse(n, n, entries, 1, 1, -1,
                                                     CHOLMOD_REAL, &common);
    if (!workspace.covariance) return false;
    auto* column_offsets =
        static_cast<SuiteSparse_long*>(workspace.covariance->p);
    auto* rows = static_cast<SuiteSparse_long*>(workspace.covariance->i);
    auto* values = static_cast<double*>(workspace.covariance->x);
    std::size_t offset = 0;
    for (Eigen::Index column = 0; column < C.cols(); ++column) {
        column_offsets[column] = static_cast<SuiteSparse_long>(offset);
        for (Eigen::Index row = column; row < C.rows(); ++row) {
            // Exact zeros are absent from CSC; no tolerance changes the matrix.
            if (C(row, column) == 0.0) continue;
            rows[offset] = static_cast<SuiteSparse_long>(row);
            values[offset] = scaling.covariance(C(row, column), row, column);
            ++offset;
        }
    }
    column_offsets[n] = static_cast<SuiteSparse_long>(offset);
    workspace.factor = cholmod_l_analyze(workspace.covariance, &common);
    if (!workspace.factor || common.status != CHOLMOD_OK) return false;
    if (!cholmod_l_factorize(workspace.covariance, workspace.factor, &common) ||
        common.status != CHOLMOD_OK || workspace.factor->minor != n ||
        !workspace.factor->is_ll || workspace.factor->itype != CHOLMOD_LONG)
        return false;
    const auto* permutation =
        static_cast<const SuiteSparse_long*>(workspace.factor->Perm);
    if (permutation) {
        for (std::size_t i = 0; i < n; ++i)
            if (permutation[i] != static_cast<SuiteSparse_long>(i))
                return false;
    }
    workspace.lower = cholmod_l_factor_to_sparse(workspace.factor, &common);
    if (!workspace.lower || common.status != CHOLMOD_OK ||
        workspace.lower->itype != CHOLMOD_LONG ||
        workspace.lower->xtype != CHOLMOD_REAL ||
        workspace.lower->dtype != CHOLMOD_DOUBLE || !workspace.lower->packed)
        return false;

    const auto* lower_offsets =
        static_cast<const SuiteSparse_long*>(workspace.lower->p);
    const auto* lower_rows =
        static_cast<const SuiteSparse_long*>(workspace.lower->i);
    const auto* lower_values = static_cast<const double*>(workspace.lower->x);
    EigenMatrix candidate = EigenMatrix::Zero(C.rows(), C.cols());
    for (Eigen::Index column = 0; column < C.cols(); ++column) {
        for (auto k = lower_offsets[column]; k < lower_offsets[column + 1];
             ++k) {
            const auto row = lower_rows[k];
            if (row < column || row >= C.rows()) return false;
            candidate(row, column) =
                scaling.physicalFactor(lower_values[k], row);
        }
    }
    if (!candidate.allFinite() || !(candidate.diagonal().array() > 0.0).all())
        return false;
    L = std::move(candidate);
    return true;
}

}  // namespace gpr::linalg

#include "DenseFactorOperations.h"

#endif  // GPR_LINALG_CHOLMODBACKEND_H_
