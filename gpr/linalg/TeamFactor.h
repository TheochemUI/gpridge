// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <cstdint>

namespace gpr::linalg {

/// Column panel of the triangular solve. The width is the largest power of
/// two whose panel fits in one core's level-2 cache at the joint order of
/// the scaling grid. TeamFactor.cpp states that rule. The solve bits do not
/// follow this width: teamPanelBitsIndependent checks that.
[[nodiscard]] std::int64_t teamPanelWidth();

/// True when a one-thread solve, a one-column panel, and the derived panel
/// write the same bits on one lower factor. The check is the sweep behind
/// the claim that the published solve does not depend on the panel width.
[[nodiscard]] bool teamPanelBitsIndependent();

/// Wall time accumulated inside teamSolveLower since the last reset.
[[nodiscard]] double teamSolveWallSeconds();
void teamSolveWallReset();
void teamAddSolveWall(double seconds);

/// C = B^T B for a column-major B. One BLAS thread per panel. A team of one
/// calls dgemm once. Row panels of the same width write the same bits, which
/// teamPanelBitsIndependent's solve check does not cover; the Gram check is
/// the same idea and lives next to this call.
void teamSymmetricGram(const double* b, std::int64_t ldb, double* c,
                       std::int64_t ldc, std::int64_t n);

/// Wall time accumulated inside teamCholeskyLower since the last reset.
[[nodiscard]] double teamFactorWallSeconds();
void teamFactorWallReset();

/// False. Vendor BLAS already uses the affinity count, so this function
/// does not start a second team. The flop argument is ignored. There is
/// no cutoff and no saved clock.
[[nodiscard]] bool teamParallelPays(double flops);

/// Lower Cholesky of a column-major matrix. Only the lower triangle is read
/// and written. With OpenBLAS the factor is one dpotrf on the affinity
/// team, the same team the base process leaves in place. Without OpenBLAS
/// the fixed-order kernel is used instead. Returns false when a pivot is
/// not positive; the matrix may then be partly overwritten.
bool teamCholeskyLower(double* lower, std::int64_t lda, std::int64_t n);

/// Solves L X = B (lower == true) or L^T X = B, L stored lower-triangular
/// and column-major. With OpenBLAS the published call is one dtrsm on the
/// affinity team. The sweep still compares panel widths on one BLAS thread.
/// Without OpenBLAS the fixed-order substitution is used instead.
void teamSolveLower(const double* lower, std::int64_t lda, bool lower_factor,
                    double* rhs, std::int64_t ldb, std::int64_t n,
                    std::int64_t cols);

inline bool teamCholeskyLower(Eigen::Ref<Eigen::MatrixXd> lower)
{
    if (lower.rows() != lower.cols()) return false;
    return teamCholeskyLower(lower.data(), lower.outerStride(), lower.rows());
}

inline void teamSolveLower(const Eigen::Ref<const Eigen::MatrixXd>& lower,
                           bool lower_factor, Eigen::Ref<Eigen::MatrixXd> rhs)
{
    teamSolveLower(lower.data(), lower.outerStride(), lower_factor, rhs.data(),
                   rhs.outerStride(), lower.rows(), rhs.cols());
}

}  // namespace gpr::linalg
