// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#pragma once

#include <Eigen/Core>
#include <cstdint>

namespace gpr::linalg {

/// Panel width of the blocked factor. The width is the largest power of two
/// whose panel fits in one core's level-2 cache at the joint order of the
/// scaling grid. TeamFactor.cpp states that rule.
[[nodiscard]] std::int64_t teamPanelWidth();

/// Wall time accumulated inside teamSolveLower since the last reset.
[[nodiscard]] double teamSolveWallSeconds();
void teamSolveWallReset();

/// True when a measured fork plus the serial work split across the current
/// Open Multi-Processing team is cheaper than the serial work. A team of one
/// is never cheaper. The caller must run the same per-entry arithmetic either
/// way.
[[nodiscard]] bool teamParallelPays(double flops);

/// Lower Cholesky of a column-major matrix. Only the lower triangle is read
/// and written. Every entry is updated by the same ascending-panel sequence
/// at every OpenMP team size, including a team of one, so the factor bits do
/// not depend on the team. Returns false when a pivot is not positive and
/// finite; the matrix may then be partly overwritten.
bool teamCholeskyLower(double* lower, std::int64_t lda, std::int64_t n);

/// Solves L X = B (lower == true) or L^T X = B, L stored lower-triangular
/// and column-major. Each right-hand side is independent. Within one side
/// the substitutions run in solution order, so the bits match a team of one.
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
