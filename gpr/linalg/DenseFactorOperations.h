// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
#define GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_

#include <algorithm>
#include <chrono>
#include <cstdint>

#include "../../backend/Macros.h"
#include "LinalgThreads.h"
#if defined(USE_OPENMP)
#include "TeamFactor.h"
#endif

namespace gpr::linalg {

// Every operation uses the supplied physical factor. Factorization workspaces
// have no role in solving a system or forming its inverse.
// Under OpenMP the substitutions are the fixed-order team kernels: one
// right-hand side per thread, and a single side splits independent rows.
// The operation order on each entry matches a team of one.
inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
#if defined(USE_OPENMP)
    if (!librarySerialKernels()) {
        Eigen::VectorXd x = b;
        teamSolveLower(L, true, x);
        return x;
    }
    const auto solve_start = std::chrono::steady_clock::now();
    Eigen::VectorXd x = L.triangularView<Eigen::Lower>().solve(b);
    teamAddSolveWall(std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - solve_start)
                         .count());
    return x;
#else
    return L.triangularView<Eigen::Lower>().solve(b);
#endif
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
#if defined(USE_OPENMP)
    if (!librarySerialKernels()) {
        Eigen::VectorXd x = b;
        teamSolveLower(L, false, x);
        return x;
    }
    const auto solve_start = std::chrono::steady_clock::now();
    Eigen::VectorXd x =
        L.transpose().triangularView<Eigen::Upper>().solve(b);
    teamAddSolveWall(std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - solve_start)
                         .count());
    return x;
#else
    return L.transpose().triangularView<Eigen::Upper>().solve(b);
#endif
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
#if defined(USE_OPENMP)
    if (!librarySerialKernels()) {
        EigenMatrix X = B;
        teamSolveLower(L, true, X);
        return X;
    }
    const auto solve_start = std::chrono::steady_clock::now();
    EigenMatrix X = L.triangularView<Eigen::Lower>().solve(B);
    teamAddSolveWall(std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - solve_start)
                         .count());
    return X;
#else
    return L.triangularView<Eigen::Lower>().solve(B);
#endif
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
#if defined(USE_OPENMP)
    if (!librarySerialKernels()) {
        EigenMatrix X = B;
        teamSolveLower(L, false, X);
        return X;
    }
    const auto solve_start = std::chrono::steady_clock::now();
    EigenMatrix X = L.transpose().triangularView<Eigen::Upper>().solve(B);
    teamAddSolveWall(std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - solve_start)
                         .count());
    return X;
#else
    return L.transpose().triangularView<Eigen::Upper>().solve(B);
#endif
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return X.colwise().squaredNorm().transpose();
}

// Panel width of the blocked triangular inverse. It is a fixed recurrence
// width, the same on every machine: the inverse does not follow a CPU
// dispatch, and a different width changes only how the products are grouped.
inline constexpr Eigen::Index kTriangularInversePanel = 64;

// Triangular inverses formed since process start. A test reads the increase.
inline std::uint64_t& triangularCholeskyInversesForTesting()
{
    static std::uint64_t count = 0;
    return count;
}

namespace detail {

// LAPACK DTRTI2, lower non-unit: invert one triangular column at a time,
// using the inverse already stored in the trailing triangle.
inline void invertLowerUnblocked(EigenMatrix& A)
{
    const Eigen::Index n = A.rows();
    for (Eigen::Index j = n - 1; j >= 0; --j) {
        A(j, j) = 1.0 / A(j, j);
        const double scale = -A(j, j);
        if (j + 1 >= n) continue;
        const Eigen::Index m = n - j - 1;
        const Eigen::VectorXd column = A.block(j + 1, j, m, 1);
        Eigen::VectorXd updated =
            A.block(j + 1, j + 1, m, m).triangularView<Eigen::Lower>() * column;
        updated *= scale;
        A.block(j + 1, j, m, 1) = updated;
    }
}

// LAPACK DLAUU2, lower: overwrite L with the lower triangle of L^T L.
inline void multiplyLowerTransposeUnblocked(EigenMatrix& A)
{
    const Eigen::Index n = A.rows();
    for (Eigen::Index i = 0; i < n; ++i) {
        const double diagonal = A(i, i);
        if (i + 1 < n) {
            A(i, i) = A.col(i).tail(n - i).squaredNorm();
            if (i > 0) {
                const Eigen::VectorXd left = A.block(i, 0, 1, i).transpose();
                const Eigen::VectorXd below = A.col(i).tail(n - i - 1);
                const Eigen::RowVectorXd updated =
                    (diagonal * left +
                     A.block(i + 1, 0, n - i - 1, i).transpose() * below)
                        .transpose();
                A.block(i, 0, 1, i) = updated;
            }
        } else if (i > 0 || n == 1) {
            A.block(i, 0, 1, i + 1) *= diagonal;
        }
    }
}

// LAPACK DTRTRI, lower non-unit. The products are Eigen's, in panel order,
// so the bits do not follow a BLAS kernel choice.
inline void invertLower(EigenMatrix& A)
{
    const Eigen::Index n = A.rows();
    const Eigen::Index nb = kTriangularInversePanel;
    if (n <= 1) {
        if (n == 1) A(0, 0) = 1.0 / A(0, 0);
        return;
    }
    if (nb <= 1 || nb >= n) {
        invertLowerUnblocked(A);
        return;
    }
    for (Eigen::Index j = ((n - 1) / nb) * nb; j >= 0; j -= nb) {
        const Eigen::Index jb = std::min(nb, n - j);
        if (j + jb < n) {
            const Eigen::Index m = n - j - jb;
            EigenMatrix below = A.block(j + jb, j, m, jb);
            below = A.block(j + jb, j + jb, m, m)
                        .triangularView<Eigen::Lower>() *
                    below;
            const EigenMatrix diagonal =
                A.block(j, j, jb, jb).triangularView<Eigen::Lower>();
            const EigenMatrix solved =
                diagonal.triangularView<Eigen::Lower>().transpose().solve(
                    below.transpose());
            A.block(j + jb, j, m, jb) = -solved.transpose();
        }
        EigenMatrix diagonal =
            A.block(j, j, jb, jb).triangularView<Eigen::Lower>();
        invertLowerUnblocked(diagonal);
        A.block(j, j, jb, jb).triangularView<Eigen::Lower>() =
            diagonal.triangularView<Eigen::Lower>();
    }
}

// LAPACK DLAUUM, lower. The diagonal block is replaced by its own Gram
// before the trailing rectangle is accumulated, matching the blocked
// recurrence.
inline void multiplyLowerTranspose(EigenMatrix& A)
{
    const Eigen::Index n = A.rows();
    const Eigen::Index nb = kTriangularInversePanel;
    if (n == 0) return;
    if (nb <= 1 || nb >= n) {
        multiplyLowerTransposeUnblocked(A);
        return;
    }
    for (Eigen::Index i = 0; i < n; i += nb) {
        const Eigen::Index ib = std::min(nb, n - i);
        if (i > 0) {
            const EigenMatrix left = A.block(i, 0, ib, i);
            const EigenMatrix diagonal =
                A.block(i, i, ib, ib).triangularView<Eigen::Lower>();
            A.block(i, 0, ib, i) =
                diagonal.triangularView<Eigen::Lower>().transpose() * left;
        }
        EigenMatrix diagonal =
            A.block(i, i, ib, ib).triangularView<Eigen::Lower>();
        multiplyLowerTransposeUnblocked(diagonal);
        A.block(i, i, ib, ib).triangularView<Eigen::Lower>() =
            diagonal.triangularView<Eigen::Lower>();
        if (i + ib >= n) continue;
        const Eigen::Index k = n - i - ib;
        const EigenMatrix tail = A.block(i + ib, i, k, ib);
        if (i > 0) {
            A.block(i, 0, ib, i).noalias() +=
                tail.transpose() * A.block(i + ib, 0, k, i);
        }
        A.block(i, i, ib, ib).triangularView<Eigen::Lower>() +=
            tail.transpose() * tail;
    }
}

}  // namespace detail

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
#if defined(USE_OPENMP)
    const auto inverse_start = std::chrono::steady_clock::now();
#endif
    // C^{-1} = L^{-T} L^{-1} from one triangular inverse and its Gram
    // (LAPACK DTRTRI + DLAUUM). That is 2 n^3 / 3 flops. Substituting the
    // identity and multiplying the factor inverse is 3 n^3.
    EigenMatrix inverse = L.triangularView<Eigen::Lower>();
    detail::invertLower(inverse);
    detail::multiplyLowerTranspose(inverse);
    const Eigen::Index n = inverse.rows();
    for (Eigen::Index j = 0; j < n; ++j)
        for (Eigen::Index i = 0; i < j; ++i)
            inverse(i, j) = inverse(j, i);
    ++triangularCholeskyInversesForTesting();
#if defined(USE_OPENMP)
    if (librarySerialKernels()) {
        teamAddSolveWall(std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - inverse_start)
                             .count());
    }
#endif
    return inverse;
}

inline double trace_product(const EigenMatrix& A, const EigenMatrix& B)
{
    return A.cwiseProduct(B).sum();
}

inline double log_det_cholesky(const EigenMatrix& L)
{
    return L.diagonal().array().log().sum();
}

}  // namespace gpr::linalg

#endif  // GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
