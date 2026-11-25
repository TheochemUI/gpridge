// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
#define GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_

#include <chrono>
#include <limits>

#include "../../backend/Macros.h"
#include "DenseFactorTrace.h"
#include "LinalgThreads.h"
#include "TeamFactor.h"

namespace gpr::linalg {

// Every operation uses the supplied physical factor. Factorization workspaces
// have no role in solving a system or forming its inverse.
// A team larger than one substitutes with the fixed-order panel kernels. A
// vector takes Eigen's matrix-vector sweep and a matrix takes the blocked
// kernel, as in a serial build, so a vector solve has the same bits in both
// builds. One configured thread uses Eigen's own triangular solve, and the
// oracle counts were measured on it.
inline Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                     const Eigen::VectorXd& b)
{
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        Eigen::VectorXd x = b;
        teamSolveLowerVector(L, true, x);
        return x;
    }
    const auto solve_start = std::chrono::steady_clock::now();
    Eigen::VectorXd x = L.triangularView<Eigen::Lower>().solve(b);
    teamAddSolveWall(std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - solve_start)
                         .count());
    return x;
#else
    KernelWall wall(KernelWall::Kind::Solve);
    return L.triangularView<Eigen::Lower>().solve(b);
#endif
}

inline Eigen::VectorXd back_solve(const EigenMatrix& L,
                                  const Eigen::VectorXd& b)
{
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        Eigen::VectorXd x = b;
        teamSolveLowerVector(L, false, x);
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
    KernelWall wall(KernelWall::Kind::Solve);
    return L.transpose().triangularView<Eigen::Upper>().solve(b);
#endif
}

inline EigenMatrix forward_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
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
    KernelWall wall(KernelWall::Kind::Solve);
    return L.triangularView<Eigen::Lower>().solve(B);
#endif
}

inline EigenMatrix back_solve_mat(const EigenMatrix& L, const EigenMatrix& B)
{
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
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
    KernelWall wall(KernelWall::Kind::Solve);
    return L.transpose().triangularView<Eigen::Upper>().solve(B);
#endif
}

inline Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
    const EigenMatrix& L, const EigenMatrix& B)
{
    const EigenMatrix X = forward_solve_mat(L, B);
    return X.colwise().squaredNorm().transpose();
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
#if defined(USE_OPENMP)
    EigenMatrix L_inv;
    if (teamPanelKernels()) {
        L_inv = EigenMatrix::Identity(L.rows(), L.cols());
        teamSolveLower(L, true, L_inv);
    } else {
        const auto solve_start = std::chrono::steady_clock::now();
        L_inv = L.triangularView<Eigen::Lower>().solve(
            EigenMatrix::Identity(L.rows(), L.cols()));
        teamAddSolveWall(std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - solve_start)
                             .count());
    }
#else
    KernelWall wall(KernelWall::Kind::Solve);
    EigenMatrix L_inv = L.triangularView<Eigen::Lower>().solve(
        EigenMatrix::Identity(L.rows(), L.cols()));
#endif
    EigenMatrix invC(L.rows(), L.cols());
#if defined(USE_OPENMP)
    if (teamPanelKernels()) {
        // Row panels of B^T B. One thread uses a single dgemm. The panels
        // write the same bits, so the Gram does not follow the team.
        teamSymmetricGram(L_inv.data(), L_inv.outerStride(), invC.data(),
                          invC.outerStride(), L_inv.rows());
        return invC;
    }
#endif
    const auto gram_start = std::chrono::steady_clock::now();
    invC.noalias() = L_inv.transpose() * L_inv;
#if defined(USE_OPENMP)
    teamAddSolveWall(std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - gram_start)
                         .count());
#else
    (void)gram_start;
#endif
    return invC;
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
