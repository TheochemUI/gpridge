// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_
#define GPR_LINALG_DENSE_FACTOR_OPERATIONS_H_

#include <chrono>

#include "../../backend/Macros.h"
#include "LinalgThreads.h"
#include "TeamFactor.h"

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
    KernelWall wall(KernelWall::Kind::Solve);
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
    KernelWall wall(KernelWall::Kind::Solve);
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
    KernelWall wall(KernelWall::Kind::Solve);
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

// L^{-1} over the lower triangle of X, by halves: the inverse of
// [A 0; B C] has off-diagonal block -C^{-1} B A^{-1}. n^3/3 flops.
inline void invertLowerInPlace(Eigen::Ref<EigenMatrix> X)
{
    const Eigen::Index n = X.rows();
    if (n <= teamPanelWidth()) {
        X.triangularView<Eigen::Lower>() =
            X.triangularView<Eigen::Lower>().solve(EigenMatrix::Identity(n, n));
        return;
    }
    const Eigen::Index h = n / 2;
    auto A = X.topLeftCorner(h, h);
    auto B = X.bottomLeftCorner(n - h, h);
    auto C = X.bottomRightCorner(n - h, n - h);
    A.triangularView<Eigen::Lower>().solveInPlace<Eigen::OnTheRight>(B);
    C.triangularView<Eigen::Lower>().solveInPlace(B);
    B = -B;
    invertLowerInPlace(A);
    invertLowerInPlace(C);
}

// Lower triangle of X^T X for a lower-triangular X, in place, by halves:
// [A 0; B C]^T [A 0; B C] = [A^T A + B^T B, B^T C; C^T B, C^T C]. n^3/3
// flops.
inline void lowerGramInPlace(Eigen::Ref<EigenMatrix> X)
{
    const Eigen::Index n = X.rows();
    if (n <= teamPanelWidth()) {
        const EigenMatrix T = X.triangularView<Eigen::Lower>();
        X.triangularView<Eigen::Lower>() = T.transpose() * T;
        return;
    }
    const Eigen::Index h = n / 2;
    auto A = X.topLeftCorner(h, h);
    auto B = X.bottomLeftCorner(n - h, h);
    auto C = X.bottomRightCorner(n - h, n - h);
    lowerGramInPlace(A);
    A.selfadjointView<Eigen::Lower>().rankUpdate(B.transpose());
    B = C.triangularView<Eigen::Lower>().transpose() * B;
    lowerGramInPlace(C);
}

inline EigenMatrix cholesky_inverse(const EigenMatrix& L)
{
#if defined(USE_OPENMP)
    if (!librarySerialKernels()) {
        EigenMatrix L_inv = EigenMatrix::Identity(L.rows(), L.cols());
        teamSolveLower(L, true, L_inv);
        EigenMatrix invC(L.rows(), L.cols());
        // Row panels of B^T B. One thread uses a single dgemm. The panels
        // write the same bits, so the Gram does not follow the team.
        teamSymmetricGram(L_inv.data(), L_inv.outerStride(), invC.data(),
                          invC.outerStride(), L_inv.rows());
        return invC;
    }
#endif
    KernelWall wall(KernelWall::Kind::Solve);
    EigenMatrix work = L;
    invertLowerInPlace(work);
    lowerGramInPlace(work);
    EigenMatrix invC = work.selfadjointView<Eigen::Lower>();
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
