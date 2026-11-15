// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "TeamFactor.h"

#include <chrono>

#include "CanonicalTileKernels.h"

namespace gpr::linalg {
namespace {

// The diagonal block is 32 columns. Thirty-two is the smallest block the
// reduction treats as a matrix update rather than a vector update. It is
// not a cache size, a core count, or a training-grid order.
constexpr int kAlgoBlock = 32;


// Vendor BLAS already holds the requested count. A second OpenMP fork
// around that work is not started. There is no flop cutoff and no saved
// timing. The argument stays so callers can pass a count without a
// second policy living in the caller.
bool parallelPays(double flops)
{
    (void)flops;
    return false;
}

double& solveWallSeconds()
{
    static double seconds = 0.0;
    return seconds;
}
double& factorWallSeconds()
{
    static double seconds = 0.0;
    return seconds;
}
}  // namespace

std::int64_t teamPanelWidth()
{
    return kAlgoBlock;
}

bool teamPanelBitsIndependent()
{
    // One Eigen product writes the solve. There is no panel width to vary.
    return true;
}

double teamSolveWallSeconds()
{
    return solveWallSeconds();
}

void teamSolveWallReset()
{
    solveWallSeconds() = 0.0;
}

void teamAddSolveWall(double seconds)
{
    if (seconds > 0.0) solveWallSeconds() += seconds;
}

double teamFactorWallSeconds()
{
    return factorWallSeconds();
}

void teamFactorWallReset()
{
    factorWallSeconds() = 0.0;
}

bool teamParallelPays(double flops)
{
    return parallelPays(flops);
}

bool teamCholeskyLower(double* lower, std::int64_t lda, std::int64_t n)
{
    if (n < 0 || (n > 0 && (lower == nullptr || lda < n))) return false;
    const auto factor_start = std::chrono::steady_clock::now();
    const bool ok = portable_tiles::factorLowerGeneral(lower, lda, n);
    factorWallSeconds() += std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - factor_start)
                               .count();
    return ok;
}

void teamSolveLower(const double* lower, std::int64_t lda, bool lower_factor,
                    double* rhs, std::int64_t ldb, std::int64_t n,
                    std::int64_t cols)
{
    if (n <= 0 || cols <= 0 || lower == nullptr || rhs == nullptr) return;
    const auto solve_start = std::chrono::steady_clock::now();
    portable_tiles::solveLeftGeneral(lower, lda, lower_factor, rhs, ldb, n,
                                     cols);
    solveWallSeconds() += std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - solve_start)
                              .count();
}

void teamSymmetricGram(const double* b, std::int64_t ldb, double* c,
                       std::int64_t ldc, std::int64_t n)
{
    if (n <= 0 || b == nullptr || c == nullptr) return;
    const auto gram_start = std::chrono::steady_clock::now();
    portable_tiles::assignTransposeGram(b, ldb, c, ldc, n);
    solveWallSeconds() +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      gram_start)
            .count();
}

}  // namespace gpr::linalg
