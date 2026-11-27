// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "TeamFactor.h"

#include <atomic>
#include <chrono>

#include "CanonicalTileKernels.h"
#include "LinalgThreads.h"
#include "TileParallel.h"

namespace gpr::linalg {
namespace {

void runOnTilePool(void* context, std::ptrdiff_t count,
                   void (*item)(void*, std::ptrdiff_t), void* item_context)
{
    const int threads = *static_cast<const int*>(context);
    TilePool::instance().runWith(threads, count, [&](long i) {
        item(item_context, static_cast<std::ptrdiff_t>(i));
    });
}

struct TeamRunner {
    int threads = configuredLinalgThreads();
    [[nodiscard]] portable_tiles::ParallelItems run() const noexcept
    {
        return threads > 1 ? runOnTilePool : nullptr;
    }
    [[nodiscard]] void* context() noexcept
    {
        return &threads;
    }
};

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
// Serial dense solves can run inside a kernel team, so two outermost
// scopes may add at once.
void addWall(double& total, double seconds)
{
    std::atomic_ref<double>(total).fetch_add(seconds,
                                             std::memory_order_relaxed);
}
int& wallDepth()
{
    thread_local int depth = 0;
    return depth;
}
std::int64_t nowNanoseconds()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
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
    if (seconds > 0.0) addWall(solveWallSeconds(), seconds);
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

KernelWall::KernelWall(Kind kind) noexcept
    : kind_(kind), outermost_(wallDepth()++ == 0), start_ns_(nowNanoseconds())
{
}

KernelWall::~KernelWall()
{
    --wallDepth();
    if (!outermost_) return;
    const double seconds =
        1e-9 * static_cast<double>(nowNanoseconds() - start_ns_);
    addWall(kind_ == Kind::Factor ? factorWallSeconds() : solveWallSeconds(),
            seconds);
}

bool teamCholeskyLower(double* lower, std::int64_t lda, std::int64_t n)
{
    if (n < 0 || (n > 0 && (lower == nullptr || lda < n))) return false;
    KernelWall wall(KernelWall::Kind::Factor);
    TeamRunner team;
    return portable_tiles::factorLowerGeneral(lower, lda, n, team.run(),
                                              team.context());
}

void teamSolveLower(const double* lower, std::int64_t lda, bool lower_factor,
                    double* rhs, std::int64_t ldb, std::int64_t n,
                    std::int64_t cols)
{
    if (n <= 0 || cols <= 0 || lower == nullptr || rhs == nullptr) return;
    KernelWall wall(KernelWall::Kind::Solve);
    TeamRunner team;
    portable_tiles::solveLeftGeneral(lower, lda, lower_factor, rhs, ldb, n,
                                     cols, team.run(), team.context());
}

void teamSolveLowerVector(const double* lower, std::int64_t lda,
                          bool lower_factor, double* rhs, std::int64_t n)
{
    if (n <= 0 || lower == nullptr || rhs == nullptr) return;
    KernelWall wall(KernelWall::Kind::Solve);
    portable_tiles::solveVectorGeneral(lower, lda, lower_factor, rhs, n);
}

void teamSymmetricGram(const double* b, std::int64_t ldb, double* c,
                       std::int64_t ldc, std::int64_t n)
{
    if (n <= 0 || b == nullptr || c == nullptr) return;
    KernelWall wall(KernelWall::Kind::Solve);
    TeamRunner team;
    portable_tiles::assignTransposeGram(b, ldb, c, ldc, n, team.run(),
                                        team.context());
}

}  // namespace gpr::linalg
