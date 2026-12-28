// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "LocalExecutor.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>

#include "LinalgThreads.h"

namespace gpr::linalg {
namespace {
std::atomic<int> requested_kernel_threads{1};
std::atomic<int> default_concurrency{1};
}  // namespace

void configureKernelThreads(int threads)
{
    const LocalExecutor validated(threads);
    requested_kernel_threads.store(validated.concurrency(),
                                   std::memory_order_relaxed);
    refreshKernelTeam();
}

void refreshKernelTeam()
{
    // The linalg count is the assembly team; --kernel-threads can widen it
    // but its default of one must not shrink it.
    int team = requested_kernel_threads.load(std::memory_order_relaxed);
    if (LocalExecutor::parallelAvailable())
        team = std::max(team, configuredLinalgThreads());
    default_concurrency.store(team, std::memory_order_relaxed);
}

LocalExecutor::LocalExecutor()
    : LocalExecutor(default_concurrency.load(std::memory_order_relaxed))
{
}

LocalExecutor::LocalExecutor(int concurrency) : concurrency_(concurrency)
{
    if (concurrency < 1 || (concurrency > 1 && !parallelAvailable()))
        throw std::invalid_argument(
            "kernel threads require a positive count and OpenMP or parallel "
            "STL support");
}

bool LocalExecutor::parallelAvailable() noexcept
{
#if defined(GPR_USE_STDPAR) || defined(USE_OPENMP)
    return true;
#else
    return false;
#endif
}

}  // namespace gpr::linalg
