// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include "LocalExecutor.h"

#include <atomic>
#include <stdexcept>

namespace gpr::linalg {
namespace {
std::atomic<int> default_concurrency{1};
}

void configureKernelThreads(int threads)
{
    const LocalExecutor validated(threads);
    default_concurrency.store(validated.concurrency(),
                              std::memory_order_relaxed);
}

LocalExecutor::LocalExecutor()
    : LocalExecutor(default_concurrency.load(std::memory_order_relaxed))
{
}

LocalExecutor::LocalExecutor(int concurrency) : concurrency_(concurrency)
{
    if (concurrency < 1 || (concurrency > 1 && !parallelAvailable()))
        throw std::invalid_argument(
            "kernel threads require a positive count and parallel STL support");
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
