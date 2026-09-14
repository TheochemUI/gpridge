// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#include "LocalExecutor.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef GPR_USE_STDPAR
#include <tbb/task_arena.h>

#include <execution>
#endif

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
#ifdef GPR_USE_STDPAR
    return true;
#else
    return false;
#endif
}

void LocalExecutor::forEach(
    std::size_t count, const std::function<void(std::size_t)>& operation) const
{
    if (concurrency_ == 1 || count < 2) {
        for (std::size_t index = 0; index < count; ++index)
            operation(index);
        return;
    }
#ifdef GPR_USE_STDPAR
    std::vector<std::size_t> indices(count);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    std::vector<std::exception_ptr> failures(count);
    tbb::task_arena arena(concurrency_);
    arena.execute([&] {
        std::for_each(std::execution::par, indices.begin(), indices.end(),
                      [&](std::size_t index) noexcept {
                          try {
                              operation(index);
                          } catch (...) {
                              failures[index] = std::current_exception();
                          }
                      });
    });
    for (const auto& failure: failures)
        if (failure) std::rethrow_exception(failure);
#endif
}

}  // namespace gpr::linalg
