// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <exception>
#include <mutex>
#include <numeric>
#include <vector>

#if defined(USE_OPENMP)
#include <omp.h>
#endif

#ifdef GPR_USE_STDPAR
#include <tbb/task_arena.h>

#include <execution>
#endif

#include "LinalgThreads.h"

namespace gpr::linalg {

/// Process default captured by subsequently constructed local executors.
/// Configure before constructing models; CPU allocation and BLAS thread
/// limits belong to the application that owns the process.
void configureKernelThreads(int threads);

/// Recompute the default team from the requested kernel threads and the
/// configured linalg threads: the larger of the two when a parallel
/// runtime is built in. configureLinalgThreads calls this.
void refreshKernelTeam();

/// Bounded host execution of independent outputs, without MPI calls or
/// numerical reductions. Each callback owns its output storage. Exceptions
/// reach the calling thread after workers join, in increasing work-index order.
class LocalExecutor {
public:
    LocalExecutor();
    explicit LocalExecutor(int concurrency);
    [[nodiscard]] int concurrency() const noexcept
    {
        return concurrency_;
    }
    [[nodiscard]] static bool parallelAvailable() noexcept;
    /// Fine work stays serial below eight tasks per thread. Coarse work
    /// is one directional tile, so a team runs from one task per thread.
    enum class Grain { Fine, Coarse };
    template <class Operation>
        requires std::invocable<Operation&, std::size_t>
    void forEach(std::size_t count, Operation&& operation,
                 Grain grain = Grain::Fine) const
    {
        // Eight tasks per thread. A shorter count stays on the calling
        // thread: a team of stripes lost to one thread on this host.
        // A team that does run holds the vendor count at one so the
        // stripes do not multiply it, then restores that count.
        const std::size_t tasks_per_thread = grain == Grain::Coarse ? 1 : 8;
        if (concurrency_ <= 1 ||
            count < static_cast<std::size_t>(concurrency_) * tasks_per_thread) {
            for (std::size_t index = 0; index < count; ++index)
                operation(index);
            return;
        }
        const ScopedSerialProducts products;
#if defined(USE_OPENMP) || defined(GPR_USE_STDPAR)
        std::mutex lock;
        std::exception_ptr failure;
        std::size_t first = count;
        const auto run = [&](std::size_t index) noexcept {
            try {
                operation(index);
            } catch (...) {
                const std::lock_guard guard(lock);
                if (index < first) {
                    first = index;
                    failure = std::current_exception();
                }
            }
        };
#if defined(USE_OPENMP)
        // When both runtimes are present, OpenMP owns the thread places.
        // A task arena can inherit only the primary thread's CPU mask.
#pragma omp parallel for schedule(static) num_threads(concurrency_)
        for (std::size_t index = 0; index < count; ++index)
            run(index);
#else
        std::vector<std::size_t> indices(count);
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        tbb::task_arena arena(concurrency_);
        arena.execute([&] {
            std::for_each(std::execution::par, indices.begin(), indices.end(),
                          run);
        });
#endif
        if (failure) std::rethrow_exception(failure);
#else
        for (std::size_t index = 0; index < count; ++index)
            operation(index);
#endif
    }

    /// @brief Give a synchronous row or column algorithm the current budget.
    [[nodiscard]] auto coarseTasks() const
    {
        return [*this](std::size_t count, auto&& work) {
            forEach(count, work, Grain::Coarse);
        };
    }

private:
    int concurrency_;
};

}  // namespace gpr::linalg
