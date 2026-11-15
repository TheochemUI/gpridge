// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <exception>
#include <numeric>
#include <vector>

#if defined(USE_OPENMP)
#include <omp.h>
#endif

#ifdef GPR_HAVE_OPENBLAS
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);
#endif

#ifdef GPR_USE_STDPAR
#include <tbb/task_arena.h>

#include <execution>
#endif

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
#ifdef GPR_HAVE_OPENBLAS
        const int saved_blas = openblas_get_num_threads();
        if (saved_blas > 1) openblas_set_num_threads(1);
#endif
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
#elif defined(USE_OPENMP)
        std::vector<std::exception_ptr> failures(count);
#pragma omp parallel for schedule(static) num_threads(concurrency_)
        for (long index = 0; index < static_cast<long>(count); ++index) {
            try {
                operation(static_cast<std::size_t>(index));
            } catch (...) {
                failures[static_cast<std::size_t>(index)] =
                    std::current_exception();
            }
        }
        for (const auto& failure: failures)
            if (failure) std::rethrow_exception(failure);
#else
        for (std::size_t index = 0; index < count; ++index)
            operation(index);
#endif
#ifdef GPR_HAVE_OPENBLAS
        if (saved_blas > 1) openblas_set_num_threads(saved_blas);
#endif
    }

private:
    int concurrency_;
};

}  // namespace gpr::linalg
