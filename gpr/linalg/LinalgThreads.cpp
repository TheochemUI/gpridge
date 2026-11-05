// SPDX-License-Identifier: MIT
#include "LinalgThreads.h"

#include <Eigen/Core>
#include <atomic>

#include "LocalExecutor.h"
#include "TileParallel.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifdef __linux__
#include <sched.h>
#endif

#ifdef GPR_HAVE_OPENBLAS
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);
#endif

namespace gpr::linalg {
namespace {
std::atomic<int> configured_threads{1};
std::atomic<int> requested_tile_threads{1};
std::atomic<bool> library_serial_kernels{false};
std::atomic<DistributedFactorization> factorization{
    DistributedFactorization::Reproducible};
std::atomic<std::uint64_t> factorization_generation{0};
}  // namespace

DistributedFactorization distributedFactorization() noexcept
{
    return factorization.load(std::memory_order_relaxed);
}

std::uint64_t distributedFactorizationGeneration() noexcept
{
    return factorization_generation.load(std::memory_order_relaxed);
}

void configureDistributedFactorization(DistributedFactorization mode)
{
    if (factorization.exchange(mode, std::memory_order_relaxed) != mode)
        factorization_generation.fetch_add(1, std::memory_order_relaxed);
    configureLinalgThreads(configuredLinalgThreads());
    configureTileThreads(
        requested_tile_threads.load(std::memory_order_relaxed));
}

const char* distributedFactorizationName(DistributedFactorization mode) noexcept
{
    return mode == DistributedFactorization::Library ? "library"
                                                     : "reproducible";
}

std::optional<DistributedFactorization> parseDistributedFactorization(
    std::string_view name) noexcept
{
    if (name == "reproducible") return DistributedFactorization::Reproducible;
    if (name == "library") return DistributedFactorization::Library;
    return std::nullopt;
}

int configuredLinalgThreads() noexcept
{
    return configured_threads.load(std::memory_order_relaxed);
}

void configureLinalgThreads(int threads)
{
    if (threads < 1) threads = 1;
    // The base process never calls this function, so OpenBLAS keeps the
    // affinity count. A one-thread OpenMP train uses that same count.
    // Cutting it to one thread was the serial regression against the base.
    // A requested team of two or four does not lower the vendor count
    // either, because a shorter vendor team lost to the one-thread train
    // at 64 rows. Eigen stays at one thread so it does not multiply the
    // vendor team. The OpenMP team is the requested count for loops that
    // sit outside those vendor calls.
    const int cores = affinityCpuCount();
    const int blas_threads = cores > 0 ? cores : 1;
    Eigen::setNbThreads(1);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(blas_threads);
#endif
    configured_threads.store(threads, std::memory_order_relaxed);
#if defined(_OPENMP)
    omp_set_dynamic(0);
    // One active level: an assembly worker must not start another team on
    // top of the factor team. The factor itself runs outside those regions.
    omp_set_max_active_levels(1);
    omp_set_num_threads(threads);
#endif
    if (LocalExecutor::parallelAvailable())
        configureKernelThreads(threads);
}

void configureProductThreads(int threads)
{
    if (threads < 1) threads = 1;
    Eigen::setNbThreads(threads);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(threads);
#endif
}

void configureLibrarySerialKernels(bool enabled) noexcept
{
    library_serial_kernels.store(enabled, std::memory_order_relaxed);
}

bool librarySerialKernels() noexcept
{
    return library_serial_kernels.load(std::memory_order_relaxed);
}

void configureTileThreads(int threads)
{
    requested_tile_threads.store(threads, std::memory_order_relaxed);
    // The library routines thread inside BLAS; tiles stay on the calling
    // thread so the two do not multiply.
    setTileThreads(distributedFactorization() ==
                           DistributedFactorization::Reproducible
                       ? threads
                       : 1);
}

int affinityCpuCount() noexcept
{
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 0;
    return CPU_COUNT(&set);
#else
    return 0;
#endif
}

int blasThreadCount() noexcept
{
#ifdef GPR_HAVE_OPENBLAS
    return openblas_get_num_threads();
#else
    return 0;
#endif
}

}  // namespace gpr::linalg
