// SPDX-License-Identifier: MIT
#include "LinalgThreads.h"

#include <Eigen/Core>
#include <atomic>

#include "TileParallel.h"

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
    // Eigen picks its GEMM and TRSM blocking from the thread count, which
    // changes the summation order inside a product. Reproducible products
    // run single threaded so that a result does not depend on the thread
    // count; the library parallelizes across independent tiles instead.
    // The library routines take the configured count in their BLAS.
    const int product_threads =
        distributedFactorization() == DistributedFactorization::Reproducible
            ? 1
            : threads;
    Eigen::setNbThreads(product_threads);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(product_threads);
#endif
    configured_threads.store(threads, std::memory_order_relaxed);
}

void configureProductThreads(int threads)
{
    if (threads < 1) threads = 1;
    Eigen::setNbThreads(threads);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(threads);
#endif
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
