// SPDX-License-Identifier: MIT
#include "LinalgThreads.h"

#include <Eigen/Core>
#include <atomic>
#include <cstdlib>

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
    // Eigen picks its GEMM and TRSM blocking from the thread count, which
    // changes the summation order inside a product. A threaded OpenBLAS
    // GEMM does the same. Either one moves a band or saddle search onto a
    // different oracle-call count, so products stay single threaded under
    // both selections. The requested count is still recorded; reproducible
    // mode spends it on independent tiles.
    Eigen::setNbThreads(1);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(1);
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
    // A restore of the configured count used to hand that count back to
    // BLAS. Products stay at one thread so the restore cannot reintroduce
    // a thread-count-dependent reduction.
    (void)threads;
    Eigen::setNbThreads(1);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(1);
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

int& fullGramLibraryFactorDepth() noexcept
{
    static thread_local int depth = 0;
    return depth;
}

FullGramLibraryFactorScope::FullGramLibraryFactorScope() noexcept
{
    ++fullGramLibraryFactorDepth();
}

FullGramLibraryFactorScope::~FullGramLibraryFactorScope()
{
    --fullGramLibraryFactorDepth();
}

bool fullGramUsesLibraryFactor() noexcept
{
#ifdef GPR_HAVE_OPENBLAS
    return fullGramLibraryFactorDepth() > 0 &&
           distributedFactorization() == DistributedFactorization::Library;
#else
    return false;
#endif
}

int& varianceLibrarySolveDepth() noexcept
{
    static thread_local int depth = 0;
    return depth;
}

VarianceLibrarySolveScope::VarianceLibrarySolveScope() noexcept
{
    ++varianceLibrarySolveDepth();
}

VarianceLibrarySolveScope::~VarianceLibrarySolveScope()
{
    --varianceLibrarySolveDepth();
}

bool varianceUsesLibrarySolve() noexcept
{
#ifdef GPR_HAVE_OPENBLAS
    return varianceLibrarySolveDepth() > 0 &&
           distributedFactorization() == DistributedFactorization::Library;
#else
    return false;
#endif
}

void configureTileThreads(int threads)
{
    requested_tile_threads.store(threads, std::memory_order_relaxed);
    // Products are already one thread. Reproducible mode spends the count
    // on independent tiles. Library mode keeps tiles on the calling thread;
    // its ScaLAPACK rounding still follows the process grid, not this count.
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
