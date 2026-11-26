// SPDX-License-Identifier: MIT
#include "LinalgThreads.h"

#include <Eigen/Core>
#include <atomic>
#include <cstdlib>
#include <mutex>

#include "LocalExecutor.h"
#include "SerialEigenThreads.h"
#include "TileParallel.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

#ifdef __linux__
#include <sched.h>
#endif

// Packet width and fused multiply-adds would make every Eigen reduction
// round by instruction set. meson.build passes EIGEN_DONT_VECTORIZE to each
// library translation unit (eigen_policy_args).
#ifdef EIGEN_VECTORIZE
#error "the library builds Eigen with EIGEN_DONT_VECTORIZE"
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
bool initialUnconstrainedReductions() noexcept
{
    const char* raw = std::getenv("GPR_UNCONSTRAINED_REDUCTIONS");
    return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
}
std::atomic<bool> unconstrained_library_reductions{
    initialUnconstrainedReductions()};
std::atomic<DistributedFactorization> factorization{
    DistributedFactorization::Reproducible};
std::atomic<std::uint64_t> factorization_generation{0};

struct SerialEigenThreadState {
    std::recursive_mutex mutex;
    int depth = 0;
    int saved_threads = 1;
};

// The state is process-lifetime and is never destroyed. A function-local
// static would run its destructor during exit, and a later static destructor
// that fits a model or factors a matrix would then lock a destroyed mutex.
// The allocation is reclaimed by the operating system at exit.
SerialEigenThreadState& serialEigenThreadState()
{
    static SerialEigenThreadState& state = *new SerialEigenThreadState;
    return state;
}
}  // namespace

ScopedSerialEigenThreads::ScopedSerialEigenThreads()
{
    auto& state = serialEigenThreadState();
    state.mutex.lock();
    if (state.depth == 0) {
        state.saved_threads = Eigen::nbThreads();
        if (state.saved_threads != 1) Eigen::setNbThreads(1);
    }
    ++state.depth;
}

ScopedSerialEigenThreads::~ScopedSerialEigenThreads()
{
    auto& state = serialEigenThreadState();
    --state.depth;
    if (state.depth == 0 && state.saved_threads != 1) {
        Eigen::setNbThreads(state.saved_threads);
    }
    state.mutex.unlock();
}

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
    {
        const std::lock_guard<std::recursive_mutex> lock(
            serialEigenThreadState().mutex);
        Eigen::setNbThreads(1);
    }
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
    refreshKernelTeam();
}

void configureProductThreads(int threads)
{
    // A restore of the configured count used to hand that count back to
    // BLAS. Products stay at one thread so the restore cannot reintroduce
    // a thread-count-dependent reduction.
    (void)threads;
    {
        const std::lock_guard<std::recursive_mutex> lock(
            serialEigenThreadState().mutex);
        Eigen::setNbThreads(1);
    }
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

void configureUnconstrainedLibraryReductions(bool enabled) noexcept
{
    if (unconstrained_library_reductions.exchange(
            enabled, std::memory_order_relaxed) != enabled) {
        factorization_generation.fetch_add(1, std::memory_order_relaxed);
    }
}

bool unconstrainedLibraryReductions() noexcept
{
    return unconstrained_library_reductions.load(std::memory_order_relaxed);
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
