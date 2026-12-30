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

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#ifdef __linux__
#include <sched.h>
#endif

// The default build passes EIGEN_DONT_VECTORIZE and GPR_SCALAR_EIGEN,
// matching develop. -Dscalar_eigen=false leaves Eigen vectorized.
#if defined(GPR_SCALAR_EIGEN) && defined(EIGEN_VECTORIZE)
#error "scalar_eigen builds Eigen with EIGEN_DONT_VECTORIZE"
#endif

#ifdef GPR_HAVE_OPENBLAS
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);
#endif

namespace gpr::linalg {
namespace {
std::atomic<int> configured_threads{1};

struct ProductThreadState {
    std::recursive_mutex eigen_owner;
    std::mutex settings;
    std::size_t users = 0;
    int eigen = 1;
    int blas = 0;
};

// The state is process-lifetime and is never destroyed. A function-local
// static would run its destructor during exit, and a later static destructor
// that fits a model or factors a matrix would then lock a destroyed mutex.
// The allocation is reclaimed by the operating system at exit.
ProductThreadState& productThreadState()
{
    static ProductThreadState& state = *new ProductThreadState;
    return state;
}
}  // namespace

ScopedSerialProducts::ScopedSerialProducts()
{
    auto& state = productThreadState();
    const std::lock_guard lock(state.settings);
    if (state.users++ != 0) return;
    state.eigen = Eigen::nbThreads();
    if (state.eigen != 1) Eigen::setNbThreads(1);
    state.blas = blasThreadCount();
#ifdef GPR_HAVE_OPENBLAS
    if (state.blas > 1) openblas_set_num_threads(1);
#endif
}

ScopedSerialProducts::~ScopedSerialProducts()
{
    auto& state = productThreadState();
    const std::lock_guard lock(state.settings);
    if (--state.users != 0) return;
    if (state.eigen != 1) Eigen::setNbThreads(state.eigen);
#ifdef GPR_HAVE_OPENBLAS
    if (state.blas > 1) openblas_set_num_threads(state.blas);
#endif
}

ScopedSerialEigenThreads::ScopedSerialEigenThreads()
{
    productThreadState().eigen_owner.lock();
}

ScopedSerialEigenThreads::~ScopedSerialEigenThreads()
{
    productThreadState().eigen_owner.unlock();
}

int configuredLinalgThreads() noexcept
{
    return configured_threads.load(std::memory_order_relaxed);
}

void configureLinalgThreads(int threads)
{
    if (threads < 1) threads = 1;
    configured_threads.store(threads, std::memory_order_relaxed);
    // Search products keep one fixed reduction order. The requested budget
    // is spent by the canonical tile and panel executors instead.
    configureProductThreads(1);
    configureTileThreads(threads);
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
    if (threads < 1) threads = 1;
    auto& state = productThreadState();
    const std::lock_guard lock(state.settings);
    if (state.users != 0) {
        // A caller can request a new budget from inside an oracle.
        // Apply it when the last single-threaded product finishes.
        state.eigen = state.blas = threads;
        return;
    }
    Eigen::setNbThreads(threads);
#ifdef GPR_HAVE_OPENBLAS
    openblas_set_num_threads(threads);
#endif
}

void preferPassiveOpenMPWait() noexcept
{
#if defined(__unix__) || defined(__APPLE__)
    void* existing_gomp = dlopen("libgomp.so.1", RTLD_NOLOAD | RTLD_LAZY);
    if (existing_gomp != nullptr) {
        dlclose(existing_gomp);
        return;
    }
    setenv("GOMP_SPINCOUNT", "0", /*overwrite=*/0);
    setenv("OMP_WAIT_POLICY", "PASSIVE", /*overwrite=*/0);
#endif
}

void configureTileThreads(int threads)
{
    setTileThreads(threads);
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
