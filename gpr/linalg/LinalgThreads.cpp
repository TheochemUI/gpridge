// SPDX-License-Identifier: MIT
#include "LinalgThreads.h"

#include <Eigen/Core>
#include <atomic>

#include "TileParallel.h"

#ifdef __linux__
#include <sched.h>
#endif

#ifdef EIGEN_USE_BLAS
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);
#endif

namespace gpr::linalg {
namespace {
std::atomic<int> configured_threads{1};
}

int configuredLinalgThreads() noexcept
{
    return configured_threads.load(std::memory_order_relaxed);
}

void configureLinalgThreads(int threads)
{
    if (threads < 1) threads = 1;
    // Eigen picks its GEMM and TRSM blocking from the thread count, which
    // changes the summation order inside a product. Products run single
    // threaded so that a result does not depend on the thread count; the
    // library parallelizes across independent tiles instead.
    Eigen::setNbThreads(1);
#ifdef EIGEN_USE_BLAS
    openblas_set_num_threads(1);
#endif
    configured_threads.store(threads, std::memory_order_relaxed);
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
#ifdef EIGEN_USE_BLAS
    return openblas_get_num_threads();
#else
    return 0;
#endif
}

}  // namespace gpr::linalg
