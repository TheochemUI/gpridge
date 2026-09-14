// SPDX-License-Identifier: MIT
#ifndef GPR_LINALG_LINALG_THREADS_H_
#define GPR_LINALG_LINALG_THREADS_H_

#include <Eigen/Core>

// Resolved by the linker when OpenBLAS is linked (static or shared); null
// otherwise, so the call below is a no-op on builds without it.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

namespace gpr {
namespace linalg {

/// Actual thread count of the BLAS runtime linked inside this library, or
/// zero when the build uses no OpenBLAS runtime.
[[nodiscard]] int blasThreadCount() noexcept;

/// Dense linear-algebra thread count for this process: Eigen's parallel
/// kernels and OpenBLAS when linked. The OpenMP runtime is left alone on
/// purpose: the oracle's compiled kernels share it, and their reductions are
/// reproducible only single-threaded, which the oracle adapters configure. Blocked kernels partition their work
/// by thread count, so a fixed count gives run-to-run identical results;
/// the count is therefore a run parameter carried in the provenance record.
inline void configureLinalgThreads(int threads)
{
    if (threads < 1) threads = 1;
    Eigen::setNbThreads(threads);
    if (openblas_set_num_threads != nullptr) openblas_set_num_threads(threads);
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_LINALG_THREADS_H_
