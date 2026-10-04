// SPDX-License-Identifier: MIT
#ifndef GPR_LINALG_LINALG_THREADS_H_
#define GPR_LINALG_LINALG_THREADS_H_

namespace gpr {
namespace linalg {

/// Actual thread count of the BLAS runtime linked inside this library, or
/// zero when the build uses no OpenBLAS runtime.
[[nodiscard]] int blasThreadCount() noexcept;

/// CPUs in this process's scheduling affinity, or 0 when unknown.
[[nodiscard]] int affinityCpuCount() noexcept;

/// Requested dense numerical budget, independent of nested BLAS controls.
[[nodiscard]] int configuredLinalgThreads() noexcept;

/// Configure Eigen and the library's own BLAS runtime before concurrent
/// numerical work. Keeping the call inside the library reaches private
/// static BLAS symbols without exposing them to an oracle's BLAS runtime.
/// The count is a process-wide run parameter. Oracle adapters own OpenMP
/// configuration for their reproducible compiled kernels.
void configureLinalgThreads(int threads);

/// Threads one rank devotes to independent tile products of the canonical
/// factorization and solves. Each product runs on one thread, so the values
/// do not depend on this count.
void configureTileThreads(int threads);

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_LINALG_THREADS_H_
