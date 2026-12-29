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

/// Configure the process thread budget before concurrent numerical work.
/// Keeping the call inside the library reaches private static BLAS symbols
/// without exposing them to an oracle's BLAS runtime. The count is a
/// process-wide run parameter; set it before constructing models. Eigen
/// and BLAS search products keep one fixed reduction order; canonical tiles
/// and panels spend the requested budget in parallel without changing their
/// inner product order. The count is also the OpenMP team of kernel and
/// Hessian assembly. The OpenMP runtime receives the same count, so
/// `OMP_NUM_THREADS` does not fight the team.
void configureLinalgThreads(int threads);

/// Thread count of Eigen and BLAS products alone, leaving
/// configuredLinalgThreads() unchanged. This low-level control honours its
/// argument; callers that require invariant reductions explicitly select one
/// thread per independently scheduled tile.
void configureProductThreads(int threads);

/// @brief Keep Eigen and BLAS products single-threaded during independent work.
/// Nested and concurrent scopes share the limit. The last scope restores
/// both counts, including when a worker or an oracle throws.
class [[nodiscard]] ScopedSerialProducts {
public:
    ScopedSerialProducts();
    ~ScopedSerialProducts();
    ScopedSerialProducts(const ScopedSerialProducts&) = delete;
    ScopedSerialProducts& operator=(const ScopedSerialProducts&) = delete;
};

/// @brief Default libgomp to passive waiting when it is not yet loaded.
///
/// Leaves the environment unchanged once `libgomp.so.1` is already resident
/// so callers that inspect `GOMP_SPINCOUNT` / `OMP_WAIT_POLICY` after
/// startup still observe the policy libgomp initialized with.
void preferPassiveOpenMPWait() noexcept;

/// Threads one rank devotes to independent tile products of the canonical
/// factorization and solves. Each product runs on one thread, so the values
/// do not depend on this count.
void configureTileThreads(int threads);

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_LINALG_THREADS_H_
