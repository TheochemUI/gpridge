// SPDX-License-Identifier: MIT
#ifndef GPR_LINALG_LINALG_THREADS_H_
#define GPR_LINALG_LINALG_THREADS_H_

#include <cstdint>
#include <optional>
#include <string_view>

namespace gpr {
namespace linalg {

/// How the distributed backend factors, solves and inverts.
/// Reproducible runs the tile-ordered kernels: every product inside a tile
/// runs on one thread in a fixed order, so the results carry the same bits
/// at every rank and thread count. Library calls the ScaLAPACK (or SLATE)
/// routines, whose rounding depends on the process grid and on the BLAS
/// thread count.
enum class DistributedFactorization { Reproducible, Library };

/// Process-wide selection; Reproducible unless configured otherwise.
[[nodiscard]] DistributedFactorization distributedFactorization() noexcept;

/// Changes each time the selection changes. A cached factor, inverse or
/// replica records the generation it was computed under and is not reused
/// under another one.
[[nodiscard]] std::uint64_t distributedFactorizationGeneration() noexcept;

/// Select the distributed factorization and reapply the configured thread
/// count, since the BLAS thread policy depends on the selection.
void configureDistributedFactorization(DistributedFactorization mode);

[[nodiscard]] const char* distributedFactorizationName(
    DistributedFactorization mode) noexcept;

/// "reproducible" or "library"; anything else gives no value.
[[nodiscard]] std::optional<DistributedFactorization>
parseDistributedFactorization(std::string_view name) noexcept;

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
/// process-wide run parameter. Under the reproducible factorization, Eigen
/// and BLAS products stay on one thread (their blocking would change
/// rounding) and this count is the OpenMP team for fixed-order Cholesky,
/// triangular solves, and kernel and Hessian assembly. Set it before
/// constructing models. Under Library the BLAS and Eigen runtimes receive
/// the count. `OMP_NUM_THREADS` is overwritten with the same count so it
/// does not fight the team; leave `OPENBLAS_NUM_THREADS` at 1 in
/// reproducible mode so a BLAS team does not multiply the OpenMP team.
void configureLinalgThreads(int threads);

/// Thread count of the Eigen and BLAS products alone, leaving the
/// configured count (configuredLinalgThreads) unchanged. A library-mode call
/// that runs on the tile kernels sets one product thread for its duration
/// and restores the configured count after it.
void configureProductThreads(int threads);

/// Threads one rank devotes to independent tile products of the canonical
/// factorization and solves. Each product runs on one thread, so the values
/// do not depend on this count. Under the Library factorization the tiles
/// run on the calling thread and the BLAS takes the configured count.
void configureTileThreads(int threads);

/// When set, the dense factor and the triangular solves use Eigen's
/// library kernels (LAPACK when BLAS is linked) instead of the OpenMP
/// panel kernels. One thread is the serial baseline the scaling notes
/// compare with the panel path. The panel path at one thread is timed
/// separately. Clearing the flag restores the panel kernels.
void configureLibrarySerialKernels(bool enabled) noexcept;

[[nodiscard]] bool librarySerialKernels() noexcept;

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_LINALG_THREADS_H_
