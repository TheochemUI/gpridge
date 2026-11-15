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
/// routines. In-process Eigen and BLAS products stay on one thread in both
/// selections: a threaded reduction changes the summation order, and that
/// changes band and saddle oracle counts between thread counts and between
/// OpenBLAS and a reference LAPACK.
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
/// process-wide run parameter; set it before constructing models. Eigen
/// and BLAS products run on one thread under both selections, because
/// their blocking follows the thread count and would change the rounding
/// of a product. OpenBLAS DYNAMIC_ARCH picks that kernel from the CPU,
/// and the same binary then takes a different oracle count (Haswell
/// against Cooperlake on one argv). Drivers restart onto HASWELL, the
/// x86-64-v3 baseline. The count is the OpenMP team of the fixed-order
/// Cholesky, the triangular solves, and the kernel and Hessian assembly,
/// and under Reproducible it is also spent on independent tiles. The
/// OpenMP runtime receives the same count, so `OMP_NUM_THREADS` does not
/// fight the team.
void configureLinalgThreads(int threads);

/// Thread count of the Eigen and BLAS products alone, leaving the
/// configured count (configuredLinalgThreads) unchanged. Products stay on
/// one thread: the argument is accepted and ignored, so a caller that
/// restores "the configured count" cannot turn a threaded reduction back on.
void configureProductThreads(int threads);

/// Threads one rank devotes to independent tile products of the canonical
/// factorization and solves. Each product runs on one thread, so the values
/// do not depend on this count. Under the Library factorization the tiles
/// stay on the calling thread as well.
void configureTileThreads(int threads);

/// When set, the dense factor and the triangular solves use Eigen's
/// library kernels (LAPACK when BLAS is linked) instead of the OpenMP
/// panel kernels. One thread is the serial baseline the scaling notes
/// compare with the panel path. The panel path at one thread is timed
/// separately. Clearing the flag restores the panel kernels.
void configureLibrarySerialKernels(bool enabled) noexcept;

[[nodiscard]] bool librarySerialKernels() noexcept;

/// OpenBLAS kernel that matches the x86-64-v3 baseline (AVX2 + FMA).
inline constexpr const char* kOpenBlasCoretype = "HASWELL";

/// True when this process was not started on that kernel. The OpenBLAS
/// choice is fixed when the library initializes, which is before main, so
/// the driver re-executes itself with the variable set.
[[nodiscard]] bool openBlasCoretypeNeedsPin(const char* env_value) noexcept;

/// Re-exec this process with OPENBLAS_CORETYPE=HASWELL when it was not
/// already started that way. A failed exec leaves the host kernel in place.
void pinOpenBlasCoretype(char** argv);

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_LINALG_THREADS_H_
