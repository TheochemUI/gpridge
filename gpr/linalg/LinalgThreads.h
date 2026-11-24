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
/// of a product. The GP factor, the triangular solve and the
/// hyperparameter gradient use Eigen's own blocked kernels, so the
/// OpenBLAS microkernel is not part of that sum. The count is the OpenMP
/// team of the kernel and Hessian assembly, and under Reproducible it is
/// also spent on independent tiles. The OpenMP runtime receives the same
/// count, so `OMP_NUM_THREADS` does not fight the team.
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
/// compare with the panel path. Clearing the flag restores the panel
/// kernels for a team of more than one. A single configured thread stays
/// on Eigen's factor and triangular solve: the panel kernels are a
/// different rounding even with one worker, and the oracle counts were
/// measured on Eigen.
void configureLibrarySerialKernels(bool enabled) noexcept;

[[nodiscard]] bool librarySerialKernels() noexcept;

/// Opt into unconstrained library reductions (e.g. SLATE MethodTrsm::Auto
/// hypercube reductions and unaligned ScaLAPACK slab views) for diagnostic
/// overhead comparisons. Disabled by default so both Reproducible and Library
/// factorizations preserve canonical tile order across ranks, grids and
/// threads.
void configureUnconstrainedLibraryReductions(bool enabled) noexcept;

[[nodiscard]] bool unconstrainedLibraryReductions() noexcept;

/// Panel factorization and substitution. False when the library serial
/// flag is set, when OpenMP is off, and when the configured team is one
/// thread. The one-thread case is Eigen's own kernels.
[[nodiscard]] inline bool teamPanelKernels() noexcept
{
#if defined(USE_OPENMP)
    return !librarySerialKernels() && configuredLinalgThreads() > 1;
#else
    return false;
#endif
}

/// Serialize callers that temporarily force Eigen's global thread budget to 1,
/// restoring the previous budget when the outermost scope exits. Reentrant on
/// the owning thread so nested scopes (e.g. AtomicInducingPosterior calling
/// DenseLLTInverse) neither deadlock nor restore early.
///
/// Internal to libgpr_optim: hidden so the shared library's exported symbol set
/// does not grow, and so no other module can depend on its layout.
#if defined(__GNUC__)
class __attribute__((visibility("hidden"))) ScopedSerialEigenThreads {
#else
class ScopedSerialEigenThreads {
#endif
public:
    ScopedSerialEigenThreads();
    ~ScopedSerialEigenThreads();
    ScopedSerialEigenThreads(const ScopedSerialEigenThreads&) = delete;
    ScopedSerialEigenThreads& operator=(const ScopedSerialEigenThreads&) =
        delete;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_LINALG_THREADS_H_
