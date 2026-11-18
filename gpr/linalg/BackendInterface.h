// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file BackendInterface.h
 * @brief Vocabulary of the swappable dense linear-algebra backend.
 *
 * Three layers, each with its own seam:
 *
 * 1. Local dense backend. One process, one execution space, one memory
 *    space. Eigen/LAPACK (default), Kokkos (Serial, OpenMP, CUDA, HIP),
 *    cuSOLVER, stdpar and CHOLMOD. The operation set is the free functions
 *    of @c gpr::linalg that Backend.h declares and the selected backend
 *    header defines. BackendTraits describes the selected backend, and
 *    Backend.h checks that it provides the whole set.
 * 2. Distributed layout and collectives. Process group, grid, descriptors,
 *    scatter and gather, the cached factor, and the ordered, exact and
 *    disjoint reductions. One implementation (DistributedState over MPI and
 *    BLACS). It owns the contract that every rank holds the same bits. A
 *    local backend answers the layout trivially: one rank, a 1 x 1 grid,
 *    reductions that return their input.
 * 3. Distributed kernel provider on that layout. ScaLAPACK, SLATE (host or
 *    devices) and the canonical reproducible tile kernels implement
 *    DistributedKernelProvider. The choice is made at run time, by the
 *    same selection as DistributedFactorization.
 *
 * Nothing here changes arithmetic. The header holds declarations, traits and
 * compile-time checks; the Eigen backend's numerics are untouched.
 *
 * @par Contracts every provider keeps
 * - Collective ordering. All ranks of a group issue the same sequence of
 *   provider calls. A provider does not skip a collective on one rank, for
 *   example on a cache hit.
 * - Arithmetic class. A provider declares ArithmeticClass. A comparison of
 *   trajectories is valid only between providers whose classes satisfy the
 *   comparison asked for (see satisfies()).
 * - Thread budget. Each provider is handed a ThreadBudget and spends no
 *   more than it. The nested BLAS team of a tile kernel counts inside it.
 * - Wall accounting. Factor and solve kernels open a KernelWall scope, so
 *   the "GP kernel times" line does not depend on the provider.
 * - Shape. Tile width and grid follow from the order N and the rank count.
 *   A provider whose arithmetic is grid-invariant fixes its tile order and
 *   does not vary the tile with N.
 */

#ifndef GPR_LINALG_BACKEND_INTERFACE_H_
#define GPR_LINALG_BACKEND_INTERFACE_H_

#include <cstddef>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr {
namespace linalg {

class DistributedState;

/// Where an operand lives. Host memory is addressable by every backend;
/// a device kind names the vendor runtime that owns the allocation.
enum class MemoryKind { Host, CudaDevice, HipDevice, SyclDevice };

/// Which units run the operation.
enum class ExecutionKind { Serial, HostThreads, Cuda, Hip, Sycl };

[[nodiscard]] constexpr bool hostAccessible(MemoryKind kind) noexcept
{
    return kind == MemoryKind::Host;
}

[[nodiscard]] constexpr const char* memoryKindName(MemoryKind kind) noexcept
{
    switch (kind) {
        case MemoryKind::Host:
            return "host";
        case MemoryKind::CudaDevice:
            return "cuda";
        case MemoryKind::HipDevice:
            return "hip";
        case MemoryKind::SyclDevice:
            return "sycl";
    }
    return "unknown";
}

[[nodiscard]] constexpr const char* executionKindName(
    ExecutionKind kind) noexcept
{
    switch (kind) {
        case ExecutionKind::Serial:
            return "serial";
        case ExecutionKind::HostThreads:
            return "host-threads";
        case ExecutionKind::Cuda:
            return "cuda";
        case ExecutionKind::Hip:
            return "hip";
        case ExecutionKind::Sycl:
            return "sycl";
    }
    return "unknown";
}

/// What a provider promises about the bits of its results.
///
/// SerialEqual: every result equals the serial Eigen result bit for bit, at
/// any thread count and rank count. GridInvariant: the result is the same
/// at every rank count and process grid, but need not equal serial Eigen.
/// Unconstrained: neither; results can differ with the grid, the thread
/// count and the library version. SerialEqual implies GridInvariant.
enum class ArithmeticClass { Unconstrained, GridInvariant, SerialEqual };

[[nodiscard]] constexpr const char* arithmeticClassName(
    ArithmeticClass cls) noexcept
{
    switch (cls) {
        case ArithmeticClass::SerialEqual:
            return "serial-equal";
        case ArithmeticClass::GridInvariant:
            return "grid-invariant";
        case ArithmeticClass::Unconstrained:
            return "unconstrained";
    }
    return "unknown";
}

/// True when a provider of class @p provided meets the class @p required.
[[nodiscard]] constexpr bool satisfies(ArithmeticClass provided,
                                       ArithmeticClass required) noexcept
{
    return static_cast<int>(provided) >= static_cast<int>(required);
}

/// CPU threads a provider may use on one rank. @c workers run independent
/// tasks (tiles, kernel blocks); each may open a nested BLAS team of
/// @c nested_blas threads. The provider spends workers * nested_blas
/// threads at most; callers hand over a budget within the rank's CPU share.
struct ThreadBudget {
    int workers = 1;
    int nested_blas = 1;

    [[nodiscard]] constexpr int total() const noexcept
    {
        return workers * nested_blas;
    }
    [[nodiscard]] constexpr bool fits(int cpu_share) const noexcept
    {
        return workers >= 1 && nested_blas >= 1 && total() <= cpu_share;
    }
};

/// Block-cyclic shape of a distributed operand. Both the tile width and the
/// grid follow from the order and the rank count; see the page on the SLATE
/// backend for the measured choice.
struct DistributedShape {
    int tile = 0;
    int grid_rows = 1;
    int grid_cols = 1;

    [[nodiscard]] constexpr int ranks() const noexcept
    {
        return grid_rows * grid_cols;
    }
};

namespace backend {
struct EigenTag { };
struct CholmodTag { };
struct StdParTag { };
struct KokkosTag { };
struct CusolverTag { };
struct ScalapackTag { };
struct SlateTag { };
}  // namespace backend

/**
 * Description of a local dense backend. Specialised once per backend tag.
 *
 * @c matrix_type and @c vector_type are the operand types of the operation
 * set. Host backends use EigenMatrix and Eigen::VectorXd. A backend whose
 * operands stay in device memory between calls names its resident matrix
 * type and sets @c resident.
 *
 * @c resident is true only when an operation set call reads and writes
 * operands in @c memory without staging through host memory.
 *
 * @c retains_factor is true when the backend's BackendContext keeps a copy of
 * the physical host factor in @c memory between solves, so repeated solves
 * against one factor upload it once. Operands and results still cross the
 * host interface unless @c resident is also set.
 */
template <class Backend>
struct BackendTraits;

template <>
struct BackendTraits<backend::EigenTag> {
    using matrix_type = EigenMatrix;
    using vector_type = Eigen::VectorXd;
    static constexpr const char* name = "eigen";
    static constexpr ExecutionKind execution = ExecutionKind::Serial;
    static constexpr MemoryKind memory = MemoryKind::Host;
    static constexpr ArithmeticClass arithmetic = ArithmeticClass::SerialEqual;
    static constexpr bool resident = true;
    static constexpr bool retains_factor = false;
    static constexpr bool distributed = false;
};

template <>
struct BackendTraits<backend::CholmodTag> {
    using matrix_type = EigenMatrix;
    using vector_type = Eigen::VectorXd;
    static constexpr const char* name = "cholmod";
    static constexpr ExecutionKind execution = ExecutionKind::Serial;
    static constexpr MemoryKind memory = MemoryKind::Host;
    static constexpr ArithmeticClass arithmetic =
        ArithmeticClass::Unconstrained;
    static constexpr bool resident = true;
    static constexpr bool retains_factor = false;
    static constexpr bool distributed = false;
};

template <>
struct BackendTraits<backend::StdParTag> {
    using matrix_type = EigenMatrix;
    using vector_type = Eigen::VectorXd;
    static constexpr const char* name = "stdpar";
    static constexpr ExecutionKind execution = ExecutionKind::HostThreads;
    static constexpr MemoryKind memory = MemoryKind::Host;
    static constexpr ArithmeticClass arithmetic =
        ArithmeticClass::Unconstrained;
    static constexpr bool resident = true;
    static constexpr bool retains_factor = false;
    static constexpr bool distributed = false;
};

template <>
struct BackendTraits<backend::CusolverTag> {
    using matrix_type = EigenMatrix;
    using vector_type = Eigen::VectorXd;
    static constexpr const char* name = "cusolver";
    static constexpr ExecutionKind execution = ExecutionKind::Cuda;
    static constexpr MemoryKind memory = MemoryKind::CudaDevice;
    static constexpr ArithmeticClass arithmetic =
        ArithmeticClass::Unconstrained;
    static constexpr bool resident = false;
    static constexpr bool retains_factor = false;
    static constexpr bool distributed = false;
};

/// The distributed builds. @c arithmetic is the class of the library kernels
/// (pdpotrf and friends, or SLATE). The canonical tile kernels of the same
/// build are GridInvariant; a run-time provider reports the class in use.
template <>
struct BackendTraits<backend::ScalapackTag> {
    using matrix_type = EigenMatrix;
    using vector_type = Eigen::VectorXd;
    static constexpr const char* name = "scalapack";
    static constexpr ExecutionKind execution = ExecutionKind::HostThreads;
    static constexpr MemoryKind memory = MemoryKind::Host;
    static constexpr ArithmeticClass arithmetic =
        ArithmeticClass::Unconstrained;
    static constexpr bool resident = false;
    static constexpr bool retains_factor = false;
    static constexpr bool distributed = true;
};

template <>
struct BackendTraits<backend::SlateTag> {
    using matrix_type = EigenMatrix;
    using vector_type = Eigen::VectorXd;
    static constexpr const char* name = "slate";
    static constexpr ExecutionKind execution = ExecutionKind::HostThreads;
    static constexpr MemoryKind memory = MemoryKind::Host;
    static constexpr ArithmeticClass arithmetic =
        ArithmeticClass::Unconstrained;
    static constexpr bool resident = false;
    static constexpr bool retains_factor = false;
    static constexpr bool distributed = true;
};

/// Operand of a distributed kernel: the local block-cyclic buffer, its
/// descriptor, and the memory the buffer lives in.
struct TileView {
    double* data = nullptr;
    const int* desc = nullptr;
    MemoryKind memory = MemoryKind::Host;
};

struct ConstTileView {
    const double* data = nullptr;
    const int* desc = nullptr;
    MemoryKind memory = MemoryKind::Host;
};

/// Description of a distributed kernel provider.
struct ProviderTraits {
    const char* name = "";
    ArithmeticClass arithmetic = ArithmeticClass::Unconstrained;
    MemoryKind memory = MemoryKind::Host;
    /// Operands in @c memory are consumed without staging through host.
    bool resident = false;
};

/**
 * Distributed kernel provider (layer 3). Every operation is collective over
 * the provider's process group: all ranks call it, in the same order, with
 * descriptors of the same layout. Operands are local blocks of a
 * block-cyclic matrix described by @p desc (ScaLAPACK descriptor layout);
 * the layout and collectives of layer 2 own the descriptor and the group.
 *
 * Each operation returns false on a numerical rejection that all ranks
 * observe (for example a non-positive pivot); device and runtime failures
 * throw. The lower triangle is the stored triangle.
 */
class DistributedKernelProvider {
public:
    virtual ~DistributedKernelProvider() = default;

    [[nodiscard]] virtual ProviderTraits traits() const noexcept = 0;

    /// Threads this provider spends on one rank, within @p cpu_share.
    [[nodiscard]] virtual ThreadBudget threadBudget(
        int cpu_share) const noexcept = 0;

    /// Cholesky factor of the order-@p n lower triangle, in place.
    virtual bool potrf_lower(TileView a, int n) = 0;

    /// Inverse of the matrix whose lower Cholesky factor @p a holds,
    /// in place.
    virtual bool potri_lower(TileView a, int n) = 0;

    /// Solve L X = B (or L^T X = B when @p transpose) in place on @p b.
    virtual bool trsm_left_lower(ConstTileView l, int n, TileView b, int nrhs,
                                 bool transpose) = 0;

    /// Eigenvalues (ascending) and eigenvectors @p z of the symmetric
    /// matrix whose lower triangle is @p a.
    virtual bool heev_lower(TileView a, int n, TileView z,
                            std::vector<double>& eigenvalues) = 0;

    /// Extend the cached factor of order @p cached_n to order @p n with the
    /// rows appended to @p a.
    virtual bool rank_block_cholesky_append_lower(TileView a, int n,
                                                  int cached_n) = 0;

    /// Lower triangle of B^T B for the @p rows x @p columns block @p b.
    virtual bool gram_lower(TileView b, int rows, int columns,
                            TileView product) = 0;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_BACKEND_INTERFACE_H_
