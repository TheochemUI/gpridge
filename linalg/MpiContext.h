// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file MpiContext.h
 * @brief Tiny value type describing the MPI dispatch context for a probe loop.
 *
 * A value of @ref MpiContext carries the rank, the process count, and the
 * communicator that @ref ProbeExecutor uses to partition probes round-robin
 * (RankLocal operator path) or to broadcast collective participation
 * (Distributed operator path).
 *
 * Two helpers construct the standard contexts:
 *
 *   - @ref MpiContext::local() returns @c {rank=0, nprocs=1,
 * comm=MPI_COMM_NULL} for the single-process path. Always available.
 *   - @ref MpiContext::world() returns the live @c MPI_COMM_WORLD context with
 *     @c rank and @c nprocs queried via @c MPI_Comm_rank / @c MPI_Comm_size.
 *     Only declared when @c GPR_LINALG_SCALAPACK is defined (no MPI symbol
 *     is in scope otherwise).
 *
 * @c MpiContext is a pure value: no caches, no statics, no ownership of the
 * communicator. It is the caller's responsibility to ensure MPI is
 * initialised (e.g. via @c gpr::linalg::DistributedState::initialize) before
 * calling @c world().
 */

#ifndef GPR_LINALG_MPI_CONTEXT_H_
#define GPR_LINALG_MPI_CONTEXT_H_

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

namespace gpr {
namespace linalg {

#ifdef GPR_LINALG_SCALAPACK
using MpiCommType = MPI_Comm;
// MPI_COMM_NULL on OpenMPI expands to a runtime void*-cast that is not a
// C++17 constant expression, so a constexpr alias would not compile under
// the scalapack build matrix. Inline non-constexpr keeps the same
// header-only ODR semantics without the constexpr restriction.
inline const MpiCommType kMpiCommNull = MPI_COMM_NULL;
#else
// Stand-in opaque communicator type for non-MPI builds. ProbeExecutor only
// inspects nprocs (always 1 here) and never dereferences the communicator,
// so an int placeholder is safe and avoids leaking <mpi.h> into translation
// units that compile without MPI.
using MpiCommType = int;
inline constexpr MpiCommType kMpiCommNull = 0;
#endif

struct MpiContext {
    int rank{0};
    int nprocs{1};
    MpiCommType comm{kMpiCommNull};

    /// True iff the context spans more than one rank. Callers gate
    /// collective code paths on this rather than spelling @c nprocs > 1
    /// inline so the policy lives next to the data it depends on.
    [[nodiscard]] bool is_distributed() const noexcept
    {
        return nprocs > 1;
    }

    /// Single-process context. Always available, regardless of build flavour.
    /// Returned communicator is @c MPI_COMM_NULL (or the int placeholder)
    /// because no collective is dispatched on the local path.
    [[nodiscard]] static MpiContext local() noexcept
    {
        return MpiContext{0, 1, kMpiCommNull};
    }

#ifdef GPR_LINALG_SCALAPACK
    /// Live @c MPI_COMM_WORLD context. Caller must have already initialised
    /// MPI (e.g. via @c gpr::linalg::DistributedState::initialize); this helper
    /// only queries the existing world. Pure: no MPI_Init side effect.
    [[nodiscard]] static MpiContext world() noexcept
    {
        MpiContext ctx;
        ctx.comm = MPI_COMM_WORLD;
        MPI_Comm_rank(MPI_COMM_WORLD, &ctx.rank);
        MPI_Comm_size(MPI_COMM_WORLD, &ctx.nprocs);
        return ctx;
    }
#endif
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_MPI_CONTEXT_H_
