// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file MpiContext.h
 * @brief Tiny value type describing the MPI dispatch context for a probe loop.
 *
 * A value of @ref gpr::linalg::MpiContext carries the rank, the process count,
 * and the communicator that @ref gpr::linalg::ProbeExecutor uses to partition
 * probes round-robin
 * (RankLocal operator path) or to broadcast collective participation
 * (Distributed operator path).
 *
 * Two helpers construct the standard contexts:
 *
 *   - @ref gpr::linalg::MpiContext::local() returns @c {rank=0, nprocs=1,
 * comm=MPI_COMM_NULL} for the single-process path. Always available.
 *   - @c gpr::linalg::MpiContext::world() returns the live @c MPI_COMM_WORLD
 *     context with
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

#include <stdexcept>

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>
#endif

namespace gpr {
namespace linalg {

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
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

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    /// Borrow an active intracommunicator. Its owner outlives every use of
    /// this view. MPI_COMM_NULL denotes a local operation without collectives.
    [[nodiscard]] static MpiContext fromCommunicator(MPI_Comm communicator)
    {
        if (communicator == MPI_COMM_NULL) return local();
        int initialized = 0;
        int finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (!initialized || finalized)
            throw std::logic_error(
                "MPI context requires an active MPI runtime");
        int intercommunicator = 0;
        if (MPI_Comm_test_inter(communicator, &intercommunicator) !=
            MPI_SUCCESS)
            throw std::runtime_error("could not inspect MPI communicator");
        if (intercommunicator)
            throw std::invalid_argument(
                "MPI context requires an intracommunicator");
        MpiContext ctx;
        ctx.comm = communicator;
        if (MPI_Comm_rank(communicator, &ctx.rank) != MPI_SUCCESS ||
            MPI_Comm_size(communicator, &ctx.nprocs) != MPI_SUCCESS)
            throw std::runtime_error("could not inspect MPI process group");
        return ctx;
    }

    /// Live @c MPI_COMM_WORLD context. Caller must have already initialised
    /// MPI (e.g. via @c gpr::linalg::DistributedState::initialize); this helper
    /// only queries the existing world. Pure: no MPI_Init side effect.
    [[nodiscard]] static MpiContext world()
    {
        return fromCommunicator(MPI_COMM_WORLD);
    }
#endif

    /// @brief Borrow the world while MPI is active and stay local otherwise.
    [[nodiscard]] static MpiContext activeWorld()
    {
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        int initialized = 0, finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (initialized && !finalized) return world();
#endif
        return local();
    }
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_MPI_CONTEXT_H_
