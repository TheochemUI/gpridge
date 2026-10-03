// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#ifndef GPR_LINALG_MPI_COLLECTIVES_H_
#define GPR_LINALG_MPI_COLLECTIVES_H_

#include <stdexcept>
#include <vector>

#include "MpiContext.h"

namespace gpr::linalg {

/// Replicate a sum with at most one nonzero contributor per entry. Adding
/// positive zeros preserves that contributor's value regardless of the
/// reduction tree. Overlapping contributions require ordered_sum_bcast.
inline void disjoint_sum_bcast(double* data, int count,
                               const MpiContext& context)
{
    if (count <= 0 || context.nprocs == 1) return;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_SUM, context.comm);
#else
    (void)data;
    throw std::logic_error("distributed reduction requires MPI");
#endif
}

/// Sum overlapping contributions in rank order and replicate the result.
/// Only the supplied process group participates. Local views enter no MPI.
inline void ordered_sum_bcast(double* data, int count,
                              const MpiContext& context)
{
    if (count <= 0 || context.nprocs == 1) return;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)

    if (count <= 0) return;

    if (context.nprocs == 1) return;

#ifdef GPR_NATIVE_REDUCTIONS
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_SUM, context.comm);
#else
    std::vector<double> gathered;
    if ((context.rank == 0))
        gathered.resize(static_cast<size_t>(count) *
                        static_cast<size_t>(context.nprocs));

    MPI_Gather(data, count, MPI_DOUBLE,
               (context.rank == 0) ? gathered.data() : nullptr, count,
               MPI_DOUBLE, 0, context.comm);

    if ((context.rank == 0)) {
        for (int i = 0; i < count; ++i) {
            long double accum = 0.0L;
            for (int rank = 0; rank < context.nprocs; ++rank) {
                accum += static_cast<long double>(
                    gathered[static_cast<size_t>(rank) * count + i]);
            }
            data[i] = static_cast<double>(accum);
        }
    }

    MPI_Bcast(data, count, MPI_DOUBLE, 0, context.comm);
#endif

#else
    (void)data;
    throw std::logic_error("distributed reduction requires MPI");
#endif
}

}  // namespace gpr::linalg

#endif
