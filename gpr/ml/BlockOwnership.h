// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

// Round-robin MPI block ownership for distributed covariance assembly.
// Pure predicate: no I/O, no DistributedState — callers supply rank/nprocs
// and a loop-local block counter.

namespace gpr {

// Invariant:
//   - When serial_per_rank is false (reduce mode): every block_idx is owned
//     by exactly one rank, namely rank == (block_idx % nprocs). This one-
//     owner-per-block disjointness makes Allreduce / disjoint_sum_bcast
//     assemblies exact.
//   - When serial_per_rank is true: every rank owns every block (each rank
//     computes the full matrix locally; no collective reduce).
//
// Requires nprocs >= 1. The predicate is block_idx % nprocs == rank in
// reduce mode and always true in serial mode.
[[nodiscard]] inline bool ownsBlock(long block_idx, int rank, int nprocs,
                                    bool serial_per_rank)
{
    if (serial_per_rank) return true;
    return (block_idx % nprocs) == rank;
}

// Adapter for call sites that gate on do_reduce (true => reduce mode).
// Equivalent to ownsBlock(block_idx, rank, nprocs, /*serial=*/!do_reduce).
[[nodiscard]] inline bool ownsBlockIfReduce(long block_idx, int rank,
                                            int nprocs, bool do_reduce)
{
    return ownsBlock(block_idx, rank, nprocs, /*serial_per_rank=*/!do_reduce);
}

}  // namespace gpr
