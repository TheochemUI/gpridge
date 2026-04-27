// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ProbeExecutor.h"

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

namespace gpr {
namespace linalg {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Single-rank sequential dispatch. Every probe evaluated, NaN propagates
// to every output entry. No collective. Used both by the local() context
// path and by the Distributed kind under nprocs == 1.
std::vector<double> run_sequential(int n_probes,
                                   const std::function<double(int)>& probe_fn)
{
    std::vector<double> out(static_cast<size_t>(n_probes), 0.0);
    bool failed = false;
    for (int idx = 0; idx < n_probes; ++idx) {
        const double v = probe_fn(idx);
        if (std::isnan(v)) {
            failed = true;
            break;
        }
        out[static_cast<size_t>(idx)] = v;
    }
    if (failed) {
        std::fill(out.begin(), out.end(), kNaN);
    }
    return out;
}

}  // namespace

std::vector<double> ProbeExecutor::run(
    int n_probes,
    const std::function<double(int)>& probe_fn,
    KernelInverse::Kind kind,
    const MpiContext& ctx) const
{
    if (n_probes <= 0) return {};

    // Single-process fast path. nprocs == 1 means there is nobody to
    // Allreduce with, and Distributed degenerates to "every rank runs
    // every probe" which on a single rank is just the sequential loop.
    if (ctx.nprocs <= 1) {
        return run_sequential(n_probes, probe_fn);
    }

#ifdef GPR_LINALG_SCALAPACK
    // Distributed kind: the operator's solve / solve_mat is itself a
    // collective. Every rank must enter every probe together; partitioning
    // would deadlock at the next pdtrsm. No Allreduce on the result --
    // the operator's collective solve already produced the same answer
    // on every rank.
    if (kind == KernelInverse::Kind::Distributed) {
        return run_sequential(n_probes, probe_fn);
    }

    // RankLocal kind: round-robin partition. Rank r evaluates probe idx
    // iff idx % nprocs == r. Other ranks fill 0.0 in their local result
    // vector. A SUM-Allreduce reconstitutes the full result on every
    // rank since each entry is owned by exactly one rank.
    std::vector<double> local(static_cast<size_t>(n_probes), 0.0);
    bool local_failed = false;
    for (int idx = 0; idx < n_probes; ++idx) {
        if (idx % ctx.nprocs != ctx.rank) continue;
        const double v = probe_fn(idx);
        if (std::isnan(v)) {
            local_failed = true;
            // Keep iterating only through this rank's owned probes? No --
            // bail out. Other ranks may have already reduced or be ahead;
            // they will hit the OR-flag Allreduce below regardless of
            // when this rank stops. Skipping further work on the failed
            // rank avoids burning compute that will be discarded.
            break;
        }
        local[static_cast<size_t>(idx)] = v;
    }

    // Allreduce-OR the failure flag first. Every rank must enter this
    // collective even on the failed-rank early-break path above (the
    // break left `local_failed` set, which propagates here). MPI_C_BOOL
    // matches a scalar `bool` (which is a `_Bool` in C terms) byte-for-byte
    // on every supported MPI implementation; std::vector<bool> would be
    // the wrong storage class for the Allreduce buffer (bit-packed), so
    // a scalar bool here is the correct buffer.
    bool global_failed = false;
    MPI_Allreduce(&local_failed, &global_failed, 1, MPI_C_BOOL,
                  MPI_LOR, ctx.comm);

    if (global_failed) {
        // Bypass the result Allreduce on global failure: every rank
        // returns NaN-vector immediately. Skipping the second Allreduce
        // is safe because it is the only collective remaining and every
        // rank takes the same branch (driven by the global OR flag, not
        // by per-rank state). No deadlock risk.
        std::vector<double> nan_vec(static_cast<size_t>(n_probes), kNaN);
        return nan_vec;
    }

    std::vector<double> global(static_cast<size_t>(n_probes), 0.0);
    MPI_Allreduce(local.data(), global.data(), n_probes, MPI_DOUBLE,
                  MPI_SUM, ctx.comm);
    return global;
#else
    // Non-SCALAPACK build with nprocs > 1 cannot happen on the supported
    // build matrix (MpiContext::local() is the only constructor available
    // and it pins nprocs to 1). The sequential fall-through is correct
    // either way.
    (void)kind;
    return run_sequential(n_probes, probe_fn);
#endif
}

}  // namespace linalg
}  // namespace gpr
