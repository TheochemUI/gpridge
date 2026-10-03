// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ProbeExecutor.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>
#endif

namespace gpr {
namespace linalg {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Single-rank sequential dispatch. Every probe evaluated, NaN propagates
// to every output entry. No collective. Used both by the local() context
// path and by the Distributed kind under nprocs == 1.
Eigen::VectorXd run_sequential(int n_probes,
                               const std::function<double(int)>& probe_fn)
{
    Eigen::VectorXd out = Eigen::VectorXd::Zero(n_probes);
    bool failed = false;
    for (int idx = 0; idx < n_probes; ++idx) {
        const double v = probe_fn(idx);
        if (std::isnan(v)) {
            failed = true;
            break;
        }
        out(idx) = v;
    }
    if (failed) {
        return Eigen::VectorXd::Constant(n_probes, kNaN);
    }
    return out;
}

}  // namespace

Eigen::VectorXd ProbeExecutor::run(int n_probes,
                                   const std::function<double(int)>& probe_fn,
                                   KernelInverse::Kind kind,
                                   const MpiContext& ctx) const
{
    if (n_probes <= 0) return Eigen::VectorXd();

    // Single-process fast path. nprocs == 1 means there is nobody to
    // Allreduce with, and Distributed degenerates to "every rank runs
    // every probe" which on a single rank is just the sequential loop.
    if (!ctx.is_distributed()) {
        return run_sequential(n_probes, probe_fn);
    }

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    // Distributed kind: the operator's solve / solve_mat is itself a
    // collective. Every rank must enter every probe together; partitioning
    // would deadlock at the next pdtrsm. No Allreduce on the result --
    // the operator's collective solve already produced the same answer
    // on every rank.
    if (kind == KernelInverse::Kind::Distributed) {
        // run_sequential stops at the first NaN. probe_fn here is an MPI
        // collective, so a rank that stops early leaves the others waiting in
        // the next solve. Run every probe on every rank, then agree on the
        // failure afterwards.
        Eigen::VectorXd out = Eigen::VectorXd::Zero(n_probes);
        bool local_failed = false;
        for (int idx = 0; idx < n_probes; ++idx) {
            const double v = probe_fn(idx);
            if (std::isnan(v)) {
                local_failed = true;
                continue;
            }
            out(idx) = v;
        }
        bool global_failed = false;
        MPI_Allreduce(&local_failed, &global_failed, 1, MPI_C_BOOL, MPI_LOR,
                      ctx.comm);
        if (global_failed) return Eigen::VectorXd::Constant(n_probes, kNaN);
        return out;
    }

    // RankLocal kind: round-robin partition. Rank r evaluates probe idx
    // iff idx % nprocs == r. Other ranks fill 0.0 in their local result
    // vector. A SUM-Allreduce reconstitutes the full result on every
    // rank since each entry is owned by exactly one rank.
    Eigen::VectorXd local = Eigen::VectorXd::Zero(n_probes);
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
        local(idx) = v;
    }

    // Allreduce-OR the failure flag first. Every rank must enter this
    // collective even on the failed-rank early-break path above (the
    // break left `local_failed` set, which propagates here).
    // Scalar bool + MPI_C_BOOL is the conventional pairing for a single-flag
    // OR-reduce: MPI_LOR operates on truth value, not bit pattern, so the
    // implementation-defined bool/_Bool size does not matter here. Do NOT
    // extend this pairing to bool* buffers; std::vector<bool> is bit-packed
    // and has the wrong storage class for MPI buffer semantics.
    bool global_failed = false;
    MPI_Allreduce(&local_failed, &global_failed, 1, MPI_C_BOOL, MPI_LOR,
                  ctx.comm);

    if (global_failed) {
        // Bypass the result Allreduce on global failure: every rank
        // returns NaN-vector immediately. Skipping the second Allreduce
        // is safe because it is the only collective remaining and every
        // rank takes the same branch (driven by the global OR flag, not
        // by per-rank state). No deadlock risk.
        return Eigen::VectorXd::Constant(n_probes, kNaN);
    }

    Eigen::VectorXd global = Eigen::VectorXd::Zero(n_probes);
    MPI_Allreduce(local.data(), global.data(), static_cast<int>(local.size()),
                  MPI_DOUBLE, MPI_SUM, ctx.comm);
    return global;
#else
    // Non-SCALAPACK build with nprocs > 1 cannot happen on the supported
    // build matrix (MpiContext::local() is the only constructor available
    // and it pins nprocs to 1). The sequential fall-through is correct
    // either way.
    // The non-MPI build only supports MpiContext::local() (nprocs == 1).
    // A user who hand-constructs `MpiContext{0, 4, 0}` would get silently
    // partitioned probes without a reduce, returning per-rank-incorrect
    // results. assert() is compiled out under -Db_ndebug=true, which is
    // exactly the configuration that would ship the silent wrong answer, so
    // throw instead.
    if (ctx.nprocs != 1) {
        throw std::logic_error(
            "ProbeExecutor: nprocs > 1 requires the SCALAPACK build");
    }
    (void)kind;
    return run_sequential(n_probes, probe_fn);
#endif
}

}  // namespace linalg
}  // namespace gpr
