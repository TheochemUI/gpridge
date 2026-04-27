// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file ProbeExecutor.h
 * @brief MPI-aware dispatcher for the Hutchinson-style probe loop used by
 *        the Laplace Hessian assembler and the Williams-Rasmussen
 *        polarisation-curvature estimator.
 *
 * Two-axis dispatch driven by @ref KernelInverse::Kind:
 *
 *   - @c Kind::RankLocal: each probe runs on exactly one rank, partitioned
 *     round-robin (@c idx % nprocs == rank). Ranks fill 0.0 in their own
 *     local result vector for probes they did not own. A single
 *     @c MPI_Allreduce(MPI_SUM) at the end reconstitutes the global vector
 *     on every rank. Ideal for backends whose @c solve / @c solve_mat is
 *     entirely rank-local (DenseLLT, HODLR, Nystrom).
 *
 *   - @c Kind::Distributed: every rank runs every probe. The operator's
 *     @c solve / @c solve_mat is itself an MPI collective (e.g. ScaLAPACK
 *     pdtrsm); partitioning would deadlock at the next collective entry.
 *     No Allreduce on the result vector -- every rank already holds the
 *     full answer.
 *
 * Failure propagation: a probe that returns NaN sets a per-rank
 * @c local_failed flag. An @c MPI_Allreduce(MPI_LOR) on the flag (always
 * issued before the result reduce, so all ranks agree) flips the global
 * outcome to NaN-vector when any rank's probe failed. This avoids the
 * footgun where a single rank's NaN pollutes the SUM-reduce silently into
 * a finite-looking but wrong answer (NaN + finite = NaN, but the global
 * pattern is still confusing across ranks; the explicit OR-flag makes the
 * failure obvious in tests and downstream code).
 *
 * Stateless. The executor holds no caches, no statics. @c run is @c const.
 */

#ifndef GPR_LINALG_PROBE_EXECUTOR_H_
#define GPR_LINALG_PROBE_EXECUTOR_H_

#include <functional>

#include <Eigen/Core>

#include "KernelInverse.h"
#include "MpiContext.h"

namespace gpr {
namespace linalg {

class ProbeExecutor {
public:
    ProbeExecutor() = default;

    /// Run @p n_probes probe evaluations under the dispatch policy implied
    /// by @p kind, against the MPI context @p ctx, and return the global
    /// result vector. The result vector has length @p n_probes on every
    /// rank.
    ///
    /// @param n_probes Total number of probes to evaluate. Must be >= 0.
    /// @param probe_fn Callable with signature @c double(int) returning
    ///                 the scalar contribution of probe @c idx (in the
    ///                 range @c [0, n_probes)). May return @c NaN to
    ///                 signal failure; the executor will then return a
    ///                 vector of @c NaN on every rank.
    /// @param kind     Dispatch policy. @c RankLocal triggers round-robin
    ///                 partitioning + Allreduce-SUM. @c Distributed runs
    ///                 every probe on every rank with no Allreduce.
    /// @param ctx      MPI context. Use @c MpiContext::local() for the
    ///                 single-process path (always available) or
    ///                 @c MpiContext::world() under the ScaLAPACK build.
    /// @return The @p n_probes -element vector of probe values, identical
    ///         on every rank.
    ///
    /// Performance contract: the std::function<double(int)> parameter is
    /// type-erased; lambdas larger than the SBO threshold (~24-32 bytes
    /// on libstdc++) heap-allocate on construction. Callers should
    /// construct the std::function ONCE outside the loop and reuse it,
    /// not re-bind on every probe. The probe lambda itself is invoked
    /// n_probes / nprocs times under RankLocal kind, n_probes times
    /// under Distributed kind.
    [[nodiscard]] Eigen::VectorXd run(
        int n_probes,
        const std::function<double(int)>& probe_fn,
        KernelInverse::Kind kind,
        const MpiContext& ctx) const;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_PROBE_EXECUTOR_H_
