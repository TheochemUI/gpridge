// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file KernelInverse.h
 * @brief Abstract operator interface for K^{-1} actions used by Laplace
 *        Hessian probe loops and Williams-Rasmussen polarisation curvature.
 *
 * The interface separates two orthogonal concerns:
 *
 *   1. The factorisation backend (DenseLLT, HODLR, Nystrom, ScaLAPACK pdpotrf).
 *   2. The MPI dispatch strategy for the probe loop.
 *
 * Each concrete implementation declares whether its solve / solve_mat run
 * rank-locally (so the probe loop benefits from probe-level round-robin
 * across ranks) or are themselves MPI collectives (so the probe loop must
 * run sequentially because partitioning would deadlock at the next pdtrsm).
 *
 * All operators expose four ops:
 *
 *   solve(b)            -> x with K x = b
 *   solve_mat(B)        -> X with K X = B
 *   log_det()           -> log |K|
 *   trace_inv_times(A)  -> tr(K^{-1} A)
 *
 * Mathematical contract: each op must agree with a dense Cholesky reference
 * on the unit-test fixture to a backend-specific tolerance documented at
 * the impl's factorise() entry point.
 */

#ifndef GPR_LINALG_KERNEL_INVERSE_H_
#define GPR_LINALG_KERNEL_INVERSE_H_

#include <Eigen/Core>

#include "../../backend/Macros.h"

namespace gpr {
namespace linalg {

class KernelInverse {
public:
    enum class Kind {
        // The operator's solve / solve_mat run rank-locally on whatever
        // CPU the caller invokes them on. ProbeExecutor parallelises the
        // probe loop by partitioning probes round-robin across MPI ranks
        // and Allreduce-summing the per-rank partial result vectors.
        RankLocal,
        // The operator's solve / solve_mat are MPI collectives (e.g. the
        // ScaLAPACK pdtrsm path). ProbeExecutor runs the probe loop on
        // every rank because all ranks must enter each solve together.
        Distributed,
    };

    virtual ~KernelInverse() = default;

    /// Reports whether the operator parallelises internally (Distributed)
    /// or is rank-local (RankLocal). Used by ProbeExecutor to choose the
    /// dispatch strategy.
    [[nodiscard]] virtual Kind kind() const noexcept = 0;

    /// Solve K x = b for a single right-hand side.
    [[nodiscard]] virtual Eigen::VectorXd solve(
        const Eigen::VectorXd& b) const = 0;

    /// Solve K X = B for a multi right-hand side.
    [[nodiscard]] virtual EigenMatrix solve_mat(const EigenMatrix& B) const = 0;

    /// Returns log |K|.
    [[nodiscard]] virtual double log_det() const = 0;

    /// Returns tr(K^{-1} A). Implementations may exploit structure
    /// (e.g. HODLR's tree-walked solve, ScaLAPACK's distributed dpotri)
    /// rather than materialising K^{-1} A.
    ///
    /// Symmetry contract: A is treated as a general dense matrix; no
    /// symmetry of A is exploited by the base contract. Concrete
    /// implementations may relax this contract if their override
    /// docstring documents the additional assumption.
    [[nodiscard]] virtual double trace_inv_times(
        const EigenMatrix& A) const = 0;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_KERNEL_INVERSE_H_
