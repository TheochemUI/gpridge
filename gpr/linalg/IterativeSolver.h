// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file IterativeSolver.h
 * @brief Preconditioned conjugate gradient (PCG) solver for symmetric
 *        positive-definite systems. Replaces the Cholesky factor + pdtrsm
 *        path of the strong-scaling-limited regime with a matrix-free
 *        Krylov solver whose dominant cost is rank-local matvec plus one
 *        Allreduce per iteration for the inner product.
 *
 * Reference: Wenger, Pleiss, Reuther, Hennig, Cunningham, "Reducing the
 * variance of Gaussian process hyperparameter optimisation with
 * preconditioning", AISTATS 2022. The block-Jacobi preconditioner is the
 * inverse of each rank's diagonal block of the kernel matrix; the matvec
 * is supplied by the caller (e.g. accumulateCrossCovarianceMatVecLocal in
 * GaussianProcessRegression, which is matrix-free in the Schmitz eq-6
 * sense).
 *
 * Determinism: bit-identical results across rank counts when (a) the
 * matvec callback is bit-deterministic, (b) the preconditioner is
 * bit-deterministic, (c) the inner-product reduction uses
 * ordered_sum_bcast or an equivalent fixed-tree reduction. The solver
 * itself runs the same loop on every rank with replicated state.
 */

#ifndef GPR_LINALG_ITERATIVE_SOLVER_H_
#define GPR_LINALG_ITERATIVE_SOLVER_H_

#include <cassert>
#include <cmath>
#include <functional>
#include <limits>

#include <Eigen/Core>

#include "../../backend/Macros.h"

#ifdef GPR_LINALG_SCALAPACK
#include "ScalapackBackend.h"
#endif

namespace gpr {
namespace linalg {

struct PCGResult {
    Eigen::VectorXd x;       ///< Solution vector
    int iterations;          ///< Number of CG iterations actually performed
    double final_residual;   ///< ||r_k|| at termination
    bool converged;          ///< true if final_residual < tol * ||b||
};

struct PCGSettings {
    double rtol = 1e-12;       ///< Relative residual tolerance
    int max_iterations = 0;    ///< 0 = use 2 * n as the iteration cap
    bool log_progress = false; ///< Emit per-iteration residual to stderr
};

/// Fixed-tree global inner product. Bit-deterministic across rank counts
/// because we route through ordered_sum_bcast (Gather + long-double sum
/// on rank 0 + Bcast). At single-rank builds this collapses to the local
/// dot product.
[[nodiscard]] inline double pcg_dot(
    const Eigen::VectorXd& a, const Eigen::VectorXd& b)
{
    assert(a.size() == b.size());
    double local = 0.0;
    const Eigen::Index n = a.size();
    long double accum = 0.0L;
    for (Eigen::Index i = 0; i < n; ++i) {
        accum += static_cast<long double>(a(i)) *
                 static_cast<long double>(b(i));
    }
    local = static_cast<double>(accum);
#ifdef GPR_LINALG_SCALAPACK
    ordered_sum_bcast(&local, 1);
#endif
    return local;
}

/// Preconditioned conjugate gradient on a SPD matrix A whose action on a
/// vector is given by @p apply_A. The preconditioner inverse is
/// @p apply_M_inv. Both are evaluated once per CG iteration.
///
/// The full CG state (x, r, p, z) is replicated on every rank; only the
/// matvec inside @p apply_A and the inner products inside the loop need
/// to invoke MPI. Each iteration performs:
///
///   - 1 matvec     A @ p
///   - 1 precondit  z = M^{-1} r
///   - 3 inner prod p^T A p, r^T z, ||r||^2 (latter for tolerance check)
///   - 2 axpy       x += alpha p; r -= alpha A p
///   - 1 vec sum    p = z + beta p
///
/// The reduction order in pcg_dot is fixed (long double accumulation in
/// rank order via ordered_sum_bcast), so the floating-point trajectory
/// of CG is bit-identical at every rank count when the matvec and
/// preconditioner are also bit-identical.
inline PCGResult preconditioned_cg(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_A,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_M_inv,
    const Eigen::VectorXd& b, const PCGSettings& settings = {})
{
    const Eigen::Index n = b.size();
    const int max_iter = settings.max_iterations > 0
                             ? settings.max_iterations
                             : static_cast<int>(2 * n);

    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd r = b;  // r_0 = b - A x_0 = b
    Eigen::VectorXd z = apply_M_inv(r);
    Eigen::VectorXd p = z;

    const double b_norm_sq = pcg_dot(b, b);
    const double tol_sq =
        settings.rtol * settings.rtol * (b_norm_sq + std::numeric_limits<double>::min());

    double rz_old = pcg_dot(r, z);

    PCGResult result;
    result.iterations = 0;
    result.converged = false;
    result.final_residual = std::sqrt(b_norm_sq);

    if (b_norm_sq <= 0.0) {
        result.x = x;
        result.converged = true;
        result.final_residual = 0.0;
        return result;
    }

    for (int k = 0; k < max_iter; ++k) {
        Eigen::VectorXd Ap = apply_A(p);
        const double pAp = pcg_dot(p, Ap);
        if (!(pAp > 0.0)) {
            // Loss of positive-definiteness. The matvec or the iteration
            // hit a non-PD direction; bail out with the best-so-far x.
            result.x = x;
            result.iterations = k;
            result.final_residual = std::sqrt(pcg_dot(r, r));
            result.converged = false;
            return result;
        }
        const double alpha = rz_old / pAp;

        x.noalias() += alpha * p;
        r.noalias() -= alpha * Ap;

        const double r_norm_sq = pcg_dot(r, r);
        if (settings.log_progress) {
            std::fprintf(stderr, " PCG iter %d: ||r||=%.6e\n", k + 1,
                         std::sqrt(r_norm_sq));
        }
        if (r_norm_sq < tol_sq) {
            result.x = x;
            result.iterations = k + 1;
            result.final_residual = std::sqrt(r_norm_sq);
            result.converged = true;
            return result;
        }

        z = apply_M_inv(r);
        const double rz_new = pcg_dot(r, z);
        const double beta = rz_new / rz_old;
        p = z + beta * p;
        rz_old = rz_new;
    }

    result.x = x;
    result.iterations = max_iter;
    result.final_residual = std::sqrt(pcg_dot(r, r));
    result.converged = false;
    return result;
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_ITERATIVE_SOLVER_H_
