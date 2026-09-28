// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file IterativeSolver.h
 * @brief Preconditioned conjugate gradient (PCG) solver for symmetric
 *        positive-definite systems. Replaces the Cholesky factor + pdtrsm
 *        path of the strong-scaling-limited regime with a matrix-free
 *        Krylov solver. The CG state and the caller-supplied matvec are
 *        replicated across ranks, so the per-iteration inner products are
 *        taken on local replicated vectors with no cross-rank reduction.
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
 * matvec callback is bit-deterministic and returns a replicated result,
 * and (b) the preconditioner is bit-deterministic. The solver runs the
 * same loop on every rank with replicated state and takes the inner
 * products locally, so the floating-point trajectory does not depend on
 * the rank count.
 */

#ifndef GPR_LINALG_ITERATIVE_SOLVER_H_
#define GPR_LINALG_ITERATIVE_SOLVER_H_

#include <Eigen/Core>
#include <cassert>
#include <cmath>
#include <functional>
#include <limits>

#include "../../backend/Macros.h"

#ifdef GPR_LINALG_SCALAPACK
#include "ScalapackBackend.h"
#endif

namespace gpr {
namespace linalg {

struct PCGResult {
    Eigen::VectorXd x;      ///< Solution vector
    int iterations;         ///< Number of CG iterations actually performed
    double final_residual;  ///< Explicitly evaluated ||b - A x|| at termination
    bool converged;         ///< true if the explicit residual meets the tolerance
};

struct PCGSettings {
    double rtol = 1e-12;        ///< Relative residual tolerance
    int max_iterations = 0;     ///< 0 = use 2 * n as the iteration cap
    bool log_progress = false;  ///< Emit per-iteration residual to stderr
};

/// Inner product over the replicated CG state. The solver runs the same
/// loop on every rank with x, r, p, z held identically replicated, and
/// apply_A returns an already-assembled (replicated) matvec, so each
/// rank's long-double dot is the full inner product. No cross-rank
/// reduction is taken: summing the P identical replicated copies would
/// scale every dot by P (harmless in the alpha/beta ratios) but the
/// long-double accumulation of P identical doubles rounds differently
/// per rank count, so a reduction here makes the CG trajectory match
/// only within a fixed-P group. Returning the local replicated dot is
/// bit-identical at every rank count.
[[nodiscard]] inline double pcg_dot(const Eigen::VectorXd& a,
                                    const Eigen::VectorXd& b)
{
    assert(a.size() == b.size());
    const Eigen::Index n = a.size();
    long double accum = 0.0L;
    for (Eigen::Index i = 0; i < n; ++i) {
        accum +=
            static_cast<long double>(a(i)) * static_cast<long double>(b(i));
    }
    return static_cast<double>(accum);
}

/// Preconditioned conjugate gradient on a SPD matrix A whose action on a
/// vector is given by @p apply_A. The preconditioner inverse is
/// @p apply_M_inv. Both are evaluated once per CG iteration.
///
/// The full CG state (x, r, p, z) is replicated on every rank; @p apply_A
/// returns a replicated matvec, so the inner products inside the loop are
/// taken locally without MPI. Each iteration performs:
///
///   - 1 matvec     A @ p
///   - 1 precondit  z = M^{-1} r
///   - 3 inner prod p^T A p, r^T z, ||r||^2 (latter for tolerance check)
///   - 2 axpy       x += alpha p; r -= alpha A p
///   - 1 vec sum    p = z + beta p
///
/// pcg_dot accumulates in long double over the replicated vector, so the
/// floating-point trajectory of CG is bit-identical at every rank count
/// when the matvec and preconditioner are also bit-identical.
inline PCGResult preconditioned_cg(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_A,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& apply_M_inv,
    const Eigen::VectorXd& b, const PCGSettings& settings = {})
{
    const Eigen::Index n = b.size();
    const int max_iter = settings.max_iterations > 0 ? settings.max_iterations
                                                     : static_cast<int>(2 * n);

    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd r = b;  // r_0 = b - A x_0 = b
    Eigen::VectorXd z = apply_M_inv(r);
    Eigen::VectorXd p = z;

    const double b_norm = b.stableNorm();
    const double tolerance = settings.rtol * b_norm;

    double rz_old = pcg_dot(r, z);

    PCGResult result;
    result.iterations = 0;
    result.converged = false;
    result.final_residual = b_norm;

    if (b_norm == 0.0) {
        result.x = x;
        result.converged = true;
        result.final_residual = 0.0;
        return result;
    }

    const auto finish = [&](int iterations) {
        result.x = x;
        result.iterations = iterations;
        result.final_residual = (b - apply_A(x)).stableNorm();
        result.converged = std::isfinite(tolerance) && tolerance >= 0.0 &&
                           std::isfinite(result.final_residual) &&
                           result.final_residual <= tolerance;
        return result;
    };
    if (!std::isfinite(b_norm) || !std::isfinite(tolerance) ||
        tolerance < 0.0 || !(rz_old > 0.0) || !std::isfinite(rz_old))
        return finish(0);

    for (int k = 0; k < max_iter; ++k) {
        Eigen::VectorXd Ap = apply_A(p);
        const double pAp = pcg_dot(p, Ap);
        if (!(pAp > 0.0) || !std::isfinite(pAp)) {
            // Loss of positive-definiteness. The matvec or the iteration
            // hit a non-PD direction; bail out with the best-so-far x.
            return finish(k);
        }
        const double alpha = rz_old / pAp;

        x.noalias() += alpha * p;
        r.noalias() -= alpha * Ap;

        const double r_norm = r.stableNorm();
        if (settings.log_progress) {
            std::fprintf(stderr, " PCG iter %d: ||r||=%.6e\n", k + 1,
                         r_norm);
        }
        if (r_norm <= tolerance) {
            // Recurrence residuals accumulate rounding error independently
            // of b - A x. Only an explicit product certifies convergence.
            r = b - apply_A(x);
            const double explicit_norm = r.stableNorm();
            if (std::isfinite(explicit_norm) && explicit_norm <= tolerance) {
                result.x = x;
                result.iterations = k + 1;
                result.final_residual = explicit_norm;
                result.converged = true;
                return result;
            }
            // Restart conjugacy from the corrected residual: directions
            // generated by the drifted recurrence cannot be reused.
            z = apply_M_inv(r);
            rz_old = pcg_dot(r, z);
            if (!(rz_old > 0.0) || !std::isfinite(rz_old)) return finish(k + 1);
            p = z;
            continue;
        }

        z = apply_M_inv(r);
        const double rz_new = pcg_dot(r, z);
        if (!(rz_new > 0.0) || !std::isfinite(rz_new)) return finish(k + 1);
        const double beta = rz_new / rz_old;
        p = z + beta * p;
        rz_old = rz_new;
    }

    return finish(max_iter);
}

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_ITERATIVE_SOLVER_H_
