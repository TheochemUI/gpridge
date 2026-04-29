// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file HodlrCurvatureProbe.h
 * @brief HODLR-resolved Williams-Rasmussen 5.9 directional-curvature kernel.
 *
 * The closed-form directional curvature of the GP NLML along a hyperparameter
 * direction p is (Williams-Rasmussen 5.9, polarised in
 * python/tests/test_sympy_laplace.py::test_polarisation_identity_recovers_off_diagonal):
 *
 *   p^T H p = 0.5 * ( -tr(K^{-1} D K^{-1} D)
 *                     + tr(K^{-1} E)
 *                     + 2 v^T K^{-1} v
 *                     - alpha^T E alpha )
 *           + p^T H_prior p
 *
 * where D = d K / d p (the directional first-derivative of the training
 * covariance), E = d^2 K / d p^2 (the second-derivative), v = D alpha,
 * and alpha = K^{-1} y is the cached posterior weight vector. The dense
 * implementation in GaussianProcessRegression::evaluateDirectionalCurvature
 * resolves all four occurrences of K^{-1} via two triangular solves
 * against the cached Cholesky factor L. This file does the same algebra
 * with a HodlrFactor of K instead of L:
 *
 *   - K^{-1} D     -> hodlr.solve_mat(D)
 *   - K^{-1} v     -> hodlr.solve(v)
 *   - tr(K^{-1} E) -> hodlr.trace_inv_times(E)
 *
 * Per-probe complexity drops from O(N^3) (one O(N^3) triangular-solve on
 * an N x N matrix per probe) to O(N^2 r log(N/leaf)) (HODLR solve_mat).
 * Across the p(p+1)/2 probes inside assembleExactHessian the savings are
 * multiplicative, with the HODLR factorisation cost amortised once.
 *
 * Numerical contract: the relative error of the HODLR-resolved curvature
 * versus the dense reference scales like the ACA Frobenius truncation
 * error times the spectral condition number of K. With tol=1e-8 and the
 * SexpAt + ConstantCF + LikGaussian kernel at PET-MAD-style hyperparameters,
 * tests/gpr/ml/laplace/HodlrLaplaceHessianTest.cpp pins the per-Hessian
 * Frobenius relative error at <= 1e-5 on a 200-row synthetic fixture.
 */

#ifndef GPR_ML_LAPLACE_HODLRCURVATUREPROBE_H_
#define GPR_ML_LAPLACE_HODLRCURVATUREPROBE_H_

#include <Eigen/Dense>
#include <cmath>
#include <limits>

#include "../../../backend/Macros.h"
#include "../../linalg/hodlr/HodlrFactor.h"

namespace gpr {
namespace laplace {

[[nodiscard]] inline double localTraceProduct(const EigenMatrix& A,
                                              const EigenMatrix& B)
{
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum = 0.0;
    const Eigen::Index size = A.size();
    const double* a = A.data();
    const double* b = B.data();
    for (Eigen::Index i = 0; i < size; ++i) sum += a[i] * b[i];
    return sum;
}

/**
 * @brief Single-probe Williams-Rasmussen 5.9 with K^{-1} resolved via HODLR.
 *
 * Mirrors the per-probe block inside
 * GaussianProcessRegression::evaluateDirectionalCurvature and
 * GaussianProcessRegression::assembleExactHessian. Caller owns:
 *
 *   - @p hodlr     : a factorised HodlrFactor of the (permuted, jittered)
 *                    training covariance K.
 *   - @p alpha     : K^{-1} y in the same permuted frame as @p first /
 *                    @p second. Resolving alpha via HODLR (vs the dense
 *                    L) keeps the bilinear form (alpha^T E alpha)
 *                    consistent with the rest of the kernel.
 *   - @p first     : D = d K / d theta_p, permuted to match the HODLR
 *                    factor's frame.
 *   - @p second    : E = d^2 K / d theta_p^2, permuted to match the HODLR
 *                    factor's frame.
 *   - @p prior_curvature  : -p^T H_logprior p (the negated log-prior
 *                           directional curvature; matches the dense
 *                           code's sign convention).
 *
 * @returns the directional curvature p^T H p, or quiet_NaN on a non-finite
 *          intermediate (e.g. HODLR solve produced an Inf because the
 *          factorisation was on a near-singular matrix the caller should
 *          have caught earlier).
 */
[[nodiscard]] inline double directionalCurvatureViaHodlr(
    const gpr::linalg::hodlr::HodlrFactor& hodlr,
    const Eigen::VectorXd& alpha,
    const EigenMatrix& first,
    const EigenMatrix& second,
    double prior_curvature)
{
    // K^{-1} D, applied column by column. solve_mat copies its argument
    // and applies hodlrSolveInPlace to each column; this is the dominant
    // cost per probe at O(N^2 r log N).
    const EigenMatrix solve_first = hodlr.solve_mat(first);

    // tr(K^{-1} D K^{-1} D) computed as sum_ij A_ij * B_ij. Setting
    // B = M^T gives sum_ij M_ij * M_ji =
    // sum_i (M M)_ii = tr(MM). The dense reference path runs the same
    // Frobenius contraction; we mirror it here so the two backends differ
    // only by the HODLR truncation error in solve_mat, not by a different
    // trace recipe.
    const double trace_adad =
        localTraceProduct(solve_first, solve_first.transpose());

    // tr(K^{-1} E). HodlrFactor::trace_inv_times runs a column-wise
    // solve_mat on E and reads the diagonal -- same asymptotic cost as
    // solve_first above.
    const double trace_ae = hodlr.trace_inv_times(second);

    // v = D alpha, z = K^{-1} v -- one HODLR vector solve.
    const Eigen::VectorXd v = first * alpha;
    const Eigen::VectorXd z = hodlr.solve(v);
    const double quad = v.dot(z);

    // alpha^T E alpha. Both alpha and E live in the same permuted frame
    // by precondition.
    const double alpha_e_alpha = alpha.dot(second * alpha);

    const double curvature =
        0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
        prior_curvature;
    return std::isfinite(curvature)
               ? curvature
               : std::numeric_limits<double>::quiet_NaN();
}

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_HODLRCURVATUREPROBE_H_
