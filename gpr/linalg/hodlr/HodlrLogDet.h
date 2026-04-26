// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file HodlrLogDet.h
 * @brief Per-node log_det helpers used by HodlrFactor::factorise.
 *
 * The recursive identity (H6 in test_sympy_hodlr.py):
 *
 *     log det(K_N) = log det(K_L) + log det(K_R) + log |det M_N|
 *
 * means every node contributes a single scalar to the global log_det
 * tally:
 *
 *   - Leaves: 2 * sum(log diag(L_leaf)) where L_leaf is the Cholesky
 *             factor of the leaf block. Standard SPD half-log-det.
 *   - Internal nodes: log |det M_N| where M_N is the 2r x 2r Woodbury
 *             inner matrix; cheap, since 2r is bounded by 2 * max_rank
 *             (typically << 100). Uses partial-pivot LU's |det| with the
 *             sign tracked via the permutation parity.
 *
 * Numerical care: M_N is non-symmetric in general (it's I + a non-
 * symmetric outer product), so we cannot use Cholesky here. PartialPivLU
 * is stable for non-symmetric well-conditioned matrices and gives the
 * determinant for free via the LU diagonal product.
 */

#ifndef GPR_LINALG_HODLR_HODLRLOGDET_H_
#define GPR_LINALG_HODLR_HODLRLOGDET_H_

#include <Eigen/Dense>
#include <cmath>

namespace gpr {
namespace linalg {
namespace hodlr {

/**
 * @brief Half log-determinant of a Cholesky factor: sum(log diag(L)).
 *
 * The leaf log_det contribution is twice this value.
 */
inline double choleskyHalfLogDet(const Eigen::MatrixXd& L)
{
    return L.diagonal().array().log().sum();
}

/**
 * @brief Log of |det| of a non-symmetric square matrix via partial-pivot
 *        LU. Returns +inf on a singular factor (this surfaces as an
 *        immediate factorisation failure in callers).
 */
inline double absLogDetLU(const Eigen::PartialPivLU<Eigen::MatrixXd>& lu)
{
    const Eigen::MatrixXd& LU = lu.matrixLU();
    double total = 0.0;
    for (int i = 0; i < LU.rows(); ++i) {
        const double d = LU(i, i);
        if (d == 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        total += std::log(std::fabs(d));
    }
    return total;
}

}  // namespace hodlr
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_HODLR_HODLRLOGDET_H_
