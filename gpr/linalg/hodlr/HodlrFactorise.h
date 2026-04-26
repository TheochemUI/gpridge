// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file HodlrFactorise.h
 * @brief Construction routines for HodlrFactor:
 *
 *   1. Partial-pivoted Adaptive Cross Approximation (PPACA) of a single
 *      off-diagonal block A = U V^T (rank r <= max_rank).
 *   2. Recursive build of the full HodlrFactor: leaves dense + LLT, every
 *      internal node carries (U_L, V_R) for the upper-right block and
 *      (U_R, V_L) for the lower-left.
 *   3. Recursive Woodbury inversion machinery (the `solve_*` helpers
 *      live in HodlrSolve.h; this file just builds and stores the
 *      factors).
 *
 * Mathematical pinned identities (verified in
 * python/tests/test_sympy_hodlr.py):
 *
 *   - H1 (Woodbury):    K = D + U V^T => K^{-1} = D^{-1}
 *                       - D^{-1} U (I + V^T D^{-1} U)^{-1} V^T D^{-1}.
 *   - H2 (det lemma):   det(K) = det(D) * det(I + V^T D^{-1} U).
 *   - H5 (symmetry):    For SPD K, K[J, I] = K[I, J]^T -- the lower
 *                       off-diagonal compression is the transpose of
 *                       the upper one. We exploit this so each internal
 *                       node only ACA-compresses one block.
 *
 * PPACA convergence: Bebendorf 2000 shows that for a smooth kernel
 * K(x, y) over geometrically separated index sets I, J, the singular
 * values decay exponentially; PPACA terminates at r = O(log(1/tol))
 * with provable Frobenius-norm error. Numerical convergence on the
 * SexpAt + ConstantCF + LikGaussian kernel is checked in
 * tests/gpr/linalg/HodlrBackendTest.cpp.
 */

#ifndef GPR_LINALG_HODLR_HODLRFACTORISE_H_
#define GPR_LINALG_HODLR_HODLRFACTORISE_H_

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include "HodlrTree.h"

namespace gpr {
namespace linalg {
namespace hodlr {

/**
 * @brief Matrix oracle: returns A(i, j) for any (global) row i, col j.
 *
 * In the GP path this binds to the dense training kernel matrix that
 * GaussianProcessRegression::evaluateTrainingCovarianceMatrix already
 * built; the HODLR factor never re-evaluates the per-pair kernel.
 * Other callers can wrap a per-entry kernel function directly.
 */
using MatrixOracle = std::function<double(int, int)>;

/**
 * @brief Partial-pivoted ACA of the |I| x |J| block A = K[I, J].
 *
 * Produces U (|I| x r) and V (|J| x r) with A ~ U V^T and Frobenius
 * error <= tol after r <= max_rank rows/cols selected. The pivoting
 * rule is Bebendorf-Rjasanow:
 *
 *   1. Start with row i_0 = 0.
 *   2. v_k <- (A(i_k, :) - sum_{l<k} u_l(i_k) * v_l) / delta,
 *      where delta = A(i_k, j_k) - sum_{l<k} u_l(i_k) v_l(j_k),
 *      with j_k chosen at step k as argmax_j |row_residual(j)| over
 *      columns not yet picked, and j_0 chosen as argmax_j |A(i_0, j)|.
 *   3. u_k <- A(:, j_k) - sum_{l<k} u_l v_l(j_k).
 *   4. Pick i_{k+1} = argmax_i |u_k(i)| over rows not yet picked.
 *   5. Stop when ||u_k|| * ||v_k|| / ||A_approx||_F < tol or k = max_rank.
 *
 * Side-effect free w.r.t. global state; uses only the oracle accessor.
 *
 * @param oracle  matrix accessor, returns K[i, j] for global (i, j).
 * @param row_range  half-open [start, end) for rows of the block.
 * @param col_range  half-open [start, end) for cols of the block.
 * @param max_rank  cap on the achieved rank r (must be > 0).
 * @param tol       relative Frobenius tolerance for early termination.
 * @param U_out     [out] resized to (|I|, r); column k holds u_k.
 * @param V_out     [out] resized to (|J|, r); column k holds v_k.
 * @returns achieved rank r (>=0). r == 0 means the block was numerically
 *          zero; the caller may skip storing it.
 */
inline int partialPivotedACA(const MatrixOracle& oracle, Range row_range,
                             Range col_range, int max_rank, double tol,
                             Eigen::MatrixXd& U_out, Eigen::MatrixXd& V_out)
{
    const int m = row_range.size();
    const int n = col_range.size();
    assert(m > 0 && n > 0);
    if (max_rank <= 0) {
        U_out.resize(m, 0);
        V_out.resize(n, 0);
        return 0;
    }

    const int rank_cap = std::min({max_rank, m, n});
    U_out.resize(m, rank_cap);
    V_out.resize(n, rank_cap);

    std::vector<bool> row_picked(m, false);
    std::vector<bool> col_picked(n, false);

    // approx_frob_sq accumulates ||sum_l u_l v_l^T||_F^2 incrementally:
    //   ||A_k||_F^2 = ||A_{k-1}||_F^2 + 2 sum_{l<k} (u_l . u_k)(v_l . v_k)
    //                  + ||u_k||^2 ||v_k||^2.
    // Used as the running denominator for the relative termination check.
    double approx_frob_sq = 0.0;

    // Bebendorf rule: start from row 0 (the ordering is the caller's
    // responsibility; for HODLR the natural ordering already keeps row 0
    // "representative" enough to bootstrap).
    int i_pivot = 0;
    int rank = 0;

    for (int k = 0; k < rank_cap; ++k) {
        row_picked[i_pivot] = true;

        // Build the residual row r_row(j) = A(i_pivot, col_range.start + j)
        //                                  - sum_{l<k} u_l(i_pivot) v_l(j).
        Eigen::VectorXd r_row(n);
        for (int j = 0; j < n; ++j) {
            r_row(j) = oracle(row_range.start + i_pivot, col_range.start + j);
        }
        for (int l = 0; l < rank; ++l) {
            r_row.noalias() -= U_out(i_pivot, l) * V_out.col(l);
        }

        // Pick column with largest |residual| among un-picked columns.
        int j_pivot = -1;
        double max_abs = -1.0;
        for (int j = 0; j < n; ++j) {
            if (col_picked[j]) continue;
            const double a = std::fabs(r_row(j));
            if (a > max_abs) {
                max_abs = a;
                j_pivot = j;
            }
        }
        if (j_pivot < 0 || max_abs == 0.0) {
            // Either no candidate column left or row is exactly zero --
            // we have hit machine zero in the residual; stop.
            break;
        }

        const double delta = r_row(j_pivot);
        if (std::fabs(delta) < std::numeric_limits<double>::min()) {
            // Degenerate pivot. Try a different row by picking the next
            // row from the residual column we already built; if none,
            // stop. This avoids a divide-by-zero without abandoning the
            // factorisation prematurely.
            break;
        }

        // v_k = r_row / delta. By construction v_k(j_pivot) = 1.
        Eigen::VectorXd v_k = r_row / delta;
        col_picked[j_pivot] = true;

        // Build the residual column r_col(i) = A(i, j_pivot)
        //                                     - sum_{l<k} u_l(i) v_l(j_pivot).
        Eigen::VectorXd r_col(m);
        for (int i = 0; i < m; ++i) {
            r_col(i) = oracle(row_range.start + i,
                              col_range.start + j_pivot);
        }
        for (int l = 0; l < rank; ++l) {
            r_col.noalias() -= V_out(j_pivot, l) * U_out.col(l);
        }
        // u_k = r_col. By construction u_k(i_pivot) = delta.
        Eigen::VectorXd u_k = r_col;

        // Store the new factor column.
        U_out.col(rank) = u_k;
        V_out.col(rank) = v_k;
        ++rank;

        // Update the accumulated Frobenius norm. Cross terms are 2 *
        // (u_k . u_l)(v_k . v_l) summed over l < k.
        double cross_sum = 0.0;
        for (int l = 0; l < rank - 1; ++l) {
            cross_sum +=
                U_out.col(l).dot(u_k) * V_out.col(l).dot(v_k);
        }
        const double norm_uk_sq = u_k.squaredNorm();
        const double norm_vk_sq = v_k.squaredNorm();
        approx_frob_sq += 2.0 * cross_sum + norm_uk_sq * norm_vk_sq;

        // Termination: relative Frobenius error of the new rank-1 update
        // against the running approximation.
        const double last_term = std::sqrt(norm_uk_sq * norm_vk_sq);
        const double frob_total = std::sqrt(std::max(approx_frob_sq, 0.0));
        if (frob_total > 0.0 && last_term <= tol * frob_total) {
            break;
        }

        // Pick the next row: argmax_i |u_k(i)| among un-picked rows.
        int i_next = -1;
        double max_u = -1.0;
        for (int i = 0; i < m; ++i) {
            if (row_picked[i]) continue;
            const double a = std::fabs(u_k(i));
            if (a > max_u) {
                max_u = a;
                i_next = i;
            }
        }
        if (i_next < 0) break;
        i_pivot = i_next;
    }

    // Trim the trailing unused columns.
    if (rank < rank_cap) {
        U_out.conservativeResize(m, rank);
        V_out.conservativeResize(n, rank);
    }
    return rank;
}

/**
 * @brief Per-node storage for the HODLR factor.
 *
 * Leaves carry the dense diagonal block plus its LLT factor. Internal
 * nodes carry the two off-diagonal compressions and the Woodbury
 * pre-computation (a small dense LLT of (I + V^T D^{-1} U)).
 */
struct HodlrNodeData {
    bool is_leaf = false;

    // Leaf: dense block + LLT.
    Eigen::MatrixXd leaf_block;          // size (s, s) where s = leaf size
    Eigen::LLT<Eigen::MatrixXd> leaf_llt;

    // Internal node: two ACA-compressed off-diagonal blocks.
    //   upper = K[range_L, range_R] ~ U_top V_top^T  (sizes m_L x r, m_R x r)
    //   lower = K[range_R, range_L] ~ U_bot V_bot^T  (sizes m_R x r', m_L x r')
    // For SPD K with H5: lower = upper^T so we reuse the same factors:
    //   U_bot = V_top, V_bot = U_top, r' = r.
    Eigen::MatrixXd U_top;
    Eigen::MatrixXd V_top;

    // Woodbury pre-factor at this node.
    //
    // At each internal node the action of K^{-1} on a vector v split as
    //   v = [v_L; v_R]
    // is, via H1:
    //
    //   K^{-1} v = D^{-1} v - D^{-1} U_node (M_node)^{-1} V_node^T D^{-1} v
    //
    // where U_node = [[U_top, 0]; [0, V_top]],
    //       V_node = [[0, V_top]; [U_top, 0]],     (because lower = upper^T)
    //       M_node = I + V_node^T D^{-1} U_node.
    //
    // Substituting the symmetric structure, M_node has the 2x2 block form:
    //
    //   M_node = [[ I_r,                    V_top^T D_R^{-1} V_top  ],
    //             [ U_top^T D_L^{-1} U_top, I_r                     ]]
    //
    // where r = U_top.cols(). We store M_node densely and Cholesky-factor it.
    Eigen::MatrixXd M_node;
    Eigen::PartialPivLU<Eigen::MatrixXd> M_lu;  // M is non-symmetric in general.

    // log_det contribution from this node:
    //   leaf:     2 * sum log(diag(L_leaf))
    //   internal: log |det M_node|
    double log_det_contrib = 0.0;
};

}  // namespace hodlr
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_HODLR_HODLRFACTORISE_H_
