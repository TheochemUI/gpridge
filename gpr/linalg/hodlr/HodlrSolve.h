// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file HodlrSolve.h
 * @brief Recursive solve / log_det / trace_inv_times helpers for the
 *        HODLR factor.
 *
 * All recursions follow H1, H2, H4, H6 from
 * python/tests/test_sympy_hodlr.py. The mathematical content is:
 *
 *   At an internal node N with left child L and right child R, write
 *   K_N = D + U V^T where D = blockdiag(K_L, K_R) and (U, V) carry the
 *   ACA-compressed off-diagonal blocks. By H5 (symmetry), the upper
 *   block K_N[L, R] ~ U_top V_top^T determines the lower
 *   block K_N[R, L] ~ V_top U_top^T, so we stack:
 *
 *       U = [[U_top, 0    ],   V = [[0,    U_top],
 *            [0,     V_top]]        [V_top, 0    ]]
 *
 *   each of size (m_N, 2r). The 2r x 2r Woodbury inner matrix is
 *
 *       M_N = I + V^T D^{-1} U
 *           = [[I_r,                    V_top^T K_R^{-1} V_top],
 *              [U_top^T K_L^{-1} U_top, I_r                   ]]
 *
 *   (the off-diagonal entries are zero because each row of V^T touches
 *   exactly one column block of U.) Then by H1 / H2:
 *
 *       K_N^{-1} v = D^{-1} v
 *                  - D^{-1} U M_N^{-1} V^T D^{-1} v               (H1)
 *
 *       log det K_N = log det D + log |det M_N|                   (H2/H6)
 *                   = log det K_L + log det K_R + log |det M_N|.
 *
 * Recursion bottoms out at leaves, where K_leaf is a dense LLT factor.
 *
 * Complexity per `solve(v)`: at depth d the work is O(N r) for the
 * Woodbury correction (since U has 2r columns acting on a length-N
 * vector), and O(r^3) for the M_N LU solve. Summed over log(N/leaf)
 * levels: O(N r log(N/leaf)) -- the textbook HODLR cost.
 */

#ifndef GPR_LINALG_HODLR_HODLRSOLVE_H_
#define GPR_LINALG_HODLR_HODLRSOLVE_H_

#include <Eigen/Dense>
#include <vector>

#include "HodlrFactorise.h"
#include "HodlrTree.h"

namespace gpr {
namespace linalg {
namespace hodlr {

/**
 * @brief In-place HODLR solve: writes K^{-1} @ v into @p v.
 *
 * @p data is keyed by node id (HodlrNode::id). The solve recursion uses
 * pre-order enumeration only via the node pointer, so the data layout
 * is opaque to callers.
 */
inline void hodlrSolveInPlace(const HodlrNode& node,
                              const std::vector<HodlrNodeData>& data,
                              Eigen::Ref<Eigen::VectorXd> v)
{
    const auto& nd = data[node.id];
    if (node.is_leaf) {
        // Dense leaf: in-place LLT solve.
        Eigen::VectorXd local = v;  // LLT::solve does not accept Ref input.
        local = nd.leaf_llt.solve(local);
        v = local;
        return;
    }

    const int m_L = node.left->range.size();
    const int m_R = node.right->range.size();

    // Step 1: y = D^{-1} v -- recurse on each half.
    hodlrSolveInPlace(*node.left, data, v.head(m_L));
    hodlrSolveInPlace(*node.right, data, v.tail(m_R));

    // Step 2: w = V^T y. By the V layout above:
    //   w[0:r]    = V_top^T  y_R         (top half of V hits y_R only)
    //   w[r:2r]   = U_top^T  y_L         (bottom half of V hits y_L only)
    const int r = static_cast<int>(nd.U_top.cols());
    if (r == 0) {
        // Off-diagonal is exactly zero -- nothing to correct, just return.
        return;
    }
    Eigen::VectorXd w(2 * r);
    w.head(r).noalias() = nd.V_top.transpose() * v.tail(m_R);
    w.tail(r).noalias() = nd.U_top.transpose() * v.head(m_L);

    // Step 3: z = M^{-1} w (small dense LU solve, 2r x 2r).
    Eigen::VectorXd z = nd.M_lu.solve(w);

    // Step 4: y_corr = D^{-1} (U z). U z = [U_top z[0:r]; V_top z[r:2r]].
    Eigen::VectorXd corr_L = nd.U_top * z.head(r);
    Eigen::VectorXd corr_R = nd.V_top * z.tail(r);
    hodlrSolveInPlace(*node.left, data, corr_L);
    hodlrSolveInPlace(*node.right, data, corr_R);

    // Step 5: v -= y_corr.
    v.head(m_L).noalias() -= corr_L;
    v.tail(m_R).noalias() -= corr_R;
}

/**
 * @brief Recursive log determinant: sum of leaf 2*sum(log diag(L_leaf))
 *        plus log|det M_node| for each internal node. Pre-computed at
 *        factorisation time and cached in nd.log_det_contrib; this just
 *        sums them.
 */
inline double hodlrLogDet(const HodlrTree& tree,
                          const std::vector<HodlrNodeData>& data)
{
    double total = 0.0;
    tree.preorder([&](const HodlrNode& node) {
        total += data[node.id].log_det_contrib;
    });
    return total;
}

}  // namespace hodlr
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_HODLR_HODLRSOLVE_H_
