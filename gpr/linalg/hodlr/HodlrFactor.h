// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file HodlrFactor.h
 * @brief Public HODLR factorisation type. Drop-in replacement for a dense
 *        SPD Cholesky on the GP per-particle oracle path.
 *
 * Usage:
 *
 *     gpr::linalg::hodlr::HodlrFactor F;
 *     F.factoriseDense(K_dense, leaf_size, max_rank, tol);
 *     Eigen::VectorXd alpha = F.solve(y);
 *     double half_log_det = 0.5 * F.log_det();
 *     Eigen::MatrixXd invK = F.solve_mat(Eigen::MatrixXd::Identity(N, N));
 *     double tr = F.trace_inv_times(B);
 *
 * Construction cost: O(N * leaf^2) for leaf factorisations + O(N^2 * r *
 * log(N/leaf)) for ACA (read-from-dense, so it's bandwidth-bound).
 *
 * Solve cost (per RHS): O(N * r * log(N/leaf)).
 *
 * Math: see HodlrSolve.h for the recursion. Identities pinned in
 * python/tests/test_sympy_hodlr.py (H1-H6).
 *
 * Numerical contract: the relative L2 error of solve(v) against the
 * dense LLT solve scales like the ACA Frobenius truncation error
 * times the spectral condition number of K. On the SexpAt + ConstantCF
 * + LikGaussian kernel at PET-MAD-style hyperparameters the achieved
 * ACA rank for tol=1e-8 is r ~ 30-50, which yields solve error ~ 1e-6.
 * Validated in tests/gpr/linalg/HodlrBackendTest.cpp.
 */

#ifndef GPR_LINALG_HODLR_HODLRFACTOR_H_
#define GPR_LINALG_HODLR_HODLRFACTOR_H_

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "HodlrFactorise.h"
#include "HodlrLogDet.h"
#include "HodlrSolve.h"
#include "HodlrTree.h"

namespace gpr {
namespace linalg {
namespace hodlr {

class HodlrFactor {
public:
    HodlrFactor() = default;

    /// True if a successful factorise* call has completed.
    [[nodiscard]] bool factorised() const noexcept { return factorised_; }

    /// Matrix dimension N. Zero before factorisation.
    [[nodiscard]] int n() const noexcept { return tree_ ? tree_->n() : 0; }

    /// Leaf size used at construction.
    [[nodiscard]] int leaf_size() const noexcept
    {
        return tree_ ? tree_->leaf_size() : 0;
    }

    /// Sum of achieved ACA ranks across all internal nodes (diagnostic
    /// for tuning leaf_size / max_rank).
    [[nodiscard]] int total_rank() const noexcept { return total_rank_; }

    /**
     * @brief Factorise the SPD matrix K via HODLR, reading from the dense
     *        EigenMatrix @p K_dense.
     *
     * @param K_dense   N x N dense SPD matrix (caller is responsible for
     *                  PD; jitter should already be added).
     * @param leaf_size leaf block size. Typical: 64-128. Must be > 0.
     * @param max_rank  cap on ACA rank per off-diagonal block. Typical: 40-80.
     * @param tol       relative Frobenius tolerance for ACA early
     *                  termination. Typical: 1e-8.
     * @returns true on success, false if any leaf LLT or any internal
     *          M_node LU is singular (caller should fall back to dense).
     */
    bool factoriseDense(const Eigen::MatrixXd& K_dense, int leaf_size,
                        int max_rank, double tol)
    {
        if (K_dense.rows() != K_dense.cols() || K_dense.rows() == 0) {
            return false;
        }
        const int n = static_cast<int>(K_dense.rows());
        // The matrix oracle binds to K_dense by reference; the caller
        // owns the storage for the duration of factoriseDense. Once
        // factorisation returns the oracle is no longer used.
        auto oracle = [&K_dense](int i, int j) -> double {
            return K_dense(i, j);
        };
        return factorise_(oracle, n, leaf_size, max_rank, tol);
    }

    /**
     * @brief Factorise from a per-entry oracle. Useful when the caller
     *        does not want to materialise the full N x N matrix.
     */
    bool factoriseOracle(const MatrixOracle& oracle, int n, int leaf_size,
                         int max_rank, double tol)
    {
        return factorise_(oracle, n, leaf_size, max_rank, tol);
    }

    /**
     * @brief Apply K^{-1} to a vector. Allocates one length-N temporary;
     *        does not modify the factor or its internal state.
     */
    [[nodiscard]] Eigen::VectorXd solve(const Eigen::VectorXd& v) const
    {
        check_factorised_();
        if (v.size() != tree_->n()) {
            throw std::invalid_argument("HodlrFactor::solve: size mismatch");
        }
        Eigen::VectorXd out = v;
        hodlrSolveInPlace(tree_->root(), node_data_, out);
        return out;
    }

    /**
     * @brief Apply K^{-1} to a matrix column-by-column.
     *
     * For B with c columns this costs c * O(N r log(N/leaf)). Used by
     * trace_inv_times and by callers that need the full inverse (e.g.
     * the legacy gradient path that consumes invC entrywise).
     */
    [[nodiscard]] Eigen::MatrixXd solve_mat(const Eigen::MatrixXd& B) const
    {
        check_factorised_();
        if (B.rows() != tree_->n()) {
            throw std::invalid_argument(
                "HodlrFactor::solve_mat: row count mismatch");
        }
        Eigen::MatrixXd out = B;
        for (int j = 0; j < B.cols(); ++j) {
            // Eigen::Ref<VectorXd> over a Matrix column requires the
            // column to be Stride 1 (default for ColMajor); that is the
            // case for Eigen::MatrixXd which is ColMajor by default.
            Eigen::Ref<Eigen::VectorXd> col_ref = out.col(j);
            hodlrSolveInPlace(tree_->root(), node_data_, col_ref);
        }
        return out;
    }

    /**
     * @brief log |det K|. Constant-time after factorisation.
     */
    [[nodiscard]] double log_det() const
    {
        check_factorised_();
        return log_det_;
    }

    /**
     * @brief tr(K^{-1} B). Equals sum(diag(K^{-1} B)) by H3
     *        (test_sympy_hodlr.py::test_trace_inv_times_equals_diagonal_sum).
     *
     * Cost: c * O(N r log(N/leaf)) for c = B.cols(); we read only the
     * diagonal of the result, but the solve work is per-column so the
     * full inverse-times-matrix has to be assembled implicitly.
     */
    [[nodiscard]] double trace_inv_times(const Eigen::MatrixXd& B) const
    {
        check_factorised_();
        if (B.rows() != tree_->n() || B.cols() != tree_->n()) {
            throw std::invalid_argument(
                "HodlrFactor::trace_inv_times: B must be N x N");
        }
        const Eigen::MatrixXd Kinv_B = solve_mat(B);
        double tr = 0.0;
        for (int i = 0; i < Kinv_B.rows(); ++i) tr += Kinv_B(i, i);
        return tr;
    }

    /**
     * @brief Hutchinson 1990 stochastic trace estimator for tr(K^{-1} B).
     *
     * For Rademacher z in {-1, +1}^N (each entry +/- 1 with prob 1/2):
     *   E[z^T A z] = tr(A)  (Hutchinson 1990 Theorem 1 + diagonal-zero
     *                        property of B's off-diagonal under Rademacher).
     *
     * With A = K^{-1} B:
     *   tr(K^{-1} B) ~= (1/N_p) sum_n z_n^T K^{-1} (B z_n)
     *                = (1/N_p) sum_n (K^{-T} z_n)^T (B z_n)
     *                = (1/N_p) sum_n (K^{-1} z_n)^T (B z_n)   [K SPD => K = K^T]
     *
     * Per probe: 1 HODLR solve = O(N r log(N/leaf)) + 1 mat-vec = O(N^2)
     *            + 1 dot = O(N).
     * Total: N_p * (HODLR solve + matvec). For HODLR's N r log N solve cost
     * far below the dense O(N^2) matvec, the per-probe cost is dominated
     * by the matvec; total stays O(N_p * N^2) vs the dense
     * trace_inv_times O(N^2 r log N).
     *
     * Variance of the estimator: Var = (2/N_p) ||K^{-1} B||_F^2 -
     *   (2/N_p) sum_i (K^{-1} B)_{ii}^2 (Hutchinson 1990 eq 4).
     * For PETMAD-shaped trace targets the relative SE at N_p = 16 is
     * typically ~0.01-0.05, well within the SVGD step-size budget
     * (sympy A3, A7).
     *
     * @param B          N x N target matrix (caller owns).
     * @param n_probes   Number of Rademacher samples; 16-32 typical.
     * @param seed       RNG seed for reproducibility.
     * @returns          stochastic estimate of tr(K^{-1} B).
     */
    [[nodiscard]] double trace_inv_times_hutchinson(
        const Eigen::MatrixXd& B, int n_probes, std::uint64_t seed) const
    {
        check_factorised_();
        const int N = tree_->n();
        if (B.rows() != N || B.cols() != N) {
            throw std::invalid_argument(
                "HodlrFactor::trace_inv_times_hutchinson: B must be N x N");
        }
        if (n_probes <= 0) return 0.0;

        // Rademacher generator: 64-bit PCG-like via mt19937_64 seeded from
        // the caller's seed. Each probe gets +/- 1 entries; biased
        // estimators (Gaussian, Hadamard) are also valid but Rademacher
        // gives the lowest variance among unbiased N-vector schemes
        // (Avron-Toledo 2011 Theorem 4.1).
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int> rad(0, 1);

        double sum_estimate = 0.0;
        for (int p = 0; p < n_probes; ++p) {
            Eigen::VectorXd z(N);
            for (int i = 0; i < N; ++i) {
                z(i) = rad(rng) == 0 ? -1.0 : 1.0;
            }
            const Eigen::VectorXd Bz = B * z;
            const Eigen::VectorXd KinvZ = solve(z);
            sum_estimate += KinvZ.dot(Bz);
        }
        return sum_estimate / static_cast<double>(n_probes);
    }

private:
    void check_factorised_() const
    {
        if (!factorised_) {
            throw std::logic_error(
                "HodlrFactor: solve/log_det called before factorise");
        }
    }

    bool factorise_(const MatrixOracle& oracle, int n, int leaf_size,
                    int max_rank, double tol)
    {
        factorised_ = false;
        tree_ = std::make_unique<HodlrTree>(n, leaf_size);
        node_data_.assign(tree_->n_nodes(), HodlrNodeData{});
        log_det_ = 0.0;
        total_rank_ = 0;

        // Phase 1 (post-order): factor leaves, then assemble each
        // internal node's M_N once both children are factored.
        bool ok = true;
        tree_->postorder([&](const HodlrNode& node) {
            if (!ok) return;  // Short-circuit on prior failure.
            if (node.is_leaf) {
                ok = factoriseLeaf_(node, oracle);
            } else {
                ok = factoriseInternal_(node, oracle, max_rank, tol);
            }
        });
        if (!ok) return false;

        log_det_ = hodlrLogDet(*tree_, node_data_);
        if (!std::isfinite(log_det_)) {
            return false;
        }
        factorised_ = true;
        return true;
    }

    bool factoriseLeaf_(const HodlrNode& node, const MatrixOracle& oracle)
    {
        auto& nd = node_data_[node.id];
        nd.is_leaf = true;
        const int s = node.range.size();
        nd.leaf_block.resize(s, s);
        for (int j = 0; j < s; ++j) {
            for (int i = 0; i < s; ++i) {
                nd.leaf_block(i, j) =
                    oracle(node.range.start + i, node.range.start + j);
            }
        }
        nd.leaf_llt.compute(nd.leaf_block);
        if (nd.leaf_llt.info() != Eigen::Success) {
            return false;
        }
        // 2 * sum(log diag(L)) = log det (K_leaf).
        nd.log_det_contrib =
            2.0 * choleskyHalfLogDet(nd.leaf_llt.matrixL());
        return true;
    }

    bool factoriseInternal_(const HodlrNode& node, const MatrixOracle& oracle,
                            int max_rank, double tol)
    {
        auto& nd = node_data_[node.id];
        nd.is_leaf = false;

        // Phase 2a: ACA-compress the upper off-diagonal K[range_L, range_R].
        // By H5 the lower block is its transpose, so we never compress
        // it explicitly.
        const int rank = partialPivotedACA(oracle, node.left->range,
                                            node.right->range, max_rank, tol,
                                            nd.U_top, nd.V_top);
        total_rank_ += rank;
        if (rank == 0) {
            // The off-diagonal is numerically zero; this node contributes
            // nothing. M_node = I_0, log_det_contrib = 0.
            nd.M_node = Eigen::MatrixXd::Identity(0, 0);
            nd.M_lu.compute(nd.M_node);
            nd.log_det_contrib = 0.0;
            return true;
        }

        // Phase 2b: assemble the 2r x 2r Woodbury inner matrix M_N.
        //
        //   M_N = [[ I_r,                       V_top^T K_R^{-1} V_top ],
        //          [ U_top^T K_L^{-1} U_top,    I_r                    ]].
        //
        // K_L^{-1} U_top is built column-by-column via the (already-
        // factored) left-child HODLR solve. Same for K_R^{-1} V_top on
        // the right child.
        const int r = rank;
        Eigen::MatrixXd KL_inv_Utop(node.left->range.size(), r);
        for (int j = 0; j < r; ++j) {
            Eigen::VectorXd col = nd.U_top.col(j);
            Eigen::Ref<Eigen::VectorXd> col_ref = col;
            hodlrSolveInPlace(*node.left, node_data_, col_ref);
            KL_inv_Utop.col(j) = col;
        }
        Eigen::MatrixXd KR_inv_Vtop(node.right->range.size(), r);
        for (int j = 0; j < r; ++j) {
            Eigen::VectorXd col = nd.V_top.col(j);
            Eigen::Ref<Eigen::VectorXd> col_ref = col;
            hodlrSolveInPlace(*node.right, node_data_, col_ref);
            KR_inv_Vtop.col(j) = col;
        }

        nd.M_node = Eigen::MatrixXd::Identity(2 * r, 2 * r);
        // Top-right r x r block: V_top^T K_R^{-1} V_top.
        nd.M_node.block(0, r, r, r).noalias() =
            nd.V_top.transpose() * KR_inv_Vtop;
        // Bottom-left r x r block: U_top^T K_L^{-1} U_top.
        nd.M_node.block(r, 0, r, r).noalias() =
            nd.U_top.transpose() * KL_inv_Utop;

        nd.M_lu.compute(nd.M_node);
        // PartialPivLU is well-defined for any square matrix; check the
        // diagonal of the LU factor for numerical singularity.
        nd.log_det_contrib = absLogDetLU(nd.M_lu);
        if (!std::isfinite(nd.log_det_contrib)) {
            return false;
        }
        return true;
    }

    bool factorised_ = false;
    std::unique_ptr<HodlrTree> tree_;
    std::vector<HodlrNodeData> node_data_;
    double log_det_ = 0.0;
    int total_rank_ = 0;
};

}  // namespace hodlr
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_HODLR_HODLRFACTOR_H_
