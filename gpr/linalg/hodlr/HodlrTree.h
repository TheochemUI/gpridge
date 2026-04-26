// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file HodlrTree.h
 * @brief Binary partition tree for Hierarchically Off-Diagonal Low-Rank
 *        (HODLR) factorisations.
 *
 * The tree partitions [0, N) into contiguous index ranges. Each leaf
 * holds a dense diagonal block (size <= leaf_size); each internal node
 * holds two children plus the two off-diagonal blocks K[range_L, range_R]
 * and K[range_R, range_L] compressed via partial-pivoted ACA. The tree
 * itself stores ranges only -- the dense leaf blocks and the (U_L, V_R)
 * /(U_R, V_L) low-rank factors live in HodlrFactor (see HodlrFactorise.h).
 *
 * Node enumeration:
 *
 *   - Pre-order index used by HodlrFactor's parallel storage vectors.
 *   - Leaves come at the deepest level; max depth is ceil(log2(N /
 *     leaf_size)) when N is a power of two times leaf_size, else +1.
 *
 * Mathematical contract:
 *
 *   - Ranges are half-open: [start, end), with end > start.
 *   - At each internal node, range = union of left.range and right.range
 *     with no overlap and no gap.
 *   - For SPD inputs, the upper off-diagonal block K[range_L, range_R]
 *     and the lower K[range_R, range_L] satisfy K[range_R, range_L] =
 *     K[range_L, range_R].transpose() entry-by-entry. Pinned in
 *     test_sympy_hodlr.py::test_symmetric_off_diagonal_blocks_are_transposes.
 */

#ifndef GPR_LINALG_HODLR_HODLRTREE_H_
#define GPR_LINALG_HODLR_HODLRTREE_H_

#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

namespace gpr {
namespace linalg {
namespace hodlr {

/**
 * @brief Half-open index range [start, end). Represents one block of the
 *        global N x N matrix this node owns.
 */
struct Range {
    int start = 0;
    int end = 0;

    [[nodiscard]] int size() const noexcept { return end - start; }
    [[nodiscard]] bool empty() const noexcept { return end <= start; }
};

/**
 * @brief A single node in the HODLR binary tree.
 *
 * Leaves have left == right == nullptr; internal nodes hold two children.
 * The pre-order index is assigned by HodlrTree::build so that callers
 * can size flat vectors keyed by node id.
 */
struct HodlrNode {
    Range range;
    int id = -1;             ///< Pre-order index assigned by HodlrTree.
    int level = 0;           ///< Depth from root (root = 0).
    bool is_leaf = false;
    std::unique_ptr<HodlrNode> left;
    std::unique_ptr<HodlrNode> right;
};

/**
 * @brief Binary partition tree for the HODLR scheme.
 *
 * Construct with @c HodlrTree(N, leaf_size). The split rule is "halve
 * each range as evenly as possible until size <= leaf_size"; this is
 * the standard textbook choice for HODLR (Ambikasaran-Darve 2013) and
 * gives a balanced tree of depth ceil(log2(N / leaf_size)).
 *
 * No geometry / nearest-neighbour ordering is used: the index ordering
 * is the *caller's* responsibility. For the GP-with-derivatives kernel
 * the natural ordering happens to put rows from the same training
 * observation contiguously, and ACA finds compressible off-diagonal
 * blocks regardless of the absolute index labels.
 */
class HodlrTree {
public:
    /**
     * @brief Build the tree.
     *
     * @param n         total matrix dimension (must be > 0).
     * @param leaf_size leaves split until size <= leaf_size (must be > 0).
     */
    HodlrTree(int n, int leaf_size)
        : n_(n), leaf_size_(leaf_size), n_nodes_(0), n_leaves_(0)
    {
        assert(n > 0);
        assert(leaf_size > 0);
        Range root_range{0, n};
        root_ = build_(root_range, /*level=*/0);
    }

    [[nodiscard]] const HodlrNode& root() const noexcept { return *root_; }
    [[nodiscard]] int n() const noexcept { return n_; }
    [[nodiscard]] int leaf_size() const noexcept { return leaf_size_; }
    [[nodiscard]] int n_nodes() const noexcept { return n_nodes_; }
    [[nodiscard]] int n_leaves() const noexcept { return n_leaves_; }

    /**
     * @brief Visit every node in pre-order. Visitor signature:
     *        void(const HodlrNode&). Used by HodlrFactor to walk the
     *        tree during construction and during solves.
     */
    template <typename Visitor>
    void preorder(Visitor&& v) const
    {
        preorder_(*root_, std::forward<Visitor>(v));
    }

    /**
     * @brief Visit every node in post-order. Used during factorisation:
     *        children must be factored before the parent's Woodbury
     *        update can be assembled.
     */
    template <typename Visitor>
    void postorder(Visitor&& v) const
    {
        postorder_(*root_, std::forward<Visitor>(v));
    }

private:
    std::unique_ptr<HodlrNode> build_(Range range, int level)
    {
        auto node = std::make_unique<HodlrNode>();
        node->range = range;
        node->level = level;
        node->id = n_nodes_++;
        if (range.size() <= leaf_size_) {
            node->is_leaf = true;
            ++n_leaves_;
            return node;
        }
        const int mid = range.start + range.size() / 2;
        node->left = build_(Range{range.start, mid}, level + 1);
        node->right = build_(Range{mid, range.end}, level + 1);
        return node;
    }

    template <typename Visitor>
    static void preorder_(const HodlrNode& node, Visitor&& v)
    {
        v(node);
        if (node.left) preorder_(*node.left, std::forward<Visitor>(v));
        if (node.right) preorder_(*node.right, std::forward<Visitor>(v));
    }

    template <typename Visitor>
    static void postorder_(const HodlrNode& node, Visitor&& v)
    {
        if (node.left) postorder_(*node.left, std::forward<Visitor>(v));
        if (node.right) postorder_(*node.right, std::forward<Visitor>(v));
        v(node);
    }

    int n_;
    int leaf_size_;
    int n_nodes_;
    int n_leaves_;
    std::unique_ptr<HodlrNode> root_;
};

}  // namespace hodlr
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_HODLR_HODLRTREE_H_
