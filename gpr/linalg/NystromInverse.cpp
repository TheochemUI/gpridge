// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "NystromInverse.h"

#include <Eigen/Dense>
#include <stdexcept>
#include <vector>

// Implicit-conversion path (option a from the Task 2 brief): gpr::EigenMatrix
// is Eigen::Matrix<double, Dynamic, Dynamic, ColMajor>, identical to
// Eigen::MatrixXd, so NystromFactor's Eigen::MatrixXd-typed signatures bind
// to EigenMatrix arguments without an explicit cast or wrap.

namespace gpr {
namespace linalg {

bool NystromInverse::factorise(const EigenMatrix& K, double sigma2,
                               std::size_t m)
{
    // Knob validation. Mirrors the (!(x > 0.0)) idiom from HodlrInverse so
    // NaN inputs also reject (NaN comparisons against > are always false).
    if (!(sigma2 > 0.0)) return false;
    if (m == 0) return false;
    if (K.rows() != K.cols()) return false;
    if (m > static_cast<std::size_t>(K.rows())) return false;

    // Pick the inducing-row indices. farthestPointSample is deterministic
    // (seed row fixed at 0, no RNG) and at m == K.rows() returns the full
    // identity permutation [0, n) per its documented contract, which
    // makes the m == n exactness path bit-identical across runs.
    const std::vector<std::size_t> idx =
        nystrom::farthestPointSample(K, m);

    // Slice K into the (n x m) cross-covariance K_nm = K(:, idx) and the
    // (m x m) inducing covariance K_mm = K(idx, idx). Eigen 3.4's
    // operator()(all, indices) returns a sliced expression; we assign
    // into materialised matrices so NystromFactor receives the
    // dense-storage MatrixXd that its signature requires.
    const Eigen::Index m_e = static_cast<Eigen::Index>(m);
    Eigen::MatrixXd K_nm(K.rows(), m_e);
    for (Eigen::Index j = 0; j < m_e; ++j) {
        K_nm.col(j) = K.col(static_cast<Eigen::Index>(idx[static_cast<std::size_t>(j)]));
    }
    Eigen::MatrixXd K_mm(m_e, m_e);
    for (Eigen::Index j = 0; j < m_e; ++j) {
        const Eigen::Index col_j =
            static_cast<Eigen::Index>(idx[static_cast<std::size_t>(j)]);
        for (Eigen::Index i = 0; i < m_e; ++i) {
            const Eigen::Index row_i =
                static_cast<Eigen::Index>(idx[static_cast<std::size_t>(i)]);
            K_mm(i, j) = K(row_i, col_j);
        }
    }

    return factor_.factorise(K_nm, K_mm, sigma2, m);
}

Eigen::VectorXd NystromInverse::solve(const Eigen::VectorXd& b) const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "NystromInverse: solve called before factorise");
    }
    return factor_.solve(b);
}

EigenMatrix NystromInverse::solve_mat(const EigenMatrix& B) const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "NystromInverse: solve_mat called before factorise");
    }
    return factor_.solve_mat(B);
}

double NystromInverse::log_det() const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "NystromInverse: log_det called before factorise");
    }
    return factor_.log_det();
}

double NystromInverse::trace_inv_times(const EigenMatrix& A) const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "NystromInverse: trace_inv_times called before factorise");
    }
    // NystromFactor exposes solve_mat but no dedicated trace_inv_times,
    // so route through solve_mat(A).trace(). Matches HodlrInverse's
    // fallback path (HodlrFactor's trace_inv_times itself reduces to
    // solve_mat(A).trace()) and the base contract: A treated as a
    // general dense matrix, no symmetry exploitation.
    return factor_.solve_mat(A).trace();
}

}  // namespace linalg
}  // namespace gpr
