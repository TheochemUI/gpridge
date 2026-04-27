// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "HodlrInverse.h"

#include <stdexcept>

// Implicit-conversion path (option a from the task brief): gpr::EigenMatrix
// is Eigen::Matrix<double, Dynamic, Dynamic, ColMajor>, identical to
// Eigen::MatrixXd, so HodlrFactor's Eigen::MatrixXd-typed signatures bind
// to EigenMatrix arguments without an explicit cast or wrap.

namespace gpr {
namespace linalg {

bool HodlrInverse::factorise(const EigenMatrix& K, int leaf, int max_rank,
                             double tol)
{
    if (leaf <= 0) return false;
    if (max_rank <= 0) return false;
    if (!(tol > 0.0)) return false;  // also catches NaN
    return factor_.factoriseDense(K, leaf, max_rank, tol);
}

Eigen::VectorXd HodlrInverse::solve(const Eigen::VectorXd& b) const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "HodlrInverse: solve called before factorise");
    }
    return factor_.solve(b);
}

EigenMatrix HodlrInverse::solve_mat(const EigenMatrix& B) const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "HodlrInverse: solve_mat called before factorise");
    }
    return factor_.solve_mat(B);
}

double HodlrInverse::log_det() const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "HodlrInverse: log_det called before factorise");
    }
    return factor_.log_det();
}

double HodlrInverse::trace_inv_times(const EigenMatrix& A) const
{
    if (!factor_.factorised()) {
        throw std::logic_error(
            "HodlrInverse: trace_inv_times called before factorise");
    }
    // HodlrFactor::trace_inv_times accepts an N x N dense matrix and
    // routes to solve_mat(A).trace() internally; no extra symmetry
    // exploitation here, so the base contract docstring applies.
    return factor_.trace_inv_times(A);
}

}  // namespace linalg
}  // namespace gpr
