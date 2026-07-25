// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "CusolverInverse.h"

#include <stdexcept>

namespace gpr {
namespace linalg {

bool CusolverInverse::factorise(const EigenMatrix& K)
{
    factored_ = cholesky(K, L_);
    return factored_;
}

Eigen::VectorXd CusolverInverse::solve(const Eigen::VectorXd& b) const
{
    if (!factored_) {
        throw std::logic_error(
            "CusolverInverse: solve called before factorise");
    }
    // K x = b  with K = L L^T:  L y = b (forward), L^T x = y (back).
    return back_solve(L_, forward_solve(L_, b));
}

EigenMatrix CusolverInverse::solve_mat(const EigenMatrix& B) const
{
    if (!factored_) {
        throw std::logic_error(
            "CusolverInverse: solve_mat called before factorise");
    }
    return back_solve_mat(L_, forward_solve_mat(L_, B));
}

double CusolverInverse::log_det() const
{
    if (!factored_) {
        throw std::logic_error(
            "CusolverInverse: log_det called before factorise");
    }
    // log|K| = 2 sum_i log L_ii; log_det_cholesky returns sum_i log L_ii.
    return 2.0 * log_det_cholesky(L_);
}

double CusolverInverse::trace_inv_times(const EigenMatrix& A) const
{
    if (!factored_) {
        throw std::logic_error(
            "CusolverInverse: trace_inv_times called before factorise");
    }
    // tr(K^{-1} A) = tr(L^{-T} L^{-1} A). Solve K Z = A column-wise, sum
    // the diagonal -- avoids forming K^{-1} explicitly, matching the
    // DenseLLTInverse contract (A treated as general dense).
    return solve_mat(A).trace();
}

}  // namespace linalg
}  // namespace gpr
