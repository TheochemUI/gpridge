// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "DenseLLTInverse.h"

#include <stdexcept>

namespace gpr {
namespace linalg {

bool DenseLLTInverse::factorise(const EigenMatrix& K)
{
    llt_.compute(K);
    factored_ = (llt_.info() == Eigen::Success);
    return factored_;
}

Eigen::VectorXd DenseLLTInverse::solve(const Eigen::VectorXd& b) const
{
    if (!factored_) {
        throw std::logic_error("DenseLLTInverse: solve called before factorise");
    }
    return llt_.solve(b);
}

EigenMatrix DenseLLTInverse::solve_mat(const EigenMatrix& B) const
{
    if (!factored_) {
        throw std::logic_error(
            "DenseLLTInverse: solve_mat called before factorise");
    }
    return llt_.solve(B);
}

double DenseLLTInverse::log_det() const
{
    if (!factored_) {
        throw std::logic_error(
            "DenseLLTInverse: log_det called before factorise");
    }
    // log |K| = log |L L^T| = 2 sum_i log L_ii. Eigen exposes the
    // lower factor as a TriangularView; .toDenseMatrix() materialises
    // its (n) diagonal entries via .diagonal(). The cost is O(n).
    return 2.0 *
           llt_.matrixL().toDenseMatrix().diagonal().array().log().sum();
}

double DenseLLTInverse::trace_inv_times(const EigenMatrix& A) const
{
    if (!factored_) {
        throw std::logic_error(
            "DenseLLTInverse: trace_inv_times called before factorise");
    }
    // tr(K^{-1} A) = tr(L^{-T} L^{-1} A). Solve K Z = A then sum the
    // diagonal of Z. The two-step trsm route avoids materialising
    // K^{-1} explicitly, so the cost is one O(n^2) solve per RHS column
    // times n columns = O(n^3) total -- same as forming K^{-1} A but
    // without the upper-triangle pollution of dpotri.
    const EigenMatrix Z = llt_.solve(A);
    return Z.trace();
}

}  // namespace linalg
}  // namespace gpr
