// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "DenseLLTInverse.h"

#include <stdexcept>

namespace gpr {
namespace linalg {
namespace {
// LLT blocking follows Eigen::nbThreads. One thread is the product the
// compact posterior compares against; a larger team is a different sum.
struct SerialEigenFactor {
    int saved = Eigen::nbThreads();
    SerialEigenFactor()
    {
        if (saved != 1) Eigen::setNbThreads(1);
    }
    ~SerialEigenFactor()
    {
        if (saved != 1) Eigen::setNbThreads(saved);
    }
    SerialEigenFactor(const SerialEigenFactor&) = delete;
    SerialEigenFactor& operator=(const SerialEigenFactor&) = delete;
};
}  // namespace

bool DenseLLTInverse::factorise(const EigenMatrix& K)
{
    [[maybe_unused]] const SerialEigenFactor serial_factor;
    llt_.compute(K);
    factored_ = (llt_.info() == Eigen::Success);
    return factored_;
}

Eigen::VectorXd DenseLLTInverse::solve(const Eigen::VectorXd& b) const
{
    if (!factored_) {
        throw std::logic_error(
            "DenseLLTInverse: solve called before factorise");
    }
    [[maybe_unused]] const SerialEigenFactor serial_factor;
    return llt_.solve(b);
}

EigenMatrix DenseLLTInverse::solve_mat(const EigenMatrix& B) const
{
    if (!factored_) {
        throw std::logic_error(
            "DenseLLTInverse: solve_mat called before factorise");
    }
    [[maybe_unused]] const SerialEigenFactor serial_factor;
    return llt_.solve(B);
}

double DenseLLTInverse::log_det() const
{
    if (!factored_) {
        throw std::logic_error(
            "DenseLLTInverse: log_det called before factorise");
    }
    // log |K| = log |L L^T| = 2 sum_i log L_ii. matrixLLT() returns the
    // packed in-place LLT storage (lower triangle holds L); .diagonal()
    // is a non-allocating view of L's diagonal entries. Cost is O(n)
    // reads, no allocation. Numerically identical to reading the
    // diagonal of the materialised lower factor.
    return 2.0 * llt_.matrixLLT().diagonal().array().log().sum();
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
    [[maybe_unused]] const SerialEigenFactor serial_factor;
    const EigenMatrix Z = llt_.solve(A);
    return Z.trace();
}

}  // namespace linalg
}  // namespace gpr
