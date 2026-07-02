// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file DenseLLTInverse.h
 * @brief Rank-local Eigen LLT implementation of KernelInverse.
 *
 * Reference implementation: every other concrete KernelInverse is
 * validated against this one on the same PSD fixture. Cost: O(n^3 / 3)
 * factorise + O(n^2) solve.
 */

#ifndef GPR_LINALG_DENSE_LLT_INVERSE_H_
#define GPR_LINALG_DENSE_LLT_INVERSE_H_

#include <Eigen/Cholesky>

#include "KernelInverse.h"

namespace gpr {
namespace linalg {

class DenseLLTInverse final : public KernelInverse {
public:
    /// Factor K via Eigen LLT. Returns true on success, false if the
    /// decomposition reports NumericalIssue (i.e. K is not numerically
    /// PD); the caller decides how to react. Each subsequent solve /
    /// solve_mat / log_det / trace_inv_times call requires a successful
    /// factorise; otherwise the op throws std::logic_error.
    [[nodiscard]] bool factorise(const EigenMatrix& K);

    [[nodiscard]] Kind kind() const noexcept override
    {
        return Kind::RankLocal;
    }
    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::VectorXd& b) const override;
    [[nodiscard]] EigenMatrix solve_mat(const EigenMatrix& B) const override;
    [[nodiscard]] double log_det() const override;
    [[nodiscard]] double trace_inv_times(const EigenMatrix& A) const override;

private:
    Eigen::LLT<EigenMatrix> llt_;
    bool factored_{false};
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_DENSE_LLT_INVERSE_H_
