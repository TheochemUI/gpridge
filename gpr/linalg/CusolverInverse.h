// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file CusolverInverse.h
 * @brief Rank-local SPD inverse with a verified Cholesky solve.
 *
 * The device path factors with cuSOLVER and keeps the lower triangle
 * resident across corrections. rgsafemath checks the final rounding
 * against the original matrix on the host. A failed proof raises
 * std::runtime_error. Log determinants use the computed pivots.
 */

#ifndef GPR_LINALG_CUSOLVER_INVERSE_H_
#define GPR_LINALG_CUSOLVER_INVERSE_H_

#include <memory>

#include "KernelInverse.h"

namespace gpr {
namespace linalg {

class CusolverInverse final : public KernelInverse {
public:
    /// @brief Factor the symmetric matrix described by the lower triangle.
    /// A failed factorisation invalidates all solves.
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
    struct Factor;
    std::shared_ptr<const Factor> factor_;
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CUSOLVER_INVERSE_H_
