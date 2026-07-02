// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file CusolverInverse.h
 * @brief KernelInverse backed by the compile-time linalg backend free
 *        functions (Backend.h): under -Dlinalg_backend=cusolver these run
 *        the Cholesky factor + triangular solves on the GPU via the
 *        dlopen'd cuSOLVER/cuBLAS path (CusolverBackend.h); under the
 *        default Eigen backend they run on the CPU and are numerically
 *        identical to DenseLLTInverse.
 *
 * This is the K^{-1} operator RFFModel uses for its D_eff x D_eff Bayesian
 * linear-regression normal equations. Routing that small dense solve onto
 * the GPU is what makes the RFF path cheap for the large-molecule cells
 * (dim ~ 60, design rows ~ 7000+) whose exact dual-kernel eigensolve is
 * the campaign bottleneck (gpr_optim-13rv): RFF collapses the rank-6000
 * eigensolve to a D_rff-sized Cholesky, and this operator puts that
 * Cholesky on the A100.
 *
 * Same Cholesky-based contract as DenseLLTInverse; validated against it on
 * the shared PSD fixture to backend tolerance.
 */

#ifndef GPR_LINALG_CUSOLVER_INVERSE_H_
#define GPR_LINALG_CUSOLVER_INVERSE_H_

#include "Backend.h"
#include "KernelInverse.h"

namespace gpr {
namespace linalg {

class CusolverInverse final : public KernelInverse {
public:
    /// Factor K = L L^T via the compiled backend's cholesky(). Returns
    /// true on success, false if K is not numerically PD (the backend
    /// cholesky returned false); the caller decides how to react. Each
    /// subsequent op requires a successful factorise or throws
    /// std::logic_error.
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
    EigenMatrix L_;
    bool factored_{false};
};

}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_CUSOLVER_INVERSE_H_
