// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CusolverInverse.h"

#include <limits>
#include <rgsafemath_solve.hpp>
#include <stdexcept>

#include "Backend.h"
#include "DenseLLTInverse.h"
#include "LocalExecutor.h"
#include "TeamFactor.h"

namespace gpr::linalg {

// A solve may need more than one correction. Every call is rank-local,
// including in a build with a distributed training backend.
struct CusolverInverse::Factor {
    EigenMatrix original;
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
    DenseLLTInverse local;
#else
    EigenMatrix lower;
#endif
};

bool CusolverInverse::factorise(const EigenMatrix& K)
{
    factor_.reset();
    if (K.rows() == 0 || K.rows() != K.cols() ||
        K.rows() > std::numeric_limits<int>::max())
        return false;
    auto factor = std::make_shared<Factor>();
    // POTRF consumes only the lower triangle. Preserve that system before
    // equilibration, never a reconstruction from the rounded factor.
    factor->original = K.selfadjointView<Eigen::Lower>();
    if (!factor->original.allFinite()) return false;
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
    if (!factor->local.factorise(factor->original)) return false;
#elif defined(GPR_LINALG_CUSOLVER)
    // A requested device inverse keeps its POTRF/POTRS pair on the device.
    CovarianceEquilibration scaling;
    if (!scaling.compute(factor->original.diagonal()) ||
        !detail::deviceCholesky(factor->original, factor->lower, scaling))
        return false;
#else
    if (!cholesky(factor->original, factor->lower)) return false;
#endif
    factor_ = std::move(factor);
    return true;
}

Eigen::VectorXd CusolverInverse::solve(const Eigen::VectorXd& b) const
{
    return solve_mat(b);
}

EigenMatrix CusolverInverse::solve_mat(const EigenMatrix& B) const
{
    if (!factor_)
        throw std::logic_error("CusolverInverse: solve before factorise");
    const auto& K = factor_->original;
    if (B.rows() != K.rows() || B.cols() > std::numeric_limits<int>::max() ||
        !B.allFinite())
        throw std::invalid_argument("CusolverInverse: invalid right-hand side");
    if (B.cols() == 0) return B;
    const auto n = static_cast<int>(K.rows());
    const auto columns = static_cast<int>(B.cols());
    const auto size = static_cast<std::size_t>(B.size());
    EigenMatrix X(n, columns);
#ifdef GPR_LINALG_CUSOLVER
    // Upload the factor once and retain it for every POTRS call. The
    // process-wide workspace must stay locked across the corrections.
    auto& state = detail::DeviceState::instance();
    std::lock_guard<std::mutex> lock(state.mu);
    state.ensureDevice();
    state.ensureCapacity(n);
    state.ensureX(size);
    state.ensureInfo();
    detail::h2d(state.d_L, factor_->lower.data(),
                static_cast<std::size_t>(K.size()));
    auto& solver = detail::CusolverLib::instance();
    auto apply = [&](std::span<double> rhs) {
        KernelWall wall(KernelWall::Kind::Solve);
        detail::h2d(state.d_x, rhs.data(), size);
        detail::check_cusolver(
            solver.cusolverDnDpotrs(detail::cusolver_handle(),
                                    CUBLAS_FILL_MODE_LOWER, n, columns,
                                    state.d_L, n, state.d_x, n, state.d_info),
            "potrs");
        if (state.d_info.get() != 0) return false;
        detail::d2h(rhs.data(), state.d_x, size);
        return true;
    };
#else
    auto apply = [&](std::span<double> rhs) {
        Eigen::Map<EigenMatrix> values(rhs.data(), n, columns);
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
        values = factor_->local.solve_mat(values);
#else
        const auto& lower = factor_->lower;
        values = back_solve_mat(lower, forward_solve_mat(lower, values));
#endif
        return true;
    };
#endif
    const auto status = rgsafemath::rounded_spd_solve_cm(
        {K.data(), static_cast<std::size_t>(K.size())},
        static_cast<std::size_t>(n), {B.data(), size}, {X.data(), size}, apply,
        LocalExecutor().coarseTasks());
    if (status == rgsafemath::SolveStatus::solver_failed)
        throw std::runtime_error("CusolverInverse: factor solve failed");
    if (status != rgsafemath::SolveStatus::certified)
        throw std::runtime_error(
            "CusolverInverse: cannot prove solve rounding");
    return X;
}

double CusolverInverse::log_det() const
{
    if (!factor_)
        throw std::logic_error("CusolverInverse: log_det before factorise");
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
    return factor_->local.log_det();
#else
    return 2.0 * log_det_cholesky(factor_->lower);
#endif
}

double CusolverInverse::trace_inv_times(const EigenMatrix& A) const
{
    if (!factor_)
        throw std::logic_error("CusolverInverse: trace before factorise");
    if (A.rows() != A.cols())
        throw std::invalid_argument(
            "CusolverInverse: trace needs a square RHS");
    const EigenMatrix X = solve_mat(A);
    return hostTrace(X);
}

}  // namespace gpr::linalg
