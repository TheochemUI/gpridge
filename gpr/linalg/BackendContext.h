// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_LINALG_BACKEND_CONTEXT_H_
#define GPR_LINALG_BACKEND_CONTEXT_H_

#include <memory>
#include <utility>

#include "Backend.h"
#include "CholeskyUpdate.h"
#include "EnvironmentGpuExecutor.h"
#include "ExactSchur.h"
#include "KokkosWorkspace.h"
#include "LocalExecutor.h"
#include "MpiCommunicator.h"
#include "gpr/PublicLayout.h"

namespace gpr::linalg {

class DistributedState;

/// Numerical workspace for one conditioning operation or posterior.
/// Communication may be shared; factors and their derived storage are owned
/// by this workspace. Collective operations require identical ordering within
/// the selected process group. Independent posteriors use separate workspaces.
class BackendContext {
public:
    BackendContext() = default;
    explicit BackendContext(
        std::shared_ptr<const MpiCommunicator> communication);
    friend PublicLayoutBytes gpr::libraryPublicLayout();
    friend PublicLayoutBytes gpr::consumerPublicLayout();
    BackendContext(const BackendContext&) = delete;
    BackendContext& operator=(const BackendContext&) = delete;

    [[nodiscard]] MpiContext mpi() const;
    /// Node rank count when known; the whole group gives a conservative
    /// memory share without initializing a collective backend.
    [[nodiscard]] int memorySharingRanks() const;
    [[nodiscard]] const LocalExecutor& local() const noexcept
    {
        return local_;
    }
    [[nodiscard]] const std::shared_ptr<const EnvironmentGpuExecutor>&
    environmentGpu() const noexcept
    {
        return environment_gpu_;
    }
    [[nodiscard]] bool cholesky_rank_update(EigenMatrix& lower,
                                            const Eigen::VectorXd& vector)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::cholesky_rank_update(lower, vector, distributed());
#else
        return linalg::cholesky_rank_update(lower, vector);
#endif
    }
#ifdef GPR_LINALG_SCALAPACK
    [[nodiscard]] DistributedState& distributed() const;
#endif

    /// @brief Factor a temporary covariance without changing the model cache.
    /// Collective callers supply a common square matrix on the whole grid.
    /// Every caller receives the lower factor for independent block solves.
    [[nodiscard]] bool factorReplicatedLower(EigenMatrix& lower,
                                             bool collective) const;

    [[nodiscard]] bool cholesky(const EigenMatrix& C, EigenMatrix& L)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::cholesky(C, L, distributed());
#else
        return linalg::cholesky(C, L);
#endif
    }

    [[nodiscard]] EigenMatrix forward_solve_mat(const EigenMatrix& L,
                                                const EigenMatrix& B)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::forward_solve_mat(L, B, distributed());
#elif defined(GPR_LINALG_KOKKOS)
        if (kokkosHostExecutionMemory()) return linalg::forward_solve_mat(L, B);
        return kokkos_.forward(L, B);
#else
        return linalg::forward_solve_mat(L, B);
#endif
    }

    [[nodiscard]] EigenMatrix back_solve_mat(const EigenMatrix& L,
                                             const EigenMatrix& B)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::back_solve_mat(L, B, distributed());
#elif defined(GPR_LINALG_KOKKOS)
        if (kokkosHostExecutionMemory()) return linalg::back_solve_mat(L, B);
        return kokkos_.backward(L, B);
#else
        return linalg::back_solve_mat(L, B);
#endif
    }

    /// Apply (L L^T)^-1 without exposing its intermediate triangular solve.
    [[nodiscard]] EigenMatrix solve_covariance_mat(const EigenMatrix& L,
                                                   const EigenMatrix& B)
    {
#ifdef GPR_LINALG_KOKKOS
        if (kokkosHostExecutionMemory())
            return linalg::back_solve_mat(L, linalg::forward_solve_mat(L, B));
        return kokkos_.solve(L, B);
#else
        return back_solve_mat(L, forward_solve_mat(L, B));
#endif
    }

    [[nodiscard]] Eigen::VectorXd solve_covariance(const EigenMatrix& L,
                                                   const Eigen::VectorXd& b)
    {
#ifdef GPR_LINALG_KOKKOS
        if (kokkosHostExecutionMemory())
            return linalg::back_solve(L, linalg::forward_solve(L, b));
        const EigenMatrix rhs = b;
        return kokkos_.solve(L, rhs).col(0);
#else
        return back_solve(L, forward_solve(L, b));
#endif
    }

    [[nodiscard]] Eigen::VectorXd forward_solve_mat_colwise_squared_norm(
        const EigenMatrix& L, const EigenMatrix& B)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::forward_solve_mat_colwise_squared_norm(L, B,
                                                              distributed());
#elif defined(GPR_LINALG_KOKKOS)
        if (kokkosHostExecutionMemory())
            return linalg::forward_solve_mat_colwise_squared_norm(L, B);
        return kokkos_.squaredNorms(L, B);
#else
        return linalg::forward_solve_mat_colwise_squared_norm(L, B);
#endif
    }

    [[nodiscard]] Eigen::VectorXd bordered_cholesky_diagonal(
        const EigenMatrix& L, const EigenMatrix& B,
        const Eigen::VectorXd& prior)
    {
        if (!stablePosteriorVarianceEnabled())
            return prior - forward_solve_mat_colwise_squared_norm(L, B);
#ifdef GPR_LINALG_SCALAPACK
        return linalg::bordered_cholesky_diagonal(L, B, prior, distributed());
#else
        return linalg::bordered_cholesky_diagonal(L, B, prior);
#endif
    }

#ifdef GPR_LINALG_SCALAPACK
    /// choleskySchurRelativeError of the cached distributed factor of order
    /// m. Collective.
    [[nodiscard]] double cached_factor_schur_relative_error(int m)
    {
        return linalg::cachedFactorSchurRelativeError(m, distributed());
    }
#endif

    [[nodiscard]] Eigen::VectorXd forward_solve(const EigenMatrix& L,
                                                const Eigen::VectorXd& b)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::forward_solve(L, b, distributed());
#elif defined(GPR_LINALG_KOKKOS)
        if (kokkosHostExecutionMemory()) return linalg::forward_solve(L, b);
        const EigenMatrix rhs = b;
        return kokkos_.forward(L, rhs).col(0);
#else
        return linalg::forward_solve(L, b);
#endif
    }

    [[nodiscard]] Eigen::VectorXd back_solve(const EigenMatrix& L,
                                             const Eigen::VectorXd& b)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::back_solve(L, b, distributed());
#elif defined(GPR_LINALG_KOKKOS)
        if (kokkosHostExecutionMemory()) return linalg::back_solve(L, b);
        const EigenMatrix rhs = b;
        return kokkos_.backward(L, rhs).col(0);
#else
        return linalg::back_solve(L, b);
#endif
    }

    [[nodiscard]] EigenMatrix cholesky_inverse(const EigenMatrix& L)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::cholesky_inverse(L, distributed());
#elif defined(GPR_LINALG_KOKKOS)
        if (kokkosHostExecutionMemory()) return linalg::cholesky_inverse(L);
        return kokkos_.inverse(L);
#else
        return linalg::cholesky_inverse(L);
#endif
    }

    [[nodiscard]] double trace_product(const EigenMatrix& A,
                                       const EigenMatrix& B)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::trace_product(A, B, distributed());
#else
        return linalg::trace_product(A, B);
#endif
    }

    [[nodiscard]] double log_det_cholesky(const EigenMatrix& L)
    {
#ifdef GPR_LINALG_SCALAPACK
        return linalg::log_det_cholesky(L, distributed());
#else
        return linalg::log_det_cholesky(L);
#endif
    }

#ifdef GPR_LINALG_SCALAPACK
    void ordered_sum_bcast(double* data, int count)
    {
        linalg::ordered_sum_bcast(data, count, distributed());
    }

    template <int Factors, std::integral Count>
    void exact_sum_bcast(linalg::ExactAccumulator<Factors>* sums, Count count)
    {
        linalg::exact_sum_bcast(sums, count, distributed());
    }

    void disjoint_sum_bcast(double* data, int count)
    {
        linalg::disjoint_sum_bcast(data, count, distributed());
    }

    [[nodiscard]] bool distributed_gemm_nn(const EigenMatrix& A,
                                           const EigenMatrix& B, EigenMatrix& C)
    {
        return linalg::distributed_gemm_nn(A, B, C, distributed());
    }

    [[nodiscard]] bool cholesky_distributed(std::vector<double> C_dist,
                                            const int* desc, int n,
                                            EigenMatrix& L)
    {
        return linalg::cholesky_distributed(std::move(C_dist), desc, n, L,
                                            distributed());
    }

    [[nodiscard]] bool distributed_thin_svd(const EigenMatrix& A,
                                            EigenMatrix& U, Eigen::VectorXd& S,
                                            EigenMatrix& V)
    {
        return linalg::distributed_thin_svd(A, U, S, V, distributed());
    }

    [[nodiscard]] bool distributed_symmetric_eigen(
        const EigenMatrix& A, Eigen::VectorXd& eigenvalues,
        EigenMatrix& eigenvectors, const char** driver_name = nullptr)
    {
        return linalg::distributed_symmetric_eigen(A, eigenvalues, eigenvectors,
                                                   driver_name, distributed());
    }

    [[nodiscard]] bool distributed_thin_svd_colblock(const EigenMatrix& A_local,
                                                     int m, int n,
                                                     EigenMatrix& U,
                                                     Eigen::VectorXd& S,
                                                     EigenMatrix& V)
    {
        return linalg::distributed_thin_svd_colblock(A_local, m, n, U, S, V,
                                                     distributed());
    }

    [[nodiscard]] bool distributed_thin_svd_tsqr(const EigenMatrix& A_local,
                                                 int nobs, int N,
                                                 EigenMatrix& U,
                                                 Eigen::VectorXd& S,
                                                 EigenMatrix& V)
    {
        return linalg::distributed_thin_svd_tsqr(A_local, nobs, N, U, S, V,
                                                 distributed());
    }

    [[nodiscard]] EigenMatrix forward_solve_mat_bilinear_distributed(
        const EigenMatrix& L, std::vector<double> b_buf, const int* desc_b,
        int m, int ncols, const Eigen::VectorXd* prior = nullptr,
        Eigen::VectorXd* posterior_diagonal = nullptr)
    {
        return linalg::forward_solve_mat_bilinear_distributed(
            L, std::move(b_buf), desc_b, m, ncols, distributed(), prior,
            posterior_diagonal);
    }

    [[nodiscard]] Eigen::VectorXd
    forward_solve_mat_colwise_squared_norm_distributed(
        const EigenMatrix& L, std::vector<double> b_buf, const int* desc_b,
        int m, int ncols)
    {
        return linalg::forward_solve_mat_colwise_squared_norm_distributed(
            L, std::move(b_buf), desc_b, m, ncols, distributed());
    }

    [[nodiscard]] Eigen::VectorXd bordered_cholesky_diagonal_distributed(
        const EigenMatrix& L, std::vector<double> b_buf, const int* desc_b,
        int m, int ncols, const Eigen::VectorXd& prior)
    {
        if (!stablePosteriorVarianceEnabled())
            return prior - forward_solve_mat_colwise_squared_norm_distributed(
                               L, std::move(b_buf), desc_b, m, ncols);
        return linalg::bordered_cholesky_diagonal_distributed(
            L, std::move(b_buf), desc_b, m, ncols, prior, distributed());
    }

    [[nodiscard]] Eigen::VectorXd cholesky_inverse_diagonal_distributed(
        const EigenMatrix& L, int order)
    {
        return linalg::cholesky_inverse_diagonal_distributed(L, order,
                                                             distributed());
    }

    [[nodiscard]] double trace_cholesky_solve_scalapack(const EigenMatrix& L,
                                                        const EigenMatrix& B)
    {
        return linalg::trace_cholesky_solve_scalapack(L, B, distributed());
    }

    /// tr(C^{-1} B) for symmetric B from the inverse of the factor.
    [[nodiscard]] double trace_inverse_times_symmetric(const EigenMatrix& L,
                                                       const EigenMatrix& B)
    {
        return linalg::trace_inverse_times_symmetric(
            L, &B, static_cast<int>(B.rows()), distributed());
    }

    /// Lower triangle of C^{-1} in the factor's layout; see
    /// linalg::factor_inverse_lower.
    [[nodiscard]] bool factor_inverse_lower(const EigenMatrix& L, int order,
                                            std::vector<double>& inverse,
                                            int* desc)
    {
        return linalg::factor_inverse_lower(L, order, inverse, desc,
                                            distributed());
    }

    template <class Entry>
    [[nodiscard]] linalg::ExactSum trace_lower_symmetric_local(const double* A,
                                                               int lda,
                                                               int order,
                                                               Entry&& entry)
    {
        return linalg::trace_lower_symmetric_local(
            A, lda, order, std::forward<Entry>(entry), distributed());
    }

    /// tr(C^{-1}) from the inverse of the factor.
    [[nodiscard]] double trace_inverse(const EigenMatrix& L, int order)
    {
        return linalg::trace_inverse_times_symmetric(L, nullptr, order,
                                                     distributed());
    }

    [[nodiscard]] linalg::ExactSum
    trace_cholesky_solve_scalapack_distributed_local(const EigenMatrix& L,
                                                     const double* B_dist,
                                                     const int* desc_b, int m,
                                                     int ncols)
    {
        return linalg::trace_cholesky_solve_scalapack_distributed_local(
            L, B_dist, desc_b, m, ncols, distributed());
    }

    [[nodiscard]] double trace_cholesky_solve_scalapack_distributed(
        const EigenMatrix& L, const double* B_dist, const int* desc_b, int m,
        int ncols)
    {
        return linalg::trace_cholesky_solve_scalapack_distributed(
            L, B_dist, desc_b, m, ncols, distributed());
    }

    void cache_cholesky_inverse(const EigenMatrix& L)
    {
        linalg::cache_cholesky_inverse(L, distributed());
    }

    [[nodiscard]] double cached_inverse_observation_tile_trace_np1(
        const EigenMatrix& block, int row_component, int col_component,
        int tile_size, bool transpose_block = false)
    {
        return linalg::cached_inverse_observation_tile_trace_np1(
            block, row_component, col_component, tile_size, transpose_block,
            distributed());
    }

    [[nodiscard]] double trace_cached_inverse_times_symmetric_distributed(
        const double* B_dist, const int* desc_b, int n)
    {
        return linalg::trace_cached_inverse_times_symmetric_distributed(
            B_dist, desc_b, n, distributed());
    }

    [[nodiscard]] EigenMatrix cholesky_inverse_root(const EigenMatrix& L)
    {
        return linalg::cholesky_inverse_root(L, distributed());
    }
#endif

private:
    // Present in every build. The execution-space state stays behind
    // KokkosWorkspace::impl_ and is created only by a Kokkos call, so a
    // consumer compiled without GPR_LINALG_KOKKOS matches this layout.
    KokkosWorkspace kokkos_;
    LocalExecutor local_;
    std::shared_ptr<const EnvironmentGpuExecutor> environment_gpu_ =
        configuredEnvironmentGpu();
    mutable std::shared_ptr<const MpiCommunicator> communication_;
    mutable std::shared_ptr<DistributedState> distributed_;
};

}  // namespace gpr::linalg

#endif
