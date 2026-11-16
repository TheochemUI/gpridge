// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SlateKernels.h"

#ifdef GPR_LINALG_SLATE

#include <dlfcn.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <exception>
#include <slate/slate.hh>

#include "DistributedState.h"
#include "LinalgThreads.h"
#include "LocalExecutor.h"
#include "TeamFactor.h"

namespace gpr {
namespace linalg {
namespace slate_kernels {

namespace {

struct DescriptorGrid {
    int nprow = 1;
    int npcol = 1;
};

std::atomic<std::size_t> triangular_solve_calls{0};

// Every caller must take the same branch before another distributed kernel.
bool collective_success(bool success, const DistributedState& st)
{
    int common = success ? 1 : 0;
    if (st.nprocs() > 1 &&
        MPI_Allreduce(MPI_IN_PLACE, &common, 1, MPI_INT, MPI_MIN,
                      st.world_comm()) != MPI_SUCCESS)
        return false;
    return common != 0;
}

int descriptor_row_block_size(const int* desc, const DistributedState& st)
{
    return desc != nullptr && desc[4] > 0 ? desc[4] : st.block_size();
}

int descriptor_col_block_size(const int* desc, const DistributedState& st)
{
    return desc != nullptr && desc[5] > 0 ? desc[5]
                                          : descriptor_row_block_size(desc, st);
}

int descriptor_leading_dim(const int* desc, int n, const DistributedState& st)
{
    return desc != nullptr && desc[8] > 0 ? desc[8]
                                          : std::max(1, st.local_rows(n));
}

DescriptorGrid descriptor_grid(const int* desc, const DistributedState& st)
{
    DescriptorGrid grid;
    if (desc != nullptr && desc[1] >= 0) {
        int myrow = 0;
        int mycol = 0;
        Cblacs_gridinfo(desc[1], &grid.nprow, &grid.npcol, &myrow, &mycol);
        if (grid.nprow > 0 && grid.npcol > 0) return grid;
    }

    grid.nprow = st.nprow();
    grid.npcol = st.npcol();
    return grid;
}

// SLATE runs the GP trainstep on the host task queue.
//
// Measured on a single-GPU host (D = 7 * n_obs up to 5600), Target::Devices
// loses at every size tried: 24.8 s vs 18.5 s at n_obs=400 and 217 s vs 138 s
// at n_obs=800, with ~65% of CUDA memory time spent on H2D and ~10k
// cudaMemcpy2DAsync tile copies for a matrix that already lives in host
// memory. Multi-rank Devices also anti-scales, since every rank targets the
// one GPU, while HostTask reaches 1.28x/1.77x at np=2/4 on n_obs=800.
// The cuSOLVER eigensolve dispatch is separate and still uses the GPU.
slate::Options host_task_options()
{
    return {
        {slate::Option::Target, slate::Target::HostTask},
    };
}

}  // namespace

const DistributedState& defaultDistributedState()
{
    return DistributedState::instance();
}

int task_thread_budget(const DistributedState& st)
{
    // Kernel-block workers are idle during the distributed solve and can run
    // these tasks. The team is capped at this rank's share of the CPUs: the
    // task workers of every rank wait on broadcasts by spinning, and ranks
    // whose teams together exceed the CPUs they share make progress only
    // when the scheduler happens to run the worker that holds a tile.
    const int requested =
        std::max(configuredLinalgThreads(), LocalExecutor().concurrency());
    const int share = st.cpu_share();
    const int cpus = share > 0 ? share : affinityCpuCount();
    return cpus > 0 ? std::min(requested, cpus) : requested;
}

void configure_nested_blas_threading(const DistributedState& st)
{
    // Thread controls are mutable process state. Each kernel establishes its
    // task budget while each task uses one BLAS worker.
    const int task_threads = task_thread_budget(st);
    omp_set_dynamic(0);

    using SetThreads = void (*)(int);
    static const auto set_threads = reinterpret_cast<SetThreads>(
        dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
    if (set_threads != nullptr) set_threads(nested_blas_thread_team_size);
    omp_set_num_threads(task_threads);
}

bool potrf_lower(double* local_a, const int* desc, int n,
                 const DistributedState& st)
{
    KernelWall wall(KernelWall::Kind::Factor);
    if (!collective_success(desc != nullptr && n > 0, st)) return false;
    bool success = false;
    try {
        configure_nested_blas_threading(st);
        const DescriptorGrid grid = descriptor_grid(desc, st);
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, descriptor_leading_dim(desc, n, st),
            descriptor_row_block_size(desc, st), slate::GridOrder::Row,
            grid.nprow, grid.npcol, st.world_comm());
        const int64_t info = slate::potrf(A, host_task_options());
        success = info == 0;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_potrf] %s\n", e.what());
        }
    }
    return collective_success(success, st);
}

bool potri_lower(double* local_a, const int* desc, int n,
                 const DistributedState& st)
{
    KernelWall wall(KernelWall::Kind::Solve);
    if (!collective_success(desc != nullptr && n > 0, st)) return false;
    bool success = false;
    try {
        configure_nested_blas_threading(st);
        const DescriptorGrid grid = descriptor_grid(desc, st);
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, descriptor_leading_dim(desc, n, st),
            descriptor_row_block_size(desc, st), slate::GridOrder::Row,
            grid.nprow, grid.npcol, st.world_comm());
        // Inverse panels communicate in dependency order. Concurrent
        // lookahead broadcasts can occupy every worker while waiting for
        // a broadcast task queued on another rank.
        auto options = host_task_options();
        options[slate::Option::Lookahead] = int64_t(0);
        slate::potri(A, options);
        success = true;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_potri] %s\n", e.what());
        }
    }
    return collective_success(success, st);
}

bool trsm_left_lower(const double* local_l, const int* desc_l, int n,
                     double* local_b, const int* desc_b, int nrhs,
                     bool transpose, const DistributedState& st)
{
    KernelWall wall(KernelWall::Kind::Solve);
    if (!collective_success(
            desc_l != nullptr && desc_b != nullptr && n > 0 && nrhs >= 0, st))
        return false;
    bool success = false;
    try {
        configure_nested_blas_threading(st);
        const DescriptorGrid l_grid = descriptor_grid(desc_l, st);
        const DescriptorGrid b_grid = descriptor_grid(desc_b, st);
        auto L = slate::TriangularMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, slate::Diag::NonUnit, n,
            const_cast<double*>(local_l), descriptor_leading_dim(desc_l, n, st),
            descriptor_row_block_size(desc_l, st), slate::GridOrder::Row,
            l_grid.nprow, l_grid.npcol, st.world_comm());
        auto B = slate::Matrix<double>::fromScaLAPACK(
            n, nrhs, local_b, descriptor_leading_dim(desc_b, n, st),
            descriptor_row_block_size(desc_b, st),
            descriptor_col_block_size(desc_b, st), slate::GridOrder::Row,
            b_grid.nprow, b_grid.npcol, st.world_comm());
        if (transpose) {
            auto Lt = slate::transpose(L);
            slate::trsm(slate::Side::Left, 1.0, Lt, B, host_task_options());
        } else {
            slate::trsm(slate::Side::Left, 1.0, L, B, host_task_options());
        }
        ++triangular_solve_calls;
        success = true;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_trsm] %s\n", e.what());
        }
    }
    return collective_success(success, st);
}

bool heev_lower(double* local_a, const int* desc_a, int n, double* local_z,
                const int* desc_z, std::vector<double>& eigenvalues,
                const DistributedState& st)
{
    if (!collective_success(desc_a != nullptr && desc_z != nullptr && n > 0,
                            st)) {
        eigenvalues.clear();
        return false;
    }
    bool success = false;
    try {
        configure_nested_blas_threading(st);
        const DescriptorGrid a_grid = descriptor_grid(desc_a, st);
        const DescriptorGrid z_grid = descriptor_grid(desc_z, st);
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a,
            descriptor_leading_dim(desc_a, n, st),
            descriptor_row_block_size(desc_a, st), slate::GridOrder::Row,
            a_grid.nprow, a_grid.npcol, st.world_comm());
        auto Z = slate::Matrix<double>::fromScaLAPACK(
            n, n, local_z, descriptor_leading_dim(desc_z, n, st),
            descriptor_row_block_size(desc_z, st),
            descriptor_col_block_size(desc_z, st), slate::GridOrder::Row,
            z_grid.nprow, z_grid.npcol, st.world_comm());
        eigenvalues.clear();
        slate::heev(A, eigenvalues, Z, host_task_options());
        success = static_cast<int>(eigenvalues.size()) == n;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_heev] %s\n", e.what());
        }
    }
    success = collective_success(success, st);
    if (!success) eigenvalues.clear();
    return success;
}

bool gram_lower(double* local_b, const int* desc_b, int rows, int columns,
                double* local_product, const int* desc_product,
                const DistributedState& st)
{
    if (!collective_success(desc_b != nullptr && desc_product != nullptr &&
                                rows > 0 && columns > 0,
                            st))
        return false;
    bool success = false;
    try {
        configure_nested_blas_threading(st);
        const DescriptorGrid b_grid = descriptor_grid(desc_b, st);
        const DescriptorGrid product_grid = descriptor_grid(desc_product, st);
        auto B = slate::Matrix<double>::fromScaLAPACK(
            rows, columns, local_b, descriptor_leading_dim(desc_b, rows, st),
            descriptor_row_block_size(desc_b, st),
            descriptor_col_block_size(desc_b, st), slate::GridOrder::Row,
            b_grid.nprow, b_grid.npcol, st.world_comm());
        auto product = slate::SymmetricMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, columns, local_product,
            descriptor_leading_dim(desc_product, columns, st),
            descriptor_row_block_size(desc_product, st), slate::GridOrder::Row,
            product_grid.nprow, product_grid.npcol, st.world_comm());
        auto transposed = slate::transpose(B);
        slate::syrk(1.0, transposed, 0.0, product, host_task_options());
        success = true;
    } catch (const std::exception& e) {
        if (st.is_root())
            std::fprintf(stderr, "[gpr::linalg::slate_gram] %s\n", e.what());
    }
    return collective_success(success, st);
}

bool rank_block_cholesky_append_lower(double* local_a, const int* desc, int n,
                                      int cached_n, const DistributedState& st)
{
    KernelWall wall(KernelWall::Kind::Factor);
    if (!collective_success(local_a != nullptr && desc != nullptr &&
                                cached_n > 0 && cached_n < n,
                            st)) {
        return false;
    }
    bool success = false;
    try {
        configure_nested_blas_threading(st);
        const DescriptorGrid grid = descriptor_grid(desc, st);
        const int64_t lda = descriptor_leading_dim(desc, n, st);
        const int64_t row_nb = descriptor_row_block_size(desc, st);
        const int64_t col_nb = descriptor_col_block_size(desc, st);
        auto A_tri = slate::TriangularMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, slate::Diag::NonUnit, n, local_a, lda, row_nb,
            slate::GridOrder::Row, grid.nprow, grid.npcol, st.world_comm());
        auto A_herm = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, lda, row_nb, slate::GridOrder::Row,
            grid.nprow, grid.npcol, st.world_comm());
        auto A_full = slate::Matrix<double>::fromScaLAPACK(
            n, n, local_a, lda, row_nb, col_nb, slate::GridOrder::Row,
            grid.nprow, grid.npcol, st.world_comm());

        auto L_cached = A_tri.slice(0, cached_n - 1);
        auto Y_transpose = A_tri.slice(cached_n, n - 1, 0, cached_n - 1);
        auto L_cached_transpose = slate::transpose(L_cached);
        slate::trsm(slate::Side::Right, 1.0, L_cached_transpose, Y_transpose,
                    host_task_options());
        ++triangular_solve_calls;

        auto schur = A_herm.slice(cached_n, n - 1);
        slate::syrk(-1.0, Y_transpose, 1.0, schur, host_task_options());
        const int64_t info = slate::potrf(schur, host_task_options());
        if (info == 0) {
            auto top_right = A_full.slice(0, cached_n - 1, cached_n, n - 1);
            slate::set(0.0, top_right, host_task_options());
            success = true;
        }
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_append] %s\n", e.what());
        }
    }
    return collective_success(success, st);
}

void resetTriangularSolveCallsForTesting()
{
    triangular_solve_calls.store(0);
}

std::size_t triangularSolveCallsForTesting()
{
    return triangular_solve_calls.load();
}

}  // namespace slate_kernels
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SLATE
