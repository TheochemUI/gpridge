// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "SlateKernels.h"

#ifdef GPR_LINALG_SLATE

#include <dlfcn.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <slate/slate.hh>

#include "DistributedState.h"

namespace gpr {
namespace linalg {
namespace slate_kernels {

namespace {

struct DescriptorGrid {
    int nprow = 1;
    int npcol = 1;
};

std::atomic<std::size_t> triangular_solve_calls{0};

int descriptor_row_block_size(const int* desc)
{
    return desc != nullptr && desc[4] > 0
               ? desc[4]
               : DistributedState::instance().block_size();
}

int descriptor_col_block_size(const int* desc)
{
    return desc != nullptr && desc[5] > 0 ? desc[5]
                                          : descriptor_row_block_size(desc);
}

int descriptor_leading_dim(const int* desc, int n)
{
    return desc != nullptr && desc[8] > 0
               ? desc[8]
               : std::max(1, DistributedState::instance().local_rows(n));
}

DescriptorGrid descriptor_grid(const int* desc)
{
    DescriptorGrid grid;
    if (desc != nullptr && desc[1] >= 0) {
        int myrow = 0;
        int mycol = 0;
        Cblacs_gridinfo(desc[1], &grid.nprow, &grid.npcol, &myrow, &mycol);
        if (grid.nprow > 0 && grid.npcol > 0) return grid;
    }

    auto& st = DistributedState::instance();
    grid.nprow = st.nprow();
    grid.npcol = st.npcol();
    return grid;
}

// SLATE Target selection for the GP trainstep.
//
// Measured on a single-GPU host (D = 7 * n_obs up to 5600):
//   - Target::Devices is slower than HostTask at every size tried
//     (N=400: 24.8 s vs 18.5 s; N=800: 217 s vs 138 s).
//   - Multi-rank Devices anti-scales because every rank targets the
//     same GPU; HostTask scales (N=800: 1.00x / 1.28x / 1.77x at
//     np=1/2/4).
//
// Default is therefore HostTask. Opt into device offload with
// GPR_SLATE_TARGET=devices (requires blas::get_device_count() > 0).
// GPR_SLATE_TARGET=host forces HostTask. Unset / auto uses the default.
slate::Target preferred_target()
{
    static const slate::Target target = [] {
        auto lower = [](std::string s) {
            for (char& c : s) c = static_cast<char>(std::tolower(
                static_cast<unsigned char>(c)));
            return s;
        };

        const char* raw = std::getenv("GPR_SLATE_TARGET");
        const std::string choice =
            raw == nullptr || *raw == '\0' ? "auto" : lower(raw);

        int devices = 0;
        try {
            devices = blas::get_device_count();
        } catch (const std::exception&) {
            devices = 0;
        }

        if (choice == "devices" || choice == "device" || choice == "gpu") {
            if (devices <= 0) {
                std::fprintf(stderr,
                             "[SlateKernels] GPR_SLATE_TARGET=%s but no GPU "
                             "is visible; using HostTask\n",
                             raw);
                return slate::Target::HostTask;
            }
            return slate::Target::Devices;
        }
        // host, auto, or anything else: measured-default HostTask.
        return slate::Target::HostTask;
    }();
    return target;
}

slate::Options host_task_options()
{
    slate::Target target = preferred_target();
    // nsys (N=400, np=1, GPR_SLATE_TARGET=devices): Devices spent ~65% of
    // CUDA mem time on H2D and issued ~10k cudaMemcpy2DAsync tile copies
    // for a single-rank matrix that already lives in host memory. HostTask
    // wins by a wide margin on that shape (baseline Devices ~11 s vs
    // HostTask ~6-7 s). Keep Devices for multi-rank offload experiments.
    if (target == slate::Target::Devices) {
        auto& st = DistributedState::instance();
        if (st.nprocs() <= 1) {
            target = slate::Target::HostTask;
        }
    }
    return {
        {slate::Option::Target, target},
    };
}

}  // namespace

void configure_nested_blas_threading()
{
    static std::once_flag once;
    std::call_once(once, [] {
        omp_set_dynamic(0);
        omp_set_num_threads(nested_blas_thread_team_size);

        using SetThreads = void (*)(int);
        auto* symbol = dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
        if (symbol != nullptr) {
            auto set_threads = reinterpret_cast<SetThreads>(symbol);
            set_threads(nested_blas_thread_team_size);
        }
    });
}

bool potrf_lower(double* local_a, const int* desc, int n)
{
    auto& st = DistributedState::instance();
    try {
        configure_nested_blas_threading();
        const DescriptorGrid grid = descriptor_grid(desc);
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, descriptor_leading_dim(desc, n),
            descriptor_row_block_size(desc), slate::GridOrder::Row, grid.nprow,
            grid.npcol, st.world_comm());
        const int64_t info = slate::potrf(A, host_task_options());
        return info == 0;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_potrf] %s\n", e.what());
        }
        return false;
    }
}

bool potri_lower(double* local_a, const int* desc, int n)
{
    auto& st = DistributedState::instance();
    try {
        configure_nested_blas_threading();
        const DescriptorGrid grid = descriptor_grid(desc);
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, descriptor_leading_dim(desc, n),
            descriptor_row_block_size(desc), slate::GridOrder::Row, grid.nprow,
            grid.npcol, st.world_comm());
        slate::potri(A, host_task_options());
        return true;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_potri] %s\n", e.what());
        }
        return false;
    }
}

bool trsm_left_lower(const double* local_l, const int* desc_l, int n,
                     double* local_b, const int* desc_b, int nrhs,
                     bool transpose)
{
    auto& st = DistributedState::instance();
    try {
        configure_nested_blas_threading();
        const DescriptorGrid l_grid = descriptor_grid(desc_l);
        const DescriptorGrid b_grid = descriptor_grid(desc_b);
        auto L = slate::TriangularMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, slate::Diag::NonUnit, n,
            const_cast<double*>(local_l), descriptor_leading_dim(desc_l, n),
            descriptor_row_block_size(desc_l), slate::GridOrder::Row,
            l_grid.nprow, l_grid.npcol, st.world_comm());
        auto B = slate::Matrix<double>::fromScaLAPACK(
            n, nrhs, local_b, descriptor_leading_dim(desc_b, n),
            descriptor_row_block_size(desc_b),
            descriptor_col_block_size(desc_b), slate::GridOrder::Row,
            b_grid.nprow, b_grid.npcol, st.world_comm());
        if (transpose) {
            auto Lt = slate::transpose(L);
            slate::trsm(slate::Side::Left, 1.0, Lt, B, host_task_options());
        } else {
            slate::trsm(slate::Side::Left, 1.0, L, B, host_task_options());
        }
        ++triangular_solve_calls;
        return true;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_trsm] %s\n", e.what());
        }
        return false;
    }
}

bool heev_lower(double* local_a, const int* desc_a, int n, double* local_z,
                const int* desc_z, std::vector<double>& eigenvalues)
{
    auto& st = DistributedState::instance();
    try {
        configure_nested_blas_threading();
        const DescriptorGrid a_grid = descriptor_grid(desc_a);
        const DescriptorGrid z_grid = descriptor_grid(desc_z);
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, descriptor_leading_dim(desc_a, n),
            descriptor_row_block_size(desc_a), slate::GridOrder::Row,
            a_grid.nprow, a_grid.npcol, st.world_comm());
        auto Z = slate::Matrix<double>::fromScaLAPACK(
            n, n, local_z, descriptor_leading_dim(desc_z, n),
            descriptor_row_block_size(desc_z),
            descriptor_col_block_size(desc_z), slate::GridOrder::Row,
            z_grid.nprow, z_grid.npcol, st.world_comm());
        eigenvalues.clear();
        slate::heev(A, eigenvalues, Z, host_task_options());
        return static_cast<int>(eigenvalues.size()) == n;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_heev] %s\n", e.what());
        }
        eigenvalues.clear();
        return false;
    }
}

bool rank_block_cholesky_append_lower(double* local_a, const int* desc, int n,
                                      int cached_n)
{
    auto& st = DistributedState::instance();
    if (local_a == nullptr || desc == nullptr || cached_n <= 0 ||
        cached_n >= n) {
        return false;
    }

    try {
        configure_nested_blas_threading();
        const DescriptorGrid grid = descriptor_grid(desc);
        const int64_t lda = descriptor_leading_dim(desc, n);
        const int64_t row_nb = descriptor_row_block_size(desc);
        const int64_t col_nb = descriptor_col_block_size(desc);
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
        if (info != 0) return false;

        auto top_right = A_full.slice(0, cached_n - 1, cached_n, n - 1);
        slate::set(0.0, top_right, host_task_options());
        return true;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_append] %s\n", e.what());
        }
        return false;
    }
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
