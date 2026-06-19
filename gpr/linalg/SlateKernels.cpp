// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "SlateKernels.h"

#ifdef GPR_LINALG_SLATE

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <dlfcn.h>
#include <exception>
#include <mutex>

#include <omp.h>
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
    return desc != nullptr && desc[5] > 0
               ? desc[5]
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

slate::Options host_task_options()
{
    return {
        {slate::Option::Target, slate::Target::HostTask},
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
            descriptor_row_block_size(desc), slate::GridOrder::Row,
            grid.nprow, grid.npcol, st.world_comm());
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
            descriptor_row_block_size(desc), slate::GridOrder::Row,
            grid.nprow, grid.npcol, st.world_comm());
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
            const_cast<double*>(local_l),
            descriptor_leading_dim(desc_l, n), descriptor_row_block_size(desc_l),
            slate::GridOrder::Row, l_grid.nprow, l_grid.npcol,
            st.world_comm());
        auto B = slate::Matrix<double>::fromScaLAPACK(
            n, nrhs, local_b, descriptor_leading_dim(desc_b, n),
            descriptor_row_block_size(desc_b), descriptor_col_block_size(desc_b),
            slate::GridOrder::Row, b_grid.nprow, b_grid.npcol,
            st.world_comm());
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
