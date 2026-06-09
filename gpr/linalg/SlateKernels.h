// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_LINALG_SLATEKERNELS_H_
#define GPR_LINALG_SLATEKERNELS_H_

#ifdef GPR_LINALG_SLATE

#include <algorithm>
#include <cstdio>
#include <dlfcn.h>
#include <exception>
#include <mutex>

#include <slate/slate.hh>

#include "ScalapackState.h"

namespace gpr {
namespace linalg {
namespace slate_kernels {

constexpr int nested_blas_thread_team_size = 1;

inline void configure_nested_blas_threading()
{
    static std::once_flag once;
    std::call_once(once, [] {
        using SetOpenMpInt = void (*)(int);
        if (auto* symbol = dlsym(RTLD_DEFAULT, "omp_set_dynamic");
            symbol != nullptr) {
            auto set_dynamic = reinterpret_cast<SetOpenMpInt>(symbol);
            set_dynamic(0);
        }
        if (auto* symbol = dlsym(RTLD_DEFAULT, "omp_set_num_threads");
            symbol != nullptr) {
            auto set_threads = reinterpret_cast<SetOpenMpInt>(symbol);
            set_threads(nested_blas_thread_team_size);
        }

        using SetThreads = void (*)(int);
        auto* symbol = dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
        if (symbol != nullptr) {
            auto set_threads = reinterpret_cast<SetThreads>(symbol);
            set_threads(nested_blas_thread_team_size);
        }
    });
}

inline int descriptor_block_size(const int* desc)
{
    return desc != nullptr && desc[4] > 0 ? desc[4]
                                          : ScalapackState::instance().block_size();
}

inline int descriptor_leading_dim(const int* desc, int n)
{
    return desc != nullptr && desc[8] > 0
               ? desc[8]
               : std::max(1, ScalapackState::instance().local_rows(n));
}

inline slate::Options host_task_options()
{
    return {
        {slate::Option::Target, slate::Target::HostTask},
    };
}

inline bool potrf_lower(double* local_a, const int* desc, int n)
{
    auto& st = ScalapackState::instance();
    try {
        configure_nested_blas_threading();
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, descriptor_leading_dim(desc, n),
            descriptor_block_size(desc), slate::GridOrder::Row, st.nprow(),
            st.npcol(), st.world_comm());
        const int64_t info = slate::potrf(A, host_task_options());
        return info == 0;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_potrf] %s\n", e.what());
        }
        return false;
    }
}

inline bool potri_lower(double* local_a, const int* desc, int n)
{
    auto& st = ScalapackState::instance();
    try {
        configure_nested_blas_threading();
        auto A = slate::HermitianMatrix<double>::fromScaLAPACK(
            slate::Uplo::Lower, n, local_a, descriptor_leading_dim(desc, n),
            descriptor_block_size(desc), slate::GridOrder::Row, st.nprow(),
            st.npcol(), st.world_comm());
        slate::potri(A, host_task_options());
        return true;
    } catch (const std::exception& e) {
        if (st.is_root()) {
            std::fprintf(stderr, "[gpr::linalg::slate_potri] %s\n", e.what());
        }
        return false;
    }
}

}  // namespace slate_kernels
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SLATE

#endif  // GPR_LINALG_SLATEKERNELS_H_
