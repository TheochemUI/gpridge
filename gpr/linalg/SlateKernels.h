// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_LINALG_SLATEKERNELS_H_
#define GPR_LINALG_SLATEKERNELS_H_

#ifdef GPR_LINALG_SLATE

#include <cstddef>
#include <vector>

namespace gpr {
namespace linalg {
class DistributedState;
namespace slate_kernels {

constexpr int nested_blas_thread_team_size = 1;

const DistributedState& defaultDistributedState();
/// OpenMP task workers a SLATE kernel on state uses: the configured linear
/// algebra and kernel-block budget, capped at state's CPU share
/// (DistributedState::cpu_share) or, before initialize, at the affinity
/// mask.
int task_thread_budget(
    const DistributedState& state = defaultDistributedState());
void configure_nested_blas_threading(
    const DistributedState& state = defaultDistributedState());
bool potrf_lower(double* local_a, const int* desc, int n,
                 const DistributedState& state = defaultDistributedState());
bool potri_lower(double* local_a, const int* desc, int n,
                 const DistributedState& state = defaultDistributedState());
bool trsm_left_lower(const double* local_l, const int* desc_l, int n,
                     double* local_b, const int* desc_b, int nrhs,
                     bool transpose,
                     const DistributedState& state = defaultDistributedState());
/// @brief Replace eigenvalues only when every rank obtains all n values.
bool heev_lower(double* local_a, const int* desc_a, int n, double* local_z,
                const int* desc_z, std::vector<double>& eigenvalues,
                const DistributedState& state = defaultDistributedState());
bool rank_block_cholesky_append_lower(
    double* local_a, const int* desc, int n, int cached_n,
    const DistributedState& state = defaultDistributedState());
bool gram_lower(double* local_b, const int* desc_b, int rows, int columns,
                double* local_product, const int* desc_product,
                const DistributedState& state = defaultDistributedState());
void resetTriangularSolveCallsForTesting();
std::size_t triangularSolveCallsForTesting();

}  // namespace slate_kernels
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SLATE

#endif  // GPR_LINALG_SLATEKERNELS_H_
