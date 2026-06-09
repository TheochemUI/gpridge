// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_LINALG_SLATEKERNELS_H_
#define GPR_LINALG_SLATEKERNELS_H_

#ifdef GPR_LINALG_SLATE

namespace gpr {
namespace linalg {
namespace slate_kernels {

constexpr int nested_blas_thread_team_size = 1;

void configure_nested_blas_threading();
bool potrf_lower(double* local_a, const int* desc, int n);
bool potri_lower(double* local_a, const int* desc, int n);

}  // namespace slate_kernels
}  // namespace linalg
}  // namespace gpr

#endif  // GPR_LINALG_SLATE

#endif  // GPR_LINALG_SLATEKERNELS_H_
