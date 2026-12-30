// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Column-major binary64 operands. Transpose flags are zero or one. A failed
// call leaves the host output untouched and writes a terminated diagnostic.
void* gpr_training_product_create_v1(char* error, size_t capacity);
void gpr_training_product_destroy_v1(void* workspace);
int gpr_training_product_gemm_v1(void* workspace, int transpose_a,
                                 int transpose_b, int64_t m, int64_t n,
                                 int64_t k, double alpha, const double* a,
                                 int64_t lda, const double* b, int64_t ldb,
                                 double beta, double* c, int64_t ldc,
                                 char* error, size_t capacity);

// Optional certified Gram filter (rgsafemath integrations/gpridge/rgsafemath_gram.h).
// Reuses a workspace from gpr_training_product_create_v1. For a finite
// binary64 n by k column-major X (1 <= k <= 131068), writes certified
// nearest-even entries of X X^T, writes a quiet NaN for each undecided entry,
// and reports the undecided entry count across both triangles.
int rgsafemath_gram_filter_v1(void* workspace, int64_t n, int64_t k,
                              const double* x, int64_t ldx, int correction,
                              double* out, int64_t ldout, uint64_t* undecided,
                              char* error, size_t capacity);

#ifdef __cplusplus
}
#endif
