// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// C ABI of libgpr_scheme2_cuda.so, the device half of the INT8 Scheme II
// engine (provider=cuda). The host computes the scale exponents; the device
// scales the operands and forms their residues with the operations of the
// CPU residue pass (SchemeII.cpp), multiplies them on INT8 tensor cores
// with INT32 accumulation, which is exact, reduces the products modulo each
// p_t and reconstructs the integer A'B' with the limb arithmetic of the CPU
// reconstruction, so every output entry has the bits of the CPU engines.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Moduli and CRT tables of one inner dimension (Context::Impl::Table).
typedef struct gpr_scheme2_cuda_table_v1 {
    int32_t count;            // moduli
    int32_t limbs;            // limbs of M and of the CRT weights
    int32_t beta_bits;        // limb width
    int64_t chunk;            // inner length of one exact INT32 product
    const uint32_t* moduli;   // count
    const double* weight;     // count * limbs, weight[t * limbs + l]
    const double* modulus;    // limbs of M
    double inverse_modulus;   // 2^-log2(M)
    const double* inverse_p;  // count, 1.0 / p_t
} gpr_scheme2_cuda_table_v1;

/// One prepared operand, element (e, l) with e < extent indexing rows of
/// op(A) or columns of op(B) and l < depth the inner dimension. Either
/// `values` (binary64 at values[l * ld + e], or values[e * ld + l] when
/// l_contiguous; residues formed on the device) or `residues` (`count`
/// blocks of extent * depth signed bytes, [l * extent + e] for row
/// operands and [e * depth + l] for column operands) is given.
typedef struct gpr_scheme2_cuda_operand_v1 {
    const double* values;
    int64_t ld;
    int32_t l_contiguous;
    const int8_t* residues;
    int64_t extent;
    int64_t depth;
    int32_t rows;              // nonzero for a row operand
    const int32_t* exponents;  // extent scale exponents
} gpr_scheme2_cuda_operand_v1;

/// Output block (row0 .. row0 + m) x (col0 .. col0 + n) of the product of
/// operands `rows` and `cols`. `values[i + j * ld]` receives the unscaled
/// product P_ij in binary64, before alpha and beta.
typedef struct gpr_scheme2_cuda_task_v1 {
    int32_t rows;
    int32_t cols;
    int64_t row0;
    int64_t m;
    int64_t col0;
    int64_t n;
    double* values;
    int64_t ld;
} gpr_scheme2_cuda_task_v1;

/// device < 0 selects the local rank modulo the visible device count.
void* gpr_scheme2_cuda_create_v1(int device, char* error, size_t capacity);
void gpr_scheme2_cuda_destroy_v1(void* engine);
/// One line naming the device.
int gpr_scheme2_cuda_describe_v1(void* engine, char* text, size_t capacity);
/// Products of every task. Operands are copied to the device once per call.
int gpr_scheme2_cuda_run_v1(void* engine,
                            const gpr_scheme2_cuda_table_v1* table,
                            const gpr_scheme2_cuda_operand_v1* operands,
                            int32_t operand_count,
                            const gpr_scheme2_cuda_task_v1* tasks,
                            int32_t task_count, char* error, size_t capacity);
/// Column-major INT32 C (m x n) = R (m x k) S (k x n) for signed INT8
/// operands, k at most 65536.
int gpr_scheme2_cuda_gemm_s8_v1(void* engine, int64_t m, int64_t n, int64_t k,
                                const int8_t* r, int64_t ldr, const int8_t* s,
                                int64_t lds, int32_t* c, int64_t ldc,
                                char* error, size_t capacity);

#ifdef __cplusplus
}
#endif
