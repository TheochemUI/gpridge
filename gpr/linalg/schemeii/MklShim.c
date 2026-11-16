/* SPDX-License-Identifier: MIT */
/* Copyright (c) gpridge developers */

/* A shared object whose only content is its dependency list: the MKL LP64
 * interface, sequential threading and core libraries. The CPU Scheme II
 * engine opens it with RTLD_LOCAL and looks up cblas_gemm_s8u8s32 through
 * it, so MKL's BLAS and LAPACK symbols stay out of the global scope. */
int gpr_scheme2_mkl_shim_v1(void)
{
    return 1;
}
