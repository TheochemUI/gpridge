/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * Product of an ARD squared exponential and an ARD Matern 5/2 kernel,
 * checked against the SymPy reference in
 * scripts/derive_composed_kernel_blocks.py.
 */

#include <math.h>
#include <stdio.h>

#include "gpr/capi/gpr_optim_c.h"

int main(void)
{
    const double lengths[2] = {0.8, 1.1};
    const double left[2] = {0.3, -0.2};
    const double right[2] = {-0.1, 0.4};
    double value = 0.0;
    gpr_kernel_t squared;
    gpr_kernel_t matern;
    gpr_kernel_t product;
    int status;

    if (gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR) != GPR_SUCCESS) {
        fprintf(stderr, "abi: %s\n", gpr_last_error());
        return 1;
    }
    squared = gpr_kernel_squared_exponential(lengths, 2, 1.3);
    matern = gpr_kernel_matern52(lengths, 2, 0.7);
    product = gpr_kernel_product(squared, matern);
    if (!squared || !matern || !product) {
        fprintf(stderr, "kernel: %s\n", gpr_last_error());
        return 1;
    }
    status = gpr_kernel_covariance_checked(product, left, 2, 1, right, 2, 1, 2,
                                           -1, -1, &value, 1);
    gpr_kernel_destroy(product);
    gpr_kernel_destroy(matern);
    gpr_kernel_destroy(squared);
    if (status != GPR_SUCCESS) {
        fprintf(stderr, "covariance: %s\n", gpr_last_error());
        return 1;
    }
    printf("gpr_optim %s, product energy %.17g\n", gpr_version(), value);
    if (!(fabs(value - 0.47194768569433471) < 1e-12)) {
        fprintf(stderr, "product energy disagreed with the SymPy reference\n");
        return 1;
    }
    return 0;
}
