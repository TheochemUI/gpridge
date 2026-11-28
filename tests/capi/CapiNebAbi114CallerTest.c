/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 *
 * This translation unit intentionally sees only the frozen 1.14 C layout.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "gpr_optim_c_abi_1_14.h"

#define N_COORDS 9
#define N_INTERIOR 5

static const double reactant[N_COORDS] = {-0.5612310241546865,
                                          0.0,
                                          0.0,
                                          0.5612310241546865,
                                          0.0,
                                          0.0,
                                          -0.75,
                                          0.95,
                                          0.15};
static const double product[N_COORDS] = {-0.5612310241546865,
                                         0.0,
                                         0.0,
                                         0.5612310241546865,
                                         0.0,
                                         0.0,
                                         0.75,
                                         -0.95,
                                         0.35};
static const double sidpp_image1_atom2[3] = {-0.467124053524, 0.798253853382,
                                             0.443868271495};

_Static_assert(sizeof(gpr_neb_config_t) == 280,
               "the frozen 1.14 config must remain 280 bytes");
_Static_assert(offsetof(gpr_neb_config_t, use_ff_prior_mean) == 272,
               "the frozen 1.14 tail field moved");

static void quadratic_oracle(int n, const double* x, double* energy,
                             double* gradient, void* user_data)
{
    int i;
    int* calls = (int*)user_data;
    *energy = 0.0;
    ++*calls;
    for (i = 0; i < n; ++i) {
        *energy += x[i] * x[i];
        gradient[i] = 2.0 * x[i];
    }
}

static int run_with_padding(unsigned char pattern, double out[N_COORDS])
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    gpr_neb_t result;
    int calls = 0;

    memset((unsigned char*)&config + 276, pattern, 4);
    config.mode = GPR_NEB_STANDARD;
    config.max_outer_iter = 0;
    config.n_atoms = 3;
    config.use_idpp = 1;
    config.verbose = 0;

    result = gpr_neb_search(quadratic_oracle, &calls, reactant, product,
                            N_COORDS, N_INTERIOR, &config);
    if (!result) {
        fprintf(stderr, "padding 0x%02x failed: status=%d %s\n", pattern,
                gpr_last_status(), gpr_last_error_message());
        return 1;
    }
    if (calls != N_INTERIOR + 2 ||
        gpr_neb_result_image_positions(result, 1, out, N_COORDS) !=
            GPR_SUCCESS) {
        fprintf(stderr, "padding 0x%02x produced an invalid result\n", pattern);
        gpr_neb_result_destroy(result);
        return 1;
    }
    gpr_neb_result_destroy(result);
    return 0;
}

int main(void)
{
    double zero[N_COORDS];
    double garbage[N_COORDS];
    int k;

    if (run_with_padding(0x00, zero) || run_with_padding(0xa5, garbage))
        return 1;
    if (memcmp(zero, garbage, sizeof(zero)) != 0) {
        fputs("1.14 tail padding changed the selected initializer\n", stderr);
        return 1;
    }
    for (k = 0; k < 3; ++k) {
        if (fabs(zero[6 + k] - sidpp_image1_atom2[k]) > 1e-9) {
            fputs("1.14 caller did not receive the SIDPP default\n", stderr);
            return 1;
        }
    }
    puts("CapiNebAbi114CallerTest: padding 0x00/0xa5 ignored; SIDPP default");
    return 0;
}
