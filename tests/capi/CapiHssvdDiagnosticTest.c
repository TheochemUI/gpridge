/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * The one-shot [hssvd] line a trained model writes to stderr. The dual-kernel
 * basis keeps no Mercer modes, so the line has to state the retained rank
 * against the observation count instead of printing a mode count of 0 that
 * reads as a rank-0 basis.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpr/capi/gpr_optim_c.h"

#define N_OBS 5
#define N_COORDS 6
#define CAPTURE "capi_hssvd_diagnostic.stderr"

static int failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            printf("%s:%d: check failed: %s (last error: %s)\n", __FILE__, \
                   __LINE__, #cond, gpr_last_error());                     \
            ++failures;                                                    \
        }                                                                  \
    } while (0)

int main(void)
{
    double R[N_OBS * N_COORDS], E[N_OBS], G[N_OBS * N_COORDS];
    char line[512] = "";
    gpr_atoms_t atoms;
    gpr_model_t model;
    gpr_model_config_t config = gpr_model_config_defaults();
    FILE* capture;
    int rank = -1;
    long nobs = -1;
    double cond = -1.0;
    int i;

    CHECK(GPR_ABI_CHECK() == GPR_SUCCESS);
    for (i = 0; i < N_OBS; ++i) {
        double* x = R + i * N_COORDS;
        memset(x, 0, N_COORDS * sizeof(double));
        x[3] = 1.0 + 0.15 * i;
        x[4] = 0.05 * i;
        CHECK(gpr_potential_lj(x, 2, 1.0, 1.0, &E[i], G + i * N_COORDS) ==
              GPR_SUCCESS);
    }
    atoms = gpr_atoms_create_simple(2);
    model = gpr_model_create(GPR_MODEL_GP);
    CHECK(atoms != NULL && model != NULL);
    if (!atoms || !model) return 1;
    CHECK(gpr_model_init(model, &config, atoms) == GPR_SUCCESS);

    if (!freopen(CAPTURE, "w", stderr)) {
        printf("cannot redirect stderr to %s\n", CAPTURE);
        return 1;
    }
    CHECK(gpr_model_train(model, R, E, G, N_OBS, N_COORDS) == GPR_SUCCESS);
    fflush(stderr);

    capture = fopen(CAPTURE, "r");
    CHECK(capture != NULL);
    if (capture) {
        char buffer[512];
        while (fgets(buffer, sizeof buffer, capture)) {
            if (strncmp(buffer, "[hssvd]", 7) == 0) {
                strcpy(line, buffer);
                break;
            }
        }
        fclose(capture);
    }
    remove(CAPTURE);
    printf("diagnostic: %s", line[0] ? line : "(none)\n");

    CHECK(sscanf(line, "[hssvd] dual-kernel rank=%d of nobs=%ld cond(Psi)=%lf",
                 &rank, &nobs, &cond) == 3);
    CHECK(nobs == (long)N_OBS * (N_COORDS + 1));
    CHECK(rank > 0 && rank <= nobs);
    CHECK(cond == 1.0);
    CHECK(strstr(line, "/0") == NULL);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
    if (failures) printf("%d checks failed\n", failures);
    return failures ? 1 : 0;
}
