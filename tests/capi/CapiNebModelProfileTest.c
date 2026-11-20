/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * gpr_neb_request_model_profile on the adatom band of CapiGpNebTest.c. The
 * request reaches the GP band, where the two classic profiles make the same
 * run, and a search without a request runs the library default. The next
 * search consumes the request, whatever its mode. A value outside the
 * enumerators is refused and leaves the earlier request in place. A search
 * that rejects its arguments consumes the request as well.
 *
 * GPR_TEST_PROFILE_EXTENDED_CALLS and GPR_TEST_PROFILE_CLASSIC_CALLS are the
 * oracle calls of the GP-OIE band under the default and the classic
 * profiles, from tests/meson.build. -1 leaves a count unchecked. They are
 * counts of the reproducible linalg mode, which the test selects as
 * CapiGpNebTest.c does: there they do not move with the BLAS or LAPACK
 * build or the OpenBLAS kernel set.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "adatom_band.h"
#include "gpr/capi/gpr_optim_c.h"

static int failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s (last error: %s)\n", \
                    __FILE__, __LINE__, #cond, gpr_last_error());         \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

static void check_calls(int calls, int expected, const char* label)
{
    CHECK(calls > 0);
    if (expected >= 0 && calls != expected) {
        fprintf(stderr, "%s: %d oracle calls, expected %d\n", label, calls,
                expected);
        ++failures;
    }
}

/* Plain CI-NEB of the adatom alone: the oracle calls, or -1. */
static int plain_band(adatom_band_t* band, double* barrier)
{
    gpr_neb_config_t config = adatom_band_config(GPR_NEB_STANDARD);
    gpr_neb_t path;
    int calls;
    *barrier = 0.0;
    band->calls = 0;
    path = gpr_neb_search(adatom_only_oracle, band, band->hollow_a,
                          band->hollow_b, 3, ADATOM_N_IMAGES, &config);
    CHECK(path != NULL);
    if (!path) return -1;
    calls = band->calls;
    *barrier = gpr_neb_result_barrier(path);
    CHECK(gpr_neb_result_converged(path) == 1);
    gpr_neb_result_destroy(path);
    return calls;
}

/* GP-OIE band of the adatom: the oracle calls of a converged run near the
 * plain barrier, or -1. */
static int gp_band(adatom_band_t* band, gpr_atoms_t atoms, double plain_barrier,
                   const char* label, double* barrier)
{
    gpr_neb_config_t config = adatom_band_config(GPR_NEB_GP_OIE);
    gpr_neb_report_t report;
    gpr_neb_t gp;
    int calls;
    *barrier = 0.0;
    band->calls = 0;
    gp = gpr_neb_search_gp(adatom_full_oracle, band, atoms, NULL, band->initial,
                           band->final_state, ADATOM_N_COORDS, ADATOM_N_IMAGES,
                           &config);
    CHECK(gp != NULL);
    if (!gp) return -1;
    calls = band->calls;
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    CHECK(gpr_neb_result_report(gp, &report) == GPR_SUCCESS);
    printf("GP-OIE NEB (%s): barrier %.12f after %d oracle calls, %ld refits\n",
           label, report.barrier, calls, report.hyperparameter_refits);
    CHECK(report.converged == 1);
    CHECK(report.gp_used == 1);
    CHECK(report.callback_calls == calls);
    CHECK(fabs(report.barrier - plain_barrier) < 0.02);
    *barrier = report.barrier;
    gpr_neb_result_destroy(gp);
    return report.converged == 1 ? calls : -1;
}

/* A search that fails validation still consumes the pending request: the
 * GP band that follows runs the default profile. */
static void rejected_searches_consume_request(adatom_band_t* band,
                                              gpr_atoms_t atoms,
                                              double plain_barrier,
                                              int extended_calls,
                                              double extended)
{
    gpr_neb_config_t config = adatom_band_config(GPR_NEB_GP_OIE);
    gpr_periodic_band_config_t periodic = gpr_periodic_band_config_defaults();
    gpr_local_band_config_t local = gpr_local_band_config_defaults();
    double barrier = 0.0;
    int step;

    for (step = 0; step < 4; ++step) {
        gpr_neb_t rejected = NULL;
        CHECK(gpr_neb_request_model_profile(GPR_PROFILE_CHEMGP) == GPR_SUCCESS);
        if (step == 0) {
            rejected =
                gpr_neb_search(NULL, band, band->hollow_a, band->hollow_b, 3,
                               ADATOM_N_IMAGES, &config);
        } else if (step == 1) {
            rejected = gpr_neb_search_gp(NULL, band, atoms, NULL, band->initial,
                                         band->final_state, ADATOM_N_COORDS,
                                         ADATOM_N_IMAGES, &config);
        } else if (step == 2) {
            rejected = gpr_ocineb_search(adatom_full_oracle, band, atoms, NULL,
                                         band->initial, band->final_state,
                                         ADATOM_N_COORDS, 0, &config, NULL);
        } else {
            rejected = gpr_neb_search_periodic(
                NULL, band, atoms, NULL, band->initial, band->final_state,
                ADATOM_N_COORDS, ADATOM_N_IMAGES, &periodic, &local);
        }
        CHECK(rejected == NULL);
        if (rejected) gpr_neb_result_destroy(rejected);
        CHECK(gp_band(band, atoms, plain_barrier, "after a rejected search",
                      &barrier) == extended_calls);
        CHECK(barrier == extended);
    }
}

int main(void)
{
    adatom_band_t band;
    double plain_barrier = 0.0, barrier = 0.0;
    double extended = 0.0, chemgp = 0.0, gprd_zbl = 0.0;
    int plain_calls, extended_calls, chemgp_calls;
    gpr_atoms_t atoms;

    CHECK(GPR_ABI_CHECK() == GPR_SUCCESS);
    CHECK(gpr_set_linalg_mode("reproducible") == GPR_SUCCESS);
    CHECK(strcmp(gpr_linalg_mode(), "reproducible") == 0);
    adatom_band_init(&band);
    plain_calls = plain_band(&band, &plain_barrier);
    printf("plain CI-NEB: barrier %.4f after %d oracle calls\n", plain_barrier,
           plain_calls);
    CHECK(plain_calls > 0);

    atoms = adatom_atoms();
    CHECK(atoms != NULL);
    if (!atoms) return 1;

    /* No request runs the library default; a request for it makes the
     * same run. */
    extended_calls =
        gp_band(&band, atoms, plain_barrier, "no request", &extended);
    check_calls(extended_calls, GPR_TEST_PROFILE_EXTENDED_CALLS, "no request");
    CHECK(gpr_neb_request_model_profile(GPR_PROFILE_EXTENDED) == GPR_SUCCESS);
    CHECK(gp_band(&band, atoms, plain_barrier, "extended", &barrier) ==
          extended_calls);
    CHECK(barrier == extended);

    /* The refused values keep the CHEMGP request. CHEMGP and GPRD_ZBL are
     * one classic GP, so they make the same run, and it is not the
     * default's. */
    CHECK(gpr_neb_request_model_profile(GPR_PROFILE_CHEMGP) == GPR_SUCCESS);
    CHECK(gpr_neb_request_model_profile(99) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "model profile 99") != NULL);
    CHECK(gpr_neb_request_model_profile(-1) == GPR_ERR_INVALID_ARG);
    chemgp_calls = gp_band(&band, atoms, plain_barrier, "chemgp", &chemgp);
    check_calls(chemgp_calls, GPR_TEST_PROFILE_CLASSIC_CALLS, "chemgp");
    CHECK(gpr_neb_request_model_profile(GPR_PROFILE_GPRD_ZBL) == GPR_SUCCESS);
    CHECK(gp_band(&band, atoms, plain_barrier, "gprd_zbl", &gprd_zbl) ==
          chemgp_calls);
    CHECK(gprd_zbl == chemgp);
    CHECK(chemgp_calls != extended_calls || chemgp != extended);

    /* A band without a GP consumes the request and runs as before; the GP
     * band after it runs the default. */
    CHECK(gpr_neb_request_model_profile(GPR_PROFILE_GPRD_ZBL) == GPR_SUCCESS);
    CHECK(plain_band(&band, &barrier) == plain_calls);
    CHECK(barrier == plain_barrier);
    CHECK(gp_band(&band, atoms, plain_barrier, "after the plain band",
                  &barrier) == extended_calls);
    CHECK(barrier == extended);

    rejected_searches_consume_request(&band, atoms, plain_barrier,
                                      extended_calls, extended);

    gpr_atoms_destroy(atoms);
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    return failures ? 1 : 0;
}
