/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * The C API from a C99 translation unit: the header compiles as C, the ABI
 * check passes, runtime configuration reports errors as status codes, a
 * Muller-Brown NEB runs through a C oracle, and an oracle that fails
 * returns GPR_ERR_ORACLE instead of ending the process.
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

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

/* Muller-Brown through the library's analytic potential. */
static void mb_oracle(int n_coords, const double* x, double* e, double* g,
                      void* user_data)
{
    int* calls = (int*)user_data;
    (void)n_coords;
    if (calls) ++*calls;
    gpr_potential_muller_brown(x, e, g);
}

/* Fails every evaluation after the first `budget` calls. */
typedef struct {
    int calls;
    int budget;
} failing_state_t;

static void failing_oracle(int n_coords, const double* x, double* e, double* g,
                           void* user_data)
{
    failing_state_t* state = (failing_state_t*)user_data;
    (void)n_coords;
    gpr_potential_muller_brown(x, e, g);
    if (state->calls++ >= state->budget) *e = NAN;
}

static void test_version_and_abi(void)
{
    int major = -1, minor = -1, patch = -1;
    char expected[64];
    char buf[8];
    size_t length;

    gpr_version_components(&major, &minor, &patch);
    snprintf(expected, sizeof expected, "%d.%d.%d", major, minor, patch);
    CHECK(strcmp(expected, gpr_version()) == 0);

    CHECK(GPR_ABI_CHECK() == GPR_SUCCESS);
    gpr_abi_version(&major, &minor);
    CHECK(major == GPR_C_ABI_MAJOR);
    CHECK(minor >= GPR_C_ABI_MINOR);

    CHECK(gpr_abi_check(GPR_C_ABI_MAJOR + 1, 0) == GPR_ERR_ABI);
    CHECK(gpr_last_status() == GPR_ERR_ABI);
    CHECK(strstr(gpr_last_error(), "ABI mismatch") != NULL);
    CHECK(gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR + 1) == GPR_ERR_ABI);

    /* Truncated copy: terminated, and the full length is returned. */
    length = gpr_last_error_copy(buf, sizeof buf);
    CHECK(length == strlen(gpr_last_error()));
    CHECK(strlen(buf) == sizeof buf - 1);
    CHECK(gpr_last_error_copy(NULL, 0) == length);

    CHECK(strcmp(gpr_status_name(GPR_ERR_ORACLE), "GPR_ERR_ORACLE") == 0);
    CHECK(strcmp(gpr_status_name(12345), "GPR_ERR_UNKNOWN") == 0);
}

static void test_runtime_configuration(void)
{
    CHECK(strcmp(gpr_linalg_mode(), "reproducible") == 0);
    CHECK(gpr_set_linalg_mode("fastest") == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "fastest") != NULL);
    CHECK(gpr_set_linalg_mode(NULL) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_set_linalg_mode("library") == GPR_SUCCESS);
    CHECK(gpr_last_status() == GPR_SUCCESS);
    CHECK(strcmp(gpr_linalg_mode(), "library") == 0);
    CHECK(gpr_set_linalg_mode("reproducible") == GPR_SUCCESS);
    CHECK(strcmp(gpr_linalg_mode(), "reproducible") == 0);

    CHECK(gpr_set_linalg_threads(0) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_set_linalg_threads(1) == GPR_SUCCESS);

    CHECK(gpr_training_product_configured() == 0);
    CHECK(gpr_set_training_product("scheme2:quad") == GPR_ERR_INVALID_ARG);
    CHECK(gpr_training_product_configured() == 0);
    CHECK(gpr_set_training_product("/nonexistent/libproduct.so") ==
          GPR_ERR_UNSUPPORTED);
    CHECK(gpr_training_product_configured() == 0);
    CHECK(gpr_set_training_product("scheme2:fp64") == GPR_SUCCESS);
    CHECK(gpr_training_product_configured() == 1);
    CHECK(gpr_set_training_product("") == GPR_SUCCESS);
    CHECK(gpr_training_product_configured() == 0);

    CHECK(gpr_check_model_package("/nonexistent/model.pt2") ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_check_model_package(NULL) == GPR_ERR_INVALID_ARG);
}

static gpr_neb_config_t mb_neb_config(void)
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    config.verbose = 0;
    config.max_outer_iter = 400;
    config.conv_tol = 0.5;
    return config;
}

static void test_muller_brown_neb(void)
{
    /* Minima A and B of the Muller-Brown surface. */
    const double reactant[2] = {-0.558224, 1.441726};
    const double product[2] = {0.623499, 0.028038};
    gpr_neb_config_t config = mb_neb_config();
    int calls = 0;
    double energies[9];
    int n_total;
    gpr_neb_t result =
        gpr_neb_search(mb_oracle, &calls, reactant, product, 2, 7, &config);

    CHECK(result != NULL);
    if (!result) return;
    n_total = gpr_neb_result_n_images(result);
    CHECK(n_total == 9);
    CHECK(gpr_neb_result_converged(result) == 1);
    CHECK(gpr_neb_result_convergence_status(result) != GPR_NEB_NOT_CONVERGED);
    CHECK(calls > 0);
    CHECK(gpr_neb_result_all_energies(result, energies, 9) == GPR_SUCCESS);
    /* The path climbs the A-C saddle (-0.822, 0.624), E = -40.66, a
     * barrier of about 106 above A on a band of nine images. */
    printf("muller-brown barrier %.3f after %d oracle calls\n",
           gpr_neb_result_barrier(result), calls);
    CHECK(fabs(gpr_neb_result_barrier(result) - 106.0) < 12.0);
    gpr_neb_result_destroy(result);
}

static void test_oracle_failure(void)
{
    const double reactant[2] = {-0.558224, 1.441726};
    const double product[2] = {0.623499, 0.028038};
    gpr_neb_config_t config = mb_neb_config();
    failing_state_t state = {0, 4};
    gpr_neb_t result = gpr_neb_search(failing_oracle, &state, reactant, product,
                                      2, 7, &config);

    /* The oracle never recovers: the search returns no result, the status
     * names the oracle, and the process is still here. */
    CHECK(result == NULL);
    CHECK(gpr_last_status() == GPR_ERR_ORACLE);
    CHECK(strlen(gpr_last_error()) > 0);
    printf("oracle failure reported as %s: %s\n",
           gpr_status_name(gpr_last_status()), gpr_last_error());
    gpr_neb_result_destroy(result);
}

static void test_null_oracle_adapters(void)
{
    double energy = 0.0;
    double gradient[6];
    double xy[2] = {0.0, 0.0};
    double r[2] = {1.0, 1.0};
    double lj[6] = {0.0, 0.0, 0.0, 1.2, 0.0, 0.0};
    gpr_lj_params_t params;
    int i;

    for (i = 0; i < 6; ++i)
        gradient[i] = 0.0;
    energy = 0.0;
    gpr_oracle_lj(6, lj, &energy, gradient, NULL);
    CHECK(isnan(energy));

    energy = 0.0;
    gpr_oracle_muller_brown(2, NULL, &energy, gradient, NULL);
    CHECK(isnan(energy));
    gpr_oracle_muller_brown(2, xy, NULL, gradient, NULL);

    energy = 0.0;
    gpr_oracle_leps(2, NULL, &energy, gradient, NULL);
    CHECK(isnan(energy));
    gpr_oracle_leps(2, r, NULL, gradient, NULL);

    params.n_atoms = 2;
    params.epsilon = 1.0;
    params.sigma = 1.0;
    energy = 0.0;
    gpr_oracle_lj(6, lj, &energy, gradient, &params);
    CHECK(isfinite(energy));
    gpr_oracle_muller_brown(2, xy, &energy, gradient, NULL);
    CHECK(isfinite(energy));
    gpr_oracle_leps(2, r, &energy, gradient, NULL);
    CHECK(isfinite(energy));

    CHECK(gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR) == GPR_SUCCESS);
    energy = 0.0;
    gpr_oracle_lj(3, lj, &energy, gradient, &params);
    CHECK(isnan(energy));
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);

    CHECK(gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR) == GPR_SUCCESS);
    energy = 0.0;
    gpr_oracle_muller_brown(1, xy, &energy, gradient, NULL);
    CHECK(isnan(energy));
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);

    CHECK(gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR) == GPR_SUCCESS);
    energy = 0.0;
    gpr_oracle_leps(1, r, &energy, gradient, NULL);
    CHECK(isnan(energy));
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
}

static void test_minimize_oracle_failure(void)
{
    const double start[2] = {-0.5, 1.4};
    double x[2], e, g[2];
    int converged = -1, n_calls = -1;
    failing_state_t state = {0, 0};
    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    gpr_minimize_config_t config = gpr_minimize_config_defaults();
    config.verbose = 0;

    CHECK(atoms != NULL);
    CHECK(sizeof(gpr_minimize_config_t) == 72);
    CHECK(offsetof(gpr_minimize_config_t, seed) == 68);
    CHECK(config.n_initial_perturb == 4);
    CHECK(gpr_minimize(failing_oracle, &state, start, 2, atoms, &config, x, &e,
                       g, &converged, &n_calls) == GPR_ERR_ORACLE);
    CHECK(strstr(gpr_last_error(), "oracle") != NULL);

    CHECK(gpr_minimize_request_max_inner_steps(0) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "max_inner_steps") != NULL);

    CHECK(gpr_minimize_request_max_inner_steps(-1) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "max_inner_steps") != NULL);

    /* A rejected gpr_minimize call consumes any pending request. */
    CHECK(gpr_minimize_request_max_inner_steps(2) == GPR_SUCCESS);
    CHECK(gpr_minimize(gpr_oracle_muller_brown, NULL, start, 0, atoms, &config,
                       x, &e, g, &converged, &n_calls) == GPR_ERR_INVALID_ARG);

    CHECK(gpr_minimize_request_max_inner_steps(2) == GPR_SUCCESS);
    config.max_iter = 1;
    config.conv_tol = 1.0e-3;
    CHECK(gpr_minimize(gpr_oracle_muller_brown, NULL, start, 2, atoms, &config,
                       x, &e, g, &converged, &n_calls) == GPR_SUCCESS);
    CHECK(n_calls >= 1);
    gpr_atoms_destroy(atoms);
}

/* One outer cycle without perturbations on Muller-Brown from (-0.5, 1.4). A
 * cap of one inner surrogate step ends the cycle at the start point with the
 * single initial measurement. The default cap relaxes the surrogate and
 * measures the relaxed point as well, which has a lower energy. */
static void test_minimize_max_inner_steps_takes_effect(void)
{
    const double start[2] = {-0.5, 1.4};
    double x[2], e, g[2], e_start, g_start[2];
    int converged = -1, n_calls = -1, oracle_calls = 0;
    double e_capped;
    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    gpr_minimize_config_t config = gpr_minimize_config_defaults();
    config.verbose = 0;
    config.n_initial_perturb = 0;
    config.max_iter = 1;
    config.conv_tol = 1.0e-3;
    CHECK(atoms != NULL);
    gpr_potential_muller_brown(start, &e_start, g_start);

    CHECK(gpr_minimize_request_max_inner_steps(1) == GPR_SUCCESS);
    CHECK(gpr_minimize(mb_oracle, &oracle_calls, start, 2, atoms, &config, x,
                       &e, g, &converged, &n_calls) == GPR_SUCCESS);
    CHECK(n_calls == 1);
    CHECK(oracle_calls == 1);
    CHECK(x[0] == start[0] && x[1] == start[1]);
    CHECK(e == e_start);
    e_capped = e;

    /* The request was spent by that call: the next one runs the default. */
    oracle_calls = 0;
    CHECK(gpr_minimize(mb_oracle, &oracle_calls, start, 2, atoms, &config, x,
                       &e, g, &converged, &n_calls) == GPR_SUCCESS);
    CHECK(n_calls == 2);
    CHECK(oracle_calls == 2);
    CHECK(e < e_capped - 1.0);

    /* Asking for the library default of 200 gives the same search. */
    oracle_calls = 0;
    CHECK(gpr_minimize_request_max_inner_steps(200) == GPR_SUCCESS);
    CHECK(gpr_minimize(mb_oracle, &oracle_calls, start, 2, atoms, &config, x,
                       &e, g, &converged, &n_calls) == GPR_SUCCESS);
    CHECK(n_calls == 2);
    CHECK(e < e_capped - 1.0);
    gpr_atoms_destroy(atoms);
}

static void test_bayesian_quadrature(void)
{
    const double points[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const double values[5] = {0.0, 0.1875, 0.25, 0.1875, 0.0};
    const double noise[5] = {0.0, 1e-4, 2e-4, 1e-4, 0.0};
    const double lower = 0.0;
    const double uppers[3] = {0.25, 0.75, 1.0};
    double means[3] = {0.0, 0.0, 0.0};
    double covariance[9] = {0.0};
    double draws1[12], draws2[12];
    gpr_bq_config_t config = gpr_bq_config_defaults();
    gpr_bq_t bq;

    CHECK(config.use_prior_mean == 1);
    bq = gpr_bq_create(&config);
    CHECK(bq != NULL);
    CHECK(gpr_bq_train_checked(bq, points, 5, values, 5, noise, 5, 5, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_integrate_cumulative_checked(bq, &lower, 1, uppers, 3, 3, 1,
                                              means, 3, covariance,
                                              9) == GPR_SUCCESS);
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lower, 1, uppers, 3, 3, 1, 4,
                                           UINT64_C(0x7182), draws1,
                                           12) == GPR_SUCCESS);
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lower, 1, uppers, 3, 3, 1, 4,
                                           UINT64_C(0x7182), draws2,
                                           12) == GPR_SUCCESS);
    CHECK(memcmp(draws1, draws2, sizeof draws1) == 0);
    gpr_bq_destroy(bq);
}

int main(void)
{
    test_version_and_abi();
    test_runtime_configuration();
    test_muller_brown_neb();
    test_null_oracle_adapters();
    test_oracle_failure();
    test_minimize_oracle_failure();
    test_minimize_max_inner_steps_takes_effect();
    test_bayesian_quadrature();
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    return failures ? 1 : 0;
}
