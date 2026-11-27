/* SPDX-License-Identifier: MIT
 * A local band on a one-atom bowl through the C API.
 *
 * Build against an installed library:
 *   cc capi_local_band.c $(pkg-config --cflags --libs gpr_optim) -lm
 */

#include <gpr/capi/gpr_optim_c.h>
#include <stdio.h>

static void oracle(int n_coords, const double* x, double* energy,
                   double* gradient, void* user_data)
{
    int* calls = (int*)user_data;
    int i;
    double e = 0.0;
    ++*calls;
    for (i = 0; i < n_coords; ++i) {
        e += 0.5 * x[i] * x[i];
        gradient[i] = x[i];
    }
    *energy = e;
}

int main(void)
{
    const double reactant[3] = {0.4, 0.0, 0.0};
    const double product[3] = {-0.2, 0.0, 0.0};
    gpr_neb_config_t config;
    gpr_local_band_config_t local;
    gpr_neb_report_t report;
    gpr_neb_t path;
    int calls = 0;

    if (GPR_ABI_CHECK() != GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return 1;
    }
    printf("gpr_optim %s, local band\n", gpr_version());

    config = gpr_neb_config_defaults();
    config.verbose = 0;
    config.max_outer_iter = 2;
    config.conv_tol = 1.0;
    local = gpr_local_band_config_defaults();
    local.initial_sweep = 0;
    local.inner_max = 1;
    local.refit_iters = 0;

    path = gpr_neb_search_local(oracle, &calls, NULL, NULL, reactant, product,
                                3, 1, &config, &local);
    if (!path) {
        fprintf(stderr, "local band failed (%s): %s\n",
                gpr_status_name(gpr_last_status()), gpr_last_error_message());
        return 1;
    }
    report.struct_size = sizeof report;
    if (gpr_neb_result_report(path, &report) != GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        gpr_neb_result_destroy(path);
        return 1;
    }
    printf("images %d oracle %ld certificate %ld index %d certified %d\n",
           gpr_neb_result_n_images(path), report.oracle_calls,
           report.n_certificate_calls, report.index, report.certified);
    gpr_neb_result_destroy(path);
    return report.oracle_calls >= report.oracle_calls_to_convergence +
                                      report.n_certificate_calls
               ? 0
               : 1;
}
