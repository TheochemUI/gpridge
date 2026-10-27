/* SPDX-License-Identifier: MIT
 * A nudged elastic band on the Muller-Brown surface through the C API.
 *
 * Build against an installed library:
 *   cc capi_neb_muller_brown.c $(pkg-config --cflags --libs gpr_optim) -lm
 */

#include <gpr/capi/gpr_optim_c.h>
#include <stdio.h>

/* The oracle: energy and gradient at x. A failed evaluation would write a
 * non-finite energy; the search then rejects that trial. */
static void oracle(int n_coords, const double* x, double* energy,
                   double* gradient, void* user_data)
{
    int* calls = (int*)user_data;
    (void)n_coords;
    ++*calls;
    gpr_potential_muller_brown(x, energy, gradient);
}

int main(void)
{
    const double reactant[2] = {-0.558224, 1.441726};
    const double product[2] = {0.623499, 0.028038};
    double energies[9];
    int calls = 0;
    int i;
    gpr_neb_config_t config;
    gpr_neb_t path;

    if (GPR_ABI_CHECK() != GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error());
        return 1;
    }
    printf("gpr_optim %s, linear algebra: %s (%s)\n", gpr_version(),
           gpr_backend_name(), gpr_linalg_mode());

    config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_STANDARD;
    config.verbose = 0;
    config.max_outer_iter = 400;
    config.conv_tol = 0.5;

    path = gpr_neb_search(oracle, &calls, reactant, product, 2, 7, &config);
    if (!path) {
        fprintf(stderr, "NEB failed (%s): %s\n",
                gpr_status_name(gpr_last_status()), gpr_last_error());
        return 1;
    }
    gpr_neb_result_all_energies(path, energies, 9);
    for (i = 0; i < gpr_neb_result_n_images(path); ++i)
        printf("image %d  E = %9.3f\n", i, energies[i]);
    printf("converged %d after %d oracle calls, barrier %.2f\n",
           gpr_neb_result_converged(path), calls, gpr_neb_result_barrier(path));
    gpr_neb_result_destroy(path);
    return 0;
}
