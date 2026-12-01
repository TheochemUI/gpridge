/* SPDX-License-Identifier: MIT */
#include <gpr/capi/gpridge_c.h>
#include <math.h>
#include <stdio.h>

enum { atoms = 5, coords = 3 * atoms, images = 9 };

static void lj(long n, const double* x, const int* numbers, double* forces,
               double* energy, double* noise, const double* cell, void* data)
{
    (void)numbers;
    (void)cell;
    (void)data;
    if (noise) *noise = 0.0;
    if (gpr_potential_lj(x, (int)n, 1.0, 1.0, energy, forces) != GPR_SUCCESS) {
        *energy = NAN;
        return;
    }
    for (long i = 0; i < 3 * n; ++i)
        forces[i] = -forces[i];
}

static int run(gpr_potential_t potential, const double* reactant,
               const double* product, gpr_neb_mode_t mode, int iterations,
               const char* name, const char* filename)
{
    const int numbers[atoms] = {10, 10, 10, 10, 10};
    const double cell[9] = {0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = mode;
    config.conv_tol = 0.05;
    config.max_outer_iter = iterations;
    config.verbose = 0;
    gpr_neb_t band =
        gpr_neb_search_potential(potential, numbers, cell, reactant, product,
                                 coords, images - 2, &config);
    if (!band) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return -1;
    }
    int calls = -1;
    double energies[images];
    if (gpr_neb_result_converged(band) &&
        gpr_neb_result_n_images(band) == images &&
        gpr_neb_result_all_energies(band, energies, images) == GPR_SUCCESS) {
        const double barrier =
            energies[gpr_neb_result_max_energy_image(band)] - energies[0];
        if (fabs(barrier - 0.6232) <= 0.001) {
            FILE* output = fopen(filename, "w");
            if (output) {
                calls = gpr_neb_result_oracle_calls(band);
                for (int image = 0; image < images; ++image) {
                    double x[coords];
                    if (gpr_neb_result_image_positions(band, image, x,
                                                       coords) != GPR_SUCCESS) {
                        calls = -1;
                        break;
                    }
                    fprintf(output, "%.17g", energies[image]);
                    for (int i = 0; i < coords; ++i)
                        fprintf(output, " %.17g", x[i]);
                    fputc('\n', output);
                }
                if (fclose(output) != 0) calls = -1;
                if (calls >= 0)
                    printf("%s: barrier %.4f eV, %d oracle calls\n", name,
                           barrier, calls);
            }
        }
    }
    if (calls < 0)
        fprintf(stderr, "%s: could not write a converged band\n", name);
    gpr_neb_result_destroy(band);
    return calls;
}

int main(void)
{
    double endpoints[2][coords];
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < coords; ++i)
            if (scanf("%lf", &endpoints[j][i]) != 1) return 1;
    if (GPR_ABI_CHECK() != GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return 1;
    }
    gpr_potential_t potential = gpr_potential_from_force(lj, NULL);
    if (!potential) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return 1;
    }
    const int standard =
        run(potential, endpoints[0], endpoints[1], GPR_NEB_STANDARD, 2000,
            "standard", "standard.dat");
    const int gp = run(potential, endpoints[0], endpoints[1], GPR_NEB_GP_OIE,
                       200, "gp", "gp.dat");
    gpr_potential_destroy(potential);
    if (gp >= 0 && gp < standard) return 0;
    fprintf(stderr, "GP band did not reduce oracle calls\n");
    return 1;
}
