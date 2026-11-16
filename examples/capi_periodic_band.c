/* SPDX-License-Identifier: MIT
 * A periodic local band through the C API: one atom slides across a
 * frozen neighbour in an orthorhombic cell. The search itself does not
 * certify; the report's certificate fields stay at zero unless
 * gpr_neb_request_index_certificate was called first.
 *
 * Build against an installed library:
 *   cc capi_periodic_band.c $(pkg-config --cflags --libs gpr_optim) -lm
 */

#include <gpr/capi/gpr_optim_c.h>

#include <stdio.h>

#define N_ATOMS 2
#define N_COORDS (3 * N_ATOMS)
#define N_IMAGES 3

/* Not the 25 A vacuum box the library treats as isolated. */
static const double kCell[9] = {8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0};

/* A bowl. The cell is the band's periodic cell; this oracle is the same
 * quadratic the local-band example uses, so the two languages agree. */
static void oracle(int n_coords, const double* x, double* energy,
                   double* gradient, void* user_data)
{
    int i;
    double e = 0.0;
    (void)user_data;
    for (i = 0; i < n_coords; ++i) {
        e += 0.5 * x[i] * x[i];
        gradient[i] = x[i];
    }
    *energy = e;
}

int main(void)
{
    /* The second atom is fixed. The first slides from one side of it to
     * the other, through the periodic cell. */
    const double reactant[N_COORDS] = {0.4, 0.0, 0.0, 0.2, 0.0, 0.0};
    const double product[N_COORDS] = {-0.3, 0.0, 0.0, 0.2, 0.0, 0.0};
    const int frozen[N_ATOMS] = {0, 1};
    const int numbers[N_ATOMS] = {1, 1};
    gpr_atoms_config_t atoms_cfg;
    gpr_atoms_t atoms;
    gpr_periodic_band_config_t band;
    gpr_neb_report_t report;
    gpr_neb_t path;
    double energies[N_IMAGES + 2];
    double image[N_COORDS];
    int i;

    if (GPR_ABI_CHECK() != GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return 1;
    }
    printf("gpr_optim %s, periodic band\n", gpr_version());

    atoms_cfg = gpr_atoms_config_defaults();
    atoms_cfg.n_atoms_total = N_ATOMS;
    atoms_cfg.is_frozen = frozen;
    atoms_cfg.atomic_nrs = numbers;
    atoms = gpr_atoms_create(&atoms_cfg);
    if (!atoms) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return 1;
    }

    band = gpr_periodic_band_config_defaults();
    band.verbose = 0;
    band.fmax = 0.05;
    band.steps = 40;
    band.convergence_norm = GPR_NORM_L2;

    path = gpr_neb_search_periodic(oracle, NULL, atoms, kCell, reactant, product,
                                   N_COORDS, N_IMAGES, &band, NULL);
    if (!path) {
        fprintf(stderr, "periodic band failed (%s): %s\n",
                gpr_status_name(gpr_last_status()), gpr_last_error_message());
        gpr_atoms_destroy(atoms);
        return 1;
    }
    report.struct_size = sizeof report;
    if (gpr_neb_result_report(path, &report) != GPR_SUCCESS ||
        gpr_neb_result_all_energies(path, energies, N_IMAGES + 2) !=
            GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        gpr_neb_result_destroy(path);
        gpr_atoms_destroy(atoms);
        return 1;
    }
    for (i = 0; i < gpr_neb_result_n_images(path); ++i) {
        printf("image %d  E = %9.4f\n", i, energies[i]);
        if (gpr_neb_result_image_positions(path, i, image, N_COORDS) !=
            GPR_SUCCESS) {
            fprintf(stderr, "%s\n", gpr_last_error_message());
            gpr_neb_result_destroy(path);
            gpr_atoms_destroy(atoms);
            return 1;
        }
        /* The frozen atom stays on the reactant. */
        if (image[3] != product[3] || image[4] != product[4] ||
            image[5] != product[5]) {
            fprintf(stderr, "frozen atom moved on image %d\n", i);
            gpr_neb_result_destroy(path);
            gpr_atoms_destroy(atoms);
            return 1;
        }
    }
    printf("converged %d oracle %ld certificate %ld index %d certified %d "
           "barrier %.4f\n",
           gpr_neb_result_converged(path), report.oracle_calls,
           report.n_certificate_calls, report.index, report.certified,
           report.barrier);
    gpr_neb_result_destroy(path);
    gpr_atoms_destroy(atoms);
    /* The search was not asked to certify. */
    return report.n_certificate_calls == 0 && report.certified == 0 ? 0 : 1;
}
