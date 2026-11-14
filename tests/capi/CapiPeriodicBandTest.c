/* SPDX-License-Identifier: MIT
 * The periodic local band through the C API, on the heptamer pair the
 * Python test runs. Counts, energies and the barrier match that path.
 */

#include "periodic_case.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpr/capi/gpr_optim_c.h"

static int failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s (last error: %s)\n", \
                    __FILE__, __LINE__, #cond, gpr_last_error_message()); \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

/* The Python test's reading of this heptamer pair. */
static const int kAtoms = 343;
static const int kFixed = 168;
static const int kImages = 8;
static const double kFmax = 0.01;
static const int kSteps = 400;

#ifndef PERIODIC_INPUTS
#define PERIODIC_INPUTS "paper/jcim/records/periodic/inputs/heptamer"
#endif

int main(void)
{
    periodic_system_t system;
    gpr_atoms_config_t atoms_cfg;
    gpr_atoms_t atoms;
    gpr_periodic_band_config_t band;
    gpr_local_band_config_t local;
    gpr_neb_report_t report;
    gpr_neb_t path;
    double energies[kImages + 2];
    double* image = NULL;
    char why[256];
    int i, fixed_moved;

    if (gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR) != GPR_SUCCESS) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        return 1;
    }
    band = gpr_periodic_band_config_defaults();
    CHECK(band.fmax == 0.05);
    CHECK(band.steps == 1000);
    CHECK(band.max_move == 0.2);
    CHECK(band.spring_constant == 5.0);
    CHECK(band.climb == 1);
    CHECK(band.initial == GPR_PERIODIC_BAND_LINEAR);
    CHECK(band.verbose == 0);
    CHECK(band.convergence_norm == -1);
    local = gpr_local_band_config_defaults();
    CHECK(local.window == 16);
    CHECK(local.phase == 1);
    CHECK(local.force_stop_certificate == 0);

    CHECK(periodic_pair_is_at_minimum());
    CHECK(periodic_system_load(PERIODIC_INPUTS, &system) == 0);
    CHECK(system.n_atoms == kAtoms);
    CHECK(system.n_fixed == kFixed);
    if (system.n_atoms != kAtoms) {
        periodic_system_free(&system);
        return 1;
    }

    atoms_cfg = gpr_atoms_config_defaults();
    atoms_cfg.n_atoms_total = system.n_atoms;
    atoms_cfg.is_frozen = system.is_fixed;
    atoms_cfg.atomic_nrs = system.atomic_numbers;
    atoms = gpr_atoms_create(&atoms_cfg);
    CHECK(atoms != NULL);
    CHECK(gpr_atoms_n_moving(atoms) == kAtoms - kFixed);

    band.fmax = kFmax;
    band.steps = kSteps;
    band.convergence_norm = GPR_NORM_L2;
    band.verbose = 0;
    path = gpr_neb_search_periodic(periodic_morse, system.cell, atoms,
                                   system.cell, system.reactant, system.product,
                                   3 * system.n_atoms, kImages, &band, &local);
    CHECK(path != NULL);
    if (!path) {
        fprintf(stderr, "%s\n", gpr_last_error_message());
        periodic_system_free(&system);
        return 1;
    }
    CHECK(gpr_neb_result_converged(path) == 1);
    CHECK(gpr_neb_result_n_images(path) == kImages + 2);
    report.struct_size = sizeof report;
    CHECK(gpr_neb_result_report(path, &report) == GPR_SUCCESS);
    CHECK(report.certified == 0);
    CHECK(report.n_certificate_calls == 0);
    CHECK(gpr_neb_result_all_energies(path, energies, kImages + 2) ==
          GPR_SUCCESS);

    image = (double*)malloc((size_t)(3 * system.n_atoms) * sizeof(double));
    CHECK(image != NULL);
    fixed_moved = 0;
    for (i = 0; i < gpr_neb_result_n_images(path); ++i) {
        int atom;
        CHECK(gpr_neb_result_image_positions(path, i, image,
                                             3 * system.n_atoms) == GPR_SUCCESS);
        for (atom = 0; atom < system.n_atoms; ++atom) {
            if (!system.is_fixed[atom]) continue;
            if (image[3 * atom] != system.reactant[3 * atom] ||
                image[3 * atom + 1] != system.reactant[3 * atom + 1] ||
                image[3 * atom + 2] != system.reactant[3 * atom + 2])
                fixed_moved = 1;
        }
    }
    CHECK(fixed_moved == 0);

    if (periodic_matches_python(energies, gpr_neb_result_n_images(path),
                                gpr_neb_result_barrier(path),
                                gpr_neb_result_oracle_calls(path),
                                gpr_neb_result_max_energy_image(path), why,
                                (int)sizeof why) != 0) {
        fprintf(stderr, "python path: %s\n", why);
        fprintf(stderr, "calls %d barrier %.12g image %d\n",
                gpr_neb_result_oracle_calls(path), gpr_neb_result_barrier(path),
                gpr_neb_result_max_energy_image(path));
        for (i = 0; i < gpr_neb_result_n_images(path); ++i)
            fprintf(stderr, "E %d %.12g\n", i, energies[i]);
        ++failures;
    }

    gpr_neb_result_destroy(path);
    gpr_atoms_destroy(atoms);
    free(image);
    periodic_system_free(&system);
    return failures == 0 ? 0 : 1;
}
