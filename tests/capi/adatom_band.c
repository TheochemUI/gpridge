/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 */
#include "adatom_band.h"

#include <string.h>

#define NX 5
#define NY 4

/* Nearest-neighbour spacing of the layer: the LJ pair minimum. */
static const double kSpacing = 1.122462048309373;

static void system_energy(const adatom_band_t* band, const double* x, double* e,
                          double* g)
{
    gpr_potential_lj(x, ADATOM_N_ATOMS, 1.0, 1.0, e, g);
    *e -= band->layer_energy;
}

void adatom_full_oracle(int n_coords, const double* x, double* e, double* g,
                        void* user_data)
{
    adatom_band_t* band = (adatom_band_t*)user_data;
    (void)n_coords;
    ++band->calls;
    system_energy(band, x, e, g);
}

void adatom_only_oracle(int n_coords, const double* x, double* e, double* g,
                        void* user_data)
{
    adatom_band_t* band = (adatom_band_t*)user_data;
    double full[ADATOM_N_COORDS], grad[ADATOM_N_COORDS];
    (void)n_coords;
    ++band->calls;
    memcpy(full, band->layer, sizeof band->layer);
    memcpy(full + 3 * ADATOM_N_FROZEN, x, 3 * sizeof(double));
    system_energy(band, full, e, grad);
    memcpy(g, grad + 3 * ADATOM_N_FROZEN, 3 * sizeof(double));
}

static void relax_adatom(const adatom_band_t* band, double* adatom)
{
    double full[ADATOM_N_COORDS], grad[ADATOM_N_COORDS], e;
    int it, k;
    memcpy(full, band->layer, sizeof band->layer);
    for (it = 0; it < 40000; ++it) {
        double norm = 0.0;
        memcpy(full + 3 * ADATOM_N_FROZEN, adatom, 3 * sizeof(double));
        system_energy(band, full, &e, grad);
        for (k = 0; k < 3; ++k) {
            norm +=
                grad[3 * ADATOM_N_FROZEN + k] * grad[3 * ADATOM_N_FROZEN + k];
            adatom[k] -= 0.004 * grad[3 * ADATOM_N_FROZEN + k];
        }
        if (norm < 1e-20) break;
    }
}

void adatom_band_init(adatom_band_t* band)
{
    double grad[3 * ADATOM_N_FROZEN];
    int i, j;
    memset(band, 0, sizeof *band);
    for (j = 0; j < NY; ++j)
        for (i = 0; i < NX; ++i) {
            double* p = band->layer + 3 * (j * NX + i);
            p[0] = i * kSpacing;
            p[1] = j * kSpacing;
            p[2] = 0.0;
        }
    gpr_potential_lj(band->layer, ADATOM_N_FROZEN, 1.0, 1.0,
                     &band->layer_energy, grad);
    band->hollow_a[0] = 1.5 * kSpacing;
    band->hollow_a[1] = 1.5 * kSpacing;
    band->hollow_a[2] = 0.8;
    relax_adatom(band, band->hollow_a);
    band->hollow_b[0] = 4.0 * kSpacing - band->hollow_a[0];
    band->hollow_b[1] = band->hollow_a[1];
    band->hollow_b[2] = band->hollow_a[2];
    memcpy(band->initial, band->layer, sizeof band->layer);
    memcpy(band->final_state, band->layer, sizeof band->layer);
    memcpy(band->initial + 3 * ADATOM_N_FROZEN, band->hollow_a,
           sizeof band->hollow_a);
    memcpy(band->final_state + 3 * ADATOM_N_FROZEN, band->hollow_b,
           sizeof band->hollow_b);
}

gpr_atoms_t adatom_atoms(void)
{
    int is_frozen[ADATOM_N_ATOMS];
    gpr_atoms_config_t config = gpr_atoms_config_defaults();
    int i;
    for (i = 0; i < ADATOM_N_ATOMS; ++i)
        is_frozen[i] = i < ADATOM_N_FROZEN ? 1 : 0;
    config.n_atoms_total = ADATOM_N_ATOMS;
    config.is_frozen = is_frozen;
    return gpr_atoms_create(&config);
}

gpr_neb_config_t adatom_band_config(gpr_neb_mode_t mode)
{
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = mode;
    config.verbose = 0;
    config.use_idpp = 0;
    config.climbing_image = 1;
    config.conv_tol = 0.05;
    config.max_outer_iter =
        mode == GPR_NEB_STANDARD || mode == GPR_NEB_AIE || mode == GPR_NEB_OIE
            ? 2000
            : 150;
    return config;
}
