/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * The adatom hop of CapiGpNebTest.c: a Lennard-Jones adatom between two
 * hollows of a frozen 5 x 4 layer, with the oracle reporting the adatom's
 * interaction energy.
 */
#ifndef ADATOM_BAND_H
#define ADATOM_BAND_H

#include "gpr/capi/gpr_optim_c.h"

#define ADATOM_N_FROZEN 20
#define ADATOM_N_ATOMS (ADATOM_N_FROZEN + 1)
#define ADATOM_N_COORDS (3 * ADATOM_N_ATOMS)
#define ADATOM_N_IMAGES 5

typedef struct {
    double layer[3 * ADATOM_N_FROZEN];
    double layer_energy;
    double hollow_a[3];
    double hollow_b[3];
    double initial[ADATOM_N_COORDS];
    double final_state[ADATOM_N_COORDS];
    int calls;
} adatom_band_t;

/* Lays out the layer and relaxes the adatom in both hollows. */
void adatom_band_init(adatom_band_t* band);

/* Oracles over all atoms and over the adatom alone, the layer held. Both
 * take the adatom_band_t as user_data and count their calls in it. */
void adatom_full_oracle(int n_coords, const double* x, double* e, double* g,
                        void* user_data);
void adatom_only_oracle(int n_coords, const double* x, double* e, double* g,
                        void* user_data);

/* The layer frozen and the adatom moving. NULL on failure. */
gpr_atoms_t adatom_atoms(void);

/* The library defaults, quiet, without IDPP, with the climbing image and a
 * force tolerance of 0.05. The modes without a GP get 2000 outer iterations
 * and the GP modes 150. */
gpr_neb_config_t adatom_band_config(gpr_neb_mode_t mode);

#endif
