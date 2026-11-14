/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 Theochem @ Haskoli Islands
 * See LICENSE for details.
 *
 * Sizes and last-member offsets of the C API structs, compiled by the C
 * compiler for LayoutTest.f90 to compare with its bind(C) types.
 */

#include <stddef.h>

#include "gpr/capi/gpr_optim_c.h"

enum {
    LAYOUT_ATOMS_CONFIG = 0,
    LAYOUT_MODEL_CONFIG = 1,
    LAYOUT_DIMER_CONFIG = 2,
    LAYOUT_NEB_CONFIG = 3,
    LAYOUT_MINIMIZE_CONFIG = 4,
    LAYOUT_DIMER_REPORT = 5,
    LAYOUT_NEB_REPORT = 6,
    LAYOUT_OCINEB_CONFIG = 7,
    LAYOUT_LOCAL_BAND = 8,
    LAYOUT_PERIODIC_BAND = 9
};

size_t gpr_layout_sizeof(int which);
size_t gpr_layout_last_offset(int which);

size_t gpr_layout_sizeof(int which)
{
    switch (which) {
        case LAYOUT_ATOMS_CONFIG:
            return sizeof(gpr_atoms_config_t);
        case LAYOUT_MODEL_CONFIG:
            return sizeof(gpr_model_config_t);
        case LAYOUT_DIMER_CONFIG:
            return sizeof(gpr_dimer_config_t);
        case LAYOUT_NEB_CONFIG:
            return sizeof(gpr_neb_config_t);
        case LAYOUT_MINIMIZE_CONFIG:
            return sizeof(gpr_minimize_config_t);
        case LAYOUT_DIMER_REPORT:
            return sizeof(gpr_dimer_report_t);
        case LAYOUT_NEB_REPORT:
            return sizeof(gpr_neb_report_t);
        case LAYOUT_OCINEB_CONFIG:
            return sizeof(gpr_ocineb_config_t);
        case LAYOUT_LOCAL_BAND:
            return sizeof(gpr_local_band_config_t);
        case LAYOUT_PERIODIC_BAND:
            return sizeof(gpr_periodic_band_config_t);
        default:
            return 0;
    }
}

size_t gpr_layout_last_offset(int which)
{
    switch (which) {
        case LAYOUT_ATOMS_CONFIG:
            return offsetof(gpr_atoms_config_t, actdist_fro);
        case LAYOUT_MODEL_CONFIG:
            return offsetof(gpr_model_config_t, use_ff_prior_mean);
        case LAYOUT_DIMER_CONFIG:
            return offsetof(gpr_dimer_config_t, use_ff_prior_mean);
        case LAYOUT_NEB_CONFIG:
            return offsetof(gpr_neb_config_t, use_ff_prior_mean);
        case LAYOUT_MINIMIZE_CONFIG:
            return offsetof(gpr_minimize_config_t, seed);
        case LAYOUT_DIMER_REPORT:
            return offsetof(gpr_dimer_report_t, certified);
        case LAYOUT_NEB_REPORT:
            return offsetof(gpr_neb_report_t, n_certificate_calls);
        case LAYOUT_OCINEB_CONFIG:
            return offsetof(gpr_ocineb_config_t, max_burst_displacement);
        case LAYOUT_LOCAL_BAND:
            return offsetof(gpr_local_band_config_t, certificate_step);
        case LAYOUT_PERIODIC_BAND:
            return offsetof(gpr_periodic_band_config_t, convergence_norm);
        default:
            return 0;
    }
}
