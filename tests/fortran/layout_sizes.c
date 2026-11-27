/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * Sizes and last-member offsets of the C API structs, compiled by the C
 * compiler for LayoutTest.f90 to compare with its bind(C) types.
 */

#include <stddef.h>

#include "gpr/capi/gpr_optim_c.h"

_Static_assert(sizeof(gpr_model_config_t) == 120,
               "gpr_model_config_t must remain 120 bytes since ABI 1.19");
_Static_assert(offsetof(gpr_model_config_t, use_hssvd_backend) == 112,
               "use_hssvd_backend must stay at offset 112");
_Static_assert(sizeof(gpr_model_config_v15_t) == 128,
               "gpr_model_config_v15_t must remain 128 bytes");
_Static_assert(offsetof(gpr_model_config_v15_t, hyperparameter_optimizer) ==
                   120,
               "hyperparameter_optimizer must stay at offset 120");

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
    LAYOUT_PERIODIC_BAND = 9,
    LAYOUT_RFF_SELECTION = 10,
    LAYOUT_LJ_PARAMS = 11,
    LAYOUT_MARGINAL_LIKELIHOOD_REPORT = 12,
    LAYOUT_CALIBRATION_REPORT = 13,
    LAYOUT_NOISE_FLOOR = 14,
    LAYOUT_BQ_FIT_REPORT = 15,
    LAYOUT_DERIVATIVE_OPTIONS = 16,
    LAYOUT_DERIVATIVE_REPORT = 17,
    LAYOUT_HTST_OPTIONS = 18,
    LAYOUT_HTST_HALF = 19,
    LAYOUT_FES_CONFIG = 20,
    LAYOUT_FES_RATE_CONFIG = 21,
    LAYOUT_FES_RATE_REPORT = 22,
    LAYOUT_MODEL_CONFIG_V15 = 23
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
        case LAYOUT_RFF_SELECTION:
            return sizeof(gpr_rff_selection_t);
        case LAYOUT_LJ_PARAMS:
            return sizeof(gpr_lj_params_t);
        case LAYOUT_MARGINAL_LIKELIHOOD_REPORT:
            return sizeof(gpr_marginal_likelihood_report_t);
        case LAYOUT_CALIBRATION_REPORT:
            return sizeof(gpr_calibration_report_t);
        case LAYOUT_NOISE_FLOOR:
            return sizeof(gpr_noise_floor_report_t);
        case LAYOUT_BQ_FIT_REPORT:
            return sizeof(gpr_bq_fit_report_t);
        case LAYOUT_DERIVATIVE_OPTIONS:
            return sizeof(gpr_derivative_options_t);
        case LAYOUT_DERIVATIVE_REPORT:
            return sizeof(gpr_derivative_report_t);
        case LAYOUT_HTST_OPTIONS:
            return sizeof(gpr_htst_options_t);
        case LAYOUT_HTST_HALF:
            return sizeof(gpr_htst_half_t);
        case LAYOUT_FES_CONFIG:
            return sizeof(gpr_fes_config_t);
        case LAYOUT_FES_RATE_CONFIG:
            return sizeof(gpr_fes_rate_config_t);
        case LAYOUT_FES_RATE_REPORT:
            return sizeof(gpr_fes_rate_report_t);
        case LAYOUT_MODEL_CONFIG_V15:
            return sizeof(gpr_model_config_v15_t);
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
            return offsetof(gpr_model_config_t, use_hssvd_backend);
        case LAYOUT_DIMER_CONFIG:
            return offsetof(gpr_dimer_config_t, vibrational_stencil);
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
            return offsetof(gpr_local_band_config_t, vibrational_stencil);
        case LAYOUT_PERIODIC_BAND:
            return offsetof(gpr_periodic_band_config_t, convergence_norm);
        case LAYOUT_RFF_SELECTION:
            return offsetof(gpr_rff_selection_t, full_gram_bytes);
        case LAYOUT_LJ_PARAMS:
            return offsetof(gpr_lj_params_t, sigma);
        case LAYOUT_MARGINAL_LIKELIHOOD_REPORT:
            return offsetof(gpr_marginal_likelihood_report_t,
                            optimizer_iterations);
        case LAYOUT_CALIBRATION_REPORT:
            return offsetof(gpr_calibration_report_t,
                            mean_log_predictive_density);
        case LAYOUT_NOISE_FLOOR:
            return offsetof(gpr_noise_floor_report_t, certified);
        case LAYOUT_BQ_FIT_REPORT:
            return offsetof(gpr_bq_fit_report_t, failed_trials);
        case LAYOUT_DERIVATIVE_OPTIONS:
            return offsetof(gpr_derivative_options_t, variance_step);
        case LAYOUT_DERIVATIVE_REPORT:
            return offsetof(gpr_derivative_report_t, factor_appended);
        case LAYOUT_HTST_OPTIONS:
            return offsetof(gpr_htst_options_t, variance_step);
        case LAYOUT_HTST_HALF:
            return offsetof(gpr_htst_half_t, omega_scale);
        case LAYOUT_FES_CONFIG:
            return offsetof(gpr_fes_config_t, ard);
        case LAYOUT_FES_RATE_CONFIG:
            return offsetof(gpr_fes_rate_config_t, saddle_tolerance);
        case LAYOUT_FES_RATE_REPORT:
            return offsetof(gpr_fes_rate_report_t, saddle_gradient_norm);
        case LAYOUT_MODEL_CONFIG_V15:
            return offsetof(gpr_model_config_v15_t, hyperparameter_optimizer);
        default:
            return 0;
    }
}
