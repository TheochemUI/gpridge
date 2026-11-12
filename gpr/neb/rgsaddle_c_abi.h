// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_C_ABI_H_
#define GPR_NEB_RGSADDLE_C_ABI_H_

#include <rgsaddle.h>

#if RGSADDLE_ABI_MAJOR != 1 || RGSADDLE_ABI_MINOR < 15
#error "gpr_optim requires the main rgsaddle C header from ABI 1.15 or later"
#endif

// Compatibility names share the runtime's public types and declarations.
#define GPR_RGSADDLE_ABI_MAJOR RGSADDLE_ABI_MAJOR

typedef rgsaddle_version_t gpr_rgsaddle_version_t;
typedef rgsaddle_surface_request_t gpr_rgsaddle_surface_request_t;
typedef rgsaddle_surface_fn gpr_rgsaddle_surface_fn;
typedef rgsaddle_band_config_t gpr_rgsaddle_band_config_t;
typedef rgsaddle_report_t gpr_rgsaddle_report_t;
typedef rgsaddle_sella_min_config_t gpr_rgsaddle_sella_min_config_t;
typedef rgsaddle_minmode_config_t gpr_rgsaddle_minmode_config_t;
typedef rgsaddle_sella_saddle_config_t gpr_rgsaddle_sella_saddle_config_t;
typedef rgsaddle_index1_config_t gpr_rgsaddle_index1_config_t;
typedef rgsaddle_kappa_config_t gpr_rgsaddle_kappa_config_t;
typedef rgsaddle_kappa_report_t gpr_rgsaddle_kappa_report_t;
typedef rgsaddle_armijo_config_t gpr_rgsaddle_armijo_config_t;
typedef rgsaddle_armijo_report_t gpr_rgsaddle_armijo_report_t;
typedef rgsaddle_hessian_fn gpr_rgsaddle_hessian_fn;

#endif
