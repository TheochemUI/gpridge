// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_C_ABI_H_
#define GPR_NEB_RGSADDLE_C_ABI_H_

#include <rgsaddle.h>

#define GPR_RGSADDLE_MIN_ABI_MINOR 88
#if RGSADDLE_ABI_MAJOR != 2 || RGSADDLE_ABI_MINOR < GPR_RGSADDLE_MIN_ABI_MINOR
#error \
    "gpridge requires rgsaddle ABI 2.88 with frozen auto-internal Sella, batched block-Lanczos HVP/surface certification, and DLPack stepping"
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
typedef rgsaddle_hessian_fn gpr_rgsaddle_hessian_fn;
typedef rgsaddle_topology_config_t gpr_rgsaddle_topology_config_t;
typedef rgsaddle_minmode_hvp_fn gpr_rgsaddle_hvp_fn;
typedef rgsaddle_minmode_hvp_batch_fn gpr_rgsaddle_hvp_batch_fn;
typedef rgsaddle_saddle_check_t gpr_rgsaddle_saddle_check_t;
typedef rgsaddle_saddle_index_t gpr_rgsaddle_saddle_index_t;
typedef rgsaddle_dlpack_copy_fn gpr_rgsaddle_dlpack_copy_fn;
typedef rgsaddle_dlpack_surface_request_t gpr_rgsaddle_dlpack_surface_request_t;
typedef rgsaddle_dlpack_surface_fn gpr_rgsaddle_dlpack_surface_fn;
typedef rgsaddle_dlpack_hvp_request_t gpr_rgsaddle_dlpack_hvp_request_t;
typedef rgsaddle_dlpack_hvp_fn gpr_rgsaddle_dlpack_hvp_fn;
typedef rgsaddle_dlpack_workspace_t gpr_rgsaddle_dlpack_workspace_t;

#endif
