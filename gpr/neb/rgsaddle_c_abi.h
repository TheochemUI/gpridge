// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NEB_RGSADDLE_C_ABI_H_
#define GPR_NEB_RGSADDLE_C_ABI_H_

// Dest rgsaddle C wire (include/rgsaddle.h). Layout must match dest
// ABI major 1. The host dlopens librgsaddle; this header is the
// compile-time view of the request structs.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPR_RGSADDLE_ABI_MAJOR 1u

typedef struct {
    uint32_t major;
    uint32_t minor;
} gpr_rgsaddle_version_t;

typedef struct {
    gpr_rgsaddle_version_t version;
    uint64_t flags;
    int64_t n_images;
    int64_t n_atoms;
    const double* positions;
    double* energies;
    double* gradients;
} gpr_rgsaddle_surface_request_t;

typedef int (*gpr_rgsaddle_surface_fn)(void* user,
                                       gpr_rgsaddle_surface_request_t* req);

typedef struct {
    gpr_rgsaddle_version_t version;
    uint64_t flags;
    int32_t tangent;
    int32_t spring;
    int32_t projection;
    int32_t method;
    double spring_k;
    const double* spring_ks;
    double ci_trigger_factor;
    double ci_trigger_force;
    const double* cell;
    double force_tol;
    int32_t force_gate;
    double max_move;
    int64_t memory;
} gpr_rgsaddle_band_config_t;

typedef struct {
    gpr_rgsaddle_version_t version;
    uint64_t flags;
    int32_t status;
    int32_t reserved;
    double max_force;
    int64_t ci_index;
    int64_t iteration;
    double curvature;
    int64_t rotations;
} gpr_rgsaddle_report_t;

typedef struct {
    gpr_rgsaddle_version_t version;
    uint64_t flags;
    double delta;
    double force_tol;
    int32_t force_gate;
} gpr_rgsaddle_sella_min_config_t;

typedef struct {
    gpr_rgsaddle_version_t version;
    uint64_t flags;
    int32_t kind;
    int32_t method;
    double dr;
    double rotation_tol;
    int64_t max_rotations;
    int64_t krylov_dim;
    double force_tol;
    int32_t force_gate;
    double max_move;
} gpr_rgsaddle_minmode_config_t;

typedef struct {
    gpr_rgsaddle_version_t version;
    uint64_t flags;
    double delta;
    double force_tol;
    int32_t force_gate;
    int64_t order;
} gpr_rgsaddle_sella_saddle_config_t;

/// Restricted-step partitioned RFO for an index-one saddle. update: 0
/// Powell, 1 Bofill. mode: 0 minimize, 1 index one. A null Hessian at
/// create is estimated by finite differences with fd_dr.
typedef struct {
    gpr_rgsaddle_version_t version;
    uint64_t flags;
    int32_t update;
    int32_t mode;
    double trust_radius;
    double force_tol;
    double fd_dr;
} gpr_rgsaddle_index1_config_t;

typedef struct {
    gpr_rgsaddle_version_t version;
    double beta;
    double tolerance;
    int64_t max_iterations;
    int64_t krylov_dimension;
    int32_t eigen_kind;
} gpr_rgsaddle_kappa_config_t;

typedef struct {
    gpr_rgsaddle_version_t version;
    double kappa;
    double tangent_curvature;
    double gamma_parallel;
    double gamma_perpendicular;
    double residual;
    int64_t hessian_actions;
    int64_t tangent_dimension;
} gpr_rgsaddle_kappa_report_t;

typedef int (*gpr_rgsaddle_hessian_fn)(void* user, int64_t n_dof,
                                       const double* vector, double* action);

#ifdef __cplusplus
}
#endif

#endif
