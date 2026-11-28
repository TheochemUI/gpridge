/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * Optional libgpr_engine curvature-session exports. They are not part
 * of the pinned rgpot engine ABI. The vendored copy of that contract
 * is rgpot_engine_c_abi.h.
 */
#pragma once

#include "rgpot_engine_c_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RGPOT_ENGINE_ERR_OUTSIDE_SUPPORT 4

/**
 * Saddle-quadratic residual-prior configuration for a learning curvature
 * engine, passed as the config blob to rgpot_engine_create.
 *
 * The engine trains a Gaussian process on the residual of the quadratic
 * expansion at the reference geometry (the saddle point), so far from
 * training data its curvature returns to the reference Hessian.
 *
 * The config buffer consists of this header followed immediately by:
 * - n_coords doubles for the reference positions x_0;
 * - n_coords doubles for the reference gradient g_0 (only when has_gradient
 *   is nonzero; otherwise g_0 = 0);
 * - n_coords * n_coords doubles for the row-major reference Hessian H_0;
 * - n_atoms ints for atomic numbers (only when has_atomic_nrs is nonzero).
 */
#define RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_MAGIC 0x47505251u /* "GPRQ" */
#define RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_VERSION 1u

/** Where fluctuation Hessians in the Hill phase come from. */
typedef enum {
    RGPOT_GPR_HILL_TRUE = 0, /**< Oracle answers deriv=2 in the Hill phase:
                                  the engine refuses Hill curvature with
                                  RGPOT_ENGINE_ERR_UNSUPPORTED and does not
                                  learn the oracle points it evaluates there */
    RGPOT_GPR_HILL_GP = 1    /**< GP mean + prior Hessian after incorporating
                                  the Hill energies and gradients */
} rgpot_engine_gpr_hill_policy;

/** Evaluation phase of a curvature learning engine. */
typedef enum {
    RGPOT_GPR_PHASE_SADDLE =
        0, /**< Saddle point: oracle answers, rows join fit */
    RGPOT_GPR_PHASE_ORBIT =
        1, /**< Orbit solve: oracle answers force, GP answers curvature */
    RGPOT_GPR_PHASE_HILL = 2,     /**< Hill determinant: follows hill_policy */
    RGPOT_GPR_PHASE_SURROGATE = 3 /**< Surrogate only: no oracle calls */
} rgpot_engine_gpr_phase;

typedef struct {
    unsigned magic;     /**< RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_MAGIC */
    unsigned version;   /**< RGPOT_ENGINE_GPR_RESIDUAL_PRIOR_VERSION */
    long n_atoms;       /**< Moving atom count when n_coords == 3 * n_atoms and
                             n_atoms >= 2, or embedded atom count
                             ceil(n_coords / 3) + 4 */
    long n_coords;      /**< Active coordinate count (0 means 3 * n_atoms) */
    int hill_policy;    /**< rgpot_engine_gpr_hill_policy */
    int has_gradient;   /**< 1 if reference gradient follows x_0, 0 for zero */
    int has_atomic_nrs; /**< 1 if n_atoms ints of atomic numbers follow H_0 */
    double reference_energy;
    /* GP model configuration (matches gpr_model_config_t fields) */
    double sigma2;
    double jitter_sigma2;
    double magn_sigma2;
    double const_sigma2;
    double prior_mu;
    double prior_nu;
    double prior_s2;
    int optim_alg;
    int max_iter;
    double tol_func;
    double tol_sol;
    int report_level;
    double tp_hyperprior_a;
    double tp_hyperprior_b;
    int use_zbl_prior_mean;
    int use_ff_prior_mean;
} RgpotEngineGprResidualPrior;

/**
 * Hint message for a curvature learning engine, passed to rgpot_engine_hint.
 *
 * For RGPOT_ENGINE_GPR_HINT_LEARN_POINTS, the struct is followed immediately
 * by n_points * n_coords doubles of positions, n_points doubles of energies,
 * and n_points * n_coords doubles of gradients (dE/dx = -force).
 *
 * RGPOT_ENGINE_GPR_HINT_SET_TRAINING takes effect at the next fit. n_points
 * is the training window: a full fit trains on the most recent n_points
 * observations, or on all of them at zero. phase 1 selects the Cholesky
 * posterior and, after the first full fit, conditions later observations on
 * the fitted hyperparameters through gpr_model_append_fixed_checked; phase 0
 * refits in full. An append needs a zero window and a Cartesian session and
 * falls back to a full fit where the posterior cannot be extended.
 */
#define RGPOT_ENGINE_GPR_HINT_MAGIC 0x47505248u /* "GPRH" */
#define RGPOT_ENGINE_GPR_HINT_VERSION 1u

typedef enum {
    RGPOT_ENGINE_GPR_HINT_INCORPORATE = 0,
    RGPOT_ENGINE_GPR_HINT_SET_PHASE = 1,
    RGPOT_ENGINE_GPR_HINT_LEARN_POINTS = 2,
    RGPOT_ENGINE_GPR_HINT_RECORD_TRUE_CALLS = 3,
    RGPOT_ENGINE_GPR_HINT_SET_TRAINING = 4
} rgpot_engine_gpr_hint_kind;

typedef struct {
    unsigned magic;   /**< RGPOT_ENGINE_GPR_HINT_MAGIC */
    unsigned version; /**< RGPOT_ENGINE_GPR_HINT_VERSION */
    int kind;         /**< rgpot_engine_gpr_hint_kind */
    int phase;        /**< rgpot_engine_gpr_phase when kind == SET_PHASE;
                           fixed-hyperparameter appends (0 or 1) when
                           kind == SET_TRAINING */
    long n_points;    /**< Point count when kind == LEARN_POINTS; training
                           window when kind == SET_TRAINING */
    long n_coords;    /**< Coordinate count when kind == LEARN_POINTS */
} RgpotEngineGprHint;

/**
 * Operation counts reported by a learning curvature engine.
 * Set struct_size = sizeof(RgpotEngineGprStats) before calling
 * rgpot_engine_gpr_stats.
 */
typedef struct {
    size_t struct_size;
    unsigned long long true_energy_calls;
    unsigned long long true_gradient_calls;
    unsigned long long true_hessian_calls;
    unsigned long long gp_hessians;
    unsigned long long gp_predictions;
    unsigned long long fits;
    unsigned long long observations;
    /** Refits that appended rows at fixed hyperparameters; fits counts the
     *  full ones. */
    unsigned long long fixed_appends;
} RgpotEngineGprStats;

/**
 * Extent-checked dense Hessian evaluation at one geometry.
 * positions_len must be at least n_dof, and hessian_len at least n_dof *
 * n_dof. n_dof is n_coords when that count is positive, otherwise
 * 3*nAtoms. A longer positions buffer does not enlarge the
 * Hessian. Returns 0 on success.
 */
RGPOT_ENGINE_API int rgpot_engine_hessian_checked(
    RgpotEnginePot *pot, long nAtoms, const double *positions,
    size_t positions_len, const int *atomicNrs, double *hessian_out,
    size_t hessian_len, const double *box);

/**
 * Extent-checked Hessian-vector product H(positions) * direction.
 * positions_len, direction_len and hv_len must each be at least n_coords (for
 * residual sessions) or 3*nAtoms.
 * When ops_out and scale_out are non-NULL, the owning implementation writes
 * the floating-point operation count and the magnitude scale used for
 * roundoff certification (ops * DBL_EPSILON * scale).
 * Returns 0 on success, RGPOT_ENGINE_ERR_OUTSIDE_SUPPORT (4) when the query
 * lies outside the trained prediction kernel support.
 */
RGPOT_ENGINE_API int rgpot_engine_hessian_action_checked(
    RgpotEnginePot *pot, long nAtoms, const double *positions,
    size_t positions_len, const int *atomicNrs, const double *direction,
    size_t direction_len, double *hv_out, size_t hv_len, const double *box,
    unsigned long long *ops_out, double *scale_out);

/**
 * Extent-checked prediction-support query at one geometry.
 * positions_len must be at least n_coords (for residual sessions) or 3*nAtoms.
 * On success, *supported_out is 1 inside the prediction kernel support and 0
 * outside it.
 */
RGPOT_ENGINE_API int rgpot_engine_prediction_supported_checked(
    RgpotEnginePot *pot, long nAtoms, const double *positions,
    size_t positions_len, const int *atomicNrs, const double *box,
    int *supported_out);

/**
 * Extent-checked posterior energy and gradient variance query at nSystems
 * geometries. positions_len and var_gradient_len must each be at least
 * nSystems * n_coords (for residual sessions) or nSystems * 3 * nAtoms, and
 * var_energy_len at least nSystems.
 * Surrogate-phase rgpot_engine_force and rgpot_engine_force_batch write this
 * energy variance into their variance slot, so a host does not treat the GP
 * as exact. Oracle phases write 0: those evaluations are the true potential.
 * The gradient variance is only available here. Returns 0 on success.
 */
RGPOT_ENGINE_API int rgpot_engine_predict_variance_checked(
    RgpotEnginePot *pot, long nSystems, long nAtoms, const double *positions,
    size_t positions_len, const int *atomicNrs, double *var_energy_out,
    size_t var_energy_len, double *var_gradient_out, size_t var_gradient_len,
    const double *boxes);

/**
 * Read the operation counters accumulated by the engine instance.
 */
RGPOT_ENGINE_API int rgpot_engine_gpr_stats(const RgpotEnginePot *pot,
                                            RgpotEngineGprStats *stats_out);

#ifdef __cplusplus
}
#endif
