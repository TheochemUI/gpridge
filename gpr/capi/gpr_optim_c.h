/* SPDX-License-Identifier: MIT
 * Copyright (c) 2022 Theochem @ Haskoli Islands
 *
 * C API for gpr_optim: enables Fortran interop via iso_c_binding.
 *
 * All functions use flat arrays (double*) and opaque handles (void*).
 * Memory ownership follows C conventions: caller allocates output arrays,
 * library manages internal state via create/destroy pairs.
 */

#ifndef GPR_OPTIM_C_H
#define GPR_OPTIM_C_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle types */
typedef void* gpr_model_t;
typedef void* gpr_tp_model_t;

/* --- GP Model --- */

/* Create a new GP model. Returns opaque handle. */
gpr_model_t gpr_create(void);

/* Destroy a GP model and free resources. */
void gpr_destroy(gpr_model_t model);

/* Initialize the GP model.
 * n_moving: number of moving atoms
 * n_pairtype: number of pair types
 * jitter: diagonal regularization
 * max_iter: SCG iterations
 */
void gpr_initialize(gpr_model_t model, int n_moving, int n_pairtype,
                    double jitter, int max_iter);

/* Train the GP on observations.
 * R: positions, shape (n_obs, 3*n_atoms), row-major
 * E: energies, shape (n_obs,)
 * G: gradients, shape (n_obs, 3*n_atoms), row-major
 * n_obs: number of observations
 * n_coords: 3 * n_atoms
 */
void gpr_train(gpr_model_t model, const double* R, const double* E,
               const double* G, int n_obs, int n_coords);

/* Predict energy and gradient at a single point.
 * R_query: positions, shape (3*n_atoms,)
 * E_out: predicted energy (scalar, written by library)
 * G_out: predicted gradient, shape (3*n_atoms,), written by library
 */
void gpr_predict(gpr_model_t model, const double* R_query,
                 double* E_out, double* G_out, int n_coords);

/* Predict variance at a single point.
 * R_query: positions, shape (3*n_atoms,)
 * var_E_out: energy variance (scalar)
 * var_G_out: gradient variance, shape (3*n_atoms,)
 */
void gpr_predict_variance(gpr_model_t model, const double* R_query,
                          double* var_E_out, double* var_G_out, int n_coords);

/* --- T-Process Model --- */

/* Create a TP model. Returns opaque handle. */
gpr_tp_model_t gpr_tp_create(void);

/* Destroy a TP model. */
void gpr_tp_destroy(gpr_tp_model_t model);

/* Set inverse-gamma hyperprior parameters. */
void gpr_tp_set_hyperprior(gpr_tp_model_t model, double a, double b);

/* TP uses the same train/predict/variance functions as GP:
 * just cast gpr_tp_model_t to gpr_model_t. The virtual dispatch
 * handles the rest. */

/* --- Analytical Potentials (for testing) --- */

/* Lennard-Jones energy and gradient.
 * x: flat positions, shape (3*n_atoms,)
 * E_out: energy (scalar)
 * G_out: gradient, shape (3*n_atoms,)
 * n_atoms: number of atoms
 * epsilon, sigma: LJ parameters
 */
void gpr_lj_potential(const double* x, double* E_out, double* G_out,
                      int n_atoms, double epsilon, double sigma);

/* Muller-Brown 2D potential.
 * xy: [x, y] coordinates
 * E_out: energy
 * G_out: [dE/dx, dE/dy]
 */
void gpr_muller_brown(const double* xy, double* E_out, double* G_out);

#ifdef __cplusplus
}
#endif

#endif /* GPR_OPTIM_C_H */
