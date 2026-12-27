/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * The C API calls the search tests leave out, from a C99 translation unit:
 * atoms descriptors with frozen atoms and types, the model's full and batch
 * predictions and hyperparameter setters, the TP prefactor, the analytic
 * potentials and their oracle adapters against finite differences, the
 * build introspection queries, the NEB result accessors, and a GP mode on
 * the NEB entry points that carry no GP: refused for a length that names no
 * atoms and run otherwise, the potential entry typing the atoms by element.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpr/capi/gpridge_c.h"

static int failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s (last error: %s)\n", \
                    __FILE__, __LINE__, #cond, gpr_last_error());         \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

#define N_OBS 4
#define N_COORDS 6

static int close_to(double a, double b, double tol)
{
    return fabs(a - b) <= tol * (1.0 + fabs(b));
}

static void test_atoms_descriptor(void)
{
    const int is_frozen[4] = {0, 1, 0, 1};
    const int atom_types[4] = {0, 1, 0, 1};
    const int atomic_nrs[4] = {1, 29, 1, 29};
    gpr_atoms_config_t config = gpr_atoms_config_defaults();
    gpr_atoms_t atoms;

    config.n_atoms_total = 4;
    config.is_frozen = is_frozen;
    config.atom_types = atom_types;
    config.atomic_nrs = atomic_nrs;
    atoms = gpr_atoms_create(&config);
    CHECK(atoms != NULL);
    CHECK(gpr_atoms_n_moving(atoms) == 2);
    /* Two types: H-H, H-Cu and Cu-Cu. */
    CHECK(gpr_atoms_n_pairtypes(atoms) == 3);
    gpr_atoms_destroy(atoms);

    atoms = gpr_atoms_create_simple(5);
    CHECK(gpr_atoms_n_moving(atoms) == 5);
    CHECK(gpr_atoms_n_pairtypes(atoms) == 1);
    gpr_atoms_destroy(atoms);
    CHECK(gpr_atoms_n_moving(NULL) == 0);

    CHECK(gpr_atoms_create(NULL) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    config.actdist_fro = -1.0;
    CHECK(gpr_atoms_create(&config) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "actdist_fro") != NULL);
}

/* LJ dimer observations along the bond. */
static void lj_dimer_data(double* R, double* E, double* G)
{
    int i;
    for (i = 0; i < N_OBS; ++i) {
        double* x = R + i * N_COORDS;
        memset(x, 0, N_COORDS * sizeof(double));
        x[3] = 1.0 + 0.15 * i;
        x[4] = 0.05 * i;
        CHECK(gpr_potential_lj(x, 2, 1.0, 1.0, &E[i], G + i * N_COORDS) ==
              GPR_SUCCESS);
    }
}

static gpr_model_t trained_model(gpr_model_type_t type, gpr_atoms_t atoms)
{
    double R[N_OBS * N_COORDS], E[N_OBS], G[N_OBS * N_COORDS];
    gpr_model_config_t config = gpr_model_config_defaults();
    gpr_model_t model = gpr_model_create(type);

    config.max_iter = 40;
    lj_dimer_data(R, E, G);
    CHECK(model != NULL);
    CHECK(gpr_model_init(model, &config, atoms) == GPR_SUCCESS);
    CHECK(gpr_model_train(model, R, E, G, N_OBS, N_COORDS) == GPR_SUCCESS);
    return model;
}

static void test_hssvd_backend(void)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    gpr_model_config_t config = gpr_model_config_defaults();
    int enabled = -1;

    CHECK(config.use_hssvd_backend == GPR_HSSVD_BACKEND_HSSVD);
    CHECK(gpr_model_get_hssvd_backend(NULL, &enabled) == GPR_ERR_NULL_HANDLE);
    CHECK(gpr_model_set_hssvd_backend(NULL, 0) == GPR_ERR_NULL_HANDLE);
    CHECK(gpr_model_get_hssvd_backend(model, &enabled) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_set_hssvd_backend(model, 0) == GPR_ERR_INVALID_ARG);
    CHECK(atoms != NULL);
    CHECK(model != NULL);

    /* {0} is DEFAULT, which keeps the library HS-SVD selection. */
    {
        gpr_model_config_t zero = {0};
        zero.prior_s2 = 1.0;
        CHECK(zero.use_hssvd_backend == GPR_HSSVD_BACKEND_DEFAULT);
        CHECK(zero.optim_alg == GPR_OPT_SCG);
        CHECK(gpr_model_init(model, &zero, atoms) == GPR_SUCCESS);
        CHECK(gpr_model_get_hssvd_backend(model, &enabled) == GPR_SUCCESS);
        CHECK(enabled == GPR_HSSVD_BACKEND_DEFAULT);
    }

    config.use_hssvd_backend = 7;
    CHECK(gpr_model_init(model, &config, atoms) == GPR_ERR_INVALID_ARG);
    config.use_hssvd_backend = GPR_HSSVD_BACKEND_CHOLESKY;
    CHECK(gpr_model_init(model, &config, atoms) == GPR_SUCCESS);
    CHECK(gpr_model_get_hssvd_backend(model, NULL) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_get_hssvd_backend(model, &enabled) == GPR_SUCCESS);
    CHECK(enabled == GPR_HSSVD_BACKEND_CHOLESKY);
    CHECK(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_HSSVD) ==
          GPR_SUCCESS);
    CHECK(gpr_model_get_hssvd_backend(model, &enabled) == GPR_SUCCESS);
    CHECK(enabled == GPR_HSSVD_BACKEND_HSSVD);
    CHECK(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_DEFAULT) ==
          GPR_SUCCESS);
    CHECK(gpr_model_get_hssvd_backend(model, &enabled) == GPR_SUCCESS);
    CHECK(enabled == GPR_HSSVD_BACKEND_DEFAULT);
    CHECK(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_CHOLESKY) ==
          GPR_SUCCESS);
    CHECK(gpr_model_get_hssvd_backend(model, &enabled) == GPR_SUCCESS);
    CHECK(enabled == GPR_HSSVD_BACKEND_CHOLESKY);
    CHECK(gpr_model_set_hssvd_backend(model, 7) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_get_hssvd_backend(model, &enabled) == GPR_SUCCESS);
    CHECK(enabled == GPR_HSSVD_BACKEND_CHOLESKY);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

static void test_model_predictions(void)
{
    const double queries[2 * N_COORDS] = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0,
                                          0.0, 0.0, 0.0, 1.4, 0.1,  0.0};
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = trained_model(GPR_MODEL_GP, atoms);
    double e, g[N_COORDS], ve, vg[N_COORDS];
    double fe, fg[N_COORDS], fve, fvg[N_COORDS];
    double be[2], bg[2 * N_COORDS], bve[2], bvg[2 * N_COORDS];
    double only_e;
    int q, k;

    CHECK(gpr_model_type(model) == GPR_MODEL_GP);
    CHECK(gpr_model_n_observations(model) == N_OBS);

    /* The full prediction is the mean and the variance calls together. */
    CHECK(gpr_model_predict(model, queries, &e, g, N_COORDS) == GPR_SUCCESS);
    CHECK(gpr_model_predict_variance(model, queries, &ve, vg, N_COORDS) ==
          GPR_SUCCESS);
    CHECK(gpr_model_predict_full(model, queries, &fe, fg, &fve, fvg,
                                 N_COORDS) == GPR_SUCCESS);
    CHECK(fe == e);
    CHECK(fve == ve);
    CHECK(ve >= 0.0);
    for (k = 0; k < N_COORDS; ++k) {
        CHECK(fg[k] == g[k]);
        CHECK(fvg[k] == vg[k]);
    }
    /* Every output pointer of the full prediction is optional. */
    CHECK(gpr_model_predict_full(model, queries, &only_e, NULL, NULL, NULL,
                                 N_COORDS) == GPR_SUCCESS);
    CHECK(only_e == e);
    CHECK(gpr_model_predict_full(model, queries, &fe, fg, &fve, fvg, 3) ==
          GPR_ERR_INVALID_ARG);

    /* A batch is the point predictions in row order. */
    CHECK(gpr_model_predict_batch(model, queries, be, bg, bve, bvg, 2,
                                  N_COORDS) == GPR_SUCCESS);
    for (q = 0; q < 2; ++q) {
        CHECK(gpr_model_predict_full(model, queries + q * N_COORDS, &fe, fg,
                                     &fve, fvg, N_COORDS) == GPR_SUCCESS);
        CHECK(be[q] == fe);
        CHECK(bve[q] == fve);
        for (k = 0; k < N_COORDS; ++k) {
            CHECK(bg[q * N_COORDS + k] == fg[k]);
            CHECK(bvg[q * N_COORDS + k] == fvg[k]);
        }
    }
    CHECK(gpr_model_predict_batch(model, queries, be, bg, NULL, NULL, 2,
                                  N_COORDS) == GPR_SUCCESS);
    CHECK(be[0] == e);
    CHECK(gpr_model_predict_batch(model, queries, be, bg, NULL, NULL, 0,
                                  N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_batch(model, queries, NULL, bg, NULL, NULL, 2,
                                  N_COORDS) == GPR_ERR_INVALID_ARG);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

/* The extent-checked calls match the unchecked ones on a buffer that fits,
 * and refuse, without writing, one that is a double too short. */
static void test_checked_extents(void)
{
    const double queries[2 * N_COORDS] = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0,
                                          0.0, 0.0, 0.0, 1.4, 0.1,  0.0};
    const double sentinel = -7.25;
    double R[N_OBS * N_COORDS], E[N_OBS], G[N_OBS * N_COORDS];
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = trained_model(GPR_MODEL_GP, atoms);
    gpr_model_t fresh = gpr_model_create(GPR_MODEL_GP);
    gpr_model_config_t config = gpr_model_config_defaults();
    double e, g[N_COORDS], ce, cg[N_COORDS];
    double fe, fg[N_COORDS], fve, fvg[N_COORDS];
    double cfe, cfg[N_COORDS], cfve, cfvg[N_COORDS];
    double be[2], bg[2 * N_COORDS], bve[2], bvg[2 * N_COORDS];
    double cbe[2], cbg[2 * N_COORDS], cbve[2], cbvg[2 * N_COORDS];
    int k;

    lj_dimer_data(R, E, G);
    config.max_iter = 40;
    CHECK(gpr_model_init(fresh, &config, atoms) == GPR_SUCCESS);

    /* Training: every buffer is measured, the message names it. */
    CHECK(gpr_model_train_checked(fresh, R, N_OBS * N_COORDS - 1, E, N_OBS, G,
                                  N_OBS * N_COORDS, N_OBS,
                                  N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "R holds") != NULL);
    CHECK(gpr_model_train_checked(fresh, R, N_OBS * N_COORDS, E, N_OBS - 1, G,
                                  N_OBS * N_COORDS, N_OBS,
                                  N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "E holds") != NULL);
    CHECK(gpr_model_train_checked(fresh, R, N_OBS * N_COORDS, E, N_OBS, G,
                                  N_OBS * N_COORDS - 1, N_OBS,
                                  N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "G holds") != NULL);
    CHECK(gpr_model_n_observations(fresh) == 0);
    CHECK(gpr_model_train_checked(fresh, R, N_OBS * N_COORDS, E, N_OBS, G,
                                  N_OBS * N_COORDS, N_OBS,
                                  N_COORDS) == GPR_SUCCESS);
    CHECK(gpr_model_n_observations(fresh) == N_OBS);
    CHECK(gpr_model_update_checked(fresh, R, N_COORDS - 1, E, 1, G, N_COORDS, 1,
                                   N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_n_observations(fresh) == N_OBS);
    CHECK(gpr_model_update_checked(fresh, R, N_COORDS, E, 1, G, N_COORDS, 1,
                                   N_COORDS) == GPR_SUCCESS);
    CHECK(gpr_model_n_observations(fresh) == N_OBS + 1);

    /* Point predictions agree with the unchecked calls. */
    CHECK(gpr_model_predict(model, queries, &e, g, N_COORDS) == GPR_SUCCESS);
    CHECK(gpr_model_predict_checked(model, queries, N_COORDS, &ce, cg, N_COORDS,
                                    N_COORDS) == GPR_SUCCESS);
    CHECK(ce == e);
    for (k = 0; k < N_COORDS; ++k)
        CHECK(cg[k] == g[k]);

    for (k = 0; k < N_COORDS; ++k)
        cg[k] = sentinel;
    CHECK(gpr_model_predict_checked(model, queries, N_COORDS - 1, &ce, cg,
                                    N_COORDS, N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_checked(model, queries, N_COORDS, &ce, cg,
                                    N_COORDS - 1,
                                    N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "G_out holds") != NULL);
    for (k = 0; k < N_COORDS; ++k)
        CHECK(cg[k] == sentinel);

    CHECK(gpr_model_predict_variance(model, queries, &fve, fvg, N_COORDS) ==
          GPR_SUCCESS);
    CHECK(gpr_model_predict_variance_checked(model, queries, N_COORDS, &cfve,
                                             cfvg, N_COORDS,
                                             N_COORDS) == GPR_SUCCESS);
    CHECK(cfve == fve);
    for (k = 0; k < N_COORDS; ++k)
        CHECK(cfvg[k] == fvg[k]);
    for (k = 0; k < N_COORDS; ++k)
        cfvg[k] = sentinel;
    CHECK(gpr_model_predict_variance_checked(model, queries, N_COORDS, &cfve,
                                             cfvg, N_COORDS - 1,
                                             N_COORDS) == GPR_ERR_INVALID_ARG);
    for (k = 0; k < N_COORDS; ++k)
        CHECK(cfvg[k] == sentinel);

    CHECK(gpr_model_predict_full(model, queries, &fe, fg, &fve, fvg,
                                 N_COORDS) == GPR_SUCCESS);
    CHECK(gpr_model_predict_full_checked(model, queries, N_COORDS, &cfe, cfg,
                                         N_COORDS, &cfve, cfvg, N_COORDS,
                                         N_COORDS) == GPR_SUCCESS);
    CHECK(cfe == fe);
    CHECK(cfve == fve);
    for (k = 0; k < N_COORDS; ++k) {
        CHECK(cfg[k] == fg[k]);
        CHECK(cfvg[k] == fvg[k]);
    }
    /* An absent optional output is not measured. */
    CHECK(gpr_model_predict_full_checked(model, queries, N_COORDS, &cfe, NULL,
                                         0, NULL, NULL, 0,
                                         N_COORDS) == GPR_SUCCESS);
    CHECK(cfe == fe);
    CHECK(gpr_model_predict_full_checked(model, queries, N_COORDS, &cfe, cfg,
                                         N_COORDS - 1, &cfve, cfvg, N_COORDS,
                                         N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_full_checked(model, queries, N_COORDS, &cfe, cfg,
                                         N_COORDS, &cfve, cfvg, N_COORDS - 1,
                                         N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "var_G_out holds") != NULL);

    /* A batch is measured per buffer, in rows and in rows of coordinates. */
    CHECK(gpr_model_predict_batch(model, queries, be, bg, bve, bvg, 2,
                                  N_COORDS) == GPR_SUCCESS);
    CHECK(gpr_model_predict_batch_checked(
              model, queries, 2 * N_COORDS, cbe, 2, cbg, 2 * N_COORDS, cbve, 2,
              cbvg, 2 * N_COORDS, 2, N_COORDS) == GPR_SUCCESS);
    for (k = 0; k < 2; ++k) {
        CHECK(cbe[k] == be[k]);
        CHECK(cbve[k] == bve[k]);
    }
    for (k = 0; k < 2 * N_COORDS; ++k) {
        CHECK(cbg[k] == bg[k]);
        CHECK(cbvg[k] == bvg[k]);
    }
    CHECK(gpr_model_predict_batch_checked(model, queries, 2 * N_COORDS, cbe, 2,
                                          cbg, 2 * N_COORDS, NULL, 0, NULL, 0,
                                          2, N_COORDS) == GPR_SUCCESS);
    for (k = 0; k < 2; ++k)
        cbe[k] = sentinel;
    CHECK(gpr_model_predict_batch_checked(
              model, queries, 2 * N_COORDS - 1, cbe, 2, cbg, 2 * N_COORDS, NULL,
              0, NULL, 0, 2, N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_batch_checked(model, queries, 2 * N_COORDS, cbe, 1,
                                          cbg, 2 * N_COORDS, NULL, 0, NULL, 0,
                                          2, N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "E_out holds") != NULL);
    CHECK(gpr_model_predict_batch_checked(
              model, queries, 2 * N_COORDS, cbe, 2, cbg, 2 * N_COORDS - 1, NULL,
              0, NULL, 0, 2, N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_batch_checked(model, queries, 2 * N_COORDS, cbe, 2,
                                          cbg, 2 * N_COORDS, cbve, 1, NULL, 0,
                                          2, N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_batch_checked(
              model, queries, 2 * N_COORDS, cbe, 2, cbg, 2 * N_COORDS, cbve, 2,
              cbvg, 2 * N_COORDS - 1, 2, N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "var_G_out holds") != NULL);
    for (k = 0; k < 2; ++k)
        CHECK(cbe[k] == sentinel);
    CHECK(gpr_model_predict_batch_checked(model, queries, 2 * N_COORDS, cbe, 2,
                                          cbg, 2 * N_COORDS, NULL, 0, NULL, 0,
                                          0, N_COORDS) == GPR_ERR_INVALID_ARG);

    gpr_model_destroy(fresh);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

/* The mean Hessian is the derivative of the mean gradient, and symmetric. */
static void test_model_hessian(void)
{
    const double query[N_COORDS] = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    const double training_query[N_COORDS] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    const double outside_query[N_COORDS] = {0.0, 0.0, 0.0, 0.1, 0.0, 0.0};
    const double v[N_COORDS] = {0.3, -0.7, 0.2, 0.5, 1.1, -0.4};
    const double step = 1.0e-4;
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = trained_model(GPR_MODEL_GP, atoms);
    gpr_model_t untrained = gpr_model_create(GPR_MODEL_GP);
    double h[N_COORDS * N_COORDS], checked_h[N_COORDS * N_COORDS];
    double shifted[N_COORDS], e, g_plus[N_COORDS], g_minus[N_COORDS];
    double hv[N_COORDS], checked_hv[N_COORDS];
    double unsupported_query[N_COORDS];
    double max_fd_error = 0.0;
    int i, j, supported;

    CHECK(gpr_model_predict_hessian(model, query, h, N_COORDS) == GPR_SUCCESS);
    for (i = 0; i < N_COORDS; ++i) {
        for (j = 0; j < N_COORDS; ++j) {
            CHECK(h[i * N_COORDS + j] == h[j * N_COORDS + i]);
        }
    }
    /* Central difference of gpr_model_predict along each coordinate. */
    for (j = 0; j < N_COORDS; ++j) {
        memcpy(shifted, query, sizeof(shifted));
        shifted[j] = query[j] + step;
        CHECK(gpr_model_predict(model, shifted, &e, g_plus, N_COORDS) ==
              GPR_SUCCESS);
        shifted[j] = query[j] - step;
        CHECK(gpr_model_predict(model, shifted, &e, g_minus, N_COORDS) ==
              GPR_SUCCESS);
        for (i = 0; i < N_COORDS; ++i) {
            const double fd = (g_plus[i] - g_minus[i]) / (2.0 * step);
            CHECK(close_to(h[i * N_COORDS + j], fd, 1.0e-4));
        }
    }

    CHECK(gpr_model_predict_hessian(NULL, query, h, N_COORDS) ==
          GPR_ERR_NULL_HANDLE);
    CHECK(gpr_model_predict_hessian(model, NULL, h, N_COORDS) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_hessian(model, query, h, 3) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_hessian(untrained, query, h, N_COORDS) ==
          GPR_ERR_NOT_TRAINED);
    CHECK(gpr_model_predict_hessian_checked(model, query, N_COORDS, checked_h,
                                            N_COORDS * N_COORDS,
                                            N_COORDS) == GPR_SUCCESS);
    for (i = 0; i < N_COORDS * N_COORDS; ++i)
        CHECK(checked_h[i] == h[i]);
    for (i = 0; i < N_COORDS * N_COORDS; ++i)
        checked_h[i] = 12345.0;
    CHECK(gpr_model_predict_hessian_checked(model, query, N_COORDS - 1,
                                            checked_h, N_COORDS * N_COORDS,
                                            N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_hessian_checked(model, query, N_COORDS, checked_h,
                                            N_COORDS * N_COORDS - 1,
                                            N_COORDS) == GPR_ERR_INVALID_ARG);
    for (i = 0; i < N_COORDS * N_COORDS; ++i)
        CHECK(checked_h[i] == 12345.0);

    CHECK(gpr_model_predict_hessian_action(model, query, v, hv, N_COORDS) ==
          GPR_SUCCESS);
    for (i = 0; i < N_COORDS; ++i) {
        double expected = 0.0;
        for (j = 0; j < N_COORDS; ++j)
            expected += h[i * N_COORDS + j] * v[j];
        CHECK(close_to(hv[i], expected, 1.0e-10));
        shifted[i] = query[i] + step * v[i];
    }
    CHECK(gpr_model_predict(model, shifted, &e, g_plus, N_COORDS) ==
          GPR_SUCCESS);
    for (i = 0; i < N_COORDS; ++i)
        shifted[i] = query[i] - step * v[i];
    CHECK(gpr_model_predict(model, shifted, &e, g_minus, N_COORDS) ==
          GPR_SUCCESS);
    for (i = 0; i < N_COORDS; ++i) {
        const double fd = (g_plus[i] - g_minus[i]) / (2.0 * step);
        const double error = fabs(hv[i] - fd);
        if (error > max_fd_error) max_fd_error = error;
        CHECK(close_to(hv[i], fd, 1.0e-4));
    }
    printf("HVP directional FD step %.1e max_abs_error %.17g\n", step,
           max_fd_error);

    CHECK(gpr_model_predict_hessian_action_checked(
              model, query, N_COORDS, v, N_COORDS, checked_hv, N_COORDS,
              N_COORDS) == GPR_SUCCESS);
    for (i = 0; i < N_COORDS; ++i)
        CHECK(checked_hv[i] == hv[i]);
    for (i = 0; i < N_COORDS; ++i)
        checked_hv[i] = 12345.0;
    CHECK(gpr_model_predict_hessian_action_checked(
              model, query, N_COORDS, v, N_COORDS, checked_hv, N_COORDS - 1,
              N_COORDS) == GPR_ERR_INVALID_ARG);
    for (i = 0; i < N_COORDS; ++i)
        CHECK(checked_hv[i] == 12345.0);
    CHECK(gpr_model_predict_hessian_action_checked(
              model, query, N_COORDS - 1, v, N_COORDS, checked_hv, N_COORDS,
              N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_hessian_action_checked(
              model, query, N_COORDS, v, N_COORDS - 1, checked_hv, N_COORDS,
              N_COORDS) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_hessian_action(NULL, query, v, hv, N_COORDS) ==
          GPR_ERR_NULL_HANDLE);
    CHECK(gpr_model_predict_hessian_action(model, query, NULL, hv, N_COORDS) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_hessian_action(model, query, v, hv, 3) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_predict_hessian_action(untrained, query, v, hv, N_COORDS) ==
          GPR_ERR_NOT_TRAINED);
    memcpy(unsupported_query, query, sizeof(unsupported_query));
    unsupported_query[0] = NAN;
    for (i = 0; i < N_COORDS; ++i)
        checked_hv[i] = 12345.0;
    CHECK(gpr_model_predict_hessian_action_checked(
              model, unsupported_query, N_COORDS, v, N_COORDS, checked_hv,
              N_COORDS, N_COORDS) == GPR_ERR_UNSUPPORTED);
    for (i = 0; i < N_COORDS; ++i)
        CHECK(checked_hv[i] == 12345.0);

    supported = -1;
    CHECK(gpr_model_prediction_supported(model, training_query, N_COORDS,
                                         &supported) == GPR_SUCCESS);
    CHECK(supported == 1);
    CHECK(gpr_model_prediction_supported(model, outside_query, N_COORDS,
                                         &supported) == GPR_SUCCESS);
    CHECK(supported == 0);
    CHECK(gpr_model_prediction_supported(untrained, query, N_COORDS,
                                         &supported) == GPR_SUCCESS);
    CHECK(supported == 0);
    supported = 7;
    CHECK(gpr_model_prediction_supported_checked(model, query, N_COORDS - 1,
                                                 N_COORDS, &supported) ==
          GPR_ERR_INVALID_ARG);
    CHECK(supported == 7);
    CHECK(gpr_model_prediction_supported(NULL, query, N_COORDS, &supported) ==
          GPR_ERR_NULL_HANDLE);
    CHECK(gpr_model_prediction_supported(model, NULL, N_COORDS, &supported) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_prediction_supported(model, query, 3, &supported) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_prediction_supported(model, query, N_COORDS, NULL) ==
          GPR_ERR_INVALID_ARG);

    /* ABI 1.14: checked energy variance interval and unsupported paths */
    {
        double lo[2] = {-9.0, -9.0};
        double hi[2] = {-9.0, -9.0};
        double queries[2 * N_COORDS];
        int j;
        for (j = 0; j < N_COORDS; ++j) {
            queries[j] = query[j];
            queries[N_COORDS + j] = query[j] + 0.15;
        }
        CHECK(gpr_abi_check(1, 14) == GPR_ERR_ABI);
        CHECK(GPR_ABI_CHECK() == GPR_SUCCESS);
        CHECK(gpr_model_predict_energy_variance_interval(
                  model, queries, 2, N_COORDS, lo, hi) == GPR_SUCCESS);
        for (j = 0; j < 2; ++j) {
            double point = 0.0;
            double gradient[N_COORDS];
            CHECK(gpr_model_predict_variance(model, queries + j * N_COORDS,
                                             &point, gradient,
                                             N_COORDS) == GPR_SUCCESS);
            CHECK(hi[j] > lo[j]);
            CHECK(lo[j] <= point);
            CHECK(hi[j] >= point);
        }
        {
            double checked_lo[2] = {0.0, 0.0};
            double checked_hi[2] = {0.0, 0.0};
            CHECK(gpr_model_predict_energy_variance_interval_checked(
                      model, queries, 2 * N_COORDS, 2, N_COORDS, checked_lo, 2,
                      checked_hi, 2) == GPR_SUCCESS);
            CHECK(checked_lo[0] == lo[0]);
            CHECK(checked_lo[1] == lo[1]);
            CHECK(checked_hi[0] == hi[0]);
            CHECK(checked_hi[1] == hi[1]);
            CHECK(gpr_model_predict_energy_variance_interval_checked(
                      model, queries, 2 * N_COORDS - 1, 2, N_COORDS, checked_lo,
                      2, checked_hi, 2) == GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_predict_energy_variance_interval_checked(
                      model, queries, 2 * N_COORDS, 2, N_COORDS, checked_lo, 1,
                      checked_hi, 2) == GPR_ERR_INVALID_ARG);
        }
        {
            gpr_noise_floor_report_t noise;
            double sigma2 = 0.0;
            CHECK(gpr_model_get_noise_floor_report(model, &noise) ==
                  GPR_SUCCESS);
            CHECK(gpr_model_get_sigma2(model, &sigma2) == GPR_SUCCESS);
            CHECK(noise.sigma2_requested >= sigma2 * (1.0 - 4.0 * DBL_EPSILON));
            CHECK(noise.sigma2_floored >= noise.sigma2_requested);
            CHECK(noise.floor_active ==
                  (noise.sigma2_floored > noise.sigma2_requested));
            CHECK(noise.sigma2_interval >= noise.sigma2_floored);
            CHECK(noise.certified ==
                  (noise.sigma2_floored > noise.certificate_gap));
            CHECK(gpr_model_get_noise_floor_report(model, NULL) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_get_noise_floor_report(NULL, &noise) ==
                  GPR_ERR_NULL_HANDLE);
            CHECK(gpr_model_get_noise_floor_report(untrained, &noise) ==
                  GPR_ERR_NOT_TRAINED);
        }
        CHECK(gpr_model_predict_energy_variance_interval(untrained, queries, 2,
                                                         N_COORDS, lo, hi) ==
              GPR_ERR_NOT_TRAINED);
        CHECK(gpr_model_predict_energy_variance_interval(
                  NULL, queries, 2, N_COORDS, lo, hi) == GPR_ERR_NULL_HANDLE);
        CHECK(gpr_model_predict_energy_variance_interval(
                  model, queries, 0, N_COORDS, lo, hi) == GPR_ERR_INVALID_ARG);

        /* Non-HS-SVD model (RFF active) must return GPR_ERR_UNSUPPORTED. */
        gpr_model_t rff_model = gpr_model_create(GPR_MODEL_GP);
        gpr_model_config_t rff_cfg = gpr_model_config_defaults();
        double unsupported_lo = 0.0, unsupported_hi = 0.0;
        const double R_train[2 * N_COORDS] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                              0.0, 0.0, 0.0, 1.4, 0.0, 0.0};
        const double E_train[2] = {0.0, 0.2};
        const double G_train[2 * N_COORDS] = {0.0, 0.0, 0.0, 0.1,  0.0, 0.0,
                                              0.0, 0.0, 0.0, -0.1, 0.0, 0.0};
        CHECK(gpr_model_init(rff_model, &rff_cfg, atoms) == GPR_SUCCESS);
        CHECK(gpr_model_set_rff_features(rff_model, 4, 0.0) == GPR_SUCCESS);
        CHECK(gpr_model_train(rff_model, R_train, E_train, G_train, 2,
                              N_COORDS) == GPR_SUCCESS);
        CHECK(gpr_model_predict_energy_variance_interval(
                  rff_model, query, 1, N_COORDS, &unsupported_lo,
                  &unsupported_hi) == GPR_ERR_UNSUPPORTED);
        {
            gpr_noise_floor_report_t noise = {-1.0, -1.0, -1.0, -1.0, -1, -1};
            CHECK(gpr_model_get_noise_floor_report(rff_model, &noise) ==
                  GPR_ERR_UNSUPPORTED);
            CHECK(noise.sigma2_requested == -1.0 && noise.certified == -1);
        }
        gpr_model_destroy(rff_model);

        /* Rigid-null deflation getter/setter (ABI 1.22): default off, rejects
         * invalid arguments and TP models, invalidates a trained handle when
         * toggled, and produces matching predictions once re-trained. */
        {
            gpr_model_t defl_model = gpr_model_create(GPR_MODEL_GP);
            gpr_model_config_t defl_cfg = gpr_model_config_defaults();
            int flag = -1;
            double e_undef = 0.0, e_defl = 0.0;
            double g_undef[N_COORDS], g_defl[N_COORDS];
            CHECK(gpr_model_get_rigid_null_deflation(defl_model, &flag) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(flag == -1);
            CHECK(gpr_model_init(defl_model, &defl_cfg, atoms) == GPR_SUCCESS);
            CHECK(gpr_model_get_rigid_null_deflation(defl_model, NULL) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_get_rigid_null_deflation(defl_model, &flag) ==
                  GPR_SUCCESS);
            CHECK(flag == 0);
            CHECK(gpr_model_set_rigid_null_deflation(defl_model, 2) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_train(defl_model, R_train, E_train, G_train, 2,
                                  N_COORDS) == GPR_SUCCESS);
            CHECK(gpr_model_predict(defl_model, query, &e_undef, g_undef,
                                    N_COORDS) == GPR_SUCCESS);
            if (strcmp(gpr_backend_name(), "scalapack") == 0) {
                CHECK(gpr_model_set_rigid_null_deflation(defl_model, 1) ==
                      GPR_ERR_UNSUPPORTED);
                CHECK(gpr_model_get_rigid_null_deflation(defl_model, &flag) ==
                      GPR_SUCCESS);
                CHECK(flag == 0);
            } else {
                CHECK(gpr_model_set_rigid_null_deflation(defl_model, 1) ==
                      GPR_SUCCESS);
                CHECK(gpr_model_get_rigid_null_deflation(defl_model, &flag) ==
                      GPR_SUCCESS);
                CHECK(flag == 1);
                /* Toggling must invalidate the trained posterior until retrain.
                 */
                CHECK(gpr_model_predict(defl_model, query, &e_defl, g_defl,
                                        N_COORDS) == GPR_ERR_NOT_TRAINED);
                CHECK(gpr_model_train(defl_model, R_train, E_train, G_train, 2,
                                      N_COORDS) == GPR_SUCCESS);
                CHECK(gpr_model_predict(defl_model, query, &e_defl, g_defl,
                                        N_COORDS) == GPR_SUCCESS);
                CHECK(fabs(e_defl - e_undef) < 1e-4);
            }
            gpr_model_destroy(defl_model);

            gpr_model_t tp_defl = gpr_model_create(GPR_MODEL_TP);
            CHECK(gpr_model_init(tp_defl, &defl_cfg, atoms) == GPR_SUCCESS);
            CHECK(gpr_model_set_rigid_null_deflation(tp_defl, 1) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_set_rigid_null_deflation(tp_defl, 0) ==
                  GPR_SUCCESS);
            gpr_model_destroy(tp_defl);
        }

        /* Observations of the hyperparameter fit (ABI 1.29): five after init,
         * zero for every one, nothing written and nothing changed on a
         * refusal. CapiFitRowsTest.cpp tests what the setting does. */
        {
            gpr_model_t rows_model = gpr_model_create(GPR_MODEL_GP);
            gpr_model_config_t rows_cfg = gpr_model_config_defaults();
            int rows = -7;
            CHECK(gpr_model_set_fit_rows(NULL, 0) == GPR_ERR_NULL_HANDLE);
            CHECK(gpr_model_get_fit_rows(NULL, &rows) == GPR_ERR_NULL_HANDLE);
            CHECK(gpr_model_set_fit_rows(rows_model, 0) == GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_get_fit_rows(rows_model, &rows) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(rows == -7);
            CHECK(gpr_model_init(rows_model, &rows_cfg, atoms) == GPR_SUCCESS);
            CHECK(gpr_model_get_fit_rows(rows_model, NULL) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_get_fit_rows(rows_model, &rows) == GPR_SUCCESS);
            CHECK(rows == 5);
            CHECK(gpr_model_set_fit_rows(rows_model, 0) == GPR_SUCCESS);
            CHECK(gpr_model_set_fit_rows(rows_model, -1) ==
                  GPR_ERR_INVALID_ARG);
            CHECK(gpr_model_get_fit_rows(rows_model, &rows) == GPR_SUCCESS);
            CHECK(rows == 0);
            gpr_model_destroy(rows_model);
        }

        /* Noise below the condition floor is floored as in training, so every
         * such noise names one posterior instead of being refused. */
        gpr_model_t subres_model = gpr_model_create(GPR_MODEL_GP);
        gpr_model_config_t subres_cfg = gpr_model_config_defaults();
        double sub_lo = 0.0, sub_hi = 0.0, other_lo = 0.0, other_hi = 0.0;
        subres_cfg.sigma2 = 1e-32;
        subres_cfg.jitter_sigma2 = 0.0;
        CHECK(gpr_model_init(subres_model, &subres_cfg, atoms) == GPR_SUCCESS);
        CHECK(gpr_model_train(subres_model, R_train, E_train, G_train, 2,
                              N_COORDS) == GPR_SUCCESS);
        CHECK(gpr_model_predict_energy_variance_interval(
                  subres_model, query, 1, N_COORDS, &sub_lo, &sub_hi) ==
              GPR_SUCCESS);
        CHECK(sub_lo <= sub_hi);
        CHECK(gpr_model_set_sigma2(subres_model, 1e-24) == GPR_SUCCESS);
        CHECK(gpr_model_predict_energy_variance_interval(
                  subres_model, query, 1, N_COORDS, &other_lo, &other_hi) ==
              GPR_SUCCESS);
        CHECK(other_lo == sub_lo);
        CHECK(other_hi == sub_hi);
        gpr_model_destroy(subres_model);
    }

    gpr_model_destroy(untrained);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

static void test_model_hyperparameters(void)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = trained_model(GPR_MODEL_GP, atoms);
    double lengths[4], set[4], magn = -1.0;
    int n = gpr_model_n_lengthscales(model);
    int i;

    CHECK(n == 1);
    CHECK(gpr_model_get_lengthscales(model, lengths) == GPR_SUCCESS);
    for (i = 0; i < n; ++i)
        set[i] = 1.5 * lengths[i] + 0.25;
    CHECK(gpr_model_set_lengthscales(model, set, n) == GPR_SUCCESS);
    CHECK(gpr_model_get_lengthscales(model, lengths) == GPR_SUCCESS);
    for (i = 0; i < n; ++i)
        CHECK(lengths[i] == set[i]);
    CHECK(gpr_model_set_lengthscales(model, set, n + 1) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_set_lengthscales(model, NULL, n) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_set_lengthscales(NULL, set, n) == GPR_ERR_NULL_HANDLE);

    CHECK(gpr_model_set_magn_sigma2(model, 2.75) == GPR_SUCCESS);
    CHECK(gpr_model_get_magn_sigma2(model, &magn) == GPR_SUCCESS);
    CHECK(magn == 2.75);
    CHECK(gpr_model_set_magn_sigma2(NULL, 1.0) == GPR_ERR_NULL_HANDLE);

    /* The TP prefactor belongs to TP models. */
    CHECK(gpr_model_tp_prefactor(model, &magn) == GPR_ERR_INVALID_ARG);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

static void test_tp_prefactor(void)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t untrained = gpr_model_create(GPR_MODEL_TP);
    gpr_model_t model;
    double prefactor = -1.0;

    CHECK(gpr_model_type(untrained) == GPR_MODEL_TP);
    CHECK(gpr_model_tp_prefactor(untrained, &prefactor) == GPR_ERR_NOT_TRAINED);
    gpr_model_destroy(untrained);

    model = trained_model(GPR_MODEL_TP, atoms);
    CHECK(gpr_model_tp_prefactor(model, &prefactor) == GPR_SUCCESS);
    CHECK(isfinite(prefactor) && prefactor > 0.0);
    CHECK(gpr_model_tp_prefactor(model, NULL) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_tp_prefactor(NULL, &prefactor) == GPR_ERR_NULL_HANDLE);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

/* Central differences of f at x along every coordinate. */
typedef double (*energy_fn)(const double* x, void* data);

static double lj_energy(const double* x, void* data)
{
    double e, g[9];
    (void)data;
    gpr_potential_lj(x, 3, 0.8, 1.1, &e, g);
    return e;
}

static double leps_energy(const double* x, void* data)
{
    double e, g[2];
    (void)data;
    gpr_potential_leps(x, &e, g);
    return e;
}

static void check_gradient(energy_fn f, const double* x0, const double* g,
                           int n, double tol)
{
    double x[9];
    const double h = 1e-6;
    int i;
    for (i = 0; i < n; ++i) {
        double ep, em;
        memcpy(x, x0, (size_t)n * sizeof(double));
        x[i] += h;
        ep = f(x, NULL);
        x[i] -= 2.0 * h;
        em = f(x, NULL);
        CHECK(close_to(g[i], (ep - em) / (2.0 * h), tol));
    }
}

static void test_analytic_potentials(void)
{
    const double pair[6] = {0.0, 0.0, 0.0, 1.122462048309373, 0.0, 0.0};
    const double trimer[9] = {0.0, 0.0, 0.0, 1.3, 0.1, 0.0, 0.4, 1.1, 0.2};
    const double r[2] = {0.9, 1.5};
    const double xy[2] = {-0.5, 1.2};
    gpr_lj_params_t lj = {3, 0.8, 1.1};
    double e, g[9], oe, og[9];
    int i;

    /* The LJ pair minimum: E = -epsilon at r = 2^(1/6) sigma, no force. */
    CHECK(gpr_potential_lj(pair, 2, 1.0, 1.0, &e, g) == GPR_SUCCESS);
    CHECK(close_to(e, -1.0, 1e-12));
    for (i = 0; i < 6; ++i)
        CHECK(fabs(g[i]) < 1e-9);
    CHECK(gpr_potential_lj(pair, 0, 1.0, 1.0, &e, g) == GPR_ERR_INVALID_ARG);

    CHECK(gpr_potential_lj(trimer, 3, 0.8, 1.1, &e, g) == GPR_SUCCESS);
    check_gradient(lj_energy, trimer, g, 9, 1e-6);
    gpr_oracle_lj(9, trimer, &oe, og, &lj);
    CHECK(oe == e);
    for (i = 0; i < 9; ++i)
        CHECK(og[i] == g[i]);

    CHECK(gpr_potential_leps(r, &e, g) == GPR_SUCCESS);
    CHECK(isfinite(e));
    check_gradient(leps_energy, r, g, 2, 1e-6);
    gpr_oracle_leps(2, r, &oe, og, NULL);
    CHECK(oe == e);
    CHECK(og[0] == g[0] && og[1] == g[1]);
    CHECK(gpr_potential_leps(NULL, &e, g) == GPR_ERR_INVALID_ARG);

    CHECK(gpr_potential_muller_brown(xy, &e, g) == GPR_SUCCESS);
    gpr_oracle_muller_brown(2, xy, &oe, og, NULL);
    CHECK(oe == e);
    CHECK(og[0] == g[0] && og[1] == g[1]);
}

static void test_introspection(void)
{
    static const char* const backends[] = {"slate",    "scalapack", "kokkos",
                                           "cusolver", "cholmod",   "stdpar",
                                           "eigen"};
    const char* name = gpr_backend_name();
    int known = 0;
    size_t i;

    CHECK(name != NULL);
    for (i = 0; name && i < sizeof backends / sizeof backends[0]; ++i)
        if (strcmp(name, backends[i]) == 0) known = 1;
    CHECK(known);
    CHECK(gpr_backend_requires_mpi() == 0 || gpr_backend_requires_mpi() == 1);
    CHECK(gpr_mpi_initialized() == 0 || gpr_mpi_initialized() == 1);
    if (!gpr_mpi_initialized()) {
        CHECK(gpr_mpi_world_rank() == 0);
        CHECK(gpr_mpi_world_size() == 1);
    } else {
        CHECK(gpr_mpi_world_rank() >= 0);
        CHECK(gpr_mpi_world_rank() < gpr_mpi_world_size());
    }
    CHECK(gpr_omp_max_threads() >= 1);
    printf("backend %s, MPI %d (%d of %d), %d OpenMP threads\n",
           name ? name : "(null)", gpr_mpi_initialized(), gpr_mpi_world_rank(),
           gpr_mpi_world_size(), gpr_omp_max_threads());
}

static void counting_mb_oracle(int n_coords, const double* x, double* e,
                               double* g, void* user_data)
{
    ++*(int*)user_data;
    gpr_oracle_muller_brown(n_coords, x, e, g, NULL);
}

static void test_neb_result_accessors(void)
{
    const double reactant[2] = {-0.558224, 1.441726};
    const double product[2] = {0.623499, 0.028038};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    gpr_neb_report_t report;
    double energies[9], x[2], e_max;
    int calls = 0, n, i, imax;
    gpr_neb_t result;

    config.mode = GPR_NEB_STANDARD;
    config.verbose = 0;
    config.max_outer_iter = 400;
    config.conv_tol = 0.5;
    result = gpr_neb_search(counting_mb_oracle, &calls, reactant, product, 2, 7,
                            &config);
    CHECK(result != NULL);
    if (!result) return;

    n = gpr_neb_result_n_images(result);
    CHECK(n == 9);
    CHECK(gpr_neb_result_oracle_calls(result) == calls);
    CHECK(gpr_neb_result_image_positions(result, 0, x, 2) == GPR_SUCCESS);
    CHECK(x[0] == reactant[0] && x[1] == reactant[1]);
    CHECK(gpr_neb_result_image_positions(result, n - 1, x, 2) == GPR_SUCCESS);
    CHECK(x[0] == product[0] && x[1] == product[1]);
    CHECK(gpr_neb_result_image_positions(result, n, x, 2) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_neb_result_image_positions(result, -1, x, 2) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_neb_result_image_positions(NULL, 0, x, 2) == GPR_ERR_NULL_HANDLE);

    /* The maximum image is the interior image of highest energy. */
    imax = gpr_neb_result_max_energy_image(result);
    CHECK(imax > 0 && imax < n - 1);
    CHECK(gpr_neb_result_all_energies(result, energies, 9) == GPR_SUCCESS);
    e_max = energies[0];
    for (i = 1; i < n; ++i)
        if (energies[i] > e_max) e_max = energies[i];
    CHECK(energies[imax] == e_max);
    CHECK(close_to(gpr_neb_result_barrier(result), e_max - energies[0], 1e-12));

    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    CHECK(gpr_neb_result_report(result, &report) == GPR_SUCCESS);
    CHECK(report.struct_size == sizeof report);
    CHECK(report.gp_used == 0);
    CHECK(report.converged == gpr_neb_result_converged(result));
    CHECK(report.convergence_status ==
          gpr_neb_result_convergence_status(result));
    CHECK(report.max_energy_image == imax);
    CHECK(report.oracle_calls == calls);
    CHECK(report.callback_calls == calls);
    CHECK(report.outer_iterations == gpr_neb_result_outer_iterations(result));
    CHECK(report.hyperparameter_refits == 0);
    CHECK(report.barrier == gpr_neb_result_barrier(result));
    CHECK(report.dimer_ran == 0 && report.mmf_bursts == 0);

    /* A short struct is filled up to its size. */
    {
        gpr_neb_report_t sentinel;
        memset(&sentinel, 0x5a, sizeof sentinel);
        sentinel.struct_size = offsetof(gpr_neb_report_t, max_energy_image);
        CHECK(gpr_neb_result_report(result, &sentinel) == GPR_SUCCESS);
        CHECK(sentinel.gp_used == 0);
        CHECK(sentinel.converged == report.converged);
        memset(&report, 0x5a, sizeof report);
        CHECK(memcmp(&sentinel.max_energy_image, &report.max_energy_image,
                     sizeof(int)) == 0);
    }
    report.struct_size = 0;
    CHECK(gpr_neb_result_report(result, &report) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_neb_result_report(NULL, &report) == GPR_ERR_NULL_HANDLE);
    gpr_neb_result_destroy(result);

    CHECK(gpr_neb_result_n_images(NULL) == 0);
    CHECK(gpr_neb_result_oracle_calls(NULL) == 0);
    CHECK(gpr_neb_result_max_energy_image(NULL) == 0);
}

static void test_gp_mode_needs_gp_entry_point(void)
{
    const double reactant[2] = {-0.558224, 1.441726};
    const double product[2] = {0.623499, 0.028038};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    int calls = 0;

    config.verbose = 0;
    config.mode = GPR_NEB_GP_OIE;
    CHECK(gpr_neb_search(counting_mb_oracle, &calls, reactant, product, 2, 5,
                         &config) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "gpr_neb_search_gp") != NULL);
    config.mode = GPR_NEB_GP_AIE;
    CHECK(gpr_neb_search(counting_mb_oracle, &calls, reactant, product, 2, 5,
                         &config) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
    CHECK(calls == 0);
}

/* gpr_neb_config_defaults() is GPR_NEB_GP_OIE. A one-molecule length
 * must run that mode instead of returning the refusal above. user_data
 * counts the calls. */
static void harmonic_oracle(int n_coords, const double* x, double* e, double* g,
                            void* user_data)
{
    int k;
    ++*(int*)user_data;
    *e = 0.0;
    for (k = 0; k < n_coords; ++k) {
        g[k] = x[k];
        *e += 0.5 * x[k] * x[k];
    }
}

static void test_defaults_plus_search_runs_gp(void)
{
    const double reactant[6] = {0.0, 0.0, 0.0, 0.4, 0.0, 0.0};
    const double product[6] = {0.0, 0.0, 0.0, 0.6, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    gpr_neb_report_t report;
    gpr_neb_t result;
    int calls = 0;

    config.verbose = 0;
    config.max_outer_iter = 3;
    config.conv_tol = 1.0;
    CHECK(config.mode == GPR_NEB_GP_OIE);
    result = gpr_neb_search(harmonic_oracle, &calls, reactant, product, 6, 2,
                            &config);
    CHECK(result != NULL);
    if (!result) return;
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    CHECK(gpr_neb_result_report(result, &report) == GPR_SUCCESS);
    CHECK(report.gp_used == 1);
    /* Converged after two outer iterations. The physical posterior cap is
     * tighter than a training-unit signal on this small harmonic, so the
     * run buys one more evaluation than the two endpoints and one image
     * per outer. */
    CHECK(report.converged == 1);
    CHECK(report.outer_iterations == 2);
    CHECK(report.oracle_calls == 5);
    CHECK(report.callback_calls == 5);
    CHECK(calls == 5);
    gpr_neb_result_destroy(result);
}

#define TRIMER_COORDS 9
#define TRIMER_IMAGES 3
/* Each trimer search stops at TRIMER_OUTER outer iterations. How many force
 * calls the GP search schedules is not part of the C API, so the report is
 * only held to the calls the force callback saw. */
#define TRIMER_OUTER 4

/* Lennard-Jones forces that ignore the elements, so only the atom types of
 * the GP differ between the searches below. user_data counts the calls. */
static void trimer_force(long n_atoms, const double* R, const int* atomic_nrs,
                         double* F, double* energy, double* energy_noise_rms,
                         const double* box, void* user_data)
{
    double g[TRIMER_COORDS];
    int k;
    (void)atomic_nrs;
    (void)box;
    ++*(int*)user_data;
    gpr_potential_lj(R, (int)n_atoms, 1.0, 1.0, energy, g);
    for (k = 0; k < 3 * (int)n_atoms; ++k)
        F[k] = -g[k];
    if (energy_noise_rms) *energy_noise_rms = 0.0;
}

static gpr_neb_t typed_trimer_search(gpr_potential_t pot, const int* types,
                                     const int* atomic_nrs, const double* box,
                                     const double* reactant,
                                     const double* product,
                                     const gpr_neb_config_t* config)
{
    gpr_atoms_config_t atoms_config = gpr_atoms_simple(3);
    gpr_atoms_t atoms;
    gpr_neb_t result;

    atoms_config.atom_types = types;
    atoms_config.atomic_nrs = atomic_nrs;
    atoms = gpr_atoms_create(&atoms_config);
    CHECK(atoms != NULL);
    result =
        gpr_neb_search_gp_potential(pot, atoms, box, NULL, reactant, product,
                                    TRIMER_COORDS, TRIMER_IMAGES, config);
    gpr_atoms_destroy(atoms);
    return result;
}

static void check_trimer_search(gpr_neb_t result, int force_calls)
{
    gpr_neb_report_t report;

    CHECK(result != NULL);
    if (!result) return;
    memset(&report, 0, sizeof report);
    report.struct_size = sizeof report;
    CHECK(gpr_neb_result_report(result, &report) == GPR_SUCCESS);
    CHECK(report.gp_used == 1);
    CHECK(report.converged == 0);
    CHECK(report.outer_iterations == TRIMER_OUTER);
    CHECK(force_calls > 0);
    CHECK(report.oracle_calls == force_calls);
    CHECK(report.callback_calls == force_calls);
    CHECK(gpr_neb_result_oracle_calls(result) == force_calls);
}

static int same_band(gpr_neb_t a, gpr_neb_t b)
{
    double ea[TRIMER_IMAGES + 2], eb[TRIMER_IMAGES + 2];
    double xa[TRIMER_COORDS], xb[TRIMER_COORDS];
    int i, k;

    if (gpr_neb_result_n_images(a) != TRIMER_IMAGES + 2 ||
        gpr_neb_result_n_images(b) != TRIMER_IMAGES + 2)
        return 0;
    if (gpr_neb_result_all_energies(a, ea, TRIMER_IMAGES + 2) != GPR_SUCCESS ||
        gpr_neb_result_all_energies(b, eb, TRIMER_IMAGES + 2) != GPR_SUCCESS)
        return 0;
    for (i = 0; i < TRIMER_IMAGES + 2; ++i) {
        if (ea[i] != eb[i]) return 0;
        if (gpr_neb_result_image_positions(a, i, xa, TRIMER_COORDS) !=
                GPR_SUCCESS ||
            gpr_neb_result_image_positions(b, i, xb, TRIMER_COORDS) !=
                GPR_SUCCESS)
            return 0;
        for (k = 0; k < TRIMER_COORDS; ++k)
            if (xa[k] != xb[k]) return 0;
    }
    return 1;
}

/* The potential entry types the atoms of its GP search by element, in order
 * of first appearance, so O, H, O are types 0, 1, 0: the search is the one
 * over atoms with those types, and not the one over a single type. */
static void test_potential_search_types_atoms_by_element(void)
{
    const int atomic_nrs[3] = {8, 1, 8};
    const int by_element[3] = {0, 1, 0};
    const int one_type[3] = {0, 0, 0};
    const double box[9] = {0.0};
    const double r_min = pow(2.0, 1.0 / 6.0);
    double reactant[TRIMER_COORDS] = {0.0};
    double product[TRIMER_COORDS];
    gpr_neb_config_t config = gpr_neb_config_defaults();
    gpr_neb_t promoted, typed, untyped;
    gpr_potential_t pot;
    int calls = 0;

    /* An equilateral trimer at the pair minimum; the product lifts the
     * third atom out of the plane and away from the others. */
    reactant[3] = r_min;
    reactant[6] = 0.5 * r_min;
    reactant[7] = 0.5 * sqrt(3.0) * r_min;
    memcpy(product, reactant, sizeof product);
    product[7] = 1.6;
    product[8] = 0.4;
    config.verbose = 0;
    config.max_outer_iter = TRIMER_OUTER;
    pot = gpr_potential_from_force(trimer_force, &calls);
    CHECK(pot != NULL);
    if (!pot) return;

    promoted = gpr_neb_search_potential(pot, atomic_nrs, box, reactant, product,
                                        TRIMER_COORDS, TRIMER_IMAGES, &config);
    check_trimer_search(promoted, calls);
    calls = 0;
    typed = typed_trimer_search(pot, by_element, atomic_nrs, box, reactant,
                                product, &config);
    check_trimer_search(typed, calls);
    calls = 0;
    untyped = typed_trimer_search(pot, one_type, atomic_nrs, box, reactant,
                                  product, &config);
    check_trimer_search(untyped, calls);
    if (promoted && typed && untyped) {
        CHECK(same_band(promoted, typed));
        CHECK(!same_band(untyped, typed));
    }
    gpr_neb_result_destroy(untyped);
    gpr_neb_result_destroy(typed);
    gpr_neb_result_destroy(promoted);
    gpr_potential_destroy(pot);
}

static void test_loo_calibration(void)
{
    const double sentinel = -7.25;
    const double probability = (double)N_OBS / ((double)N_OBS + 1.0);
    double R[N_OBS * N_COORDS], E[N_OBS], G[N_OBS * N_COORDS];
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = trained_model(GPR_MODEL_GP, atoms);
    gpr_model_t tp_model = trained_model(GPR_MODEL_TP, atoms);
    gpr_model_t untrained = gpr_model_create(GPR_MODEL_GP);
    gpr_calibration_report_t report;

    lj_dimer_data(R, E, G);
    memset(&report, 0, sizeof report);
    report.calibration_scale = sentinel;
    CHECK(gpr_model_calibrate_loo_checked(NULL, probability, &report) ==
          GPR_ERR_NULL_HANDLE);
    CHECK(report.calibration_scale == sentinel);
    CHECK(gpr_model_calibrate_loo_checked(untrained, probability, &report) ==
          GPR_ERR_NOT_TRAINED);
    CHECK(report.calibration_scale == sentinel);
    CHECK(gpr_model_calibrate_loo_checked(model, 0.0, &report) ==
          GPR_ERR_INVALID_ARG);
    CHECK(report.calibration_scale == sentinel);
    CHECK(gpr_model_calibrate_loo_checked(model, 1.0, &report) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_calibrate_loo_checked(model, NAN, &report) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_calibrate_loo_checked(model, probability, NULL) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_calibrate_loo_checked(model, nextafter(1.0, 0.0),
                                          &report) == GPR_ERR_INVALID_ARG);
    CHECK(report.calibration_scale == sentinel);
    CHECK(gpr_model_calibrate_loo_checked(tp_model, probability, &report) ==
          GPR_ERR_INVALID_ARG);
    CHECK(report.calibration_scale == sentinel);
    CHECK(gpr_model_calibrate_forces_checked(
              tp_model, R, N_OBS * N_COORDS, G, N_OBS * N_COORDS, N_OBS,
              N_COORDS, probability, &report) == GPR_ERR_INVALID_ARG);
    CHECK(report.calibration_scale == sentinel);
    CHECK(gpr_model_calibrate_forces_checked(
              model, R, N_OBS * N_COORDS, G, N_OBS * N_COORDS, N_OBS, N_COORDS,
              nextafter(1.0, 0.0), &report) == GPR_ERR_INVALID_ARG);
    CHECK(report.calibration_scale == sentinel);

    CHECK(gpr_model_calibrate_loo_checked(model, probability, &report) ==
          GPR_SUCCESS);
    CHECK(report.components == (size_t)(N_OBS * (1 + N_COORDS)));
    CHECK(report.nominal_probability == probability);
    CHECK(report.posterior_variance_scale == 1.0);
    CHECK(report.empirical_coverage >= 0.0 && report.empirical_coverage <= 1.0);
    CHECK(report.calibrated_coverage >= 0.0 &&
          report.calibrated_coverage <= 1.0);
    CHECK(isfinite(report.calibration_scale) &&
          report.calibration_scale >= 0.0);
    CHECK(isfinite(report.mean_standardized_residual));
    CHECK(report.rms_standardized_residual == report.calibration_scale);
    CHECK(isfinite(report.mean_log_predictive_density));

    gpr_model_destroy(untrained);
    gpr_model_destroy(tp_model);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

/* gpr_marginal_likelihood_report_t as an ABI 1.13 or 1.14 caller lays it
 * out. A newer library must not write past it. */
typedef struct {
    double objective;
    double log_determinant;
    double quadratic;
    double signal_variance;
    double noise_variance;
    int n_lengthscales;
    int optimizer_iterations;
} abi_1_14_marginal_likelihood_report_t;

struct abi_1_14_report_caller {
    abi_1_14_marginal_likelihood_report_t report;
    unsigned char canary[16];
};

static void test_marginal_likelihood_restarts(void)
{
    enum { N_RESTART_OBS = 5 };
    double R[N_RESTART_OBS * N_COORDS];
    double E[N_RESTART_OBS];
    double G[N_RESTART_OBS * N_COORDS];
    double lengthscale = -1.0;
    int i, map_iters, expected_ml_iters, expected_restart_iters, restarts,
        canary_intact;
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_config_t config = gpr_model_config_defaults();
    gpr_model_t uninitialized = gpr_model_create(GPR_MODEL_GP);
    gpr_model_t probe_model = gpr_model_create(GPR_MODEL_GP);
    gpr_model_t normal_model = gpr_model_create(GPR_MODEL_GP);
    gpr_model_t restart_model = gpr_model_create(GPR_MODEL_GP);
    gpr_marginal_likelihood_report_t report;
    struct abi_1_14_report_caller old_caller;

    for (i = 0; i < N_RESTART_OBS; ++i) {
        double* x = R + i * N_COORDS;
        memset(x, 0, N_COORDS * sizeof(double));
        x[3] = 1.0 + 0.12 * i;
        x[4] = 0.04 * i;
        CHECK(gpr_potential_lj(x, 2, 1.0, 1.0, &E[i], G + i * N_COORDS) ==
              GPR_SUCCESS);
    }

    restarts = -7;
    CHECK(gpr_model_fit_restarts(NULL, &restarts) == GPR_ERR_NULL_HANDLE);
    CHECK(gpr_model_fit_restarts(uninitialized, &restarts) ==
          GPR_ERR_INVALID_ARG);
    CHECK(restarts == -7);

    config.max_iter = 25;
    config.report_level = 0;
    CHECK(gpr_model_init(normal_model, &config, atoms) == GPR_SUCCESS);
    CHECK(gpr_model_fit_restarts(normal_model, NULL) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_model_init(probe_model, &config, atoms) == GPR_SUCCESS);
    CHECK(gpr_model_train(probe_model, R, E, G, N_RESTART_OBS, N_COORDS) ==
          GPR_SUCCESS);
    map_iters = gpr_model_fit_iterations(probe_model);
    CHECK(map_iters == 18 || map_iters == 14);
    expected_ml_iters = (map_iters == 18) ? 28 : 18;
    expected_restart_iters = (map_iters == 18) ? 38 : 23;
    CHECK(gpr_model_fit_restarts(probe_model, &restarts) == GPR_SUCCESS);
    CHECK(restarts == 0);
    memset(&report, 0xa5, sizeof report);
    CHECK(gpr_model_train_marginal_likelihood_checked(
              normal_model, R, N_RESTART_OBS * N_COORDS, E, N_RESTART_OBS, G,
              N_RESTART_OBS * N_COORDS, N_RESTART_OBS, N_COORDS, &report,
              &lengthscale, 1) == GPR_SUCCESS);
    CHECK(isfinite(report.objective));
    CHECK(lengthscale > 0.0);
    /* The count of a converging optimizer follows the last bits of the
     * linear algebra: a third BLAS took 30 where these two take 28. The
     * report and the model agree exactly; the count is held to within
     * three iterations of the measured one. */
    CHECK(abs((int)report.optimizer_iterations - expected_ml_iters) <= 3);
    CHECK(gpr_model_fit_iterations(normal_model) ==
          (int)report.optimizer_iterations);
    restarts = -7;
    CHECK(gpr_model_fit_restarts(normal_model, &restarts) == GPR_SUCCESS);
    CHECK(restarts == 0);

    /* Fifteen iterations stop the first start short of convergence. The
     * caller was compiled against the 1.14 report, which ends at
     * optimizer_iterations. */
    CHECK(sizeof(gpr_marginal_likelihood_report_t) ==
          sizeof(abi_1_14_marginal_likelihood_report_t));
    CHECK(offsetof(struct abi_1_14_report_caller, canary) ==
          sizeof(abi_1_14_marginal_likelihood_report_t));
    config.max_iter = 15;
    CHECK(gpr_model_init(restart_model, &config, atoms) == GPR_SUCCESS);
    memset(&old_caller, 0xa5, sizeof old_caller);
    lengthscale = -1.0;
    CHECK(gpr_model_train_marginal_likelihood_checked(
              restart_model, R, N_RESTART_OBS * N_COORDS, E, N_RESTART_OBS, G,
              N_RESTART_OBS * N_COORDS, N_RESTART_OBS, N_COORDS,
              (gpr_marginal_likelihood_report_t*)&old_caller.report,
              &lengthscale, 1) == GPR_SUCCESS);
    canary_intact = 1;
    for (i = 0; i < (int)sizeof old_caller.canary; ++i)
        canary_intact = canary_intact && old_caller.canary[i] == 0xa5;
    CHECK(canary_intact);
    CHECK(isfinite(old_caller.report.objective));
    CHECK(isfinite(old_caller.report.signal_variance) &&
          old_caller.report.signal_variance > 0.0);
    CHECK(isfinite(old_caller.report.noise_variance) &&
          old_caller.report.noise_variance > 0.0);
    CHECK(old_caller.report.n_lengthscales == 1);
    CHECK(lengthscale > 0.0);
    restarts = -7;
    CHECK(gpr_model_fit_restarts(restart_model, &restarts) == GPR_SUCCESS);
    CHECK(restarts == 1);
    CHECK(abs((int)old_caller.report.optimizer_iterations -
              expected_restart_iters) <= 3);
    CHECK(old_caller.report.optimizer_iterations ==
          gpr_model_fit_iterations(restart_model));

    /* Any later train resets the count. */
    CHECK(gpr_model_train(restart_model, R, E, G, N_RESTART_OBS, N_COORDS) ==
          GPR_SUCCESS);
    restarts = -7;
    CHECK(gpr_model_fit_restarts(restart_model, &restarts) == GPR_SUCCESS);
    CHECK(restarts == 0);

    gpr_model_destroy(restart_model);
    gpr_model_destroy(normal_model);
    gpr_model_destroy(probe_model);
    gpr_model_destroy(uninitialized);
    gpr_atoms_destroy(atoms);
}

/* A refused dense mean Hessian is reported as GPR_ERR_UNSUPPORTED and leaves
 * H_out as it was. Two coincident atoms put the query on the pole of the
 * inverse-distance descriptor. The default model prepares its HS-SVD block
 * there, the block does not apply, and that refusal is final: the dense call
 * and the action both return GPR_ERR_UNSUPPORTED and do not write their
 * outputs. Neither falls through to the exact kernel or a stencil. A
 * non-finite query is refused before any assembly. */
static void test_model_hessian_refusal(void)
{
    const double good_query[N_COORDS] = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0};
    const double coincident[N_COORDS] = {0.3, -0.1, 0.2, 0.3, -0.1, 0.2};
    const double v[N_COORDS] = {0.3, -0.7, 0.2, 0.5, 1.1, -0.4};
    const double sentinel = -3.5;
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = trained_model(GPR_MODEL_GP, atoms);
    double h[N_COORDS * N_COORDS], hv[N_COORDS], nan_query[N_COORDS];
    int i;

    CHECK(gpr_model_predict_hessian(model, good_query, h, N_COORDS) ==
          GPR_SUCCESS);

    for (i = 0; i < N_COORDS * N_COORDS; ++i)
        h[i] = sentinel;
    CHECK(gpr_model_predict_hessian(model, coincident, h, N_COORDS) ==
          GPR_ERR_UNSUPPORTED);
    CHECK(gpr_last_status() == GPR_ERR_UNSUPPORTED);
    for (i = 0; i < N_COORDS * N_COORDS; ++i)
        CHECK(h[i] == sentinel);
    for (i = 0; i < N_COORDS; ++i)
        hv[i] = sentinel;
    CHECK(gpr_model_predict_hessian_action(model, coincident, v, hv,
                                           N_COORDS) == GPR_ERR_UNSUPPORTED);
    CHECK(gpr_last_status() == GPR_ERR_UNSUPPORTED);
    for (i = 0; i < N_COORDS; ++i)
        CHECK(hv[i] == sentinel);

    memcpy(nan_query, good_query, sizeof(nan_query));
    nan_query[4] = NAN;
    CHECK(gpr_model_predict_hessian(model, nan_query, h, N_COORDS) ==
          GPR_ERR_UNSUPPORTED);
    for (i = 0; i < N_COORDS * N_COORDS; ++i)
        CHECK(h[i] == sentinel);

    /* The refusal belongs to that query: the next one is answered. */
    CHECK(gpr_model_predict_hessian(model, good_query, h, N_COORDS) ==
          GPR_SUCCESS);
    for (i = 0; i < N_COORDS * N_COORDS; ++i)
        CHECK(isfinite(h[i]));

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

int main(void)
{
    test_atoms_descriptor();
    test_hssvd_backend();
    test_model_predictions();
    test_checked_extents();
    test_model_hessian();
    test_model_hessian_refusal();
    test_model_hyperparameters();
    test_tp_prefactor();
    test_analytic_potentials();
    test_introspection();
    test_neb_result_accessors();
    test_gp_mode_needs_gp_entry_point();
    test_defaults_plus_search_runs_gp();
    test_potential_search_types_atoms_by_element();
    test_loo_calibration();
    test_marginal_likelihood_restarts();
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    return failures ? 1 : 0;
}
