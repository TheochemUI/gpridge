/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * Every gpr_bq_* function from a strict C99 translation unit, with closed-form
 * values. One noiseless observation (x0 = 0.3, y = 1.5) of a squared
 * exponential process with signal variance 2 and length scale 0.5.
 */

#include <math.h>
#include <stdio.h>

#include "gpr/capi/gpr_optim_c.h"

static int failures = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: check failed: %s (last error: %s)\n", \
                    __FILE__, __LINE__, #cond, gpr_last_error());         \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

#define NEAR(a, b, tol) CHECK(fabs((a) - (b)) <= (tol))

static const double kClosedForm = 1e-10;

static gpr_bq_config_t scenario_config(void)
{
    gpr_bq_config_t c = gpr_bq_config_defaults();
    c.dimension = 1;
    c.kernel = GPR_BQ_KERNEL_SE;
    c.hyper_mode = GPR_BQ_HYPER_FIXED;
    c.magn_sigma2 = 2.0;
    c.lengthscale = 0.5;
    c.use_prior_mean = 0;
    return c;
}

static gpr_bq_t scenario(void)
{
    const gpr_bq_config_t c = scenario_config();
    const double x = 0.3, y = 1.5, noise = 0.0;
    gpr_bq_t bq = gpr_bq_create(&c);
    CHECK(bq != NULL);
    CHECK(gpr_bq_train_checked(bq, &x, 1, &y, 1, &noise, 1, 1, 1) ==
          GPR_SUCCESS);
    return bq;
}

static void predict_at(gpr_bq_t bq, double q, double* mean, double* var)
{
    CHECK(gpr_bq_predict_batch_checked(bq, &q, 1, mean, 1, var, 1, 1, 1) ==
          GPR_SUCCESS);
}

static void test_queries_and_state(void)
{
    gpr_bq_config_t c = scenario_config();
    gpr_bq_t many, bq;
    double mean, var, z, omega, out;
    const double lower = 0.0, upper = 1.0, x = 0.3, scale = 0.25, bad = -1.0;

    c.dimension = 3;
    c.ard = 1;
    many = gpr_bq_create(&c);
    CHECK(many != NULL);
    CHECK(gpr_bq_dimension(many) == 3);
    CHECK(gpr_bq_n_lengthscales(many) == 3);
    CHECK(gpr_bq_n_observations(many) == 0);
    gpr_bq_destroy(many);
    c.dimension = 0;
    CHECK(gpr_bq_create(&c) == NULL);
    CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);

    bq = scenario();
    predict_at(bq, 0.3, &mean, &var);
    NEAR(mean, 1.5, kClosedForm);
    NEAR(var, 0.0, kClosedForm);
    predict_at(bq, 0.8, &mean, &var);
    NEAR(mean, 0.9097959895689501, kClosedForm);
    NEAR(var, 1.2642411176571153, kClosedForm);
    CHECK(gpr_bq_kernel_mean_checked(bq, &lower, 1, &upper, 1, &x, 1, 1, 1, &z,
                                     1) == GPR_SUCCESS);
    NEAR(z, 1.6167507298728494, kClosedForm);
    CHECK(gpr_bq_kernel_double_integral_checked(bq, &lower, 1, &upper, 1, 1,
                                                &omega) == GPR_SUCCESS);
    NEAR(omega, 1.527911309881829, kClosedForm);

    CHECK(gpr_bq_get_magn_sigma2(bq, &out) == GPR_SUCCESS && out == 2.0);
    CHECK(gpr_bq_get_extra_sigma2(bq, &out) == GPR_SUCCESS && out == 0.0);
    CHECK(gpr_bq_get_lengthscales_checked(bq, &out, 1) == GPR_SUCCESS &&
          out == 0.5);
    CHECK(gpr_bq_set_lengthscales_checked(bq, &scale, 1) == GPR_SUCCESS);
    CHECK(gpr_bq_get_magn_sigma2(bq, &out) == GPR_SUCCESS && out == 2.0);
    predict_at(bq, 0.8, &mean, &var);
    NEAR(mean, 0.20300292485491905, kClosedForm);
    CHECK(gpr_bq_set_magn_sigma2(bq, 3.0) == GPR_SUCCESS);
    CHECK(gpr_bq_get_lengthscales_checked(bq, &out, 1) == GPR_SUCCESS &&
          out == 0.25);
    predict_at(bq, 0.8, &mean, &var);
    NEAR(var, 2.9450530833337973, kClosedForm);
    CHECK(gpr_bq_set_extra_sigma2(bq, 0.5) == GPR_SUCCESS);
    predict_at(bq, 0.3, &mean, &var);
    NEAR(mean, 1.2857142857142858, kClosedForm);
    NEAR(var, 0.4285714285714284, kClosedForm);
    CHECK(gpr_bq_set_lengthscales_checked(bq, &bad, 1) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_set_magn_sigma2(bq, 0.0) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_set_extra_sigma2(bq, -0.5) == GPR_ERR_INVALID_ARG);

    c = scenario_config();
    c.dimension = 2;
    CHECK(gpr_bq_n_observations(bq) == 1);
    CHECK(gpr_bq_reset(bq, &c) == GPR_SUCCESS);
    CHECK(gpr_bq_n_observations(bq) == 0);
    CHECK(gpr_bq_dimension(bq) == 2);
    gpr_bq_destroy(bq);
}

static void test_basis_and_measures(void)
{
    gpr_bq_config_t c = scenario_config();
    gpr_bq_t bq = scenario(), flat, affine;
    gpr_bq_uncertainty_t uncertainty;
    gpr_bq_basis_t basis;
    const double flat_x[3] = {0.2, 0.5, 0.8}, flat_y[3] = {3.7, 3.7, 3.7};
    const double aff_x[3] = {0.1, 0.4, 0.9}, aff_y[3] = {1.3, 1.9, 2.9};
    const double zeros[3] = {0.0, 0.0, 0.0};
    const double lo = 0.0, hi2 = 2.0, hi1 = 1.0, mu = 0.4, var = 0.09;
    const double mu2 = 0.5, var2 = 0.04, none = 0.0;
    double m, v, mass;

    CHECK(gpr_bq_get_basis(bq, &basis) == GPR_SUCCESS &&
          basis == GPR_BQ_BASIS_FOLLOW_CONFIG);
    CHECK(gpr_bq_set_basis(bq, GPR_BQ_BASIS_CONSTANT) == GPR_SUCCESS);
    CHECK(gpr_bq_get_basis(bq, &basis) == GPR_SUCCESS &&
          basis == GPR_BQ_BASIS_CONSTANT);
    CHECK(gpr_bq_set_basis(bq, GPR_BQ_BASIS_AFFINE) == GPR_ERR_INVALID_ARG);
    gpr_bq_destroy(bq);

    c.use_prior_mean = 1;
    flat = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(flat, flat_x, 3, flat_y, 3, zeros, 3, 3, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_integrate_measure_checked(flat, GPR_BQ_MEASURE_GAUSSIAN, &lo,
                                           1, &hi2, 1, &mu, 1, &var, 1, 1, &m,
                                           &v, &mass) == GPR_SUCCESS);
    NEAR(m, 3.7, 1e-12);
    CHECK(mass == 1.0);
    CHECK(gpr_bq_integrate_measure_checked(flat, GPR_BQ_MEASURE_LEBESGUE_BOX,
                                           &lo, 1, &hi2, 1, &none, 0, &none, 0,
                                           1, &m, &v, &mass) == GPR_SUCCESS);
    NEAR(m, 7.4, 1e-12);
    CHECK(mass == 2.0);
    CHECK(gpr_bq_integrate_measure_checked(flat, GPR_BQ_MEASURE_UNIFORM_BOX,
                                           &lo, 1, &hi2, 1, &none, 0, &none, 0,
                                           1, &m, &v, &mass) == GPR_SUCCESS);
    NEAR(m, 3.7, 1e-12);
    CHECK(gpr_bq_integrate_uncertainty_checked(flat, GPR_BQ_MEASURE_GAUSSIAN,
                                               &lo, 1, &hi2, 1, &mu, 1, &var, 1,
                                               1, &uncertainty) == GPR_SUCCESS);
    NEAR(uncertainty.mean, 3.7, 1e-12);
    CHECK(uncertainty.measure_mass == 1.0);
    gpr_bq_destroy(flat);

    c = scenario_config();
    affine = gpr_bq_create(&c);
    CHECK(gpr_bq_set_basis(affine, GPR_BQ_BASIS_AFFINE) == GPR_SUCCESS);
    CHECK(gpr_bq_train_checked(affine, aff_x, 3, aff_y, 3, zeros, 3, 3, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_integrate_measure_checked(affine, GPR_BQ_MEASURE_GAUSSIAN, &lo,
                                           1, &hi1, 1, &mu2, 1, &var2, 1, 1, &m,
                                           &v, &mass) == GPR_SUCCESS);
    NEAR(m, 2.1, 1e-12);
    gpr_bq_destroy(affine);
}

static void test_training_and_fit(void)
{
    gpr_bq_config_t c = scenario_config();
    gpr_bq_t grown, bounded;
    gpr_marginal_likelihood_report_t report;
    const double x0[3] = {0.0, 0.3, 0.6}, y0[3] = {0.0, 0.09, 0.36};
    const double x1[2] = {0.9, 1.0}, y1[2] = {0.81, 1.0};
    const double tiny[3] = {1e-8, 1e-8, 1e-8};
    const double bx[3] = {0.2, 0.5, 0.8}, by[3] = {1.0, 1.4, 1.1};
    const double bn[3] = {1e-6, 1e-6, 1e-6};
    const double lo = 0.0, hi = 1.0;
    double fitted, stored, signal;

    c.magn_sigma2 = 1.0;
    c.lengthscale = 0.4;
    grown = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(grown, x0, 3, y0, 3, tiny, 3, 3, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_append_checked(grown, x1, 2, y1, 2, tiny, 2, 2, 1, 0) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_n_observations(grown) == 5);
    CHECK(gpr_bq_get_lengthscales_checked(grown, &stored, 1) == GPR_SUCCESS &&
          stored == 0.4);
    CHECK(gpr_bq_fit_hyperparameters_checked(grown, GPR_BQ_HYPER_ML, &report,
                                             &fitted, 1) == GPR_SUCCESS);
    CHECK(report.n_lengthscales == 1);
    CHECK(gpr_bq_get_lengthscales_checked(grown, &stored, 1) == GPR_SUCCESS &&
          stored == fitted);
    CHECK(gpr_bq_get_magn_sigma2(grown, &signal) == GPR_SUCCESS &&
          report.signal_variance == signal);
    gpr_bq_destroy(grown);

    c = scenario_config();
    bounded = gpr_bq_create(&c);
    CHECK(gpr_bq_train_bounded_checked(bounded, bx, 3, by, 3, bn, 3, &lo, 1,
                                       &hi, 1, 3, 1) == GPR_SUCCESS);
    CHECK(gpr_bq_n_observations(bounded) == 3);
    gpr_bq_destroy(bounded);
}

static void test_reports_and_selection(void)
{
    gpr_bq_config_t c = scenario_config();
    gpr_bq_t pick, bq;
    gpr_bq_integral_report_t report;
    gpr_calibration_report_t summary;
    gpr_bq_loo_report_t loo;
    const double px[2] = {0.1, 0.9}, py[2] = {0.2, 0.4}, pn[2] = {1e-6, 1e-6};
    const double candidates[4] = {0.15, 0.5, 0.52, 0.95};
    const double rx[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const double ry[5] = {-0.6, -0.1, 0.4, 0.9, 1.4};
    const double rn[5] = {0.0, 1e-4, 2e-4, 1e-4, 0.0};
    const double limits[3] = {0.25, 0.75, 1.0};
    const double lo = 0.0, hi = 1.0;
    double reductions[4], steps[2], mean, var, means[3], cov[9];
    double draws[12], again[12], scores[5];
    int selected[2], best = 0, i;

    c.use_prior_mean = 1;
    pick = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(pick, px, 2, py, 2, pn, 2, 2, 1) == GPR_SUCCESS);
    CHECK(gpr_bq_candidate_variance_reduction_checked(
              pick, &lo, 1, &hi, 1, candidates, 4, NULL, 0, 4, 1, reductions,
              4) == GPR_SUCCESS);
    CHECK(gpr_bq_select_batch_candidates_checked(
              pick, &lo, 1, &hi, 1, candidates, 4, NULL, 0, 4, 1, 2, selected,
              2, steps, 2) == GPR_SUCCESS);
    for (i = 1; i < 4; ++i)
        if (reductions[i] > reductions[best]) best = i;
    CHECK(selected[0] == best);
    NEAR(steps[0], reductions[best], 1e-12);
    CHECK(selected[1] != selected[0]);
    gpr_bq_destroy(pick);

    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, rx, 5, ry, 5, rn, 5, 5, 1) == GPR_SUCCESS);
    CHECK(gpr_bq_integrate_checked(bq, &lo, 1, &hi, 1, 1, &mean, &var) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_integrate_report_checked(bq, &lo, 1, &hi, 1, 1, &report) ==
          GPR_SUCCESS);
    CHECK(report.mean == mean);
    CHECK(gpr_bq_integrate_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1,
                                              means, 3, cov, 9) == GPR_SUCCESS);
    NEAR(cov[8], var, 1e-10);
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1, 4, 7,
                                           draws, 12) == GPR_SUCCESS);
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1, 4, 7,
                                           again, 12) == GPR_SUCCESS);
    for (i = 0; i < 12; ++i)
        CHECK(draws[i] == again[i]);
    CHECK(gpr_bq_calibrate_loo_checked(bq, 0.9, &summary) == GPR_SUCCESS);
    CHECK(summary.components == 5);
    CHECK(gpr_bq_calibrate_loo_scores_checked(bq, 0.9, &loo, scores, 5) ==
          GPR_SUCCESS);
    CHECK(loo.z_score_count == 5);
    gpr_bq_destroy(bq);
}

int main(void)
{
    test_queries_and_state();
    test_basis_and_measures();
    test_training_and_fit();
    test_reports_and_selection();
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    return failures ? 1 : 0;
}
