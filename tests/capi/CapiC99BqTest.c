/* SPDX-License-Identifier: MIT
 * Copyright (c) gpridge developers
 * See LICENSE for details.
 *
 * Every gpr_bq_* function from a strict C99 translation unit, with closed-form
 * values. One noiseless observation (x0 = 0.3, y = 1.5) of a squared
 * exponential process with signal variance 2 and length scale 0.5.
 *
 * test_reference_values adds a five-observation scenario whose every
 * expected number comes from the independent mpmath model in
 * tests/capi/bq_c99_references.py (kernel k = s2 exp(-r^2 / (2 l^2)), noise
 * plus s2 * jitter on the diagonal, 40 digits). The library agrees with those
 * references to about 1e-13; the checks use 1e-11.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    gpr_bq_fit_report_t report;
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
    CHECK(report.failed_trials == 0);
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

static const double kReference = 1e-11;

static const double kFiveX[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
static const double kFiveY[5] = {-0.6, -0.1, 0.4, 0.9, 1.4};
static const double kFiveNoise[5] = {1e-3, 2e-3, 3e-3, 2e-3, 1e-3};

static gpr_bq_t five(void)
{
    const gpr_bq_config_t c = scenario_config();
    gpr_bq_t bq = gpr_bq_create(&c);
    CHECK(bq != NULL);
    CHECK(gpr_bq_train_checked(bq, kFiveX, 5, kFiveY, 5, kFiveNoise, 5, 5, 1) ==
          GPR_SUCCESS);
    return bq;
}

static void check_five_integral(gpr_bq_t bq, double mean_ref, double var_ref)
{
    const double lo = 0.0, hi = 1.0;
    double mean, var;
    CHECK(gpr_bq_integrate_checked(bq, &lo, 1, &hi, 1, 1, &mean, &var) ==
          GPR_SUCCESS);
    NEAR(mean, mean_ref, kReference);
    NEAR(var, var_ref, kReference);
}

static void test_reference_queries(void)
{
    const double lo = 0.0, hi = 1.0, sub_lo = 0.2, sub_hi = 0.7;
    const double q[3] = {0.3, 0.9, 1.4};
    const double kernel_mean_ref[3] = {1.6167507298728498, 1.361924812229619,
                                       0.52463797029074463};
    const double p[2] = {0.1, 0.6};
    const double mean_ref[2] = {-0.40946496487578145, 0.59590824225184867};
    const double var_ref[2] = {0.0016072666893595351, 0.0018531097516670558};
    double z[3], omega, mean[2], var[2], out;
    gpr_bq_t bq = five();
    int i;

    CHECK(gpr_bq_predict_batch_checked(bq, p, 2, mean, 2, var, 2, 2, 1) ==
          GPR_SUCCESS);
    for (i = 0; i < 2; ++i) {
        NEAR(mean[i], mean_ref[i], kReference);
        NEAR(var[i], var_ref[i], kReference);
    }
    CHECK(gpr_bq_predict_batch_checked(bq, p, 2, mean, 2, NULL, 0, 2, 1) ==
          GPR_SUCCESS);
    NEAR(mean[1], mean_ref[1], kReference);
    CHECK(gpr_bq_predict_batch_checked(bq, p, 2, mean, 1, var, 2, 2, 1) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_predict_batch_checked(bq, p, 2, mean, 2, var, 2, 2, 2) ==
          GPR_ERR_INVALID_ARG);

    CHECK(gpr_bq_kernel_mean_checked(bq, &lo, 1, &hi, 1, q, 3, 3, 1, z, 3) ==
          GPR_SUCCESS);
    for (i = 0; i < 3; ++i)
        NEAR(z[i], kernel_mean_ref[i], kReference);
    CHECK(gpr_bq_kernel_mean_checked(bq, &lo, 1, &hi, 1, q, 3, 3, 1, z, 2) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_kernel_double_integral_checked(bq, &sub_lo, 1, &sub_hi, 1, 1,
                                                &omega) == GPR_SUCCESS);
    NEAR(omega, 0.46215505160478223, kReference);
    CHECK(gpr_bq_kernel_double_integral_checked(bq, &sub_hi, 1, &sub_lo, 1, 1,
                                                &omega) == GPR_ERR_INVALID_ARG);

    check_five_integral(bq, 0.40054372659219653, 0.00051880275775222321);
    {
        const double ls = 0.3;
        CHECK(gpr_bq_set_lengthscales_checked(bq, &ls, 1) == GPR_SUCCESS);
        check_five_integral(bq, 0.40146396427075998, 0.00061267490879678979);
        CHECK(gpr_bq_set_magn_sigma2(bq, 3.0) == GPR_SUCCESS);
        check_five_integral(bq, 0.401482397007348, 0.00066479253973321373);
        CHECK(gpr_bq_predict_batch_checked(bq, &p[1], 1, mean, 1, var, 1, 1,
                                           1) == GPR_SUCCESS);
        NEAR(mean[0], 0.57305127902693166, kReference);
        NEAR(var[0], 0.0069010332123561024, kReference);
        CHECK(gpr_bq_set_extra_sigma2(bq, 0.01) == GPR_SUCCESS);
        check_five_integral(bq, 0.40130504823194986, 0.0030761887301760595);
        CHECK(gpr_bq_predict_batch_checked(bq, &p[1], 1, mean, 1, var, 1, 1,
                                           1) == GPR_SUCCESS);
        NEAR(mean[0], 0.57372174148483737, kReference);
        NEAR(var[0], 0.015005700002089685, kReference);
        CHECK(gpr_bq_get_extra_sigma2(bq, &out) == GPR_SUCCESS && out == 0.01);
    }
    gpr_bq_destroy(bq);

    CHECK(gpr_bq_predict_batch_checked(NULL, p, 2, mean, 2, var, 2, 2, 1) ==
          GPR_ERR_NULL_HANDLE);
    CHECK(gpr_bq_kernel_mean_checked(NULL, &lo, 1, &hi, 1, q, 3, 3, 1, z, 3) ==
          GPR_ERR_NULL_HANDLE);
    CHECK(gpr_bq_set_magn_sigma2(NULL, 1.0) == GPR_ERR_NULL_HANDLE);
    CHECK(gpr_bq_set_extra_sigma2(NULL, 1.0) == GPR_ERR_NULL_HANDLE);
    CHECK(gpr_bq_n_lengthscales(NULL) == 0);
}

static void test_reference_reset(void)
{
    gpr_bq_config_t c = scenario_config();
    const double x = 0.3, y = 1.5, noise = 0.0, query = 0.8;
    const double lo = 0.0, hi = 1.0;
    double mean, var, m, v;
    gpr_bq_t bq = five();

    CHECK(gpr_bq_n_observations(bq) == 5);
    c.magn_sigma2 = 3.0;
    c.lengthscale = 0.4;
    CHECK(gpr_bq_reset(bq, &c) == GPR_SUCCESS);
    CHECK(gpr_bq_n_observations(bq) == 0);
    CHECK(gpr_bq_predict_batch_checked(bq, &query, 1, &mean, 1, &var, 1, 1,
                                       1) == GPR_ERR_NOT_TRAINED);
    CHECK(gpr_bq_train_checked(bq, &x, 1, &y, 1, &noise, 1, 1, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_predict_batch_checked(bq, &query, 1, &mean, 1, &var, 1, 1,
                                       1) == GPR_SUCCESS);
    NEAR(mean, 0.68675004265673464, kReference);
    NEAR(var, 2.3711658385473354, kReference);
    CHECK(gpr_bq_integrate_checked(bq, &lo, 1, &hi, 1, 1, &m, &v) ==
          GPR_SUCCESS);
    NEAR(m, 1.1028865980622914, kReference);
    NEAR(v, 0.43096481381769063, kReference);
    gpr_bq_destroy(bq);

    c = scenario_config();
    c.dimension = 3;
    c.ard = 0;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_n_lengthscales(bq) == 1);
    c.ard = 1;
    CHECK(gpr_bq_reset(bq, &c) == GPR_SUCCESS);
    CHECK(gpr_bq_n_lengthscales(bq) == 3);
    gpr_bq_destroy(bq);
    CHECK(gpr_bq_reset(NULL, &c) == GPR_ERR_NULL_HANDLE);
}

static void test_reference_integrals(void)
{
    const double lo = 0.0, hi = 1.0;
    const double limits[3] = {0.25, 0.75, 1.0};
    const double mean_ref[3] = {-0.089115706721386525, 0.11026809894569875,
                                0.40054372659219653};
    const double cov_ref[9] = {
        8.0739234980499116e-5, 9.4039049981597859e-5,  0.0001024260661921565,
        9.4039049981597859e-5, 0.00039468986034840932, 0.00041637669156006671,
        0.0001024260661921565, 0.00041637669156006671, 0.00051880275775222321};
    gpr_bq_integral_report_t report;
    gpr_bq_uncertainty_t uncertainty;
    double means[3], cov[9], mean, var;
    gpr_bq_t bq = five();
    int i;

    CHECK(gpr_bq_integrate_checked(bq, &lo, 1, &hi, 1, 1, &mean, &var) ==
          GPR_SUCCESS);
    NEAR(mean, 0.40054372659219653, kReference);
    NEAR(var, 0.00051880275775222321, kReference);

    CHECK(gpr_bq_integrate_report_checked(bq, &lo, 1, &hi, 1, 1, &report) ==
          GPR_SUCCESS);
    NEAR(report.mean, 0.40054372659219653, kReference);
    NEAR(report.variance, 0.00051880275775222321, kReference);
    NEAR(report.std_dev, sqrt(0.00051880275775222321), kReference);
    NEAR(report.prior_integral_variance, 1.5279113098818291, kReference);
    NEAR(report.explained_variance, 1.5273925071240769, kReference);
    NEAR(report.aleatoric_variance, 0.00050921858693727329, kReference);
    NEAR(report.epistemic_variance, 9.5841708149499233e-6, kReference);
    NEAR(report.mean_shift_variance, 0.0, kReference);
    CHECK(report.quadrature_models == 1);

    CHECK(gpr_bq_integrate_uncertainty_checked(bq, GPR_BQ_MEASURE_LEBESGUE_BOX,
                                               &lo, 1, &hi, 1, NULL, 0, NULL, 0,
                                               1, &uncertainty) == GPR_SUCCESS);
    NEAR(uncertainty.mean, 0.40054372659219653, kReference);
    NEAR(uncertainty.gp_variance, 9.5841708149499233e-6, kReference);
    NEAR(uncertainty.observation_noise_variance, 0.00050921858693727329,
         kReference);
    NEAR(uncertainty.loo_predictive_scale, 0.42973166114419985, kReference);
    NEAR(uncertainty.measure_mass, 1.0, kReference);

    CHECK(gpr_bq_integrate_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1,
                                              means, 3, cov, 9) == GPR_SUCCESS);
    for (i = 0; i < 3; ++i)
        NEAR(means[i], mean_ref[i], kReference);
    for (i = 0; i < 9; ++i)
        NEAR(cov[i], cov_ref[i], kReference);
    CHECK(gpr_bq_integrate_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1,
                                              means, 2, cov,
                                              9) == GPR_ERR_INVALID_ARG);

    gpr_bq_destroy(bq);
}

static void test_reference_sampling(void)
{
    enum { kDraws = 40000 };
    const double lo = 0.0;
    const double limits[3] = {0.25, 0.75, 1.0};
    const double mean_ref[3] = {-0.089115706721386525, 0.11026809894569875,
                                0.40054372659219653};
    const double cov_ref[9] = {
        8.0739234980499116e-5, 9.4039049981597859e-5,  0.0001024260661921565,
        9.4039049981597859e-5, 0.00039468986034840932, 0.00041637669156006671,
        0.0001024260661921565, 0.00041637669156006671, 0.00051880275775222321};
    double* draws = (double*)malloc(sizeof(double) * kDraws * 3);
    double* other = (double*)malloc(sizeof(double) * kDraws * 3);
    double mean[3] = {0, 0, 0}, cov[9] = {0};
    gpr_bq_t bq = five();
    int d, i, j, differs = 0;

    CHECK(draws != NULL && other != NULL);
    if (draws == NULL || other == NULL) {
        free(draws);
        free(other);
        gpr_bq_destroy(bq);
        return;
    }
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1, kDraws,
                                           11, draws,
                                           kDraws * 3) == GPR_SUCCESS);
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1, kDraws,
                                           12, other,
                                           kDraws * 3) == GPR_SUCCESS);
    for (d = 0; d < 3 * kDraws; ++d)
        if (draws[d] != other[d]) ++differs;
    CHECK(differs > 3 * kDraws / 2);
    for (d = 0; d < kDraws; ++d)
        for (i = 0; i < 3; ++i)
            mean[i] += draws[3 * d + i] / kDraws;
    for (d = 0; d < kDraws; ++d)
        for (i = 0; i < 3; ++i)
            for (j = 0; j < 3; ++j)
                cov[3 * i + j] += (draws[3 * d + i] - mean[i]) *
                                  (draws[3 * d + j] - mean[j]) / (kDraws - 1);
    for (i = 0; i < 3; ++i) {
        NEAR(mean[i], mean_ref[i], 6.0 * sqrt(cov_ref[4 * i] / kDraws));
        for (j = 0; j < 3; ++j)
            NEAR(cov[3 * i + j], cov_ref[3 * i + j],
                 6.0 * sqrt((cov_ref[4 * i] * cov_ref[4 * j] +
                             cov_ref[3 * i + j] * cov_ref[3 * i + j]) /
                            kDraws));
    }
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lo, 1, limits, 3, 3, 1, 0, 11,
                                           draws, 0) == GPR_ERR_INVALID_ARG);
    free(draws);
    free(other);
    gpr_bq_destroy(bq);
}

static void test_reference_loo_and_selection(void)
{
    const double lo = 0.0, hi = 1.0;
    const double z_ref[5] = {-0.45778582408568438, 0.17200558691527081,
                             0.095678753918958562, -0.36037065486030134,
                             0.73835715439681628};
    const double candidates[4] = {0.15, 0.5, 0.52, 0.95};
    const double cnoise[4] = {1e-3, 1e-3, 1e-3, 1e-3};
    const double red_ref[4] = {8.1068950660406955e-5, 0.00012921513448291279,
                               0.0001297791908718877, 3.2334813533338618e-5};
    const double red_zero_ref[4] = {
        0.00012330857943946501, 0.00019048849054742953, 0.00019169418899005683,
        6.2223127626896056e-5};
    const double step_ref[2] = {0.0001297791908718877, 0.00011216192938584185};
    gpr_calibration_report_t summary;
    gpr_bq_loo_report_t loo;
    double scores[5], red[4], steps[2];
    int selected[2], i;
    gpr_bq_t bq = five();

    CHECK(gpr_bq_calibrate_loo_checked(bq, 0.9, &summary) == GPR_SUCCESS);
    CHECK(summary.components == 5);
    NEAR(summary.mean_standardized_residual, 0.037577003257011988, kReference);
    NEAR(summary.rms_standardized_residual, 0.42973166114419985, kReference);
    NEAR(summary.calibration_scale, 0.42973166114419985, kReference);
    NEAR(summary.empirical_coverage, 1.0, 1e-15);
    NEAR(summary.calibrated_coverage, 0.8, 1e-15);
    NEAR(summary.mean_log_predictive_density, 0.73744478708653027, kReference);
    NEAR(summary.posterior_variance_scale, 1.0, 1e-15);
    NEAR(summary.nominal_probability, 0.9, 1e-15);
    CHECK(gpr_bq_calibrate_loo_checked(bq, 1.0, &summary) ==
          GPR_ERR_INVALID_ARG);

    CHECK(gpr_bq_calibrate_loo_scores_checked(bq, 0.9, &loo, scores, 5) ==
          GPR_SUCCESS);
    CHECK(loo.z_score_count == 5);
    for (i = 0; i < 5; ++i)
        NEAR(scores[i], z_ref[i], kReference);
    NEAR(loo.summary.rms_standardized_residual, 0.42973166114419985,
         kReference);
    CHECK(gpr_bq_calibrate_loo_scores_checked(bq, 0.9, &loo, scores, 4) ==
          GPR_ERR_INVALID_ARG);

    CHECK(gpr_bq_candidate_variance_reduction_checked(
              bq, &lo, 1, &hi, 1, candidates, 4, cnoise, 4, 4, 1, red, 4) ==
          GPR_SUCCESS);
    for (i = 0; i < 4; ++i)
        NEAR(red[i], red_ref[i], kReference);
    CHECK(gpr_bq_candidate_variance_reduction_checked(
              bq, &lo, 1, &hi, 1, candidates, 4, NULL, 0, 4, 1, red, 4) ==
          GPR_SUCCESS);
    for (i = 0; i < 4; ++i)
        NEAR(red[i], red_zero_ref[i], kReference);
    CHECK(gpr_bq_candidate_variance_reduction_checked(
              bq, &lo, 1, &hi, 1, candidates, 4, cnoise, 0, 4, 1, red, 4) ==
          GPR_ERR_INVALID_ARG);

    CHECK(gpr_bq_select_batch_candidates_checked(
              bq, &lo, 1, &hi, 1, candidates, 4, cnoise, 4, 4, 1, 2, selected,
              2, steps, 2) == GPR_SUCCESS);
    CHECK(selected[0] == 2 && selected[1] == 0);
    for (i = 0; i < 2; ++i)
        NEAR(steps[i], step_ref[i], kReference);
    CHECK(gpr_bq_select_batch_candidates_checked(
              bq, &lo, 1, &hi, 1, candidates, 4, cnoise, 4, 4, 1, 5, selected,
              2, steps, 2) == GPR_ERR_INVALID_ARG);
    gpr_bq_destroy(bq);
}

static void test_reference_training(void)
{
    gpr_bq_config_t c = scenario_config();
    const double lo = 0.0, hi = 1.0, tight_lo = 0.1;
    const double first[3] = {0.0, 0.25, 0.5}, first_y[3] = {-0.6, -0.1, 0.4};
    const double first_n[3] = {1e-3, 2e-3, 3e-3};
    const double rest[2] = {0.75, 1.0}, rest_y[2] = {0.9, 1.4};
    const double rest_n[2] = {2e-3, 1e-3};
    const double outside = 1.5, outside_y = 2.0, outside_n = 1e-3;
    const double bad_lo = 1.0, bad_hi = 0.0;
    double query = 0.6, mean, var, before_mean, before_var;
    gpr_bq_t bq = gpr_bq_create(&c);

    CHECK(gpr_bq_train_bounded_checked(bq, kFiveX, 5, kFiveY, 5, kFiveNoise, 5,
                                       &lo, 1, &hi, 1, 5, 1) == GPR_SUCCESS);
    CHECK(gpr_bq_n_observations(bq) == 5);
    check_five_integral(bq, 0.40054372659219653, 0.00051880275775222321);
    CHECK(gpr_bq_predict_batch_checked(bq, &query, 1, &before_mean, 1,
                                       &before_var, 1, 1, 1) == GPR_SUCCESS);
    NEAR(before_mean, 0.59590824225184867, kReference);
    NEAR(before_var, 0.0018531097516670558, kReference);

    CHECK(gpr_bq_append_checked(bq, &outside, 1, &outside_y, 1, &outside_n, 1,
                                1, 1, 0) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_n_observations(bq) == 5);
    CHECK(gpr_bq_train_bounded_checked(bq, kFiveX, 5, kFiveY, 5, kFiveNoise, 5,
                                       &tight_lo, 1, &hi, 1, 5,
                                       1) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_train_bounded_checked(bq, kFiveX, 5, kFiveY, 5, kFiveNoise, 5,
                                       &bad_lo, 1, &bad_hi, 1, 5,
                                       1) == GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_n_observations(bq) == 5);
    CHECK(gpr_bq_predict_batch_checked(bq, &query, 1, &mean, 1, &var, 1, 1,
                                       1) == GPR_SUCCESS);
    CHECK(mean == before_mean && var == before_var);
    gpr_bq_destroy(bq);

    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, first, 3, first_y, 3, first_n, 3, 3, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_append_checked(bq, rest, 2, rest_y, 2, rest_n, 2, 2, 1, 0) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_n_observations(bq) == 5);
    check_five_integral(bq, 0.40054372659219653, 0.00051880275775222321);
    CHECK(gpr_bq_predict_batch_checked(bq, &query, 1, &mean, 1, &var, 1, 1,
                                       1) == GPR_SUCCESS);
    NEAR(mean, 0.59590824225184867, kReference);
    NEAR(var, 0.0018531097516670558, kReference);
    CHECK(gpr_bq_append_checked(bq, rest, 2, rest_y, 1, rest_n, 2, 2, 1, 0) ==
          GPR_ERR_INVALID_ARG);
    CHECK(gpr_bq_n_observations(bq) == 5);
    gpr_bq_destroy(bq);

    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_append_checked(bq, rest, 2, rest_y, 2, rest_n, 2, 2, 1, 0) ==
          GPR_ERR_NOT_TRAINED);
    gpr_bq_destroy(bq);
    CHECK(gpr_bq_append_checked(NULL, rest, 2, rest_y, 2, rest_n, 2, 2, 1, 0) ==
          GPR_ERR_NULL_HANDLE);
    CHECK(gpr_bq_train_bounded_checked(NULL, kFiveX, 5, kFiveY, 5, kFiveNoise,
                                       5, &lo, 1, &hi, 1, 5,
                                       1) == GPR_ERR_NULL_HANDLE);
}

static void test_reference_fit(void)
{
    const double ls_ref = 1.358156462260403;
    const double objective_ref = -0.32334912488037127;
    const double logdet_ref = -14.61020319316335;
    const double quad_ref = 4.77411961135588;
    const double two_pi = 6.283185307179586476925286766559;
    gpr_bq_fit_report_t report;
    gpr_bq_t bq = five();
    double fitted, stored, lengthscales[2];

    CHECK(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, &report,
                                             &fitted, 1) == GPR_SUCCESS);
    NEAR(fitted, ls_ref, 1e-6);
    NEAR(report.log_determinant, logdet_ref, 1e-6);
    NEAR(report.quadratic, quad_ref, 1e-6);
    NEAR(report.objective, objective_ref, 1e-6);
    NEAR(report.objective,
         0.5 * (5.0 * log(two_pi) + report.log_determinant + report.quadratic),
         1e-12);
    NEAR(report.signal_variance, 2.0, 1e-12);
    NEAR(report.noise_variance, 0.0, 1e-12);
    CHECK(report.n_lengthscales == 1);
    CHECK(report.failed_trials == 0);
    CHECK(report.optimizer_iterations > 0);
    CHECK(report.failed_trials == 0);
    CHECK(gpr_bq_get_lengthscales_checked(bq, &stored, 1) == GPR_SUCCESS &&
          stored == fitted);
    CHECK(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, NULL, NULL,
                                             0) == GPR_SUCCESS);
    CHECK(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, NULL,
                                             lengthscales,
                                             0) == GPR_ERR_INVALID_ARG);
    gpr_bq_destroy(bq);
    CHECK(gpr_bq_fit_hyperparameters_checked(NULL, GPR_BQ_HYPER_ML, &report,
                                             &fitted,
                                             1) == GPR_ERR_NULL_HANDLE);
}

static gpr_bq_config_t singular_config(double extra_sigma2)
{
    gpr_bq_config_t c = scenario_config();
    c.magn_sigma2 = 1.0;
    c.lengthscale = 0.5;
    c.extra_sigma2 = extra_sigma2;
    c.jitter_sigma2 = 0.0;
    c.kappa_max = 1e30;
    return c;
}

/* Two observations at one location make the covariance exactly singular. A
 * factorization failure is GPR_ERR_CHOLESKY (-5), never GPR_ERR_OPTIMIZER,
 * and the model keeps what it had. */
static void test_singular_covariance_status(void)
{
    const gpr_bq_config_t c = singular_config(0.0);
    const double x[2] = {0.5, 0.5}, y[2] = {0.0, 1.0}, noise[2] = {0.0, 0.0};
    const double lo = 0.0, hi = 1.0, one_x = 0.5, one_y = 0.25, one_n = 0.0;
    gpr_bq_t bq = gpr_bq_create(&c);

    CHECK(GPR_ERR_CHOLESKY == -5);
    CHECK(gpr_bq_train_checked(bq, x, 2, y, 2, noise, 2, 2, 1) ==
          GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(strstr(gpr_last_error(), "Cholesky") != NULL);
    CHECK(gpr_bq_n_observations(bq) == 0);
    CHECK(gpr_bq_train_bounded_checked(bq, x, 2, y, 2, noise, 2, &lo, 1, &hi, 1,
                                       2, 1) == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_n_observations(bq) == 0);

    CHECK(gpr_bq_train_checked(bq, &one_x, 1, &one_y, 1, &one_n, 1, 1, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_append_checked(bq, &one_x, 1, y + 1, 1, &one_n, 1, 1, 1, 0) ==
          GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_n_observations(bq) == 1);
    CHECK(gpr_bq_append_checked(bq, &one_x, 1, y + 1, 1, &one_n, 1, 1, 1, 1) ==
          GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_n_observations(bq) == 1);
    gpr_bq_destroy(bq);
}

/* Every separation below is at least 64 length scales, so the covariance is
 * exactly the identity and the affine basis Gram matrix is diag(4, 2, 3). The
 * observation at (0, 1.5) alone fixes the x2 coefficient: its leave-one-out
 * precision 1 - (1/4 + 2.25/3) is exactly zero. That numerical failure is
 * GPR_ERR_CHOLESKY (-5), like a covariance that does not factor, never
 * GPR_ERR_OPTIMIZER, and the model keeps what it had. */
static void test_numerical_failure_status(void)
{
    gpr_bq_config_t c = scenario_config();
    const double x[8] = {-1.0, -0.5, 1.0, -0.5, 0.0, 1.5, 0.0, -0.5};
    const double y[4] = {0.25, 2.0, -0.5, 1.0};
    const double lo[2] = {-1.0, -0.5}, hi[2] = {1.0, 1.5};
    int basis = -2;
    gpr_bq_t bq;

    c.dimension = 2;
    c.magn_sigma2 = 1.0;
    c.lengthscale = 1.0 / 64.0;
    c.jitter_sigma2 = 0.0;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_set_basis(bq, GPR_BQ_BASIS_AFFINE) == GPR_SUCCESS);
    CHECK(gpr_bq_train_checked(bq, x, 8, y, 4, NULL, 0, 4, 2) ==
          GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(strstr(gpr_last_error(), "leave-one-out precision") != NULL);
    CHECK(gpr_bq_n_observations(bq) == 0);
    CHECK(gpr_bq_train_bounded_checked(bq, x, 8, y, 4, NULL, 0, lo, 2, hi, 2, 4,
                                       2) == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_n_observations(bq) == 0);

    /* Three observations determine the basis with no score left over; the
     * fourth, on the line through the first two, leaves (0, 1.5) alone. */
    CHECK(gpr_bq_train_checked(bq, x, 6, y, 3, NULL, 0, 3, 2) == GPR_SUCCESS);
    CHECK(gpr_bq_append_checked(bq, x + 6, 2, y + 3, 1, NULL, 0, 1, 2, 0) ==
          GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_n_observations(bq) == 3);

    CHECK(gpr_bq_set_basis(bq, GPR_BQ_BASIS_CONSTANT) == GPR_SUCCESS);
    CHECK(gpr_bq_train_checked(bq, x, 8, y, 4, NULL, 0, 4, 2) == GPR_SUCCESS);
    CHECK(gpr_bq_set_basis(bq, GPR_BQ_BASIS_AFFINE) == GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_get_basis(bq, &basis) == GPR_SUCCESS);
    CHECK(basis == GPR_BQ_BASIS_CONSTANT);
    gpr_bq_destroy(bq);
}

/* A diagonal that overflows to infinity stops the covariance eigensolver.
 * That is a numerical failure at fixed hyperparameters, so train and the
 * setters that refit return GPR_ERR_CHOLESKY and keep the model. */
static void test_overflowing_covariance_status(void)
{
    gpr_bq_config_t c = scenario_config();
    const double x[3] = {0.0, 0.5, 1.0}, y[3] = {0.0, 1.0, 0.5};
    const double huge_noise[3] = {1e308, 1e308, 1e308};
    double value = -1.0;
    gpr_bq_t bq;

    c.lengthscale = 0.3;
    c.magn_sigma2 = 1.5e308;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, x, 3, y, 3, huge_noise, 3, 3, 1) ==
          GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(strstr(gpr_last_error(), "eigensolver") != NULL);
    CHECK(gpr_bq_n_observations(bq) == 0);
    gpr_bq_destroy(bq);

    c.magn_sigma2 = 1e307;
    c.extra_sigma2 = 1e307;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, x, 3, y, 3, NULL, 0, 3, 1) == GPR_SUCCESS);
    CHECK(gpr_bq_set_extra_sigma2(bq, 1.7e308) == GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_get_extra_sigma2(bq, &value) == GPR_SUCCESS);
    CHECK(value == 1e307);
    CHECK(gpr_bq_set_magn_sigma2(bq, 1.7e308) == GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_get_magn_sigma2(bq, &value) == GPR_SUCCESS);
    CHECK(value == 1e307);
    CHECK(gpr_bq_n_observations(bq) == 3);
    gpr_bq_destroy(bq);
}

/* Every observation shares x2, so no affine basis is determined. Isotropic
 * and ARD marginalization both report the invalid argument it is; neither
 * turns it into an optimizer failure. */
static void test_undetermined_basis_status(void)
{
    gpr_bq_config_t c = gpr_bq_config_defaults();
    const double x[8] = {0.0, 0.5, 0.5, 0.5, 1.0, 0.5, 0.25, 0.5};
    const double y[4] = {0.0, 0.3, 1.0, 0.1};
    int ard;

    c.dimension = 2;
    for (ard = 0; ard <= 1; ++ard) {
        gpr_bq_t bq;
        c.ard = ard;
        bq = gpr_bq_create(&c);
        CHECK(gpr_bq_set_basis(bq, GPR_BQ_BASIS_AFFINE) == GPR_SUCCESS);
        CHECK(gpr_bq_train_checked(bq, x, 8, y, 4, NULL, 0, 4, 2) ==
              GPR_ERR_INVALID_ARG);
        CHECK(gpr_last_status() == GPR_ERR_INVALID_ARG);
        CHECK(strstr(gpr_last_error(), "rank deficient") != NULL);
        CHECK(gpr_bq_n_observations(bq) == 0);
        gpr_bq_destroy(bq);
    }
}

/* One observed location, no box: every span is the floor sqrt(eps) = 2^-26
 * and the minimum separation equals it, so the node box is
 * [0.35, 2] * 2^-26 and the length-scale prior is anchored at 1.25 * 2^-26 in
 * one dimension and at 2^-26 * rows^(-1/2) in two. The likelihood does not
 * depend on the length scale, so MAP and TpMarginal return the prior mode and
 * the Gauss-Legendre rule of Marginalized returns the prior mean over the
 * node box ("one location" in bq_c99_references.py). The library agrees to
 * about 1e-15 relative; the checks use 1e-12. An ARD Marginalized fit uses
 * the central composite design instead, so it is only held to the node box.
 * The integral over the unit box is the precision-weighted mean value. */
static void check_one_location(int dimension, int ard, const double* x,
                               const double* y, const double* noise, int n,
                               double mode_ls, double marginal_ls, double mean)
{
    static const gpr_bq_hyper_mode_t modes[3] = {
        GPR_BQ_HYPER_MAP, GPR_BQ_HYPER_TP_MARGINAL, GPR_BQ_HYPER_MARGINALIZED};
    const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0};
    const double span_floor = ldexp(1.0, -26);
    int m;

    for (m = 0; m < 3; ++m) {
        gpr_bq_config_t c = gpr_bq_config_defaults();
        double ls[2] = {0.0, 0.0}, integral[2] = {0.0, -1.0};
        int i, count;
        gpr_bq_t bq;

        c.dimension = dimension;
        c.ard = ard;
        c.hyper_mode = modes[m];
        bq = gpr_bq_create(&c);
        CHECK(gpr_bq_train_checked(bq, x, (size_t)(n * dimension), y, (size_t)n,
                                   noise, (size_t)n, n,
                                   dimension) == GPR_SUCCESS);
        count = gpr_bq_n_lengthscales(bq);
        CHECK(gpr_bq_get_lengthscales_checked(bq, ls, (size_t)count) ==
              GPR_SUCCESS);
        for (i = 0; i < count; ++i) {
            if (modes[m] != GPR_BQ_HYPER_MARGINALIZED) {
                NEAR(ls[i], mode_ls, 1e-12 * mode_ls);
            } else if (!ard || dimension == 1) {
                NEAR(ls[i], marginal_ls, 1e-12 * marginal_ls);
            } else {
                CHECK(ls[i] >= 0.35 * span_floor && ls[i] <= 2.0 * span_floor);
            }
        }
        CHECK(gpr_bq_integrate_checked(bq, lo, (size_t)dimension, hi,
                                       (size_t)dimension, dimension, integral,
                                       integral + 1) == GPR_SUCCESS);
        NEAR(integral[0], mean, 1e-12);
        CHECK(integral[1] >= 0.0 && isfinite(integral[1]));
        gpr_bq_destroy(bq);
    }
}

static void test_one_location_fits_in_every_prior_mode(void)
{
    const double x1[2] = {0.3, 0.3}, x2[4] = {0.3, 0.1, 0.3, 0.1};
    const double single_y = 1.5, single_noise = 0.0;
    const double pair_y[2] = {1.2, 1.0}, pair_noise[2] = {0.01, 0.02};
    const double same_y[2] = {1.2, 1.2}, no_noise[2] = {0.0, 0.0};
    const double mode_1d = 1.862645149230957e-08;
    const double marginal_1d = 1.5289153098472887e-08;
    const double pair_mean = 17.0 / 15.0;
    int ard;

    check_one_location(1, 0, x1, &single_y, &single_noise, 1, mode_1d,
                       marginal_1d, 1.5);
    check_one_location(1, 0, x1, pair_y, pair_noise, 2, mode_1d, marginal_1d,
                       pair_mean);
    check_one_location(1, 0, x1, same_y, no_noise, 2, mode_1d, marginal_1d,
                       1.2);
    for (ard = 0; ard <= 1; ++ard) {
        check_one_location(2, ard, x2, &single_y, &single_noise, 1,
                           1.4901161193847656e-08, 1.4530839377656641e-08, 1.5);
        check_one_location(2, ard, x2, pair_y, pair_noise, 2,
                           1.0536712127723508e-08, 1.3359121333924873e-08,
                           pair_mean);
    }
}

/* A refused extra-noise change leaves the stored value and the posterior as
 * they were. */
static void test_extra_noise_change_is_all_or_nothing(void)
{
    const gpr_bq_config_t c = singular_config(0.01);
    const double x[2] = {0.5, 0.5}, y[2] = {0.0, 1.0}, noise[2] = {0.0, 0.0};
    const double lo = 0.0, hi = 1.0, query = 0.4;
    double extra = -1.0, mean_before, var_before, mean_after, var_after;
    double integral_before[2], integral_after[2];
    gpr_bq_t bq = gpr_bq_create(&c);

    CHECK(gpr_bq_train_checked(bq, x, 2, y, 2, noise, 2, 2, 1) == GPR_SUCCESS);
    predict_at(bq, query, &mean_before, &var_before);
    CHECK(gpr_bq_integrate_checked(bq, &lo, 1, &hi, 1, 1, integral_before,
                                   integral_before + 1) == GPR_SUCCESS);

    CHECK(gpr_bq_set_extra_sigma2(bq, 0.0) == GPR_ERR_CHOLESKY);
    CHECK(gpr_last_status() == GPR_ERR_CHOLESKY);
    CHECK(gpr_bq_get_extra_sigma2(bq, &extra) == GPR_SUCCESS);
    CHECK(extra == 0.01);
    predict_at(bq, query, &mean_after, &var_after);
    CHECK(mean_after == mean_before);
    CHECK(var_after == var_before);
    CHECK(gpr_bq_integrate_checked(bq, &lo, 1, &hi, 1, 1, integral_after,
                                   integral_after + 1) == GPR_SUCCESS);
    CHECK(integral_after[0] == integral_before[0]);
    CHECK(integral_after[1] == integral_before[1]);
    CHECK(gpr_bq_n_observations(bq) == 2);

    CHECK(gpr_bq_set_extra_sigma2(bq, 0.02) == GPR_SUCCESS);
    CHECK(gpr_bq_get_extra_sigma2(bq, &extra) == GPR_SUCCESS);
    CHECK(extra == 0.02);
    gpr_bq_destroy(bq);
}

/* The covariance is read through one triangle, so an asymmetric matrix is
 * refused rather than integrated as a different one. */
static void test_asymmetric_covariance_is_refused(void)
{
    gpr_bq_config_t c = scenario_config();
    gpr_bq_uncertainty_t uncertainty;
    const double x[8] = {0.15, 0.2, 0.25, 0.85, 0.75, 0.25, 0.9, 0.8};
    const double y[4] = {0.2, 1.1, -0.3, 0.7};
    const double noise[4] = {1e-5, 1e-5, 1e-5, 1e-5};
    const double lo[2] = {0.0, 0.0}, hi[2] = {1.0, 1.0}, mu[2] = {0.5, 0.5};
    const double symmetric[4] = {0.05, 0.0, 0.0, 0.05};
    const double skewed[4] = {0.05, 0.9, 0.0, 0.05};
    double m = -1.0, v = -1.0, mass = -1.0, kept;
    gpr_bq_t bq;

    c.dimension = 2;
    c.magn_sigma2 = 1.0;
    c.lengthscale = 0.45;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, x, 8, y, 4, noise, 4, 4, 2) == GPR_SUCCESS);
    CHECK(gpr_bq_integrate_measure_checked(bq, GPR_BQ_MEASURE_GAUSSIAN, lo, 2,
                                           hi, 2, mu, 2, symmetric, 4, 2, &m,
                                           &v, &mass) == GPR_SUCCESS);
    kept = m;
    m = v = mass = -1.0;
    CHECK(gpr_bq_integrate_measure_checked(bq, GPR_BQ_MEASURE_GAUSSIAN, lo, 2,
                                           hi, 2, mu, 2, skewed, 4, 2, &m, &v,
                                           &mass) == GPR_ERR_INVALID_ARG);
    CHECK(strstr(gpr_last_error(), "not symmetric") != NULL);
    CHECK(m == -1.0 && v == -1.0 && mass == -1.0);
    uncertainty.mean = -1.0;
    CHECK(gpr_bq_integrate_uncertainty_checked(
              bq, GPR_BQ_MEASURE_GAUSSIAN, lo, 2, hi, 2, mu, 2, skewed, 4, 2,
              &uncertainty) == GPR_ERR_INVALID_ARG);
    CHECK(uncertainty.mean == -1.0);
    CHECK(gpr_bq_integrate_measure_checked(bq, GPR_BQ_MEASURE_GAUSSIAN, lo, 2,
                                           hi, 2, mu, 2, symmetric, 4, 2, &m,
                                           &v, &mass) == GPR_SUCCESS);
    CHECK(m == kept);
    gpr_bq_destroy(bq);
}

static const double kCalX[4] = {0.05, 0.3, 0.55, 0.8};
static const double kCalCandidates[3] = {0.15, 0.45, 0.95};

static double raw_integral_variance(const gpr_bq_integral_report_t* r)
{
    return r->prior_integral_variance - r->explained_variance +
           r->mean_shift_variance;
}

/* The library's roundoff allowance for one integral variance. */
static double variance_roundoff(const gpr_bq_integral_report_t* r)
{
    return 128.0 * DBL_EPSILON *
           (r->prior_integral_variance + r->explained_variance +
            fabs(r->mean_shift_variance));
}

/* Integral report on [0, 1] after training on kCalX and appending n_extra
 * points with their hyperparameters kept. */
static gpr_bq_integral_report_t appended_report(
    const gpr_bq_config_t* c, const double* y, const double* noise,
    const double* x_extra, const double* noise_extra, int n_extra)
{
    const double lo = 0.0, hi = 1.0, y_extra[2] = {0.0, 0.0};
    gpr_bq_integral_report_t report;
    gpr_bq_t bq = gpr_bq_create(c);

    memset(&report, 0, sizeof report);
    CHECK(gpr_bq_train_checked(bq, kCalX, 4, y, 4, noise, 4, 4, 1) ==
          GPR_SUCCESS);
    if (n_extra > 0) {
        CHECK(gpr_bq_append_checked(
                  bq, x_extra, (size_t)n_extra, y_extra, (size_t)n_extra,
                  noise_extra, (size_t)n_extra, n_extra, 1, 0) == GPR_SUCCESS);
    }
    CHECK(gpr_bq_integrate_report_checked(bq, &lo, 1, &hi, 1, 1, &report) ==
          GPR_SUCCESS);
    gpr_bq_destroy(bq);
    return report;
}

/* Every reduction is the calibration factor times the raw integral variance
 * that appending its candidate removes, to the roundoff of the two
 * variances. A batch step removes it given the steps before. */
static void check_reductions_against_appends(
    const gpr_bq_config_t* c, const double* y, const double* noise,
    const double* cnoise, double scale, const double* red, const int* selected,
    const double* steps)
{
    const gpr_bq_integral_report_t before =
        appended_report(c, y, noise, NULL, NULL, 0);
    gpr_bq_integral_report_t after, first, both;
    double pair[2], pair_noise[2];
    int i;

    for (i = 0; i < 3; ++i) {
        after = appended_report(c, y, noise, kCalCandidates + i, cnoise + i, 1);
        NEAR(red[i],
             scale * (raw_integral_variance(&before) -
                      raw_integral_variance(&after)),
             scale * (variance_roundoff(&before) + variance_roundoff(&after)));
    }
    for (i = 0; i < 2; ++i) {
        pair[i] = kCalCandidates[selected[i]];
        pair_noise[i] = cnoise[selected[i]];
    }
    first = appended_report(c, y, noise, pair, pair_noise, 1);
    both = appended_report(c, y, noise, pair, pair_noise, 2);
    NEAR(steps[0],
         scale *
             (raw_integral_variance(&before) - raw_integral_variance(&first)),
         scale * (variance_roundoff(&before) + variance_roundoff(&first)));
    NEAR(steps[1],
         scale * (raw_integral_variance(&first) - raw_integral_variance(&both)),
         scale * (variance_roundoff(&first) + variance_roundoff(&both)));
}

/* A reduction is of the calibrated integral variance. The Gaussian fit has
 * leave-one-out residuals far larger than its variance, so its variances
 * carry loo_scale^2 = mean z^2 (bq_c99_references.py). The Student-t fit
 * carries nu / (nu - 2) = 7 / 5, with nu = 2 a + n - 1 for a = 2, n = 4 and
 * the constant basis. */
static void test_reductions_carry_the_variance_calibration(void)
{
    const double y_rough[4] = {1.2, -0.8, 0.9, -1.1};
    const double y_smooth[4] = {0.3, 0.9, 1.1, 0.6};
    const double small_noise[4] = {1e-6, 1e-6, 1e-6, 1e-6};
    const double zero_noise[4] = {0.0, 0.0, 0.0, 0.0};
    const double cnoise[3] = {1e-4, 1e-4, 1e-4};
    const double red_ref[3] = {0.00045558491975703104, 0.00062850759842010408,
                               0.021095618913420187};
    const double step_ref[2] = {0.021095618913420187, 0.0020280665450461061};
    const double scale_ref = 124.52548516564545;
    const double lo = 0.0, hi = 1.0;
    gpr_bq_config_t c = gpr_bq_config_defaults();
    gpr_bq_integral_report_t report;
    double red[3], steps[2], scale;
    int selected[2], i;
    gpr_bq_t bq;

    c.hyper_mode = GPR_BQ_HYPER_FIXED;
    c.magn_sigma2 = 0.05;
    c.lengthscale = 0.2;
    c.use_prior_mean = 0;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, kCalX, 4, y_rough, 4, small_noise, 4, 4,
                               1) == GPR_SUCCESS);
    CHECK(gpr_bq_integrate_report_checked(bq, &lo, 1, &hi, 1, 1, &report) ==
          GPR_SUCCESS);
    scale = report.loo_calibration_scale * report.loo_calibration_scale;
    NEAR(scale, scale_ref, 1e-12 * scale_ref);
    NEAR(report.variance, 0.02366154922434552, kReference);
    CHECK(gpr_bq_candidate_variance_reduction_checked(
              bq, &lo, 1, &hi, 1, kCalCandidates, 3, cnoise, 3, 3, 1, red, 3) ==
          GPR_SUCCESS);
    for (i = 0; i < 3; ++i)
        NEAR(red[i], red_ref[i], kReference);
    CHECK(gpr_bq_select_batch_candidates_checked(
              bq, &lo, 1, &hi, 1, kCalCandidates, 3, cnoise, 3, 3, 1, 2,
              selected, 2, steps, 2) == GPR_SUCCESS);
    CHECK(selected[0] == 2 && selected[1] == 0);
    for (i = 0; i < 2; ++i)
        NEAR(steps[i], step_ref[i], kReference);
    check_reductions_against_appends(&c, y_rough, small_noise, cnoise, scale,
                                     red, selected, steps);
    gpr_bq_destroy(bq);

    c = gpr_bq_config_defaults();
    c.hyper_mode = GPR_BQ_HYPER_TP_MARGINAL;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, kCalX, 4, y_smooth, 4, zero_noise, 4, 4,
                               1) == GPR_SUCCESS);
    CHECK(gpr_bq_integrate_report_checked(bq, &lo, 1, &hi, 1, 1, &report) ==
          GPR_SUCCESS);
    NEAR(report.tp_variance_scale, 1.4, 1e-15);
    CHECK(gpr_bq_candidate_variance_reduction_checked(
              bq, &lo, 1, &hi, 1, kCalCandidates, 3, zero_noise, 3, 3, 1, red,
              3) == GPR_SUCCESS);
    CHECK(gpr_bq_select_batch_candidates_checked(
              bq, &lo, 1, &hi, 1, kCalCandidates, 3, zero_noise, 3, 3, 1, 2,
              selected, 2, steps, 2) == GPR_SUCCESS);
    check_reductions_against_appends(&c, y_smooth, zero_noise, zero_noise,
                                     report.tp_variance_scale, red, selected,
                                     steps);
    gpr_bq_destroy(bq);
}

static int compare_doubles(const void* left, const void* right)
{
    const double a = *(const double*)left, b = *(const double*)right;
    return (a > b) - (a < b);
}

static double student_radial_cdf(double q, double nu)
{
    return q <= 0.0 ? 0.0 : 1.0 - pow(1.0 + q / nu, -0.5 * nu);
}

/* A Student-t fit (TpMarginal, nu = 2 a + n - 1 = 7) draws one chi-squared
 * scale per row. For two limits the squared Mahalanobis distance D^2 in the
 * scale matrix Psi = covariance / tp_variance_scale then has
 * P(D^2 <= q) = 1 - (1 + q / nu)^(-nu / 2). The Kolmogorov-Smirnov distance
 * of n = 200000 draws must stay below the Dvoretzky-Kiefer-Wolfowitz radius
 * sqrt(log(2 / alpha) / (2 n)) for alpha = 1e-6, which a correct sampler
 * exceeds for at most one seed in a million. The Gaussian with the same
 * covariance, whose D^2 is tp_variance_scale chi2_2, lies more than twice
 * that radius away. */
static void test_student_t_draws_share_one_scale(void)
{
    enum { kDraws = 200000 };
    const double y[4] = {0.3, 0.9, 1.1, 0.6}, noise[4] = {0.0, 0.0, 0.0, 0.0};
    const double lo = 0.0, hi = 1.0, limits[2] = {0.5, 1.0}, nu = 7.0;
    const double eps = sqrt(log(2.0 / 1e-6) / (2.0 * kDraws));
    gpr_bq_config_t c = gpr_bq_config_defaults();
    gpr_bq_integral_report_t report;
    double means[2], cov[4], l11, l21, l22, distance = 0.0, gap = 0.0;
    double* draws = (double*)malloc(sizeof(double) * kDraws * 2);
    double* radii = (double*)malloc(sizeof(double) * kDraws);
    gpr_bq_t bq;
    int d;

    CHECK(draws != NULL && radii != NULL);
    if (draws == NULL || radii == NULL) {
        free(draws);
        free(radii);
        return;
    }
    c.hyper_mode = GPR_BQ_HYPER_TP_MARGINAL;
    bq = gpr_bq_create(&c);
    CHECK(gpr_bq_train_checked(bq, kCalX, 4, y, 4, noise, 4, 4, 1) ==
          GPR_SUCCESS);
    CHECK(gpr_bq_integrate_report_checked(bq, &lo, 1, &hi, 1, 1, &report) ==
          GPR_SUCCESS);
    NEAR(report.tp_variance_scale, nu / (nu - 2.0), 1e-15);
    CHECK(gpr_bq_integrate_cumulative_checked(bq, &lo, 1, limits, 2, 2, 1,
                                              means, 2, cov, 4) == GPR_SUCCESS);
    l11 = sqrt(cov[0] / report.tp_variance_scale);
    l21 = cov[2] / report.tp_variance_scale / l11;
    l22 = sqrt(cov[3] / report.tp_variance_scale - l21 * l21);
    CHECK(gpr_bq_sample_cumulative_checked(bq, &lo, 1, limits, 2, 2, 1, kDraws,
                                           0x7a11, draws,
                                           kDraws * 2) == GPR_SUCCESS);
    for (d = 0; d < kDraws; ++d) {
        const double z1 = (draws[2 * d] - means[0]) / l11;
        const double z2 = (draws[2 * d + 1] - means[1] - l21 * z1) / l22;
        radii[d] = z1 * z1 + z2 * z2;
    }
    qsort(radii, kDraws, sizeof(double), compare_doubles);
    for (d = 0; d < kDraws; ++d) {
        const double f = student_radial_cdf(radii[d], nu);
        distance = fmax(distance,
                        fmax((d + 1.0) / kDraws - f, f - (double)d / kDraws));
    }
    CHECK(distance < eps);
    for (d = 0; d <= 6000; ++d) {
        const double q = d * 0.01;
        gap =
            fmax(gap, fabs(student_radial_cdf(q, nu) -
                           (1.0 - exp(-q / (2.0 * report.tp_variance_scale)))));
    }
    CHECK(gap > 2.0 * eps);
    free(draws);
    free(radii);
    gpr_bq_destroy(bq);
}

/* A count query on a live handle succeeds, so it resets the status that a
 * failed call left. Only a destroyed handle leaves a failure with its 0,
 * which is how a caller tells it from an empty model. */
static void test_count_queries_report_their_status(void)
{
    const gpr_bq_config_t c = scenario_config();
    const double q = 0.4;
    double mean = 0.0, var = 0.0;
    gpr_bq_t bq = gpr_bq_create(&c);
    CHECK(bq != NULL);

    CHECK(gpr_bq_predict_batch_checked(bq, &q, 1, &mean, 1, &var, 1, 1, 1) ==
          GPR_ERR_NOT_TRAINED);
    CHECK(gpr_bq_n_observations(bq) == 0);
    CHECK(gpr_last_status() == GPR_SUCCESS);
    CHECK(gpr_bq_predict_batch_checked(bq, &q, 1, &mean, 1, &var, 1, 1, 1) ==
          GPR_ERR_NOT_TRAINED);
    CHECK(gpr_bq_dimension(bq) == 1);
    CHECK(gpr_last_status() == GPR_SUCCESS);
    CHECK(gpr_bq_predict_batch_checked(bq, &q, 1, &mean, 1, &var, 1, 1, 1) ==
          GPR_ERR_NOT_TRAINED);
    CHECK(gpr_bq_n_lengthscales(bq) == 1);
    CHECK(gpr_last_status() == GPR_SUCCESS);
    gpr_bq_destroy(bq);
}

int main(void)
{
    test_queries_and_state();
    test_basis_and_measures();
    test_training_and_fit();
    test_reports_and_selection();
    test_reference_queries();
    test_reference_reset();
    test_reference_integrals();
    test_reference_sampling();
    test_reference_loo_and_selection();
    test_reference_training();
    test_reference_fit();
    test_singular_covariance_status();
    test_numerical_failure_status();
    test_overflowing_covariance_status();
    test_undetermined_basis_status();
    test_one_location_fits_in_every_prior_mode();
    test_extra_noise_change_is_all_or_nothing();
    test_asymmetric_covariance_is_refused();
    test_reductions_carry_the_variance_calibration();
    test_student_t_draws_share_one_scale();
    test_count_queries_report_their_status();
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    return failures ? 1 : 0;
}
