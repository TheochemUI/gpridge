// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Every gpr_bq_* function is called here with a closed-form value. The
// scenario is one observation (x0 = 0.3, y = 1.5, no noise) of a
// squared-exponential process with signal variance 2 and length scale 0.5 and
// no mean basis, so each moment is an erf expression.

#include <gtest/gtest.h>

#include <cmath>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"
#include "gpr/capi/gpr_optim_c.h"

namespace {

constexpr double kClosedForm = 1e-10;
constexpr double kX0 = 0.3;
constexpr double kY = 1.5;

gpr_bq_config_t scenarioConfig()
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    config.dimension = 1;
    config.kernel = GPR_BQ_KERNEL_SE;
    config.hyper_mode = GPR_BQ_HYPER_FIXED;
    config.magn_sigma2 = 2.0;
    config.lengthscale = 0.5;
    config.use_prior_mean = 0;
    return config;
}

gpr_bq_t trainedScenario()
{
    const gpr_bq_config_t config = scenarioConfig();
    gpr_bq_t bq = gpr_bq_create(&config);
    EXPECT_NE(bq, nullptr);
    const double x = kX0;
    const double y = kY;
    const double noise = 0.0;
    EXPECT_EQ(gpr_bq_train_checked(bq, &x, 1, &y, 1, &noise, 1, 1, 1),
              GPR_SUCCESS);
    return bq;
}

void predictAt(gpr_bq_t bq, double query, double* mean, double* variance)
{
    ASSERT_EQ(
        gpr_bq_predict_batch_checked(bq, &query, 1, mean, 1, variance, 1, 1, 1),
        GPR_SUCCESS);
}

}  // namespace

TEST(CapiBqCoverage, ConfigDefaultsAndHandleQueries)
{
    const gpr_bq_config_t defaults = gpr_bq_config_defaults();
    EXPECT_EQ(defaults.dimension, 1);
    gpr_bq_config_t config = scenarioConfig();
    config.dimension = 3;
    config.ard = 1;
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    EXPECT_EQ(gpr_bq_dimension(bq), 3);
    EXPECT_EQ(gpr_bq_n_lengthscales(bq), 3);
    EXPECT_EQ(gpr_bq_n_observations(bq), 0);
    gpr_bq_destroy(bq);

    config.ard = 0;
    bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    EXPECT_EQ(gpr_bq_n_lengthscales(bq), 1);
    gpr_bq_destroy(bq);

    config.dimension = 0;
    EXPECT_EQ(gpr_bq_create(&config), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
}

TEST(CapiBqCoverage, PredictionMatchesTheSingleObservationClosedForm)
{
    gpr_bq_t bq = trainedScenario();
    double mean = 0.0;
    double variance = 0.0;
    predictAt(bq, kX0, &mean, &variance);
    EXPECT_NEAR(mean, 1.5, kClosedForm);
    EXPECT_NEAR(variance, 0.0, kClosedForm);
    predictAt(bq, 0.8, &mean, &variance);
    EXPECT_NEAR(mean, 0.9097959895689501, kClosedForm);
    EXPECT_NEAR(variance, 1.2642411176571153, kClosedForm);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, KernelMeanAndDoubleIntegralMatchErfClosedForms)
{
    gpr_bq_t bq = trainedScenario();
    const double lower = 0.0;
    const double upper = 1.0;
    double z = 0.0;
    ASSERT_EQ(gpr_bq_kernel_mean_checked(bq, &lower, 1, &upper, 1, nullptr, 0,
                                         1, 1, &z, 1),
              GPR_SUCCESS);
    EXPECT_NEAR(z, 1.6167507298728494, kClosedForm);
    const double at = kX0;
    double z_explicit = 0.0;
    ASSERT_EQ(gpr_bq_kernel_mean_checked(bq, &lower, 1, &upper, 1, &at, 1, 1, 1,
                                         &z_explicit, 1),
              GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(z_explicit, z);
    double omega = 0.0;
    ASSERT_EQ(gpr_bq_kernel_double_integral_checked(bq, &lower, 1, &upper, 1, 1,
                                                    &omega),
              GPR_SUCCESS);
    EXPECT_NEAR(omega, 1.527911309881829, kClosedForm);

    double short_out = 7.0;
    EXPECT_EQ(gpr_bq_kernel_mean_checked(bq, &lower, 1, &upper, 1, nullptr, 0,
                                         1, 1, &short_out, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(short_out, 7.0);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, HyperparameterSettersAndGettersKeepClosedFormValues)
{
    gpr_bq_t bq = trainedScenario();
    double signal = 0.0;
    double extra = -1.0;
    double scales[1] = {};
    ASSERT_EQ(gpr_bq_get_magn_sigma2(bq, &signal), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(signal, 2.0);
    ASSERT_EQ(gpr_bq_get_extra_sigma2(bq, &extra), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(extra, 0.0);
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, scales, 1), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(scales[0], 0.5);

    const double narrow = 0.25;
    ASSERT_EQ(gpr_bq_set_lengthscales_checked(bq, &narrow, 1), GPR_SUCCESS);
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, scales, 1), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(scales[0], 0.25);
    ASSERT_EQ(gpr_bq_get_magn_sigma2(bq, &signal), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(signal, 2.0);
    double mean = 0.0;
    double variance = 0.0;
    predictAt(bq, 0.8, &mean, &variance);
    EXPECT_NEAR(mean, 0.20300292485491905, kClosedForm);

    ASSERT_EQ(gpr_bq_set_magn_sigma2(bq, 3.0), GPR_SUCCESS);
    ASSERT_EQ(gpr_bq_get_magn_sigma2(bq, &signal), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(signal, 3.0);
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, scales, 1), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(scales[0], 0.25);
    predictAt(bq, 0.8, &mean, &variance);
    EXPECT_NEAR(variance, 2.9450530833337973, kClosedForm);

    ASSERT_EQ(gpr_bq_set_extra_sigma2(bq, 0.5), GPR_SUCCESS);
    ASSERT_EQ(gpr_bq_get_extra_sigma2(bq, &extra), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(extra, 0.5);
    predictAt(bq, kX0, &mean, &variance);
    EXPECT_NEAR(mean, 1.2857142857142858, kClosedForm);
    EXPECT_NEAR(variance, 0.4285714285714284, kClosedForm);

    const double bad = -1.0;
    EXPECT_EQ(gpr_bq_set_lengthscales_checked(bq, &bad, 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_set_magn_sigma2(bq, 0.0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_set_extra_sigma2(bq, -0.5), GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_bq_get_magn_sigma2(bq, &signal), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(signal, 3.0);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, SettingTheSignalVarianceKeepsTrainedArdLengthscales)
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    config.dimension = 2;
    config.ard = 1;
    config.hyper_mode = GPR_BQ_HYPER_ML;
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.10, 0.15, 0.85, 0.20, 0.30, 0.80,
                             0.70, 0.75, 0.50, 0.45, 0.05, 0.60};
    double values[6];
    for (int row = 0; row < 6; ++row)
        values[row] =
            std::sin(6.0 * points[2 * row]) + 0.2 * points[2 * row + 1];
    const double noise[6] = {1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 12, values, 6, noise, 6, 6, 2),
              GPR_SUCCESS);
    double before[2] = {};
    double after[2] = {};
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, before, 2), GPR_SUCCESS);
    ASSERT_GT(std::abs(before[0] - before[1]), 1e-3);
    ASSERT_EQ(gpr_bq_set_magn_sigma2(bq, 2.5), GPR_SUCCESS);
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, after, 2), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(after[0], before[0]);
    EXPECT_DOUBLE_EQ(after[1], before[1]);
    double signal = 0.0;
    ASSERT_EQ(gpr_bq_get_magn_sigma2(bq, &signal), GPR_SUCCESS);
    ASSERT_EQ(gpr_bq_set_lengthscales_checked(bq, before, 2), GPR_SUCCESS);
    double signal_after = 0.0;
    ASSERT_EQ(gpr_bq_get_magn_sigma2(bq, &signal_after), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(signal_after, signal);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, ResetDropsObservationsAndAppliesTheNewConfiguration)
{
    gpr_bq_t bq = trainedScenario();
    EXPECT_EQ(gpr_bq_n_observations(bq), 1);
    gpr_bq_config_t wider = scenarioConfig();
    wider.dimension = 2;
    wider.ard = 1;
    ASSERT_EQ(gpr_bq_reset(bq, &wider), GPR_SUCCESS);
    EXPECT_EQ(gpr_bq_n_observations(bq), 0);
    EXPECT_EQ(gpr_bq_dimension(bq), 2);
    EXPECT_EQ(gpr_bq_n_lengthscales(bq), 2);
    const double lower[] = {0.0, 0.0};
    const double upper[] = {1.0, 1.0};
    double mean = 0.0;
    double variance = 0.0;
    EXPECT_EQ(
        gpr_bq_integrate_checked(bq, lower, 2, upper, 2, 2, &mean, &variance),
        GPR_ERR_NOT_TRAINED);

    wider.dimension = 0;
    EXPECT_EQ(gpr_bq_reset(bq, &wider), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_dimension(bq), 2);

    ASSERT_EQ(gpr_bq_reset(bq, nullptr), GPR_SUCCESS);
    EXPECT_EQ(gpr_bq_dimension(bq), gpr_bq_config_defaults().dimension);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, BasisSelectionRoundTripsAndRejectsUnknownValues)
{
    gpr_bq_t bq = trainedScenario();
    int basis = 99;
    ASSERT_EQ(gpr_bq_get_basis(bq, &basis), GPR_SUCCESS);
    EXPECT_EQ(basis, -1);
    const int sequence[] = {GPR_BQ_BASIS_CONSTANT, GPR_BQ_BASIS_NONE, -1};
    for (const int wanted: sequence) {
        ASSERT_EQ(gpr_bq_set_basis(bq, wanted), GPR_SUCCESS);
        ASSERT_EQ(gpr_bq_get_basis(bq, &basis), GPR_SUCCESS);
        EXPECT_EQ(basis, wanted);
    }
    EXPECT_EQ(gpr_bq_set_basis(bq, 7), GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_bq_get_basis(bq, &basis), GPR_SUCCESS);
    EXPECT_EQ(basis, -1);
    EXPECT_EQ(gpr_bq_set_basis(bq, GPR_BQ_BASIS_AFFINE), GPR_ERR_INVALID_ARG)
        << "one observation cannot determine an affine mean";
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, MeasuresIntegrateAConstantExactlyWithTheConstantBasis)
{
    gpr_bq_config_t config = scenarioConfig();
    config.use_prior_mean = 1;
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.2, 0.5, 0.8};
    const double values[] = {3.7, 3.7, 3.7};
    const double noise[] = {0.0, 0.0, 0.0};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 3, values, 3, noise, 3, 3, 1),
              GPR_SUCCESS);
    const double lower = 0.0;
    const double upper = 2.0;
    const double mean_in = 0.4;
    const double covariance = 0.09;
    double mean = 0.0;
    double variance = 0.0;
    double mass = 0.0;
    ASSERT_EQ(gpr_bq_integrate_measure_checked(
                  bq, GPR_BQ_MEASURE_GAUSSIAN, &lower, 1, &upper, 1, &mean_in,
                  1, &covariance, 1, 1, &mean, &variance, &mass),
              GPR_SUCCESS);
    EXPECT_NEAR(mean, 3.7, 1e-12);
    EXPECT_DOUBLE_EQ(mass, 1.0);
    ASSERT_EQ(gpr_bq_integrate_measure_checked(
                  bq, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &mean, &variance, &mass),
              GPR_SUCCESS);
    EXPECT_NEAR(mean, 7.4, 1e-12);
    EXPECT_DOUBLE_EQ(mass, 2.0);
    ASSERT_EQ(gpr_bq_integrate_measure_checked(
                  bq, GPR_BQ_MEASURE_UNIFORM_BOX, &lower, 1, &upper, 1, nullptr,
                  0, nullptr, 0, 1, &mean, &variance, &mass),
              GPR_SUCCESS);
    EXPECT_NEAR(mean, 3.7, 1e-12);

    gpr_bq_uncertainty_t uncertainty{};
    ASSERT_EQ(gpr_bq_integrate_uncertainty_checked(
                  bq, GPR_BQ_MEASURE_GAUSSIAN, &lower, 1, &upper, 1, &mean_in,
                  1, &covariance, 1, 1, &uncertainty),
              GPR_SUCCESS);
    EXPECT_NEAR(uncertainty.mean, 3.7, 1e-12);
    EXPECT_DOUBLE_EQ(uncertainty.measure_mass, 1.0);
    EXPECT_GE(uncertainty.variance, 0.0);

    EXPECT_EQ(gpr_bq_integrate_measure_checked(bq, 42, &lower, 1, &upper, 1,
                                               nullptr, 0, nullptr, 0, 1, &mean,
                                               &variance, &mass),
              GPR_ERR_INVALID_ARG);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, AffineBasisIntegratesAnAffineFunctionExactly)
{
    gpr_bq_config_t config = scenarioConfig();
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.1, 0.4, 0.9};
    const double values[] = {1.3, 1.9, 2.9};
    const double noise[] = {0.0, 0.0, 0.0};
    ASSERT_EQ(gpr_bq_set_basis(bq, GPR_BQ_BASIS_AFFINE), GPR_SUCCESS);
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 3, values, 3, noise, 3, 3, 1),
              GPR_SUCCESS);
    const double lower = 0.0;
    const double upper = 1.0;
    const double mean_in = 0.5;
    const double covariance = 0.04;
    double mean = 0.0;
    double variance = 0.0;
    double mass = 0.0;
    ASSERT_EQ(gpr_bq_integrate_measure_checked(
                  bq, GPR_BQ_MEASURE_GAUSSIAN, &lower, 1, &upper, 1, &mean_in,
                  1, &covariance, 1, 1, &mean, &variance, &mass),
              GPR_SUCCESS);
    EXPECT_NEAR(mean, 1.1 + 2.0 * 0.5, 1e-12);
    EXPECT_GE(variance, 0.0);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, AppendAndFitHyperparametersReportTheirResults)
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    config.hyper_mode = GPR_BQ_HYPER_FIXED;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.4;
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.0, 0.3, 0.6};
    const double values[] = {0.0, 0.09, 0.36};
    const double noise[] = {1e-8, 1e-8, 1e-8};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 3, values, 3, noise, 3, 3, 1),
              GPR_SUCCESS);
    const double more_x[] = {0.9, 1.0};
    const double more_y[] = {0.81, 1.0};
    const double more_noise[] = {1e-8, 1e-8};
    ASSERT_EQ(
        gpr_bq_append_checked(bq, more_x, 2, more_y, 2, more_noise, 2, 2, 1, 0),
        GPR_SUCCESS);
    EXPECT_EQ(gpr_bq_n_observations(bq), 5);
    double scales[1] = {};
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, scales, 1), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(scales[0], 0.4);
    double mean = 0.0;
    double variance = 0.0;
    predictAt(bq, 1.0, &mean, &variance);
    EXPECT_NEAR(mean, 1.0, 1e-5);

    gpr_bq_fit_report_t report{};
    report.failed_trials = -1;
    double fitted[1] = {};
    ASSERT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, &report,
                                                 fitted, 1),
              GPR_SUCCESS);
    EXPECT_EQ(report.n_lengthscales, 1);
    EXPECT_EQ(report.failed_trials, 0);
    double stored[1] = {};
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, stored, 1), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(fitted[0], stored[0]);
    double signal = 0.0;
    ASSERT_EQ(gpr_bq_get_magn_sigma2(bq, &signal), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(report.signal_variance, signal);
    EXPECT_TRUE(std::isfinite(report.objective));
    EXPECT_NEAR(report.objective,
                0.5 * (5.0 * std::log(2.0 * std::acos(-1.0)) +
                       report.log_determinant + report.quadratic),
                1e-12);

    const double unsorted[] = {0.5};
    EXPECT_EQ(gpr_bq_append_checked(bq, unsorted, 1, more_y, 0, more_noise, 1,
                                    1, 1, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_n_observations(bq), 5);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, BatchSelectionAgreesWithTheCandidateReductions)
{
    gpr_bq_config_t config = scenarioConfig();
    config.use_prior_mean = 1;
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.1, 0.9};
    const double values[] = {0.2, 0.4};
    const double noise[] = {1e-6, 1e-6};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 2, values, 2, noise, 2, 2, 1),
              GPR_SUCCESS);
    const double lower = 0.0;
    const double upper = 1.0;
    const double candidates[] = {0.15, 0.5, 0.52, 0.95};
    double reductions[4] = {};
    ASSERT_EQ(gpr_bq_candidate_variance_reduction_checked(
                  bq, &lower, 1, &upper, 1, candidates, 4, nullptr, 0, 4, 1,
                  reductions, 4),
              GPR_SUCCESS);
    int selected[2] = {-1, -1};
    double steps[2] = {};
    ASSERT_EQ(gpr_bq_select_batch_candidates_checked(
                  bq, &lower, 1, &upper, 1, candidates, 4, nullptr, 0, 4, 1, 2,
                  selected, 2, steps, 2),
              GPR_SUCCESS);
    int best = 0;
    for (int i = 1; i < 4; ++i)
        if (reductions[i] > reductions[best]) best = i;
    EXPECT_EQ(selected[0], best);
    EXPECT_NEAR(steps[0], reductions[best], 1e-12);
    EXPECT_NE(selected[1], selected[0]);
    EXPECT_GE(selected[1], 0);
    EXPECT_LT(selected[1], 4);
    EXPECT_GE(steps[1], 0.0);
    EXPECT_LE(steps[1], steps[0] + 1e-12);

    EXPECT_EQ(gpr_bq_select_batch_candidates_checked(
                  bq, &lower, 1, &upper, 1, candidates, 4, nullptr, 0, 4, 1, 5,
                  selected, 2, steps, 2),
              GPR_ERR_INVALID_ARG);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, DestroyedHandlesReturnTheStatusOtherHandlesReturn)
{
    gpr_bq_t bq = trainedScenario();
    gpr_bq_destroy(bq);
    gpr_bq_destroy(bq);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_NE(gpr_last_error()[0], '\0');

    EXPECT_EQ(gpr_bq_dimension(bq), 0);
    EXPECT_EQ(gpr_bq_n_observations(bq), 0);
    EXPECT_EQ(gpr_bq_n_lengthscales(bq), 0);

    const double lower = 0.0;
    const double upper = 1.0;
    const double x = 0.3;
    double out[4] = {};
    int basis = 0;
    gpr_bq_config_t config = scenarioConfig();
    EXPECT_EQ(gpr_bq_reset(bq, &config), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_train_checked(bq, &x, 1, &x, 1, nullptr, 0, 1, 1),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_train_bounded_checked(bq, &x, 1, &x, 1, nullptr, 0, &lower,
                                           1, &upper, 1, 1, 1),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_append_checked(bq, &x, 1, &x, 1, nullptr, 0, 1, 1, 0),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, nullptr,
                                                 nullptr, 0),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_get_lengthscales_checked(bq, out, 1), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_set_lengthscales_checked(bq, &x, 1), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_get_magn_sigma2(bq, out), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_set_magn_sigma2(bq, 1.0), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_get_extra_sigma2(bq, out), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_set_extra_sigma2(bq, 1.0), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_predict_batch_checked(bq, &x, 1, out, 1, out + 1, 1, 1, 1),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_kernel_mean_checked(bq, &lower, 1, &upper, 1, nullptr, 0,
                                         1, 1, out, 1),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(
        gpr_bq_kernel_double_integral_checked(bq, &lower, 1, &upper, 1, 1, out),
        GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(
        gpr_bq_integrate_checked(bq, &lower, 1, &upper, 1, 1, out, out + 1),
        GPR_ERR_NULL_HANDLE);
    gpr_bq_integral_report_t report{};
    EXPECT_EQ(
        gpr_bq_integrate_report_checked(bq, &lower, 1, &upper, 1, 1, &report),
        GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  bq, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, out, out + 1, out + 2),
              GPR_ERR_NULL_HANDLE);
    gpr_bq_uncertainty_t uncertainty{};
    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  bq, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &uncertainty),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_set_basis(bq, GPR_BQ_BASIS_NONE), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_get_basis(bq, &basis), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_integrate_cumulative_checked(bq, &lower, 1, &upper, 1, 1,
                                                  1, out, 1, out + 1, 1),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_sample_cumulative_checked(bq, &lower, 1, &upper, 1, 1, 1,
                                               1, 1, out, 1),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_candidate_variance_reduction_checked(
                  bq, &lower, 1, &upper, 1, &x, 1, nullptr, 0, 1, 1, out, 1),
              GPR_ERR_NULL_HANDLE);
    int selected = 0;
    EXPECT_EQ(gpr_bq_select_batch_candidates_checked(bq, &lower, 1, &upper, 1,
                                                     &x, 1, nullptr, 0, 1, 1, 1,
                                                     &selected, 1, out, 1),
              GPR_ERR_NULL_HANDLE);
    gpr_calibration_report_t calibration{};
    EXPECT_EQ(gpr_bq_calibrate_loo_checked(bq, 0.9, &calibration),
              GPR_ERR_NULL_HANDLE);
    gpr_bq_loo_report_t loo{};
    EXPECT_EQ(gpr_bq_calibrate_loo_scores_checked(bq, 0.9, &loo, out, 1),
              GPR_ERR_NULL_HANDLE);
}

TEST(CapiBqCoverage, DenseProductMaternGaussianInThreeDimensionsIsUnsupported)
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    config.dimension = 3;
    config.kernel = GPR_BQ_KERNEL_MATERN32_PRODUCT;
    config.hyper_mode = GPR_BQ_HYPER_FIXED;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.5;
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.8, 0.7, 0.6};
    const double values[] = {1.0, 0.5, 0.2};
    const double noise[] = {1e-6, 1e-6, 1e-6};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 9, values, 3, noise, 3, 3, 3),
              GPR_SUCCESS);
    const double lower[] = {0, 0, 0};
    const double upper[] = {1, 1, 1};
    const double mean_in[] = {0.5, 0.5, 0.5};
    double covariance[9] = {0.05, 0.01, 0.0, 0.01, 0.05, 0.0, 0.0, 0.0, 0.05};
    double mean = -1.0;
    double variance = -1.0;
    double mass = -1.0;
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  bq, GPR_BQ_MEASURE_GAUSSIAN, lower, 3, upper, 3, mean_in, 3,
                  covariance, 9, 3, &mean, &variance, &mass),
              GPR_ERR_UNSUPPORTED);
    EXPECT_DOUBLE_EQ(mean, -1.0);
    covariance[1] = covariance[3] = 0.0;
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  bq, GPR_BQ_MEASURE_GAUSSIAN, lower, 3, upper, 3, mean_in, 3,
                  covariance, 9, 3, &mean, &variance, &mass),
              GPR_SUCCESS);
    gpr_bq_destroy(bq);
}

namespace {

class FaultScope {
public:
    explicit FaultScope(gpr::bo::testing::HyperparameterTrialFault fault)
    {
        gpr::bo::testing::setHyperparameterTrialFault(std::move(fault));
    }
    ~FaultScope()
    {
        gpr::bo::testing::setHyperparameterTrialFault({});
    }
    FaultScope(const FaultScope&) = delete;
    FaultScope& operator=(const FaultScope&) = delete;
};

gpr_bq_t trainedMarginalLikelihoodHandle()
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    config.dimension = 1;
    config.hyper_mode = GPR_BQ_HYPER_ML;
    gpr_bq_t bq = gpr_bq_create(&config);
    const double x[] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const double y[] = {-0.6, -0.1, 0.4, 0.9, 1.4};
    const double noise[] = {1e-3, 1e-3, 1e-3, 1e-3, 1e-3};
    EXPECT_EQ(gpr_bq_train_checked(bq, x, 5, y, 5, noise, 5, 5, 1),
              GPR_SUCCESS);
    return bq;
}

}  // namespace

TEST(CapiBqCoverage, FailedTrialsAreReportedAndAnAllFailedFitIsAnError)
{
    gpr_bq_t bq = trainedMarginalLikelihoodHandle();
    double scale[1] = {};

    gpr_bq_fit_report_t report{};
    report.failed_trials = -1;
    ASSERT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, &report,
                                                 scale, 1),
              GPR_SUCCESS);
    EXPECT_EQ(report.failed_trials, 0);
    EXPECT_GT(report.optimizer_iterations, 10);

    {
        const FaultScope scope([](int trial) { return trial == 10; });
        report.failed_trials = -1;
        ASSERT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML,
                                                     &report, scale, 1),
                  GPR_SUCCESS);
        EXPECT_EQ(report.failed_trials, 1);
        EXPECT_GT(report.optimizer_iterations, 10);
    }

    double before[1] = {};
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, before, 1), GPR_SUCCESS);
    {
        const FaultScope scope([](int) { return true; });
        report.failed_trials = -1;
        EXPECT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML,
                                                     &report, scale, 1),
                  GPR_ERR_OPTIMIZER);
        EXPECT_EQ(report.failed_trials, -1);
        EXPECT_NE(std::string(gpr_last_error()).find("every hyperparameter"),
                  std::string::npos)
            << gpr_last_error();
    }
    double after[1] = {};
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, after, 1), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(before[0], after[0]);
    EXPECT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, &report,
                                                 scale, 1),
              GPR_SUCCESS);
    EXPECT_EQ(report.failed_trials, 0);
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, AFitFailureKeepsItsStatusInsteadOfBecomingOptimizer)
{
    gpr_bq_t bq = trainedMarginalLikelihoodHandle();
    double scale[1] = {};
    double before[1] = {};
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, before, 1), GPR_SUCCESS);

    {
        const FaultScope scope([](int) -> bool { throw std::bad_alloc(); });
        EXPECT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML,
                                                     nullptr, scale, 1),
                  GPR_ERR_ALLOC);
        EXPECT_EQ(gpr_last_status(), GPR_ERR_ALLOC);
    }
    {
        const FaultScope scope(
            [](int) -> bool { throw std::length_error("too long"); });
        EXPECT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML,
                                                     nullptr, scale, 1),
                  GPR_ERR_SIZE_LIMIT);
        EXPECT_STREQ(gpr_last_error(), "too long");
    }
    {
        const FaultScope scope(
            [](int) -> bool { throw std::runtime_error("internal fault"); });
        EXPECT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML,
                                                     nullptr, scale, 1),
                  GPR_ERR_INTERNAL);
    }
    double after[1] = {};
    ASSERT_EQ(gpr_bq_get_lengthscales_checked(bq, after, 1), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(before[0], after[0]);
    EXPECT_EQ(gpr_bq_fit_hyperparameters_checked(bq, GPR_BQ_HYPER_ML, nullptr,
                                                 scale, 1),
              GPR_SUCCESS);
    gpr_bq_destroy(bq);
}

// The cumulative outputs are row-major and written through Eigen's index
// type. A non-square draw matrix would expose a transposed or truncated copy.
TEST(CapiBqCoverage, CumulativeOutputsAreRowMajorAndMatchTheModel)
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    config.dimension = 1;
    config.hyper_mode = GPR_BQ_HYPER_FIXED;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.4;
    config.use_prior_mean = 0;
    gpr_bq_t bq = gpr_bq_create(&config);
    const double x[] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const double y[] = {-0.6, -0.1, 0.4, 0.9, 1.4};
    const double noise[] = {1e-3, 1e-3, 1e-3, 1e-3, 1e-3};
    ASSERT_EQ(gpr_bq_train_checked(bq, x, 5, y, 5, noise, 5, 5, 1),
              GPR_SUCCESS);

    gpr::bo::BayesianQuadratureConfig model_config;
    model_config.dimension = 1;
    model_config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    model_config.magn_sigma2 = 1.0;
    model_config.lengthscale = 0.4;
    model_config.use_prior_mean = false;
    gpr::bo::BayesianQuadratureModel model(model_config);
    Eigen::MatrixXd points(5, 1);
    points << 0.0, 0.25, 0.5, 0.75, 1.0;
    Eigen::VectorXd values(5);
    values << -0.6, -0.1, 0.4, 0.9, 1.4;
    model.train(points, values, Eigen::VectorXd::Constant(5, 1e-3));

    const double lower[] = {0.0};
    const double limits[] = {0.3, 0.6, 0.9};
    Eigen::VectorXd lower_vector(1);
    lower_vector << 0.0;
    Eigen::MatrixXd limit_matrix(3, 1);
    limit_matrix << 0.3, 0.6, 0.9;

    double mean[3] = {};
    double covariance[9] = {};
    ASSERT_EQ(gpr_bq_integrate_cumulative_checked(bq, lower, 1, limits, 3, 3, 1,
                                                  mean, 3, covariance, 9),
              GPR_SUCCESS);
    const auto cumulative =
        model.integrateCumulative(lower_vector, limit_matrix);
    for (int row = 0; row < 3; ++row) {
        EXPECT_EQ(mean[row], cumulative.mean[row]);
        for (int column = 0; column < 3; ++column) {
            EXPECT_EQ(covariance[row * 3 + column],
                      cumulative.covariance(row, column));
        }
    }

    double draws[6] = {};
    ASSERT_EQ(gpr_bq_sample_cumulative_checked(bq, lower, 1, limits, 3, 3, 1, 2,
                                               17, draws, 6),
              GPR_SUCCESS);
    const Eigen::MatrixXd samples =
        model.sampleCumulative(lower_vector, limit_matrix, 2, 17);
    ASSERT_EQ(samples.rows(), 2);
    ASSERT_EQ(samples.cols(), 3);
    for (int draw = 0; draw < 2; ++draw) {
        for (int limit = 0; limit < 3; ++limit) {
            EXPECT_EQ(draws[draw * 3 + limit], samples(draw, limit));
        }
    }
    gpr_bq_destroy(bq);
}

TEST(CapiBqCoverage, CheckedIntegrateChecksHandleBeforeNullOutputs)
{
    const double lower = 0.0;
    const double upper = 1.0;
    double mean = 0.0;
    double variance = 0.0;
    double mass = 0.0;

    // NULL handle beats NULL output pointers.
    EXPECT_EQ(gpr_bq_integrate_checked(nullptr, &lower, 1, &upper, 1, 1,
                                       nullptr, nullptr),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  nullptr, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr, nullptr, nullptr),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  nullptr, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr),
              GPR_ERR_NULL_HANDLE);

    // Destroyed handle beats NULL output pointers.
    gpr_bq_t dead = gpr_bq_create(nullptr);
    ASSERT_NE(dead, nullptr);
    gpr_bq_destroy(dead);
    EXPECT_EQ(gpr_bq_integrate_checked(dead, &lower, 1, &upper, 1, 1, nullptr,
                                       nullptr),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  dead, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr, nullptr, nullptr),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  dead, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr),
              GPR_ERR_NULL_HANDLE);

    // Live untrained handle reports NOT_TRAINED before NULL output pointers.
    gpr_bq_t untrained = gpr_bq_create(nullptr);
    ASSERT_NE(untrained, nullptr);
    EXPECT_EQ(gpr_bq_integrate_checked(untrained, &lower, 1, &upper, 1, 1,
                                       nullptr, nullptr),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  untrained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr, nullptr, nullptr),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  untrained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr),
              GPR_ERR_NOT_TRAINED);
    gpr_bq_destroy(untrained);

    // Live trained handle reports INVALID_ARG for NULL output pointers.
    gpr_bq_t trained = trainedScenario();
    EXPECT_EQ(gpr_bq_integrate_checked(trained, &lower, 1, &upper, 1, 1,
                                       nullptr, &variance),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_integrate_checked(trained, &lower, 1, &upper, 1, 1, &mean,
                                       nullptr),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  trained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr, &variance, &mass),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  trained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &mean, nullptr, &mass),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  trained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &mean, &variance, nullptr),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  trained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, nullptr),
              GPR_ERR_INVALID_ARG);
    gpr_bq_destroy(trained);
}

TEST(CapiBqCoverage, CheckedIntegrateErrorsNamePublicEntryPoint)
{
    const double lower = 0.0;
    const double upper = 1.0;
    double mean = 0.0;
    double variance = 0.0;
    double mass = 0.0;
    gpr_bq_uncertainty_t uncertainty{};

    // Measure integration failures must name gpr_bq_integrate_measure_checked.
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  nullptr, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &mean, &variance, &mass),
              GPR_ERR_NULL_HANDLE);
    std::string err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_measure_checked"), std::string::npos)
        << err;
    EXPECT_EQ(err.find("bq_measure_report"), std::string::npos) << err;

    // Uncertainty integration failures must name
    // gpr_bq_integrate_uncertainty_checked.
    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  nullptr, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &uncertainty),
              GPR_ERR_NULL_HANDLE);
    err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_uncertainty_checked"),
              std::string::npos)
        << err;
    EXPECT_EQ(err.find("bq_measure_report"), std::string::npos) << err;

    // Box integration failures must name gpr_bq_integrate_checked.
    EXPECT_EQ(gpr_bq_integrate_checked(nullptr, &lower, 1, &upper, 1, 1, &mean,
                                       &variance),
              GPR_ERR_NULL_HANDLE);
    err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_checked"), std::string::npos) << err;
    EXPECT_EQ(err.find("gpr_bq_integrate_report_checked"), std::string::npos)
        << err;

    // Untrained handle, invalid kind, and short extent on trained handle.
    gpr_bq_t untrained = gpr_bq_create(nullptr);
    ASSERT_NE(untrained, nullptr);
    EXPECT_EQ(gpr_bq_integrate_measure_checked(
                  untrained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &mean, &variance, &mass),
              GPR_ERR_NOT_TRAINED);
    err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_measure_checked"), std::string::npos)
        << err;
    EXPECT_EQ(err.find("bq_measure_report"), std::string::npos) << err;

    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  untrained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 1, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &uncertainty),
              GPR_ERR_NOT_TRAINED);
    err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_uncertainty_checked"),
              std::string::npos)
        << err;
    EXPECT_EQ(err.find("bq_measure_report"), std::string::npos) << err;
    gpr_bq_destroy(untrained);

    gpr_bq_t trained = trainedScenario();
    EXPECT_EQ(gpr_bq_integrate_measure_checked(trained, 99, &lower, 1, &upper,
                                               1, nullptr, 0, nullptr, 0, 1,
                                               &mean, &variance, &mass),
              GPR_ERR_INVALID_ARG);
    err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_measure_checked"), std::string::npos)
        << err;
    EXPECT_EQ(err.find("bq_measure_report"), std::string::npos) << err;

    EXPECT_EQ(gpr_bq_integrate_uncertainty_checked(
                  trained, GPR_BQ_MEASURE_LEBESGUE_BOX, &lower, 0, &upper, 1,
                  nullptr, 0, nullptr, 0, 1, &uncertainty),
              GPR_ERR_INVALID_ARG);
    err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_uncertainty_checked"),
              std::string::npos)
        << err;
    EXPECT_EQ(err.find("bq_measure_report"), std::string::npos) << err;

    EXPECT_EQ(gpr_bq_integrate_checked(trained, &lower, 0, &upper, 1, 1, &mean,
                                       &variance),
              GPR_ERR_INVALID_ARG);
    err = gpr_last_error();
    EXPECT_NE(err.find("gpr_bq_integrate_checked"), std::string::npos) << err;
    EXPECT_EQ(err.find("gpr_bq_integrate_report_checked"), std::string::npos)
        << err;
    gpr_bq_destroy(trained);
}
