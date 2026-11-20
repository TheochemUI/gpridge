// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"

TEST(CapiBq, DefaultsProfileTheMeanAndAllowExactObservations)
{
    gpr_bq_config_t config = gpr_bq_config_defaults();
    EXPECT_EQ(config.dimension, 1);
    EXPECT_EQ(config.use_prior_mean, 1);
    EXPECT_EQ(config.interpolate_candidate_noise, 0);
    gpr_bq_t bq = gpr_bq_create(&config);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.0, 1e-8, 0.25, 0.5, 0.75, 1.0};
    double values[6];
    for (int i = 0; i < 6; ++i)
        values[i] = std::sin(points[i]);
    const double noise[] = {0.0, 0.0, 2e-4, 5e-4, 3e-4, 0.0};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 6, values, 6, noise, 6, 6, 1),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_bq_n_observations(bq), 6);

    gpr_bq_integral_report_t report{};
    const double lower = 0.0;
    const double upper = 1.0;
    ASSERT_EQ(
        gpr_bq_integrate_report_checked(bq, &lower, 1, &upper, 1, 1, &report),
        GPR_SUCCESS);
    EXPECT_TRUE(std::isfinite(report.mean));
    EXPECT_GE(report.variance, 0.0);
    EXPECT_GE(report.effective_nugget, 0.0);
    gpr_bq_destroy(bq);
}

TEST(CapiBq, CumulativeMomentsAndSamplesAreJointAndDeterministic)
{
    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const double values[] = {0.0, 0.28125, 0.375, 0.28125, 0.0};
    const double noise[] = {0.0, 1e-4, 2e-4, 1e-4, 0.0};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 5, values, 5, noise, 5, 5, 1),
              GPR_SUCCESS);
    const double lower = 0.0;
    const double uppers[] = {0.25, 0.75, 1.0};
    double means[3] = {};
    double covariance[9] = {};
    ASSERT_EQ(gpr_bq_integrate_cumulative_checked(bq, &lower, 1, uppers, 3, 3,
                                                  1, means, 3, covariance, 9),
              GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(covariance[1], covariance[3]);
    EXPECT_DOUBLE_EQ(covariance[2], covariance[6]);
    EXPECT_DOUBLE_EQ(covariance[5], covariance[7]);

    std::vector<double> first(24);
    std::vector<double> second(24);
    constexpr unsigned long long seed = 0x41f03ab9ULL;
    ASSERT_EQ(
        gpr_bq_sample_cumulative_checked(bq, &lower, 1, uppers, 3, 3, 1, 8,
                                         seed, first.data(), first.size()),
        GPR_SUCCESS);
    ASSERT_EQ(
        gpr_bq_sample_cumulative_checked(bq, &lower, 1, uppers, 3, 3, 1, 8,
                                         seed, second.data(), second.size()),
        GPR_SUCCESS);
    EXPECT_EQ(
        std::memcmp(first.data(), second.data(), first.size() * sizeof(double)),
        0);
    gpr_bq_destroy(bq);
}

TEST(CapiBq, RuntimeReferenceForLanguageBindings)
{
    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.0, 0.2, 0.5, 0.75, 1.0};
    const double values[] = {0.0, 0.04, 0.25, 0.5625, 1.0};
    const double noise[] = {1e-6, 2e-6, 4e-6, 8e-6, 16e-6};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 5, values, 5, noise, 5, 5, 1),
              GPR_SUCCESS);
    const double lower = 0.0;
    const double upper = 1.0;
    double mean = 0.0;
    double variance = 0.0;
    ASSERT_EQ(
        gpr_bq_integrate_checked(bq, &lower, 1, &upper, 1, 1, &mean, &variance),
        GPR_SUCCESS);
    constexpr double tolerance = 1e-13;
    EXPECT_NEAR(mean, 0.3357620041489735, tolerance);
    EXPECT_NEAR(variance, 6.6371206824763728e-05, tolerance);
    // A draw comes from one quadrature model. At the noise above its integral
    // covariance cancels to about five digits, and draws move by 2e-13
    // between SIMD baselines; at a thousand times the noise they agree to
    // 1e-17.
    const double sampling_noise[] = {1e-3, 2e-3, 4e-3, 8e-3, 16e-3};
    ASSERT_EQ(
        gpr_bq_train_checked(bq, points, 5, values, 5, sampling_noise, 5, 5, 1),
        GPR_SUCCESS);
    const double limits[] = {0.2, 0.5, 0.8, 1.0};
    double draws[12] = {};
    ASSERT_EQ(gpr_bq_sample_cumulative_checked(bq, &lower, 1, limits, 4, 4, 1,
                                               3, 0x5eed, draws, 12),
              GPR_SUCCESS);
    constexpr double reference[] = {
        0.0015018204749450155, 0.056249355804102341,  0.15800544728856231,
        0.33069476794457892,   0.0060328459035203837, 0.052563530677181176,
        0.20073496803741442,   0.38084153886485039,   0.0083188226043919046,
        0.047020890768919618,  0.16575933019432729,   0.30772893288564629,
    };
    for (std::size_t index = 0; index < std::size(reference); ++index)
        EXPECT_NEAR(draws[index], reference[index], tolerance);
    gpr_bq_destroy(bq);
}

TEST(CapiBq, ReturnsEveryLeaveOneOutZScore)
{
    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.0, 0.25, 0.5, 0.75, 1.0};
    const double values[] = {-0.6, -0.1, 0.4, 0.9, 1.4};
    const double noise[] = {0.0, 1e-4, 2e-4, 1e-4, 0.0};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 5, values, 5, noise, 5, 5, 1),
              GPR_SUCCESS);
    gpr_bq_loo_report_t report{};
    double scores[5] = {};
    ASSERT_EQ(gpr_bq_calibrate_loo_scores_checked(bq, 0.9, &report, scores, 5),
              GPR_SUCCESS);
    EXPECT_EQ(report.summary.components, 5U);
    EXPECT_EQ(report.z_score_count, 5U);
    for (double score: scores)
        EXPECT_TRUE(std::isfinite(score));
    gpr_bq_destroy(bq);
}

TEST(CapiBq, RejectsShortCumulativeBuffersWithoutWritingOutputs)
{
    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);
    const double points[] = {0.0, 0.5, 1.0};
    const double values[] = {0.0, 1.0, 0.0};
    ASSERT_EQ(gpr_bq_train_checked(bq, points, 3, values, 3, nullptr, 0, 3, 1),
              GPR_SUCCESS);
    const double lower = 0.0;
    const double uppers[] = {0.5, 1.0};
    double means[] = {91.0, 92.0};
    double covariance[4] = {};
    EXPECT_EQ(gpr_bq_integrate_cumulative_checked(bq, &lower, 1, uppers, 2, 2,
                                                  1, means, 1, covariance, 4),
              GPR_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(means[0], 91.0);
    EXPECT_DOUBLE_EQ(means[1], 92.0);
    gpr_bq_destroy(bq);
}

TEST(CapiBq, ReportsBoundaryErrorsWithoutChangingOutputs)
{
    const double points[] = {0.0, 0.5, 1.0};
    const double values[] = {0.0, 1.0, 0.0};
    const double lower = 0.0;
    const double upper = 1.0;
    double mean = 91.0;
    double variance = 92.0;

    EXPECT_EQ(
        gpr_bq_train_checked(nullptr, points, 3, values, 3, nullptr, 0, 3, 1),
        GPR_ERR_NULL_HANDLE);
    gpr_bq_t bq = gpr_bq_create(nullptr);
    ASSERT_NE(bq, nullptr);
    EXPECT_EQ(
        gpr_bq_integrate_checked(bq, &lower, 1, &upper, 1, 1, &mean, &variance),
        GPR_ERR_NOT_TRAINED);
    EXPECT_DOUBLE_EQ(mean, 91.0);
    EXPECT_DOUBLE_EQ(variance, 92.0);

    double reduction[] = {93.0, 94.0, 95.0};
    EXPECT_EQ(gpr_bq_candidate_variance_reduction_checked(
                  bq, &lower, 1, &upper, 1, points, 3, nullptr, 0, 3, 1,
                  reduction, 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(reduction[0], 93.0);
    EXPECT_EQ(gpr_bq_candidate_variance_reduction_checked(
                  bq, &lower, 1, &upper, 1, points, 3, nullptr, 0, 3, 1,
                  reduction, 3),
              GPR_ERR_NOT_TRAINED);
    EXPECT_DOUBLE_EQ(reduction[0], 93.0);

    gpr_calibration_report_t calibration{};
    EXPECT_EQ(gpr_bq_calibrate_loo_checked(bq, 0.9, &calibration),
              GPR_ERR_NOT_TRAINED);
    const double negative_noise[] = {0.0, -1e-6, 0.0};
    EXPECT_EQ(
        gpr_bq_train_checked(bq, points, 3, values, 3, negative_noise, 3, 3, 1),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_bq_n_observations(bq), 0);
    gpr_bq_destroy(bq);

    gpr_bq_config_t isotropic = gpr_bq_config_defaults();
    isotropic.dimension = 4;
    isotropic.kernel = GPR_BQ_KERNEL_MATERN52_ISOTROPIC;
    isotropic.hyper_mode = GPR_BQ_HYPER_FIXED;
    isotropic.magn_sigma2 = 1.0;
    isotropic.lengthscale = 0.8;
    gpr_bq_t high = gpr_bq_create(&isotropic);
    ASSERT_NE(high, nullptr);
    const double design[] = {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.2, 0.4};
    const double observations[] = {1.0, 1.0};
    const double quiet[] = {1e-8, 1e-8};
    ASSERT_EQ(
        gpr_bq_train_checked(high, design, 8, observations, 2, quiet, 2, 2, 4),
        GPR_SUCCESS);
    const double box_lower[] = {0, 0, 0, 0};
    const double box_upper[] = {1, 1, 1, 1};
    double high_mean = 0.0;
    double high_variance = 0.0;
    ASSERT_EQ(gpr_bq_integrate_checked(high, box_lower, 4, box_upper, 4, 4,
                                       &high_mean, &high_variance),
              GPR_SUCCESS);
    EXPECT_TRUE(std::isfinite(high_mean));
    EXPECT_GE(high_variance, 0.0);
    gpr_bq_destroy(high);
}
