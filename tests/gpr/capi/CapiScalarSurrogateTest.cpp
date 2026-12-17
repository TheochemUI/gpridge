// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "gpr/capi/gpridge.hpp"
#include "gpr/capi/gpridge_c.h"

namespace {

constexpr double kCanary = -12345.0;

double wave(double x)
{
    return std::sin(6.0 * x);
}

/// Twelve points on [0, 1] with values of wave().
void waveRows(std::vector<double>& x, std::vector<double>& y)
{
    x.clear();
    y.clear();
    for (int i = 0; i < 12; ++i) {
        x.push_back(static_cast<double>(i) / 11.0);
        y.push_back(wave(x.back()));
    }
}

}  // namespace

TEST(CapiSgp, LifecycleAndNullHandles)
{
    gpr_sgp_t sgp = gpr_sgp_create(2, GPR_BQ_KERNEL_SE);
    ASSERT_NE(sgp, nullptr);
    EXPECT_EQ(gpr_sgp_n_observations(sgp), 0);
    const double query[2] = {0.0, 0.0};
    double mean = kCanary;
    EXPECT_EQ(
        gpr_sgp_predict_checked(sgp, query, 2, 1, 2, 0.0, &mean, 1, nullptr, 0),
        GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(mean, kCanary);
    EXPECT_EQ(gpr_sgp_fit_checked(sgp, 0, 0, nullptr), GPR_ERR_NOT_TRAINED);

    EXPECT_EQ(gpr_sgp_n_observations(nullptr), 0);
    EXPECT_EQ(gpr_sgp_set_kernel(nullptr, GPR_BQ_KERNEL_SE),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_sgp_fit_checked(nullptr, 0, 0, nullptr), GPR_ERR_NULL_HANDLE);

    gpr_sgp_destroy(sgp);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_EQ(gpr_sgp_n_observations(sgp), 0);
    EXPECT_EQ(gpr_sgp_set_mean_basis(sgp, GPR_BQ_BASIS_NONE),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(
        gpr_sgp_predict_checked(sgp, query, 2, 1, 2, 0.0, &mean, 1, nullptr, 0),
        GPR_ERR_NULL_HANDLE);
    gpr_sgp_destroy(sgp);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    gpr_sgp_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    EXPECT_EQ(gpr_sgp_create(0, GPR_BQ_KERNEL_SE), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_create(1, GPR_BQ_KERNEL_MATERN52_PRODUCT), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_UNSUPPORTED);
    EXPECT_EQ(gpr_sgp_create(1, 99), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
}

TEST(CapiSgp, ScoresNoiseReductionsWithoutRefitting)
{
    const double x[] = {0.1, 0.2, 0.4, 0.8};
    const double y[] = {0.0, 1.0, -1.0, 0.5};
    const double noise[] = {0.02, 0.1, 0.4, 0.0};
    const double reductions[] = {0.005, 0.025, 0.1, 0.0};
    const double query = 0.0;
    const double scale = 0.4;
    double gains[] = {kCanary, kCanary, kCanary, kCanary};
    const auto make_model = [&](const double* variances) {
        gpr_sgp_t model = gpr_sgp_create(1, GPR_BQ_KERNEL_SE);
        EXPECT_NE(model, nullptr);
        EXPECT_EQ(gpr_sgp_set_mean_basis(model, GPR_BQ_BASIS_AFFINE),
                  GPR_SUCCESS);
        EXPECT_EQ(
            gpr_sgp_set_hyperparameters_checked(model, &scale, 1, 1.3, 0.0),
            GPR_SUCCESS);
        EXPECT_EQ(
            gpr_sgp_observe_checked(model, x, 4, y, 4, variances, 4, 4, 1),
            GPR_SUCCESS);
        EXPECT_EQ(gpr_sgp_fit_checked(model, 0, 0, nullptr), GPR_SUCCESS);
        return model;
    };
    gpr_sgp_t model = make_model(noise);
    EXPECT_EQ(gpr_sgp_noise_reduction_checked(model, nullptr, 1, reductions, 4,
                                              gains, 4),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(
        gpr_sgp_noise_reduction_checked(model, &query, 1, nullptr, 4, gains, 4),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_noise_reduction_checked(model, &query, 1, reductions, 4,
                                              nullptr, 4),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(gpr_sgp_noise_reduction_checked(model, &query, 1, reductions, 4,
                                              gains, 3),
              GPR_SUCCESS);
    EXPECT_EQ(gains[0], kCanary);
    ASSERT_EQ(gpr_sgp_noise_reduction_checked(model, &query, 1, reductions, 4,
                                              gains, 4),
              GPR_SUCCESS);
    double mean = 0.0;
    double base = 0.0;
    ASSERT_EQ(gpr_sgp_predict_checked(model, &query, 1, 1, 1, 0.0, &mean, 1,
                                      &base, 1),
              GPR_SUCCESS);
    for (int i = 0; i < 4; ++i) {
        double modified[] = {noise[0], noise[1], noise[2], noise[3]};
        modified[i] -= reductions[i];
        gpr_sgp_t trial = make_model(modified);
        double deviation = 0.0;
        ASSERT_EQ(gpr_sgp_predict_checked(trial, &query, 1, 1, 1, 0.0, &mean, 1,
                                          &deviation, 1),
                  GPR_SUCCESS);
        EXPECT_NEAR(gains[i], base * base - deviation * deviation, 2e-14);
        gpr_sgp_destroy(trial);
    }
    gpr_sgp_destroy(model);
}

TEST(CapiSgp, ObservesRowNoiseAndPredictsLatentAndNoisyDeviation)
{
    std::vector<double> x;
    std::vector<double> y;
    waveRows(x, y);
    std::vector<double> noise(12, 1e-6);
    noise[5] = 0.25;
    gpr_sgp_t sgp = gpr_sgp_create(1, GPR_BQ_KERNEL_MATERN52_ISOTROPIC);
    ASSERT_NE(sgp, nullptr);
    const double scale = 0.3;
    ASSERT_EQ(gpr_sgp_set_hyperparameters_checked(sgp, &scale, 1, 1.0, 0.5),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_sgp_observe_checked(sgp, x.data(), 6, y.data(), 6,
                                      noise.data(), 6, 6, 1),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_sgp_observe_checked(sgp, x.data() + 6, 6, y.data() + 6, 6,
                                      noise.data() + 6, 6, 6, 1),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_sgp_n_observations(sgp), 12);
    // Rows without a variance cannot follow rows with one.
    EXPECT_EQ(gpr_sgp_observe_checked(sgp, x.data(), 1, y.data(), 1, nullptr, 0,
                                      1, 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_n_observations(sgp), 12);

    double likelihood = kCanary;
    ASSERT_EQ(gpr_sgp_fit_checked(sgp, 0, 0, &likelihood), GPR_SUCCESS);
    EXPECT_TRUE(std::isfinite(likelihood));
    EXPECT_NE(likelihood, kCanary);

    const double queries[2] = {x[2], x[5]};
    double mean[2] = {kCanary, kCanary};
    double latent[2] = {kCanary, kCanary};
    double noisy[2] = {kCanary, kCanary};
    ASSERT_EQ(
        gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, 0.0, mean, 2, latent, 2),
        GPR_SUCCESS);
    EXPECT_NEAR(mean[0], y[2], 1e-3);
    EXPECT_LT(latent[0], 5e-3);
    // The row with variance 0.25 keeps latent uncertainty.
    EXPECT_GT(latent[1], latent[0]);
    ASSERT_EQ(
        gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, 0.04, mean, 2, noisy, 2),
        GPR_SUCCESS);
    for (int q = 0; q < 2; ++q) {
        EXPECT_NEAR(noisy[q] * noisy[q], latent[q] * latent[q] + 0.04, 1e-12);
    }
    // The standard deviation is optional.
    EXPECT_EQ(gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, 0.0, mean, 2,
                                      nullptr, 0),
              GPR_SUCCESS);

    // Short buffers, a wrong dimension and bad values are refused and the
    // outputs stay unwritten.
    double untouched = kCanary;
    EXPECT_EQ(gpr_sgp_predict_checked(sgp, queries, 1, 2, 1, 0.0, mean, 2,
                                      nullptr, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, 0.0, &untouched, 1,
                                      nullptr, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(untouched, kCanary);
    EXPECT_EQ(gpr_sgp_predict_checked(sgp, queries, 2, 1, 2, 0.0, mean, 2,
                                      nullptr, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, -1.0, mean, 2,
                                      nullptr, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, 0.0, mean, 2,
                                      nullptr, 2),
              GPR_ERR_INVALID_ARG);
    const double bad_noise = -1.0;
    EXPECT_EQ(gpr_sgp_observe_checked(sgp, x.data(), 1, y.data(), 1, &bad_noise,
                                      1, 1, 1),
              GPR_ERR_INVALID_ARG);
    const double not_finite = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr_sgp_observe_checked(sgp, &not_finite, 1, y.data(), 1,
                                      noise.data(), 1, 1, 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_observe_checked(sgp, x.data(), 1, y.data(), 1,
                                      noise.data(), 1, 1, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_n_observations(sgp), 12);

    // A new kernel or basis needs a new fit.
    ASSERT_EQ(gpr_sgp_set_kernel(sgp, GPR_BQ_KERNEL_MATERN32_ISOTROPIC),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, 0.0, mean, 2,
                                      nullptr, 0),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(gpr_sgp_set_kernel(sgp, GPR_BQ_KERNEL_MATERN32_PRODUCT),
              GPR_ERR_UNSUPPORTED);
    EXPECT_EQ(gpr_sgp_set_kernel(sgp, -3), GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_sgp_set_mean_basis(sgp, GPR_BQ_BASIS_AFFINE), GPR_SUCCESS);
    ASSERT_EQ(gpr_sgp_set_mean_basis(sgp, GPR_BQ_BASIS_CONSTANT), GPR_SUCCESS);
    EXPECT_EQ(gpr_sgp_set_mean_basis(sgp, GPR_BQ_BASIS_FOLLOW_CONFIG),
              GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_sgp_fit_checked(sgp, 0, 0, nullptr), GPR_SUCCESS);
    EXPECT_EQ(
        gpr_sgp_predict_checked(sgp, queries, 2, 2, 1, 0.0, mean, 2, latent, 2),
        GPR_SUCCESS);
    gpr_sgp_destroy(sgp);
}

TEST(CapiSgp, FitsHyperparametersByMarginalLikelihood)
{
    std::vector<double> x;
    std::vector<double> y;
    waveRows(x, y);
    gpr_sgp_t sgp = gpr_sgp_create(1, GPR_BQ_KERNEL_SE);
    ASSERT_NE(sgp, nullptr);
    double scale = kCanary;
    double signal = kCanary;
    double noise = kCanary;
    ASSERT_EQ(
        gpr_sgp_get_hyperparameters_checked(sgp, &scale, 1, &signal, &noise),
        GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(scale, 1.0);
    EXPECT_DOUBLE_EQ(signal, 1.0);
    EXPECT_DOUBLE_EQ(noise, 1e-8);
    EXPECT_EQ(
        gpr_sgp_get_hyperparameters_checked(sgp, &scale, 0, nullptr, nullptr),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(
        gpr_sgp_get_hyperparameters_checked(sgp, nullptr, 1, nullptr, nullptr),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(
        gpr_sgp_get_hyperparameters_checked(sgp, &scale, 1, nullptr, nullptr),
        GPR_SUCCESS);

    const double start = 2.0;
    ASSERT_EQ(gpr_sgp_set_hyperparameters_checked(sgp, &start, 1, 1.0, 0.1),
              GPR_SUCCESS);
    const double two[2] = {1.0, 1.0};
    EXPECT_EQ(gpr_sgp_set_hyperparameters_checked(sgp, two, 2, 1.0, 0.1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_set_hyperparameters_checked(sgp, nullptr, 1, 1.0, 0.1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_sgp_set_hyperparameters_checked(sgp, &start, 1, -1.0, 0.1),
              GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_sgp_observe_checked(sgp, x.data(), x.size(), y.data(),
                                      y.size(), nullptr, 0, 12, 1),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_sgp_observe_checked(sgp, x.data(), 1, y.data(), 1, nullptr, 1,
                                      1, 1),
              GPR_ERR_INVALID_ARG);
    double before = 0.0;
    ASSERT_EQ(gpr_sgp_fit_checked(sgp, 0, 0, &before), GPR_SUCCESS);
    EXPECT_EQ(gpr_sgp_fit_checked(sgp, 1, 0, nullptr), GPR_ERR_INVALID_ARG);
    double after = 0.0;
    ASSERT_EQ(gpr_sgp_fit_checked(sgp, 1, 4, &after), GPR_SUCCESS);
    EXPECT_GT(after, before);
    ASSERT_EQ(
        gpr_sgp_get_hyperparameters_checked(sgp, &scale, 1, &signal, &noise),
        GPR_SUCCESS);
    EXPECT_GT(scale, 0.0);
    EXPECT_LT(noise, 0.1);

    const double query = 0.4;
    double mean = 0.0;
    double deviation = 0.0;
    ASSERT_EQ(gpr_sgp_predict_checked(sgp, &query, 1, 1, 1, 0.0, &mean, 1,
                                      &deviation, 1),
              GPR_SUCCESS);
    EXPECT_NEAR(mean, wave(query), 0.05);
    gpr_sgp_destroy(sgp);
}

TEST(CapiPsearch, LifecycleAndArguments)
{
    const double lower[2] = {0.0, 1.0};
    const double upper[2] = {1.0, 64.0};
    const int kinds[2] = {GPR_PSEARCH_AXIS_LINEAR, GPR_PSEARCH_AXIS_LOG};
    gpr_psearch_t search = gpr_psearch_create(lower, 2, upper, 2, kinds, 2, 2,
                                              GPR_BQ_KERNEL_SE, 0);
    ASSERT_NE(search, nullptr);
    double x[2] = {kCanary, kCanary};
    double loss = kCanary;
    EXPECT_EQ(gpr_psearch_best_checked(search, x, 2, &loss),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(x[0], kCanary);
    EXPECT_EQ(loss, kCanary);
    EXPECT_EQ(gpr_psearch_best_checked(search, x, 1, &loss),
              GPR_ERR_INVALID_ARG);
    gpr_psearch_destroy(search);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_EQ(gpr_psearch_best_checked(search, x, 2, &loss),
              GPR_ERR_NULL_HANDLE);
    gpr_psearch_destroy(search);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    gpr_psearch_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    int proposed = 0;
    EXPECT_EQ(gpr_psearch_propose_checked(nullptr, 1, x, 2, 2, &proposed),
              GPR_ERR_NULL_HANDLE);

    EXPECT_EQ(gpr_psearch_create(lower, 2, upper, 2, nullptr, 0, 0,
                                 GPR_BQ_KERNEL_SE, 0),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_psearch_create(lower, 1, upper, 2, nullptr, 0, 2,
                                 GPR_BQ_KERNEL_SE, 0),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_psearch_create(upper, 2, lower, 2, nullptr, 0, 2,
                                 GPR_BQ_KERNEL_SE, 0),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    const int bad_kinds[2] = {GPR_PSEARCH_AXIS_LOG, 7};
    EXPECT_EQ(gpr_psearch_create(lower, 2, upper, 2, bad_kinds, 2, 2,
                                 GPR_BQ_KERNEL_SE, 0),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_psearch_create(lower, 2, upper, 2, nullptr, 0, 2,
                                 GPR_BQ_KERNEL_MATERN32_PRODUCT, 0),
              nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_UNSUPPORTED);
}

TEST(CapiPsearch, ProposesBatchesOnIntegerAndListedAxes)
{
    // Walkers in 1..20 and cores among the divisors of 32.
    const double lower[2] = {1.0, 1.0};
    const double upper[2] = {20.0, 32.0};
    const int kinds[2] = {GPR_PSEARCH_AXIS_INTEGER, GPR_PSEARCH_AXIS_LINEAR};
    gpr_psearch_t search = gpr_psearch_create(
        lower, 2, upper, 2, kinds, 2, 2, GPR_BQ_KERNEL_MATERN52_ISOTROPIC, 0);
    ASSERT_NE(search, nullptr);
    const double divisors[6] = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0};
    EXPECT_EQ(gpr_psearch_set_allowed_values_checked(search, 2, divisors, 6, 0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_psearch_set_allowed_values_checked(search, 1, divisors, 0, 0),
              GPR_ERR_INVALID_ARG);
    const double repeated[2] = {2.0, 2.0};
    EXPECT_EQ(gpr_psearch_set_allowed_values_checked(search, 1, repeated, 2, 0),
              GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_psearch_set_allowed_values_checked(search, 1, divisors, 6, 0),
              GPR_SUCCESS);

    auto loss = [](double walkers, double cores) {
        const double dn = walkers - 7.0;
        const double dc = std::log2(cores) - 3.0;
        return 0.05 * dn * dn + dc * dc;
    };
    std::vector<double> batch(8);
    int proposed = -1;
    EXPECT_EQ(
        gpr_psearch_propose_checked(search, 4, batch.data(), 7, 2, &proposed),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(
        gpr_psearch_propose_checked(search, 0, batch.data(), 8, 2, &proposed),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(
        gpr_psearch_propose_checked(search, 4, batch.data(), 8, 3, &proposed),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(proposed, -1);
    // The axes are fixed once the search has proposed.
    ASSERT_EQ(
        gpr_psearch_propose_checked(search, 4, batch.data(), 8, 2, &proposed),
        GPR_SUCCESS);
    EXPECT_EQ(gpr_psearch_set_allowed_values_checked(search, 1, divisors, 6, 0),
              GPR_ERR_INVALID_ARG);

    double best_loss = std::numeric_limits<double>::infinity();
    for (int round = 0; round < 10; ++round) {
        ASSERT_GE(proposed, 1);
        ASSERT_LE(proposed, 4);
        std::vector<double> values;
        for (int row = 0; row < proposed; ++row) {
            const double walkers = batch[static_cast<std::size_t>(2 * row)];
            const double cores = batch[static_cast<std::size_t>(2 * row + 1)];
            EXPECT_DOUBLE_EQ(walkers, std::round(walkers));
            EXPECT_TRUE(std::find(divisors, divisors + 6, cores) !=
                        divisors + 6)
                << cores;
            values.push_back(loss(walkers, cores));
            best_loss = std::min(best_loss, values.back());
        }
        ASSERT_EQ(gpr_psearch_observe_checked(
                      search, batch.data(),
                      static_cast<std::size_t>(2 * proposed), values.data(),
                      values.size(), nullptr, 0, nullptr, 0, proposed, 2),
                  GPR_SUCCESS);
        ASSERT_EQ(gpr_psearch_propose_checked(search, 4, batch.data(), 8, 2,
                                              &proposed),
                  GPR_SUCCESS);
    }
    double x[2] = {0.0, 0.0};
    double reported = 0.0;
    ASSERT_EQ(gpr_psearch_best_checked(search, x, 2, &reported), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(reported, best_loss);
    EXPECT_DOUBLE_EQ(reported, loss(x[0], x[1]));
    EXPECT_LE(reported, 0.2);
    EXPECT_EQ(gpr_psearch_best_checked(search, x, 2, nullptr), GPR_SUCCESS);

    // A rejected row leaves the call without effect.
    const double rows[4] = {3.0, 4.0, 5.0, 8.0};
    const double losses[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    EXPECT_EQ(gpr_psearch_observe_checked(search, rows, 4, losses, 2, nullptr,
                                          0, nullptr, 0, 2, 2),
              GPR_ERR_INVALID_ARG);
    const double variances[2] = {0.1, 0.1};
    EXPECT_EQ(gpr_psearch_observe_checked(search, rows, 4, losses, 1, variances,
                                          1, nullptr, 0, 1, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_psearch_observe_checked(search, rows, 4, losses, 1, nullptr,
                                          0, nullptr, 0, 1, 3),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_psearch_observe_checked(search, rows, 4, losses, 2, nullptr,
                                          2, nullptr, 0, 2, 2),
              GPR_ERR_INVALID_ARG);
    ASSERT_EQ(gpr_psearch_best_checked(search, x, 2, &reported), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(reported, best_loss);
    gpr_psearch_destroy(search);
}

TEST(CapiPsearch, UsesConstraintsAndTheNoisyIncumbent)
{
    const double lower = 0.0;
    const double upper = 1.0;
    gpr_psearch_t search = gpr_psearch_create(&lower, 1, &upper, 1, nullptr, 0,
                                              1, GPR_BQ_KERNEL_SE, 1);
    ASSERT_NE(search, nullptr);
    // Five replicates per grid point with zero-mean residuals, noise
    // variance 0.01, and a constraint that is feasible from 0.25 upwards.
    // The lucky run at 0.3 is 0.4 below the truth.
    const double residuals[5] = {-0.1, -0.05, 0.0, 0.05, 0.1};
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> noise;
    std::vector<double> constraint;
    for (int cell = 0; cell <= 10; ++cell) {
        const double value = 0.1 * cell;
        for (double residual: residuals) {
            x.push_back(value);
            y.push_back((value - 0.7) * (value - 0.7) + residual);
            noise.push_back(0.01);
            constraint.push_back(0.25 - value);
        }
    }
    x.push_back(0.3);
    y.push_back(0.16 - 0.4);
    noise.push_back(0.01);
    constraint.push_back(0.25 - 0.3);
    // A failed run has no loss and a positive constraint.
    x.push_back(0.05);
    y.push_back(std::numeric_limits<double>::quiet_NaN());
    noise.push_back(0.01);
    constraint.push_back(0.2);
    const int rows = static_cast<int>(y.size());
    ASSERT_EQ(gpr_psearch_observe_checked(
                  search, x.data(), x.size(), y.data(), y.size(), noise.data(),
                  noise.size(), constraint.data(), constraint.size(), rows, 1),
              GPR_SUCCESS);
    double best = 0.0;
    double loss = 0.0;
    ASSERT_EQ(gpr_psearch_best_checked(search, &best, 1, &loss), GPR_SUCCESS);
    EXPECT_NEAR(best, 0.7, 0.1 + 1e-9);
    EXPECT_GT(loss, -0.05);
    EXPECT_LT(loss, 0.05);
    double batch[3] = {0.0, 0.0, 0.0};
    int proposed = 0;
    ASSERT_EQ(gpr_psearch_propose_checked(search, 3, batch, 3, 1, &proposed),
              GPR_SUCCESS);
    ASSERT_EQ(proposed, 3);
    for (double point: batch) {
        EXPECT_GT(point, 0.2);
    }
    gpr_psearch_destroy(search);
}

// A rejected call keeps the previous handle. The search object is what
// fixes the axes, so a failure before any accepted observation or
// proposal must still allow gpr_psearch_set_allowed_values_checked.
TEST(CapiPsearch, RejectedCallLeavesAxesOpen)
{
    const double lower[2] = {1.0, 1.0};
    const double upper[2] = {20.0, 32.0};
    const double divisors[6] = {1.0, 2.0, 4.0, 8.0, 16.0, 32.0};

    gpr_psearch_t unread = gpr_psearch_create(lower, 2, upper, 2, nullptr, 0, 2,
                                              GPR_BQ_KERNEL_SE, 0);
    ASSERT_NE(unread, nullptr);
    double x[2] = {kCanary, kCanary};
    double loss = kCanary;
    EXPECT_EQ(gpr_psearch_best_checked(unread, x, 2, &loss),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(x[0], kCanary);
    EXPECT_EQ(x[1], kCanary);
    EXPECT_EQ(loss, kCanary);
    EXPECT_EQ(gpr_psearch_set_allowed_values_checked(unread, 1, divisors, 6, 0),
              GPR_SUCCESS);
    gpr_psearch_destroy(unread);

    gpr_psearch_t search = gpr_psearch_create(lower, 2, upper, 2, nullptr, 0, 2,
                                              GPR_BQ_KERNEL_SE, 0);
    ASSERT_NE(search, nullptr);
    const double rows[4] = {3.0, 4.0, 5.0, 8.0};
    const double losses[2] = {1.0, 2.0};
    // The second row's noise is negative, so the call records nothing.
    const double mixed_noise[2] = {0.1, -1.0};
    EXPECT_EQ(gpr_psearch_observe_checked(search, rows, 4, losses, 2,
                                          mixed_noise, 2, nullptr, 0, 2, 2),
              GPR_ERR_INVALID_ARG);
    const double nan_loss = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr_psearch_observe_checked(search, rows, 2, &nan_loss, 1,
                                          nullptr, 0, nullptr, 0, 1, 2),
              GPR_ERR_INVALID_ARG);
    x[0] = kCanary;
    x[1] = kCanary;
    loss = kCanary;
    EXPECT_EQ(gpr_psearch_best_checked(search, x, 2, &loss),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(x[0], kCanary);
    EXPECT_EQ(loss, kCanary);
    ASSERT_EQ(gpr_psearch_set_allowed_values_checked(search, 1, divisors, 6, 0),
              GPR_SUCCESS);

    const double point[2] = {7.0, 8.0};
    const double value = 0.2;
    ASSERT_EQ(gpr_psearch_observe_checked(search, point, 2, &value, 1, nullptr,
                                          0, nullptr, 0, 1, 2),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_psearch_set_allowed_values_checked(search, 1, divisors, 6, 0),
              GPR_ERR_INVALID_ARG);
    std::vector<double> batch(4, kCanary);
    int proposed = -1;
    ASSERT_EQ(
        gpr_psearch_propose_checked(search, 2, batch.data(), 4, 2, &proposed),
        GPR_SUCCESS);
    ASSERT_GE(proposed, 1);
    ASSERT_LE(proposed, 2);
    for (int row = 0; row < proposed; ++row) {
        const double cores = batch[static_cast<std::size_t>(2 * row + 1)];
        EXPECT_NE(std::find(divisors, divisors + 6, cores), divisors + 6)
            << cores;
    }
    gpr_psearch_destroy(search);
}

TEST(CapiWrapper, DrivesTheScalarSurrogateAndTheSearch)
{
    std::vector<double> x;
    std::vector<double> y;
    waveRows(x, y);
    gpr::capi::ScalarSurrogate empty;
    EXPECT_FALSE(static_cast<bool>(empty));
    EXPECT_THROW((void)empty.n_observations(), gpr::capi::Error);
    gpr::capi::ScalarSurrogate surrogate = gpr::capi::ScalarSurrogate::create(
        1, gpr::capi::BqKernel::Matern52Isotropic);
    EXPECT_TRUE(static_cast<bool>(surrogate));
    EXPECT_EQ(surrogate.dimension(), 1);
    surrogate.set_kernel(gpr::capi::BqKernel::SquaredExponential);
    surrogate.set_mean_basis(gpr::capi::BqBasis::Constant);
    surrogate.set_hyperparameters({{0.3}, 1.0, 1e-6});
    surrogate.observe(x, y, {}, 12);
    EXPECT_EQ(surrogate.n_observations(), 12);
    EXPECT_TRUE(std::isfinite(surrogate.fit()));
    EXPECT_TRUE(std::isfinite(surrogate.fit(true, 2)));
    const auto hyper = surrogate.hyperparameters();
    EXPECT_EQ(hyper.length_scales.size(), 1U);
    const auto prediction = surrogate.predict({0.4}, 1);
    EXPECT_NEAR(prediction.mean[0], wave(0.4), 0.05);
    EXPECT_GE(prediction.std[0], 0.0);
    gpr::capi::ScalarSurrogate moved = std::move(surrogate);
    EXPECT_EQ(moved.n_observations(), 12);
    surrogate = std::move(moved);
    EXPECT_EQ(surrogate.n_observations(), 12);
    EXPECT_NE(surrogate.handle(), nullptr);
    EXPECT_THROW((void)gpr::capi::ScalarSurrogate::create(0), gpr::capi::Error);

    gpr::capi::ParameterSearch none;
    EXPECT_FALSE(static_cast<bool>(none));
    EXPECT_THROW((void)none.propose(1), gpr::capi::Error);
    gpr::capi::ParameterSearch search = gpr::capi::ParameterSearch::create(
        {0.0, 1.0}, {1.0, 9.0},
        {gpr::capi::PsearchAxis::Linear, gpr::capi::PsearchAxis::Integer});
    EXPECT_TRUE(static_cast<bool>(search));
    EXPECT_EQ(search.dimension(), 2);
    search.set_allowed_values(1, {1.0, 3.0, 9.0});
    std::vector<double> batch = search.propose(3);
    ASSERT_EQ(batch.size(), 6U);
    std::vector<double> losses;
    for (std::size_t row = 0; row < 3; ++row) {
        losses.push_back(batch[2 * row] + batch[2 * row + 1]);
    }
    search.observe(batch, losses, {}, {}, 3);
    const auto best = search.best();
    EXPECT_DOUBLE_EQ(best.loss,
                     *std::min_element(losses.begin(), losses.end()));
    EXPECT_EQ(best.x.size(), 2U);
    gpr::capi::ParameterSearch other = std::move(search);
    search = std::move(other);
    EXPECT_NE(search.handle(), nullptr);
    EXPECT_EQ(search.propose(2).size(), 4U);
    EXPECT_THROW((void)gpr::capi::ParameterSearch::create({1.0}, {0.0}),
                 gpr::capi::Error);
}
