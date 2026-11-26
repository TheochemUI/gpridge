// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "gpr/capi/gpr_optim.hpp"
#include "gpr/capi/gpr_optim_c.h"

namespace {

constexpr double kCanary = -12345.0;

// F = (x^2 - 1)^2 + y^2: minima at (+-1, 0), index-one saddle at the origin.
double well(double x, double y)
{
    return (x * x - 1.0) * (x * x - 1.0) + y * y;
}

struct WellData {
    int n = 0;
    std::vector<double> s, F, F_noise, grad, grad_noise;
    std::vector<std::uint8_t> present;
};

WellData wellData()
{
    WellData data;
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 5; ++j) {
            const double x = -1.5 + 0.5 * i;
            const double y = -1.0 + 0.5 * j;
            data.s.insert(data.s.end(), {x, y});
            data.F.push_back(well(x, y));
            data.F_noise.push_back(1e-6);
            data.grad.insert(data.grad.end(),
                             {4.0 * x * (x * x - 1.0), 2.0 * y});
            data.grad_noise.insert(data.grad_noise.end(), {1e-6, 1e-6});
            data.present.push_back(1);
            ++data.n;
        }
    }
    return data;
}

gpr_fes_t trainedWell()
{
    gpr_fes_t fes = gpr_fes_create(2, nullptr, nullptr, nullptr, 0);
    if (!fes) return nullptr;
    WellData d = wellData();
    if (gpr_fes_train_checked(fes, d.s.data(), d.s.size(), d.F.data(),
                              d.F.size(), d.F_noise.data(), d.F_noise.size(),
                              d.grad.data(), d.grad.size(), d.grad_noise.data(),
                              d.grad_noise.size(), d.present.data(),
                              d.present.size(), d.n, 2) != GPR_SUCCESS) {
        gpr_fes_destroy(fes);
        return nullptr;
    }
    return fes;
}

std::vector<double> wellPath(int n_path)
{
    std::vector<double> path;
    for (int i = 0; i < n_path; ++i) {
        path.insert(path.end(), {-1.0 + 2.0 * i / (n_path - 1), 0.0});
    }
    return path;
}

const double kUnitDiffusion[] = {1.0, 1.0};

gpr_fes_rate_config_t rateConfig()
{
    gpr_fes_rate_config_t config{};
    EXPECT_EQ(gpr_fes_rate_config_init(&config, sizeof(config)), GPR_SUCCESS);
    config.posterior_samples = 512;
    config.seed = 0x5eedULL;
    config.beta = 4.0;
    return config;
}

}  // namespace

TEST(CapiFes, ConfigInitWritesDefaultsUpToTheCallerSize)
{
    gpr_fes_config_t config{};
    ASSERT_EQ(gpr_fes_config_init(&config, sizeof(config)), GPR_SUCCESS);
    EXPECT_EQ(config.struct_size, sizeof(config));
    EXPECT_EQ(config.kernel, GPR_BQ_KERNEL_SE);
    EXPECT_EQ(config.ard, 0);

    gpr_fes_rate_config_t rate{};
    ASSERT_EQ(gpr_fes_rate_config_init(&rate, sizeof(rate)), GPR_SUCCESS);
    EXPECT_EQ(rate.struct_size, sizeof(rate));
    EXPECT_EQ(rate.posterior_samples, 2048);
    EXPECT_EQ(rate.seed, 0u);
    EXPECT_EQ(rate.beta, 0.0);
    EXPECT_EQ(rate.credible_mass, 0.95);
    EXPECT_EQ(rate.saddle_tolerance, 1e-6);

    gpr_fes_rate_config_t truncated;
    std::memset(&truncated, 0x7f, sizeof(truncated));
    const std::size_t prefix = offsetof(gpr_fes_rate_config_t, seed);
    ASSERT_EQ(gpr_fes_rate_config_init(&truncated, prefix), GPR_SUCCESS);
    EXPECT_EQ(truncated.struct_size, prefix);
    EXPECT_EQ(truncated.posterior_samples, 2048);
    gpr_fes_rate_config_t untouched;
    std::memset(&untouched, 0x7f, sizeof(untouched));
    EXPECT_EQ(std::memcmp(reinterpret_cast<const char*>(&truncated) + prefix,
                          reinterpret_cast<const char*>(&untouched) + prefix,
                          sizeof(truncated) - prefix),
              0);

    EXPECT_EQ(gpr_fes_config_init(nullptr, sizeof(config)),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_config_init(&config, sizeof(std::size_t) - 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_rate_config_init(&rate, 0), GPR_ERR_INVALID_ARG);
}

TEST(CapiFes, CreateRejectsWhatTheSurrogateDoesNotModel)
{
    EXPECT_EQ(gpr_fes_create(0, nullptr, nullptr, nullptr, 0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    gpr_fes_config_t config{};
    ASSERT_EQ(gpr_fes_config_init(&config, sizeof(config)), GPR_SUCCESS);
    config.ard = 2;
    EXPECT_EQ(gpr_fes_create(2, nullptr, &config, nullptr, 0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    config.ard = 0;
    config.kernel = GPR_BQ_KERNEL_MATERN52_PRODUCT;
    EXPECT_EQ(gpr_fes_create(2, nullptr, &config, nullptr, 0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_UNSUPPORTED);

    gpr_model_config_t model = gpr_model_config_defaults();
    model.const_sigma2 = 1.0;
    EXPECT_EQ(gpr_fes_create(2, &model, nullptr, nullptr, 0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_UNSUPPORTED);

    model = gpr_model_config_defaults();
    model.use_zbl_prior_mean = 1;
    EXPECT_EQ(gpr_fes_create(2, &model, nullptr, nullptr, 0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_UNSUPPORTED);

    model = gpr_model_config_defaults();
    model.optim_alg = GPR_OPT_FACTORIZED;
    EXPECT_EQ(gpr_fes_create(2, &model, nullptr, nullptr, 0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    // The optimizer holds the report level in eight bits.
    model = gpr_model_config_defaults();
    model.report_level = 256;
    EXPECT_EQ(gpr_fes_create(2, &model, nullptr, nullptr, 0), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    model.report_level = 255;
    gpr_fes_t accepted = gpr_fes_create(2, &model, nullptr, nullptr, 0);
    EXPECT_NE(accepted, nullptr);
    gpr_fes_destroy(accepted);
}

TEST(CapiFes, CreateTakesOneGradientNoisePerDimension)
{
    const double noise[3] = {1e-4, 2e-4, 3e-4};
    EXPECT_EQ(gpr_fes_create(2, nullptr, nullptr, noise, 3), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_create(2, nullptr, nullptr, nullptr, 2), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    const double negative[2] = {1e-4, -1.0};
    EXPECT_EQ(gpr_fes_create(2, nullptr, nullptr, negative, 2), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    // A large gradient noise on y discounts the y gradients, which moves
    // the mean away from the one with the default noise.
    WellData d = wellData();
    const double loose[2] = {1e-6, 1e2};
    gpr_fes_t derived = gpr_fes_create(2, nullptr, nullptr, nullptr, 0);
    gpr_fes_t explicit_noise = gpr_fes_create(2, nullptr, nullptr, loose, 2);
    ASSERT_NE(derived, nullptr);
    ASSERT_NE(explicit_noise, nullptr);
    double means[2] = {kCanary, kCanary};
    const double query[2] = {0.3, 0.55};
    for (int i = 0; i < 2; ++i) {
        gpr_fes_t fes = i == 0 ? derived : explicit_noise;
        ASSERT_EQ(gpr_fes_train_checked(
                      fes, d.s.data(), d.s.size(), d.F.data(), d.F.size(),
                      d.F_noise.data(), d.F_noise.size(), d.grad.data(),
                      d.grad.size(), d.grad_noise.data(), d.grad_noise.size(),
                      d.present.data(), d.present.size(), d.n, 2),
                  GPR_SUCCESS);
        ASSERT_EQ(gpr_fes_predict_batch_checked(fes, query, 2, &means[i], 1,
                                                nullptr, 0, nullptr, 0, 1, 2),
                  GPR_SUCCESS);
    }
    EXPECT_NE(means[0], means[1]);
    gpr_fes_destroy(derived);
    gpr_fes_destroy(explicit_noise);
}

TEST(CapiFes, LifecycleAndNullHandles)
{
    gpr_fes_t fes = gpr_fes_create(3, nullptr, nullptr, nullptr, 0);
    ASSERT_NE(fes, nullptr);
    EXPECT_EQ(gpr_fes_dimension(fes), 3);
    EXPECT_EQ(gpr_fes_n_observations(fes), 0);

    const double query[3] = {0.0, 0.0, 0.0};
    double F = kCanary;
    EXPECT_EQ(gpr_fes_predict_batch_checked(fes, query, 3, &F, 1, nullptr, 0,
                                            nullptr, 0, 1, 3),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(F, kCanary);

    EXPECT_EQ(gpr_fes_dimension(nullptr), 0);
    EXPECT_EQ(gpr_fes_n_observations(nullptr), 0);
    EXPECT_EQ(gpr_fes_predict_batch_checked(nullptr, query, 3, &F, 1, nullptr,
                                            0, nullptr, 0, 1, 3),
              GPR_ERR_NULL_HANDLE);
    gpr_fes_destroy(fes);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    EXPECT_EQ(gpr_fes_dimension(fes), 0);
    EXPECT_EQ(gpr_fes_predict_batch_checked(fes, query, 3, &F, 1, nullptr, 0,
                                            nullptr, 0, 1, 3),
              GPR_ERR_NULL_HANDLE);
    gpr_fes_destroy(fes);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    gpr_fes_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
}

TEST(CapiFes, TrainAndPredictRecoverTheWell)
{
    gpr_fes_t fes = trainedWell();
    ASSERT_NE(fes, nullptr);
    EXPECT_EQ(gpr_fes_n_observations(fes), 35);

    const double query[] = {-0.7, 0.2, 0.3, -0.4, 1.1, 0.6};
    double F[3], grad[6], var[3];
    ASSERT_EQ(gpr_fes_predict_batch_checked(fes, query, 6, F, 3, grad, 6, var,
                                            3, 3, 2),
              GPR_SUCCESS);
    for (int i = 0; i < 3; ++i) {
        const double x = query[2 * i];
        const double y = query[2 * i + 1];
        EXPECT_NEAR(F[i], well(x, y), 2e-2);
        EXPECT_NEAR(grad[2 * i], 4.0 * x * (x * x - 1.0), 5e-2);
        EXPECT_NEAR(grad[2 * i + 1], 2.0 * y, 5e-2);
        EXPECT_GE(var[i], 0.0);
        EXPECT_LT(var[i], 1e-3);
    }

    double values_only[3];
    ASSERT_EQ(gpr_fes_predict_batch_checked(fes, query, 6, values_only, 3,
                                            nullptr, 0, nullptr, 0, 3, 2),
              GPR_SUCCESS);
    for (int i = 0; i < 3; ++i)
        EXPECT_EQ(values_only[i], F[i]);
    gpr_fes_destroy(fes);
}

TEST(CapiFes, ExtentsAndFlagsAreCheckedBeforeAnyWrite)
{
    gpr_fes_t fes = trainedWell();
    ASSERT_NE(fes, nullptr);
    const double query[] = {0.1, 0.2, 0.3, 0.4};
    double F[2] = {kCanary, kCanary};
    double grad[4] = {kCanary, kCanary, kCanary, kCanary};
    double var[2] = {kCanary, kCanary};
    EXPECT_EQ(gpr_fes_predict_batch_checked(fes, query, 4, F, 2, grad, 3, var,
                                            2, 2, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_predict_batch_checked(fes, query, 3, F, 2, grad, 4, var,
                                            2, 2, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_predict_batch_checked(fes, query, 4, F, 2, grad, 4, var,
                                            2, 2, 3),
              GPR_ERR_INVALID_ARG);
    for (const double v: F)
        EXPECT_EQ(v, kCanary);
    for (const double v: grad)
        EXPECT_EQ(v, kCanary);
    for (const double v: var)
        EXPECT_EQ(v, kCanary);

    WellData d = wellData();
    EXPECT_EQ(
        gpr_fes_train_checked(fes, d.s.data(), d.s.size(), d.F.data(),
                              d.F.size(), d.F_noise.data(), d.F_noise.size(),
                              d.grad.data(), d.grad.size(), nullptr, 0,
                              d.present.data(), d.present.size(), d.n, 2),
        GPR_ERR_INVALID_ARG);
    d.present[3] = 2;
    EXPECT_EQ(gpr_fes_train_checked(
                  fes, d.s.data(), d.s.size(), d.F.data(), d.F.size(),
                  d.F_noise.data(), d.F_noise.size(), d.grad.data(),
                  d.grad.size(), d.grad_noise.data(), d.grad_noise.size(),
                  d.present.data(), d.present.size(), d.n, 2),
              GPR_ERR_INVALID_ARG);
    d.present[3] = 1;
    EXPECT_EQ(gpr_fes_train_checked(fes, d.s.data(), d.s.size(), d.F.data(),
                                    d.F.size() - 1, d.F_noise.data(),
                                    d.F_noise.size(), nullptr, 0, nullptr, 0,
                                    nullptr, 0, d.n, 2),
              GPR_ERR_INVALID_ARG);
    d.F_noise[0] = -1.0;
    EXPECT_EQ(
        gpr_fes_train_checked(fes, d.s.data(), d.s.size(), d.F.data(),
                              d.F.size(), d.F_noise.data(), d.F_noise.size(),
                              nullptr, 0, nullptr, 0, nullptr, 0, d.n, 2),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_n_observations(fes), 35);
    gpr_fes_destroy(fes);
}

TEST(CapiFes, NoiseFromWeightsScalesAsTheInverseWeight)
{
    const double weights[] = {4.0, 2.0, 1.0, 1e-6};
    double noise[4];
    ASSERT_EQ(
        gpr_fes_noise_from_weights_checked(weights, 4, 0.01, 0.1, noise, 4, 4),
        GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(noise[0], 0.01);
    EXPECT_DOUBLE_EQ(noise[1], 0.02);
    EXPECT_DOUBLE_EQ(noise[2], 0.04);
    EXPECT_DOUBLE_EQ(noise[3], 0.1);

    double canary[4] = {kCanary, kCanary, kCanary, kCanary};
    EXPECT_EQ(
        gpr_fes_noise_from_weights_checked(weights, 4, 0.01, 0.1, canary, 3, 4),
        GPR_ERR_INVALID_ARG);
    const double negative[] = {1.0, -1.0};
    EXPECT_EQ(gpr_fes_noise_from_weights_checked(negative, 2, 0.01, 0.1, canary,
                                                 2, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(
        gpr_fes_noise_from_weights_checked(weights, 4, 0.01, 0.0, canary, 4, 4),
        GPR_ERR_INVALID_ARG);
    for (const double v: canary)
        EXPECT_EQ(v, kCanary);
}

TEST(CapiFes, NoiseFromWeightsNeitherOverflowsNorReturnsInfinity)
{
    // reference * max(w) overflows; the ratio max(w) / w does not.
    const double large[] = {1e308, 1e307};
    double noise[2] = {0.0, 0.0};
    ASSERT_EQ(
        gpr_fes_noise_from_weights_checked(large, 2, 10.0, 0.01, noise, 2, 2),
        GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(noise[0], 10.0);
    EXPECT_DOUBLE_EQ(noise[1], 100.0);

    const double spread[] = {1.0, 1e-20};
    double canary[2] = {-1.0, -1.0};
    EXPECT_EQ(gpr_fes_noise_from_weights_checked(spread, 2, 1e300, 1e-10,
                                                 canary, 2, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(canary[0], -1.0);
    EXPECT_EQ(canary[1], -1.0);
}

#if defined(__unix__) || defined(__APPLE__)
TEST(CapiFes, TrainDoesNotReadTheGradientsOfAbsentRows)
{
    const WellData d = wellData();
    const std::size_t present_values = static_cast<std::size_t>(d.n - 1) * 2;
    const std::size_t page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    ASSERT_LE(present_values * sizeof(double), page);
    // Rows before the last end at a page that cannot be read.
    const auto guarded = [&](const std::vector<double>& rows) {
        void* map = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        EXPECT_NE(map, MAP_FAILED);
        char* base = static_cast<char*>(map);
        EXPECT_EQ(mprotect(base + page, page, PROT_NONE), 0);
        double* start = reinterpret_cast<double*>(
            base + page - present_values * sizeof(double));
        std::memcpy(start, rows.data(), present_values * sizeof(double));
        return std::pair<void*, double*>(map, start);
    };
    const auto grad = guarded(d.grad);
    const auto grad_noise = guarded(d.grad_noise);
    std::vector<std::uint8_t> present = d.present;
    present.back() = 0;

    gpr_fes_t fes = gpr_fes_create(2, nullptr, nullptr, nullptr, 0);
    ASSERT_NE(fes, nullptr);
    EXPECT_EQ(gpr_fes_train_checked(
                  fes, d.s.data(), d.s.size(), d.F.data(), d.F.size(),
                  d.F_noise.data(), d.F_noise.size(), grad.second,
                  d.grad.size(), grad_noise.second, d.grad_noise.size(),
                  present.data(), present.size(), d.n, 2),
              GPR_SUCCESS)
        << gpr_last_error_message();

    gpr_fes_t reference = gpr_fes_create(2, nullptr, nullptr, nullptr, 0);
    ASSERT_NE(reference, nullptr);
    std::vector<double> zeroed_grad = d.grad;
    std::vector<double> zeroed_noise = d.grad_noise;
    zeroed_grad[present_values] = zeroed_grad[present_values + 1] = 0.0;
    zeroed_noise[present_values] = zeroed_noise[present_values + 1] = 0.0;
    ASSERT_EQ(gpr_fes_train_checked(
                  reference, d.s.data(), d.s.size(), d.F.data(), d.F.size(),
                  d.F_noise.data(), d.F_noise.size(), zeroed_grad.data(),
                  zeroed_grad.size(), zeroed_noise.data(), zeroed_noise.size(),
                  present.data(), present.size(), d.n, 2),
              GPR_SUCCESS);
    const double query[] = {0.3, -0.2, 1.4, 0.9};
    double mean[2], expected[2];
    ASSERT_EQ(gpr_fes_predict_batch_checked(fes, query, 4, mean, 2, nullptr, 0,
                                            nullptr, 0, 2, 2),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_fes_predict_batch_checked(reference, query, 4, expected, 2,
                                            nullptr, 0, nullptr, 0, 2, 2),
              GPR_SUCCESS);
    EXPECT_EQ(mean[0], expected[0]);
    EXPECT_EQ(mean[1], expected[1]);
    gpr_fes_destroy(reference);
    gpr_fes_destroy(fes);
    munmap(grad.first, 2 * page);
    munmap(grad_noise.first, 2 * page);
}
#endif

TEST(CapiFes, RateIsSeededAndBracketsTheWellBarrier)
{
    gpr_fes_t fes = trainedWell();
    ASSERT_NE(fes, nullptr);
    const std::vector<double> path = wellPath(9);
    const gpr_fes_rate_config_t config = rateConfig();

    gpr_fes_rate_report_t first{};
    first.struct_size = sizeof(first);
    ASSERT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &first),
              GPR_SUCCESS)
        << gpr_last_error_message();
    gpr_fes_rate_report_t second{};
    second.struct_size = sizeof(second);
    ASSERT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &second),
              GPR_SUCCESS);
    EXPECT_EQ(std::memcmp(&first, &second, sizeof(first)), 0);

    EXPECT_EQ(first.struct_size, sizeof(first));
    EXPECT_EQ(first.samples_requested, 512);
    EXPECT_GE(first.samples_accepted, 461);
    EXPECT_LE(first.barrier_lower, 1.0);
    EXPECT_GE(first.barrier_upper, 1.0);
    EXPECT_NEAR(first.barrier_mean, 1.0, 0.05);
    // Kramers-Langer: beta D |lambda_-| / 2 pi sqrt(det H_A / |det H_s|)
    // exp(-beta dF) with H_A = diag(8, 2) and H_s = diag(-4, 2).
    const double analytic =
        4.0 * 4.0 / (2.0 * M_PI) * std::sqrt(16.0 / 8.0) * std::exp(-4.0);
    EXPECT_NEAR(first.rate_mean, analytic, 0.15 * analytic);
    EXPECT_LE(first.rate_lower, first.rate_mean);
    EXPECT_GE(first.rate_upper, first.rate_mean);
    EXPECT_LE(first.saddle_gradient_norm, config.saddle_tolerance);

    gpr_fes_rate_config_t other_seed = config;
    other_seed.seed = config.seed + 1;
    gpr_fes_rate_report_t third{};
    third.struct_size = sizeof(third);
    ASSERT_EQ(
        gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0, 8,
                                  kUnitDiffusion, 2, &other_seed, &third),
        GPR_SUCCESS);
    EXPECT_NE(third.rate_mean, first.rate_mean);
    gpr_fes_destroy(fes);
}

TEST(CapiFes, RateTakesOneDiffusionPerCoordinate)
{
    gpr_fes_t fes = trainedWell();
    ASSERT_NE(fes, nullptr);
    const std::vector<double> path = wellPath(9);
    const gpr_fes_rate_config_t config = rateConfig();
    gpr_fes_rate_report_t unit{};
    unit.struct_size = sizeof(unit);
    ASSERT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &unit),
              GPR_SUCCESS);
    // The unstable mode at the saddle is along x, so D_y enters nothing.
    const double anisotropic[] = {3.0, 0.25};
    gpr_fes_rate_report_t scaled{};
    scaled.struct_size = sizeof(scaled);
    ASSERT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, anisotropic, 2, &config, &scaled),
              GPR_SUCCESS);
    EXPECT_NEAR(scaled.rate_mean, 3.0 * unit.rate_mean, 1e-3 * unit.rate_mean);
    EXPECT_EQ(scaled.barrier_mean, unit.barrier_mean);
    gpr_fes_destroy(fes);
}

TEST(CapiFes, RateStructsAreReadAndWrittenUpToStructSize)
{
    gpr_fes_t fes = trainedWell();
    ASSERT_NE(fes, nullptr);
    const std::vector<double> path = wellPath(9);
    const gpr_fes_rate_config_t config = rateConfig();

    gpr_fes_rate_report_t full{};
    full.struct_size = sizeof(full);
    ASSERT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &full),
              GPR_SUCCESS);

    gpr_fes_rate_report_t prefix;
    std::memset(&prefix, 0x5a, sizeof(prefix));
    const std::size_t written = offsetof(gpr_fes_rate_report_t, prefactor_mean);
    prefix.struct_size = written;
    ASSERT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &prefix),
              GPR_SUCCESS);
    EXPECT_EQ(prefix.struct_size, written);
    EXPECT_EQ(prefix.barrier_mean, full.barrier_mean);
    EXPECT_EQ(prefix.barrier_upper, full.barrier_upper);
    gpr_fes_rate_report_t untouched;
    std::memset(&untouched, 0x5a, sizeof(untouched));
    EXPECT_EQ(std::memcmp(reinterpret_cast<const char*>(&prefix) + written,
                          reinterpret_cast<const char*>(&untouched) + written,
                          sizeof(prefix) - written),
              0);

    // A caller whose struct ends before beta leaves beta at its default 0.
    gpr_fes_rate_config_t short_config = config;
    short_config.struct_size = offsetof(gpr_fes_rate_config_t, beta);
    gpr_fes_rate_report_t report{};
    report.struct_size = sizeof(report);
    EXPECT_EQ(
        gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0, 8,
                                  kUnitDiffusion, 2, &short_config, &report),
        GPR_ERR_INVALID_ARG);

    // A caller built against a longer report gets the size this library
    // wrote, and its trailing bytes stay untouched.
    struct LongerReport {
        gpr_fes_rate_report_t known;
        unsigned char appended[64];
    } longer;
    std::memset(&longer, 0x5a, sizeof(longer));
    longer.known.struct_size = sizeof(longer);
    ASSERT_EQ(
        gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0, 8,
                                  kUnitDiffusion, 2, &config, &longer.known),
        GPR_SUCCESS);
    EXPECT_EQ(longer.known.struct_size, sizeof(gpr_fes_rate_report_t));
    EXPECT_EQ(longer.known.rate_mean, full.rate_mean);
    for (const unsigned char byte: longer.appended)
        EXPECT_EQ(byte, 0x5a);

    gpr_fes_rate_report_t tiny{};
    tiny.struct_size = sizeof(std::size_t) - 1;
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &tiny),
              GPR_ERR_INVALID_ARG);
    gpr_fes_destroy(fes);
}

TEST(CapiFes, RateRejectsInvalidRequestsAndPathsWithoutASaddle)
{
    gpr_fes_t fes = trainedWell();
    ASSERT_NE(fes, nullptr);
    const std::vector<double> path = wellPath(9);
    gpr_fes_rate_config_t config = rateConfig();
    gpr_fes_rate_report_t report;
    std::memset(&report, 0x33, sizeof(report));
    report.struct_size = sizeof(report);
    const gpr_fes_rate_report_t before = report;

    EXPECT_EQ(
        gpr_fes_rate_path_checked(fes, path.data(), path.size() - 1, 9, 2, 0, 8,
                                  kUnitDiffusion, 2, &config, &report),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        9, kUnitDiffusion, 2, &config, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 4,
                                        5, kUnitDiffusion, 2, &config, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, nullptr, &report),
              GPR_ERR_INVALID_ARG);
    config.credible_mass = 1.0;
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &report),
              GPR_ERR_INVALID_ARG);
    config = rateConfig();
    const double infinite[] = {1.0, std::numeric_limits<double>::infinity()};
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, infinite, 2, &config, &report),
              GPR_ERR_INVALID_ARG);
    const double negative[] = {1.0, -1.0};
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, negative, 2, &config, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 1, &config, &report),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, nullptr, 0, &config, &report),
              GPR_ERR_INVALID_ARG);

    config = rateConfig();
    config.saddle_tolerance = -1.0;
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, path.data(), path.size(), 9, 2, 0,
                                        8, kUnitDiffusion, 2, &config, &report),
              GPR_ERR_INVALID_ARG);

    config = rateConfig();
    const double uphill[] = {-1.0, 0.0, -1.0, 0.4, -1.0, 0.8};
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, uphill, 6, 3, 2, 0, 2,
                                        kUnitDiffusion, 2, &config, &report),
              GPR_ERR_NOT_CONVERGED);
    // The reactant (-1.45, 0) sits on the convex outer wall of the well,
    // above the saddle at the origin.
    const double downhill[] = {-1.45, 0.0, 0.0, 0.0, 1.0, 0.0};
    EXPECT_EQ(gpr_fes_rate_path_checked(fes, downhill, 6, 3, 2, 0, 2,
                                        kUnitDiffusion, 2, &config, &report),
              GPR_ERR_UNSUPPORTED);
    EXPECT_EQ(std::memcmp(&report, &before, sizeof(report)), 0);
    gpr_fes_destroy(fes);
}

TEST(CapiFes, CppWrapperOwnsTheHandleAndThrowsOnFailure)
{
    namespace capi = gpr::capi;
    capi::FreeEnergySurrogate fes = capi::FreeEnergySurrogate::create(2);
    EXPECT_EQ(fes.dimension(), 2);
    WellData d = wellData();
    fes.train(d.s, d.F, d.F_noise, d.grad, d.grad_noise, d.present, d.n);
    EXPECT_EQ(fes.n_observations(), d.n);
    const auto prediction = fes.predict({0.5, 0.1}, 1, true, true);
    ASSERT_EQ(prediction.grad_F.size(), 2u);
    EXPECT_NEAR(prediction.F[0], well(0.5, 0.1), 2e-2);

    capi::FesRateConfig config = capi::fes_rate_config_defaults();
    config.posterior_samples = 64;
    config.beta = 4.0;
    const capi::FesRateReport report =
        fes.rate_path(wellPath(9), 9, 0, 8, {1.0, 1.0}, config);
    EXPECT_EQ(report.samples_requested, 64);

    const std::vector<double> noise =
        capi::fes_noise_from_weights({1.0, 0.5}, 0.02, 0.25);
    EXPECT_DOUBLE_EQ(noise[1], 0.04);
    EXPECT_THROW((void)capi::FreeEnergySurrogate::create(0), capi::Error);
    capi::FesRateConfig bad = config;
    bad.beta = 0.0;
    EXPECT_THROW((void)fes.rate_path(wellPath(9), 9, 0, 8, {1.0, 1.0}, bad),
                 capi::Error);
}
