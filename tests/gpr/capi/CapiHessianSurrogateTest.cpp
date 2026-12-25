// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "gpr/capi/gpridge.hpp"
#include "gpr/capi/gpridge_c.h"

namespace {

constexpr double kCanary = -12345.0;

/// Energy, gradient and Hessian of a sum of Morse pairs.
struct Sample {
    std::vector<double> x;
    double energy = 0.0;
    std::vector<double> gradient;
    std::vector<double> hessian;
};

Sample morse(const std::vector<double>& x)
{
    const std::size_t n = x.size();
    Sample out{x, 0.0, std::vector<double>(n, 0.0),
               std::vector<double>(n * n, 0.0)};
    for (std::size_t a = 0; a < n; a += 3) {
        for (std::size_t b = a + 3; b < n; b += 3) {
            const double d[3] = {x[a] - x[b], x[a + 1] - x[b + 1],
                                 x[a + 2] - x[b + 2]};
            const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            const double u = std::exp(-(r - 1.4));
            const double slope = 0.2 * (u - u * u);
            const double curvature = 0.2 * (2.0 * u * u - u);
            out.energy += 0.1 * (u * u - 2.0 * u);
            for (std::size_t i = 0; i < 3; ++i) {
                out.gradient[a + i] += slope * d[i] / r;
                out.gradient[b + i] -= slope * d[i] / r;
                for (std::size_t j = 0; j < 3; ++j) {
                    const double value =
                        (curvature - slope / r) * d[i] * d[j] / (r * r) +
                        (i == j ? slope / r : 0.0);
                    out.hessian[(a + i) * n + a + j] += value;
                    out.hessian[(b + i) * n + b + j] += value;
                    out.hessian[(a + i) * n + b + j] -= value;
                    out.hessian[(b + i) * n + a + j] -= value;
                }
            }
        }
    }
    return out;
}

std::vector<double> bent(double t)
{
    return {0.0, 0.0, 0.0, 1.5 + 0.2 * t, 0.0, 0.0, -0.3, 1.4 - 0.1 * t, 0.1};
}

const int kTypes[3] = {8, 1, 1};

int observe(gpr_hgp_t hgp, const Sample& s, std::size_t hessian_len)
{
    return gpr_hgp_observe_checked(hgp, s.x.data(), s.x.size(), &s.energy, 1,
                                   s.gradient.data(), s.gradient.size(),
                                   hessian_len ? s.hessian.data() : nullptr,
                                   hessian_len, 1, 9, 0.0, 0.0, 0.0);
}

}  // namespace

TEST(CapiHgp, LifecycleAndNullHandles)
{
    EXPECT_EQ(gpr_hgp_create(nullptr, 3), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_hgp_create(kTypes, 1), nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);

    gpr_hgp_t hgp = gpr_hgp_create(kTypes, 3);
    ASSERT_NE(hgp, nullptr);
    EXPECT_EQ(gpr_hgp_n_observations(hgp), 0);
    EXPECT_EQ(gpr_hgp_fit_checked(hgp, 1, nullptr), GPR_ERR_NOT_TRAINED);
    const Sample s = morse(bent(0.0));
    double energy = kCanary;
    EXPECT_EQ(gpr_hgp_predict_checked(hgp, s.x.data(), 9, 1, 9, &energy, 1,
                                      nullptr, 0, nullptr, 0, nullptr, 0),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(energy, kCanary);
    gpr_hgp_destroy(hgp);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);
    gpr_hgp_destroy(hgp);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_hgp_n_observations(hgp), 0);
    gpr_hgp_destroy(nullptr);
    EXPECT_EQ(gpr_last_status(), GPR_SUCCESS);

    EXPECT_EQ(gpr_hgp_fit_checked(nullptr, 1, nullptr), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(observe(nullptr, s, 81), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_hgp_get_hyperparameters_checked(nullptr, nullptr, 0, nullptr,
                                                  nullptr),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_hgp_predict_checked(nullptr, s.x.data(), 9, 1, 9, &energy, 1,
                                      nullptr, 0, nullptr, 0, nullptr, 0),
              GPR_ERR_NULL_HANDLE);
}

TEST(CapiHgp, ObservesFitsAndPredicts)
{
    gpr_hgp_t hgp = gpr_hgp_create(kTypes, 3);
    ASSERT_NE(hgp, nullptr);
    for (double t: {-1.0, 1.0}) {
        ASSERT_EQ(observe(hgp, morse(bent(t)), 81), GPR_SUCCESS)
            << gpr_last_error_message();
    }
    ASSERT_EQ(observe(hgp, morse(bent(0.2)), 0), GPR_SUCCESS);
    EXPECT_EQ(gpr_hgp_n_observations(hgp), 3);
    double likelihood = kCanary;
    ASSERT_EQ(gpr_hgp_fit_checked(hgp, 1, &likelihood), GPR_SUCCESS)
        << gpr_last_error_message();
    EXPECT_NE(likelihood, kCanary);

    // Pairs H-H and H-O.
    int count = 0;
    double signal = 0.0;
    std::vector<double> scales(3, kCanary);
    ASSERT_EQ(gpr_hgp_get_hyperparameters_checked(hgp, scales.data(), 3, &count,
                                                  &signal),
              GPR_SUCCESS);
    EXPECT_EQ(count, 2);
    EXPECT_GT(scales[0], 0.0);
    EXPECT_GT(scales[1], 0.0);
    EXPECT_EQ(scales[2], kCanary);
    EXPECT_GT(signal, 0.0);
    EXPECT_EQ(gpr_hgp_get_hyperparameters_checked(hgp, scales.data(), 1, &count,
                                                  nullptr),
              GPR_ERR_INVALID_ARG);

    // Two queries at once, in the row order that was given.
    const Sample first = morse(bent(-1.0));
    const Sample second = morse(bent(0.5));
    std::vector<double> x = first.x;
    x.insert(x.end(), second.x.begin(), second.x.end());
    std::vector<double> e(2), g(18), h(162), sd(2);
    ASSERT_EQ(
        gpr_hgp_predict_checked(hgp, x.data(), 18, 2, 9, e.data(), 2, g.data(),
                                18, h.data(), 162, sd.data(), 2),
        GPR_SUCCESS)
        << gpr_last_error_message();
    EXPECT_NEAR(e[0], first.energy, 1e-6);
    EXPECT_NEAR(e[1], second.energy, 1e-3);
    for (std::size_t i = 0; i < 9; ++i) {
        EXPECT_NEAR(g[i], first.gradient[i], 1e-7);
    }
    for (std::size_t i = 0; i < 81; ++i) {
        EXPECT_NEAR(h[i], first.hessian[i], 1e-6);
        EXPECT_NEAR(h[81 + i], second.hessian[i], 2e-2);
    }
    // Far outside the data the deviation is no longer lost in rounding.
    const Sample far = morse(bent(6.0));
    double far_energy = kCanary;
    double far_sd = kCanary;
    ASSERT_EQ(gpr_hgp_predict_checked(hgp, far.x.data(), 9, 1, 9, &far_energy,
                                      1, nullptr, 0, nullptr, 0, &far_sd, 1),
              GPR_SUCCESS);
    EXPECT_GT(far_sd, 10.0 * sd[0]);
    EXPECT_GT(far_sd, 0.0);
    gpr_hgp_destroy(hgp);
}

TEST(CapiHgp, RejectsBadBuffersWithoutAppending)
{
    gpr_hgp_t hgp = gpr_hgp_create(kTypes, 3);
    ASSERT_NE(hgp, nullptr);
    Sample s = morse(bent(0.0));
    EXPECT_EQ(observe(hgp, s, 80), GPR_ERR_INVALID_ARG);
    const auto call = [&](std::size_t x_len, int n_obs, int n_coords,
                          double noise) {
        return gpr_hgp_observe_checked(hgp, s.x.data(), x_len, &s.energy, 1,
                                       s.gradient.data(), 9, nullptr, 0, n_obs,
                                       n_coords, noise, 0.0, 0.0);
    };
    EXPECT_EQ(call(8, 1, 9, 0.0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(call(9, 0, 9, 0.0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(call(9, 2, 9, 0.0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(call(9, 1, 6, 0.0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(call(9, 1, 9, -1.0), GPR_ERR_INVALID_ARG);

    // The second geometry is bad, so the first is not kept either.
    std::vector<double> x = s.x;
    x.insert(x.end(), s.x.begin(), s.x.end());
    x[10] = std::numeric_limits<double>::infinity();
    const std::vector<double> e(2, 0.0);
    const std::vector<double> g(18, 0.0);
    EXPECT_EQ(gpr_hgp_observe_checked(hgp, x.data(), 18, e.data(), 2, g.data(),
                                      18, nullptr, 0, 2, 9, 0.0, 0.0, 0.0),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_hgp_n_observations(hgp), 0);
    gpr_hgp_destroy(hgp);
}

TEST(CapiHgp, CppWrapper)
{
    const std::vector<int> types(kTypes, kTypes + 3);
    gpr::capi::HessianSurrogate model =
        gpr::capi::HessianSurrogate::create(types);
    EXPECT_EQ(model.n_coords(), 9);
    for (double t: {-1.0, 1.0}) {
        const Sample s = morse(bent(t));
        model.observe(s.x, {s.energy}, s.gradient, s.hessian);
    }
    const Sample middle = morse(bent(0.0));
    model.observe(middle.x, {middle.energy}, middle.gradient);
    EXPECT_EQ(model.n_observations(), 3);
    EXPECT_TRUE(std::isfinite(model.fit()));
    EXPECT_EQ(model.hyperparameters().length_scales.size(), 2u);
    gpr::capi::HessianSurrogate moved = std::move(model);
    EXPECT_FALSE(model);  // NOLINT(bugprone-use-after-move)
    EXPECT_THROW((void)model.fit(), gpr::capi::Error);
    const auto found = moved.predict(middle.x, 1);
    EXPECT_NEAR(found.energy[0], middle.energy, 1e-6);
    EXPECT_EQ(found.hessian.size(), 81u);
    EXPECT_THROW((void)gpr::capi::HessianSurrogate::create({1}),
                 gpr::capi::Error);
}
