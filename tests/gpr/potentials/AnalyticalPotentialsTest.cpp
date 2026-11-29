// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

TEST(LennardJonesTest, MinimumEnergy)
{
    // Two atoms at the LJ minimum r = sigma * 2^(1/6)
    double r_min = std::pow(2.0, 1.0 / 6.0);
    std::vector<double> x = {0, 0, 0, r_min, 0, 0};
    auto [e, g] = gpr::potentials::lj_energy_gradient(x);
    EXPECT_NEAR(e, -1.0, 1e-10);
    double max_g = 0;
    for (double gi: g)
        max_g = std::max(max_g, std::abs(gi));
    EXPECT_LT(max_g, 1e-10) << "Gradient should vanish at minimum";
}

TEST(LennardJonesTest, RepulsiveClose)
{
    std::vector<double> x = {0, 0, 0, 0.5, 0, 0};
    auto [e, g] = gpr::potentials::lj_energy_gradient(x);
    EXPECT_GT(e, 0.0) << "Energy should be positive at close range";
}

TEST(LennardJonesTest, GradientFiniteDifference)
{
    std::vector<double> x = {0, 0, 0, 1.2, 0.1, -0.2};
    auto [e0, g] = gpr::potentials::lj_energy_gradient(x);
    double dx = 1e-5;
    for (int i = 0; i < 6; ++i) {
        auto xp = x, xm = x;
        xp[i] += dx;
        xm[i] -= dx;
        auto [ep, _p] = gpr::potentials::lj_energy_gradient(xp);
        auto [em, _m] = gpr::potentials::lj_energy_gradient(xm);
        double fd = (ep - em) / (2.0 * dx);
        EXPECT_NEAR(g[i], fd, 1e-4)
            << "LJ gradient[" << i << "] doesn't match central difference";
    }
}

TEST(MullerBrownTest, MinimaEnergy)
{
    auto [e, g] = gpr::potentials::muller_brown_energy_gradient(
        {gpr::potentials::MULLER_BROWN_MINIMA[0][0],
         gpr::potentials::MULLER_BROWN_MINIMA[0][1]});
    EXPECT_LT(e, -140.0) << "Energy at minimum should be < -140";
}

TEST(MullerBrownTest, GradientFiniteDifference)
{
    std::vector<double> xy = {0.1, 0.3};
    auto [e0, g] = gpr::potentials::muller_brown_energy_gradient(xy);
    double dx = 1e-7;
    for (int i = 0; i < 2; ++i) {
        auto xy_plus = xy;
        xy_plus[i] += dx;
        auto [ep, _] = gpr::potentials::muller_brown_energy_gradient(xy_plus);
        double fd = (ep - e0) / dx;
        EXPECT_NEAR(g[i], fd, 1e-4)
            << "MB gradient[" << i << "] doesn't match finite difference";
    }
}

TEST(MullerBrownTest, SaddleEnergyBetweenMinima)
{
    auto [e_min1, _1] = gpr::potentials::muller_brown_energy_gradient(
        {gpr::potentials::MULLER_BROWN_MINIMA[0][0],
         gpr::potentials::MULLER_BROWN_MINIMA[0][1]});
    auto [e_sad, _2] = gpr::potentials::muller_brown_energy_gradient(
        {gpr::potentials::MULLER_BROWN_SADDLES[0][0],
         gpr::potentials::MULLER_BROWN_SADDLES[0][1]});
    EXPECT_GT(e_sad, e_min1) << "Saddle energy should exceed minimum";
}

// The closed form of K. Muller and L. D. Brown, Theoret. Chim. Acta 53, 75
// (1979), evaluated here independently of rgpot's model.
TEST(MullerBrownTest, MatchesThePublishedClosedForm)
{
    constexpr double A[] = {-200.0, -100.0, -170.0, 15.0};
    constexpr double a[] = {-1.0, -1.0, -6.5, 0.7};
    constexpr double b[] = {0.0, 0.0, 11.0, 0.6};
    constexpr double c[] = {-10.0, -10.0, -6.5, 0.7};
    constexpr double x0[] = {1.0, 0.0, -0.5, -1.0};
    constexpr double y0[] = {0.0, 0.5, 1.5, 1.0};
    for (const auto& point:
         std::vector<std::vector<double>>{{-0.558224, 1.441726},
                                          {0.212487, 0.292988},
                                          {-1.3, 0.2},
                                          {0.9, 1.7},
                                          {0.1, -0.4}}) {
        double energy = 0.0, dx_energy = 0.0, dy_energy = 0.0;
        for (int k = 0; k < 4; ++k) {
            const double dx = point[0] - x0[k];
            const double dy = point[1] - y0[k];
            const double term =
                A[k] *
                std::exp(a[k] * dx * dx + b[k] * dx * dy + c[k] * dy * dy);
            energy += term;
            dx_energy += term * (2.0 * a[k] * dx + b[k] * dy);
            dy_energy += term * (b[k] * dx + 2.0 * c[k] * dy);
        }
        const auto [e, g] =
            gpr::potentials::muller_brown_energy_gradient(point);
        const double scale = std::max(1.0, std::abs(energy));
        EXPECT_NEAR(e, energy, 1e-12 * scale);
        ASSERT_EQ(g.size(), 2u);
        EXPECT_NEAR(g[0], dx_energy, 1e-11 * scale);
        EXPECT_NEAR(g[1], dy_energy, 1e-11 * scale);
    }
    // The tabulated stationary points carry six decimals, so the gradient
    // there is the Hessian times a 5e-7 rounding: well under 1e-2.
    for (const auto& stationary: {gpr::potentials::MULLER_BROWN_MINIMA[0],
                                  gpr::potentials::MULLER_BROWN_MINIMA[1],
                                  gpr::potentials::MULLER_BROWN_MINIMA[2],
                                  gpr::potentials::MULLER_BROWN_SADDLES[0],
                                  gpr::potentials::MULLER_BROWN_SADDLES[1]}) {
        const auto [e, g] = gpr::potentials::muller_brown_energy_gradient(
            {stationary[0], stationary[1]});
        EXPECT_LT(std::hypot(g[0], g[1]), 1e-2)
            << stationary[0] << ", " << stationary[1];
    }
}

TEST(LEPSTest, ReactantEnergy)
{
    auto [e, g] = gpr::potentials::leps_energy_gradient(
        {gpr::potentials::LEPS_REACTANT[0], gpr::potentials::LEPS_REACTANT[1]});
    EXPECT_LT(e, 0.0) << "LEPS reactant energy should be negative";
}

TEST(LEPSTest, SaddleHigherThanReactant)
{
    auto [e_r, _1] = gpr::potentials::leps_energy_gradient(
        {gpr::potentials::LEPS_REACTANT[0], gpr::potentials::LEPS_REACTANT[1]});
    auto [e_s, _2] = gpr::potentials::leps_energy_gradient(
        {gpr::potentials::LEPS_SADDLE[0], gpr::potentials::LEPS_SADDLE[1]});
    EXPECT_GT(e_s, e_r) << "Saddle should be higher than reactant";
}

TEST(LEPSTest, GradientFiniteDifference)
{
    std::vector<double> r = {1.0, 1.5};
    auto [e0, g] = gpr::potentials::leps_energy_gradient(r);
    double dx = 1e-5;
    for (int i = 0; i < 2; ++i) {
        auto rp = r, rm = r;
        rp[i] += dx;
        rm[i] -= dx;
        auto [ep, _p] = gpr::potentials::leps_energy_gradient(rp);
        auto [em, _m] = gpr::potentials::leps_energy_gradient(rm);
        double fd = (ep - em) / (2.0 * dx);
        EXPECT_NEAR(g[i], fd, 1e-4)
            << "LEPS gradient[" << i << "] doesn't match central difference";
    }
}

}  // namespace
