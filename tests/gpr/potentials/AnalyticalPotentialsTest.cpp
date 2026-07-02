// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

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
