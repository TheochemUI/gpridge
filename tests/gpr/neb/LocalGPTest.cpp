// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "../../../gpr/neb/LocalGP.h"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "../../../gpr/neb/GPNEB.h"

namespace {

// A smooth anharmonic bowl with analytic gradient.
double bowl(const Eigen::VectorXd& x, Eigen::VectorXd& grad)
{
    double e = 0.0;
    grad.resize(x.size());
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        const double k = 1.0 + 0.3 * static_cast<double>(i);
        e += 0.5 * k * x(i) * x(i) + 0.1 * std::sin(1.7 * x(i));
        grad(i) = k * x(i) + 0.17 * std::cos(1.7 * x(i));
    }
    return e;
}

gpr::neb::LocalCartesianGP trainedBowl(int n_points, unsigned seed,
                                       int refit)
{
    gpr::neb::LocalCartesianGP gp(3);
    gp.setNoise(1e-4, 1e-3);
    gp.setHyperparameters(1.0, 1.0);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-0.8, 0.8);
    for (int n = 0; n < n_points; ++n) {
        Eigen::VectorXd x(3);
        x << u(rng), u(rng), u(rng);
        Eigen::VectorXd g;
        const double e = bowl(x, g);
        EXPECT_TRUE(gp.add(x, e, g));
    }
    gp.fit(refit);
    return gp;
}

}  // namespace

TEST(LocalCartesianGP, MarginalLikelihoodGradientMatchesFiniteDifferences)
{
    auto gp = trainedBowl(6, 11, 0);
    const Eigen::Vector2d theta(std::log(0.7), std::log(0.9));
    Eigen::Vector2d analytic;
    const double value = gp.objective(theta, analytic);
    ASSERT_TRUE(std::isfinite(value));
    const double h = 1e-5;
    for (int i = 0; i < 2; ++i) {
        Eigen::Vector2d plus = theta, minus = theta, unused;
        plus(i) += h;
        minus(i) -= h;
        const double fd =
            (gp.objective(plus, unused) - gp.objective(minus, unused)) /
            (2.0 * h);
        EXPECT_NEAR(analytic(i), fd, 1e-5 * std::max(1.0, std::abs(fd)))
            << "parameter " << i;
    }
}

TEST(LocalCartesianGP, InterpolatesEnergyAndGradientOfTheBowl)
{
    auto gp = trainedBowl(24, 3, 20);
    ASSERT_TRUE(gp.ready());
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    double worst_energy = 0.0, worst_grad = 0.0;
    for (int n = 0; n < 20; ++n) {
        Eigen::VectorXd x(3);
        x << u(rng), u(rng), u(rng);
        Eigen::VectorXd g_true, g_gp;
        const double e_true = bowl(x, g_true);
        double e_gp = 0.0;
        gp.predict(x, e_gp, g_gp);
        worst_energy = std::max(worst_energy, std::abs(e_gp - e_true));
        worst_grad =
            std::max(worst_grad, (g_gp - g_true).lpNorm<Eigen::Infinity>());
    }
    EXPECT_LT(worst_energy, 2e-3);
    EXPECT_LT(worst_grad, 1e-2);
    // The retained points are reproduced to the noise level.
    Eigen::VectorXd x(3);
    x << 0.1, -0.2, 0.3;
    Eigen::VectorXd g_true, g_gp;
    const double e_true = bowl(x, g_true);
    gp.add(x, e_true, g_true);
    gp.condition();
    double e_gp = 0.0;
    gp.predict(x, e_gp, g_gp);
    EXPECT_NEAR(e_gp, e_true, 1e-3);
    EXPECT_LT((g_gp - g_true).lpNorm<Eigen::Infinity>(), 5e-3);
    EXPECT_LT(gp.energyVariance(x), 1e-3);
}

TEST(LocalCartesianGP, FitNeverWorsensTheWarmStartAndKeepsTheWindow)
{
    gpr::neb::LocalCartesianGP gp(2);
    gp.setWindow(4);
    for (int n = 0; n < 7; ++n) {
        Eigen::VectorXd x(2);
        x << 0.3 * n, -0.2 * n;
        Eigen::VectorXd g(2);
        g << x(0), 2.0 * x(1);
        gp.add(x, 0.5 * x(0) * x(0) + x(1) * x(1), g);
    }
    EXPECT_EQ(gp.size(), 4);
    gp.setHyperparameters(2.0, 0.5);
    gp.condition();
    const double before = gp.negativeLogMarginalLikelihood();
    const double after = gp.fit(15);
    EXPECT_LE(after, before + 1e-9);
    // A repeated input replaces its row instead of adding one.
    Eigen::VectorXd x(2);
    x << 0.3 * 6, -0.2 * 6;
    Eigen::VectorXd g(2);
    g << x(0), 2.0 * x(1);
    gp.add(x, 0.5 * x(0) * x(0) + x(1) * x(1), g);
    EXPECT_EQ(gp.size(), 4);
    EXPECT_FALSE(gp.add(x, std::nan(""), g));
}

TEST(LocalPolishDofs, SelectsTheAtomsThatCarryTheEndpointMotion)
{
    Eigen::VectorXd a = Eigen::VectorXd::Zero(9), b = Eigen::VectorXd::Zero(9);
    b(0) = 1.0;      // atom 0 moves 1 A
    b(4) = 0.05;     // atom 1 moves 0.05 A
    b(8) = 0.2;      // atom 2 moves 0.2 A
    const auto dofs = gpr::neb::detail::selectLocalPolishDofs(a, b, 0.1, 0.0);
    const std::vector<Eigen::Index> expected = {0, 1, 2, 6, 7, 8};
    EXPECT_EQ(dofs, expected);
    // Growing by radius pulls in atom 1 at distance 0 from atom 0.
    const auto grown = gpr::neb::detail::selectLocalPolishDofs(a, b, 0.1, 0.5);
    EXPECT_EQ(grown.size(), 9u);
    // Two-dimensional inputs select single coordinates.
    Eigen::VectorXd p(2), q(2);
    p << 0.0, 0.0;
    q << 0.0, 1.0;
    const auto planar = gpr::neb::detail::selectLocalPolishDofs(p, q, 0.1, 0.0);
    EXPECT_EQ(planar, std::vector<Eigen::Index>{1});
    // No motion selects everything.
    const auto all = gpr::neb::detail::selectLocalPolishDofs(a, a, 0.1, 0.0);
    EXPECT_EQ(all.size(), 9u);
}
