// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/LocalGP.h"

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

gpr::neb::LocalCartesianGP trainedBowl(int n_points, unsigned seed, int refit)
{
    gpr::neb::LocalCartesianGP gp(3, {0, 1, 2});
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

TEST(LocalCartesianGP, LikelihoodAndFitAgreeWithTheDifferentiatedObjective)
{
    for (const std::vector<Eigen::Index>& dofs:
         {std::vector<Eigen::Index>{}, std::vector<Eigen::Index>{2, 0}}) {
        gpr::neb::LocalCartesianGP gp(3, dofs);
        gp.setHyperparameters(1.0, 1.0);
        for (int i = 0; i < 6; ++i) {
            Eigen::VectorXd x(3);
            x << 0.1 * i, -0.14 * i, 0.05 * i * i;
            Eigen::VectorXd gradient(dofs.size());
            for (std::size_t k = 0; k < dofs.size(); ++k)
                gradient(k) = x(dofs[k]);
            ASSERT_TRUE(gp.add(x, 0.5 * x.squaredNorm(), gradient));
        }
        Eigen::Vector2d derivative;
        const double value = gp.objective(Eigen::Vector2d::Zero(), derivative);
        ASSERT_TRUE(std::isfinite(value));
        EXPECT_TRUE(derivative.allFinite());
        EXPECT_EQ(value, gp.negativeLogMarginalLikelihood());
        EXPECT_EQ(value, gp.fit(0));
        ASSERT_TRUE(gp.ready());
        const double fitted = gp.fit(5);
        EXPECT_EQ(fitted, gp.negativeLogMarginalLikelihood());
        EXPECT_LE(fitted, value);
        const Eigen::VectorXd query = Eigen::VectorXd::Zero(3);
        const double variance = gp.energyVariance(query);
        EXPECT_GE(variance, 0.0);
        EXPECT_LT(variance, gp.signalVariance());
        gp.condition();
        EXPECT_EQ(variance, gp.energyVariance(query));
    }
}

TEST(LocalCartesianGP, PredictionMayReuseThePositionBuffer)
{
    const auto gp = trainedBowl(6, 11, 0);
    ASSERT_TRUE(gp.ready());
    Eigen::VectorXd x(3), expected;
    x << 0.18, -0.23, 0.31;
    double energy = 0.0, reused = 0.0;
    gp.predict(x, energy, expected);
    gp.predict(x, reused, x);
    ASSERT_TRUE(expected.allFinite());
    EXPECT_EQ(reused, energy);
    EXPECT_EQ(x, expected);
}

TEST(LocalCartesianGP, AcceptedFactorMatchesFreshConditioning)
{
    auto gp = trainedBowl(7, 37, 0);
    const Eigen::VectorXd x = Eigen::Vector3d(0.34, -0.16, 0.45);
    for (const int steps: {0, 4}) {
        for (double signal: {1.0, 0.3, 1.0e7}) {
            gp.setHyperparameters(signal, 0.84);
            const double before = gp.negativeLogMarginalLikelihood();
            const double fitted = gp.fit(steps);
            if (steps == 0) {
                EXPECT_EQ(gp.signalVariance(), signal);
                EXPECT_EQ(gp.lengthScale(), 0.84);
                EXPECT_EQ(fitted, before);
            }
            ASSERT_TRUE(gp.ready());
            EXPECT_EQ(fitted, gp.negativeLogMarginalLikelihood());
            double energy, fresh;
            Eigen::VectorXd gradient, expected;
            gp.predict(x, energy, gradient);
            const double variance = gp.energyVariance(x);

            // Resetting even the same parameters invalidates every row.
            gp.setHyperparameters(gp.signalVariance(), gp.lengthScale());
            ASSERT_FALSE(gp.ready());
            gp.condition();
            ASSERT_TRUE(gp.ready());
            gp.predict(x, fresh, expected);
            EXPECT_EQ(energy, fresh);
            EXPECT_EQ(gradient, expected);
            EXPECT_EQ(variance, gp.energyVariance(x));
        }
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
    gpr::neb::LocalCartesianGP gp(2, {0, 1});
    gp.setWindow(4);
    for (int n = 0; n < 7; ++n) {
        Eigen::VectorXd x(2);
        x << 0.3 * n, -0.2 * n;
        Eigen::VectorXd g(2);
        g << x(0), 2.0 * x(1);
        gp.add(x, 0.5 * x(0) * x(0) + x(1) * x(1), g);
    }
    // A window of four evicts one row at a time, so seven adds leave four.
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

TEST(LocalCartesianGP, CancellingDerivativeObservationsRetainTheMiddleTerm)
{
    // One observation at zero with unit signal and length leaves an identity
    // factor. At (1,1,1) all three energy-gradient covariances are exp(-3/2).
    gpr::neb::LocalCartesianGP gp(3, {0, 1, 2});
    gp.setNoise(1e-8, 1e-8);
    gp.setHyperparameters(1.0, 1.0);
    const Eigen::VectorXd x = Eigen::VectorXd::Zero(3);
    Eigen::VectorXd observed(3);
    observed << 0x1p54, 1.0, -0x1p54;
    ASSERT_TRUE(gp.add(x, 0.0, observed));
    gp.condition();
    ASSERT_TRUE(gp.ready());
    Eigen::VectorXd predicted;
    double energy = 0.0;
    gp.predict(Eigen::VectorXd::Ones(3), energy, predicted);
    EXPECT_EQ(energy, gpr::safemath::expCertified(-1.5));
    ASSERT_EQ(predicted.size(), 3);
    EXPECT_EQ(predicted(1), 0.0);
}

TEST(LocalCartesianGP, ResolvesNoiseBelowUnitRoundoff)
{
    gpr::neb::LocalCartesianGP gp(1, {0});
    gp.setNoise(0x1p-24, 1e-6);
    gp.setLengthScaleBounds(64.0, 128.0);
    gp.setHyperparameters(512.0, 64.0);
    // The ratio is 2^-57. Subtracting it from one erases the noise.
    // At this scale -log1p(-ratio) rounds to the ratio itself.
    const double reach = gp.sameInputDistance();
    ASSERT_EQ(reach, 0x1p-22);
    const Eigen::VectorXd gradient = Eigen::VectorXd::Zero(1);
    ASSERT_TRUE(gp.add(gradient, 1.0, gradient, reach));
    ASSERT_TRUE(
        gp.add(Eigen::VectorXd::Constant(1, reach), 2.0, gradient, reach));
    EXPECT_EQ(gp.size(), 1);
}

TEST(LocalCartesianGP, FullWindowRepeatOfANonOldestRowKeepsBothSets)
{
    // A 1.5e-8 step of a row that is not the oldest, in a full window.
    // History and the live model both overwrite that row and keep four.
    gpr::neb::LocalCartesianGP gp(2, {0, 1});
    gp.setWindow(4);
    gp.setNoise(1e-3, 1e-3);
    gp.setLengthScaleBounds(0.05, 50.0);
    gp.setHyperparameters(1.0, 1.0);
    const double reach = gp.sameInputDistance();
    ASSERT_GT(reach, 1.5e-8);
    ASSERT_GT(reach, gpr::neb::LocalCartesianGP::default_duplicate_distance);
    std::deque<gpr::neb::LocalObservation> raw;
    Eigen::VectorXd oldest(2);
    for (int n = 0; n < 4; ++n) {
        gpr::neb::LocalObservation row;
        row.x.resize(2);
        row.x << 0.2 * n, -0.15 * n;
        row.gradient.resize(2);
        row.gradient << 1.0, -1.0;
        row.energy = 0.1 * n;
        row.slot = n;
        if (n == 0) oldest = row.x;
        ASSERT_FALSE(gpr::neb::retainLocalObservation(raw, row, 4, reach));
        ASSERT_TRUE(gp.add(row.x, row.energy, row.gradient, reach));
    }
    ASSERT_EQ(raw.size(), 4u);
    ASSERT_EQ(gp.size(), 4);
    gpr::neb::LocalObservation again = raw[1];
    again.x(0) += 1.5e-8;
    again.energy = 3.5;
    again.gradient << 2.0, -2.0;
    ASSERT_LT((again.x - raw[1].x).norm(), reach);
    ASSERT_GT((again.x - raw[0].x).norm(), reach);
    ASSERT_TRUE(gpr::neb::retainLocalObservation(raw, again, 4, reach));
    ASSERT_TRUE(gp.add(again.x, again.energy, again.gradient, reach));
    EXPECT_EQ(raw.size(), 4u);
    EXPECT_EQ(gp.size(), 4);
    EXPECT_EQ((raw.front().x - oldest).squaredNorm(), 0.0);
    std::vector<Eigen::VectorXd> live;
    gp.retainedInputs(live);
    ASSERT_EQ(live.size(), raw.size());
    std::vector<char> used(live.size(), 0);
    for (const auto& row: raw) {
        bool found = false;
        for (std::size_t i = 0; i < live.size(); ++i) {
            if (used[i] || row.x.size() != live[i].size() ||
                (row.x - live[i]).squaredNorm() != 0.0)
                continue;
            used[i] = 1;
            found = true;
            break;
        }
        EXPECT_TRUE(found);
    }
}

TEST(LocalCartesianGP, PartialGradientsStayConsistentWhenContextMoves)
{
    // Energy depends on four coordinates; gradient rows cover the first
    // three. Two inputs that share those three but differ in the fourth are
    // distinct observations and both are reproduced.
    gpr::neb::LocalCartesianGP gp(4, {0, 1, 2});
    gp.setNoise(1e-4, 1e-4);
    gp.setHyperparameters(1.0, 1.0);
    const auto f = [](const Eigen::VectorXd& x, Eigen::VectorXd& g) {
        g.resize(3);
        double e = 0.0;
        for (int i = 0; i < 3; ++i) {
            e += 0.5 * (i + 1) * x(i) * x(i) + 0.3 * x(i) * x(3);
            g(i) = (i + 1) * x(i) + 0.3 * x(3);
        }
        return e + 0.5 * x(3) * x(3);
    };
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(-0.5, 0.5);
    for (int n = 0; n < 20; ++n) {
        Eigen::VectorXd x(4);
        x << u(rng), u(rng), u(rng), u(rng);
        Eigen::VectorXd g;
        const double e = f(x, g);
        ASSERT_TRUE(gp.add(x, e, g));
    }
    gp.setHyperparametersFromData(3.0);
    gp.fit(20);
    Eigen::VectorXd a(4), b(4);
    a << 0.1, 0.2, -0.1, 0.4;
    b << 0.1, 0.2, -0.1, -0.4;
    Eigen::VectorXd ga, gb;
    const double ea = f(a, ga), eb = f(b, gb);
    gp.add(a, ea, ga);
    gp.add(b, eb, gb);
    gp.condition();
    double pa = 0.0, pb = 0.0;
    Eigen::VectorXd qa, qb;
    gp.predict(a, pa, qa);
    gp.predict(b, pb, qb);
    EXPECT_NEAR(pa, ea, 2e-3);
    EXPECT_NEAR(pb, eb, 2e-3);
    EXPECT_LT((qa - ga).lpNorm<Eigen::Infinity>(), 5e-3);
    EXPECT_LT((qb - gb).lpNorm<Eigen::Infinity>(), 5e-3);
}

TEST(LocalCartesianGP, AppendedConditioningMatchesAFullFactorisation)
{
    gpr::neb::LocalCartesianGP grown(3, {0, 1, 2});
    gpr::neb::LocalCartesianGP fresh(3, {0, 1, 2});
    for (auto* gp: {&grown, &fresh}) {
        gp->setNoise(1e-4, 1e-3);
        gp->setHyperparameters(0.8, 0.7);
    }
    std::mt19937 rng(9);
    std::uniform_real_distribution<double> u(-0.8, 0.8);
    std::vector<Eigen::VectorXd> xs;
    std::vector<double> es;
    std::vector<Eigen::VectorXd> gs;
    for (int n = 0; n < 12; ++n) {
        Eigen::VectorXd x(3);
        x << u(rng), u(rng), u(rng);
        Eigen::VectorXd g;
        es.push_back(bowl(x, g));
        xs.push_back(x);
        gs.push_back(g);
    }
    for (int n = 0; n < 6; ++n)
        grown.add(xs[n], es[n], gs[n]);
    grown.condition();
    for (int n = 6; n < 12; ++n)
        grown.add(xs[n], es[n], gs[n]);
    grown.condition();  // appends six observations to the factor
    for (int n = 0; n < 12; ++n)
        fresh.add(xs[n], es[n], gs[n]);
    fresh.condition();
    Eigen::VectorXd x(3);
    x << 0.05, -0.15, 0.25;
    double eg = 0.0, ef = 0.0;
    Eigen::VectorXd gg, gf;
    grown.predict(x, eg, gg);
    fresh.predict(x, ef, gf);
    EXPECT_NEAR(eg, ef, 1e-9);
    EXPECT_LT((gg - gf).lpNorm<Eigen::Infinity>(), 1e-8);
    EXPECT_NEAR(grown.energyVariance(x), fresh.energyVariance(x), 1e-9);
}

TEST(LocalCartesianGP, CertifiedBorderingMatchesFullFactorAndSurvivesCopy)
{
    // High signal-to-noise ratio stresses Cholesky bordering; certified
    // rgsafemath::SpdFactor::border must match fresh full conditioning tightly
    // and copied instances must remain usable after further appends.
    gpr::neb::LocalCartesianGP grown(3, {0, 1, 2});
    gpr::neb::LocalCartesianGP fresh(3, {0, 1, 2});
    for (auto* gp: {&grown, &fresh}) {
        gp->setNoise(1e-5, 1e-4);
        gp->setHyperparameters(1.0e5, 0.9);
    }
    std::mt19937 rng(19);
    std::uniform_real_distribution<double> u(-0.6, 0.6);
    std::vector<Eigen::VectorXd> xs;
    std::vector<double> es;
    std::vector<Eigen::VectorXd> gs;
    for (int n = 0; n < 10; ++n) {
        Eigen::VectorXd x(3);
        x << u(rng), u(rng), u(rng);
        Eigen::VectorXd g;
        es.push_back(bowl(x, g));
        xs.push_back(x);
        gs.push_back(g);
    }
    for (int n = 0; n < 5; ++n)
        grown.add(xs[n], es[n], gs[n]);
    grown.condition();
    ASSERT_TRUE(grown.ready());

    // Copy after conditioning, then append remaining points to both.
    gpr::neb::LocalCartesianGP copied = grown;
    Eigen::VectorXd probe(3);
    probe << 0.15, 0.02, -0.09;
    const double before = grown.energyVariance(probe);
    ASSERT_GT(before, 0.0);
    EXPECT_EQ(copied.energyVariance(probe), before);
    for (int n = 5; n < 10; ++n)
        grown.add(xs[n], es[n], gs[n]);
    grown.condition();
    ASSERT_TRUE(copied.ready());
    EXPECT_EQ(copied.energyVariance(probe), before);
    for (int n = 5; n < 10; ++n)
        copied.add(xs[n], es[n], gs[n]);
    copied.condition();
    for (int n = 0; n < 10; ++n)
        fresh.add(xs[n], es[n], gs[n]);
    fresh.condition();
    ASSERT_TRUE(grown.ready());
    ASSERT_TRUE(copied.ready());
    ASSERT_TRUE(fresh.ready());

    Eigen::VectorXd q(3);
    q << 0.12, -0.08, 0.21;
    double eg = 0.0, ec = 0.0, ef = 0.0;
    Eigen::VectorXd gg, gc, gf;
    grown.predict(q, eg, gg);
    copied.predict(q, ec, gc);
    fresh.predict(q, ef, gf);
    EXPECT_EQ(eg, ef);
    EXPECT_EQ(gg, gf);
    EXPECT_EQ(grown.energyVariance(q), fresh.energyVariance(q));
    EXPECT_EQ(ec, ef);
    EXPECT_EQ(gc, gf);
    EXPECT_EQ(copied.energyVariance(q), fresh.energyVariance(q));
}

TEST(LocalPolishDofs, SelectsTheAtomsThatCarryTheEndpointMotion)
{
    Eigen::VectorXd a = Eigen::VectorXd::Zero(9), b = Eigen::VectorXd::Zero(9);
    b(0) = 1.0;   // atom 0 moves 1 A
    b(4) = 0.05;  // atom 1 moves 0.05 A
    b(8) = 0.2;   // atom 2 moves 0.2 A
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

TEST(LocalPolishDofs, PeriodicCellUsesTheMinimumImage)
{
    // Cell of 10 A. Atom 0 is stored 9.5 A away and 0.5 A away on the
    // minimum image. Atom 1 moves 0.4 A. Atom 2 sits 0.3 A from atom 0
    // across the boundary. Fraction 0.1 is the gp_local default, and the
    // 0.5 A radius is inside the default 3 A grow shell.
    Eigen::VectorXd initial(9), final_state(9);
    initial << 0.2, 0.0, 0.0, 5.0, 0.0, 0.0, 9.9, 0.0, 0.0;
    final_state << 9.7, 0.0, 0.0, 5.4, 0.0, 0.0, 9.9, 0.0, 0.0;
    std::array<double, 9> cell{};
    cell[0] = cell[4] = cell[8] = 10.0;
    const gpr::geometry::PairBox box(cell);

    const auto cartesian =
        gpr::neb::detail::selectLocalPolishDofs(initial, final_state, 0.1, 0.5);
    const std::vector<Eigen::Index> crossed_only = {0, 1, 2};
    EXPECT_EQ(cartesian, crossed_only);

    const auto mic = gpr::neb::detail::selectLocalPolishDofs(
        initial, final_state, 0.1, 0.5, &box);
    const std::vector<Eigen::Index> every = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    EXPECT_EQ(mic, every);
}
