// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <random>

#include "../../../gpr/neb/PairSplineModel.h"

namespace {

constexpr double kDe = 0.7102, kA = 1.6047, kRe = 2.897, kCut = 6.0;

// Shifted Morse pair energy with analytic derivatives.
void morse(double r, double& e, double& de, double& d2e)
{
    const double x = std::exp(-kA * (r - kRe));
    e = kDe * (1.0 - x) * (1.0 - x) - kDe;
    de = 2.0 * kDe * kA * x * (1.0 - x);
    d2e = 2.0 * kDe * kA * kA * x * (2.0 * x - 1.0);
}

struct Cluster {
    Eigen::Index n_moving = 12;
    Eigen::VectorXd frozen;
    std::array<double, 9> cell{};
    gpr::geometry::PairBox box;

    Cluster()
    {
        cell = {11.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0, 11.0};
        box = gpr::geometry::PairBox(cell);
        std::mt19937 rng(21);
        frozen = sample(rng, 6, Eigen::VectorXd());
    }

    Eigen::VectorXd sample(std::mt19937& rng, Eigen::Index count,
                           const Eigen::VectorXd& avoid) const
    {
        std::uniform_real_distribution<double> u(0.0, 11.0);
        Eigen::VectorXd x(3 * count);
        for (Eigen::Index i = 0; i < count; ++i) {
            for (int attempt = 0; attempt < 10000; ++attempt) {
                Eigen::Vector3d p(u(rng), u(rng), u(rng));
                bool ok = true;
                for (Eigen::Index j = 0; j < i && ok; ++j)
                    ok = box.dist2(p, x.segment<3>(3 * j)) > 2.4 * 2.4;
                for (Eigen::Index j = 0; j < avoid.size() / 3 && ok; ++j)
                    ok = box.dist2(p, avoid.segment<3>(3 * j)) > 2.4 * 2.4;
                if (ok) {
                    x.segment<3>(3 * i) = p;
                    break;
                }
            }
        }
        return x;
    }

    double energy(const Eigen::VectorXd& x, Eigen::VectorXd& g) const
    {
        double e = 0.0;
        g.setZero(x.size());
        const Eigen::Index nf = frozen.size() / 3;
        for (Eigen::Index i = 0; i < n_moving; ++i) {
            const Eigen::Vector3d xi = x.segment<3>(3 * i);
            for (Eigen::Index j = i + 1; j < n_moving; ++j) {
                const Eigen::Vector3d d =
                    box.displacement(x.segment<3>(3 * j), xi);
                const double r = d.norm();
                if (r >= kCut) continue;
                double pe, dpe, d2;
                morse(r, pe, dpe, d2);
                e += pe;
                g.segment<3>(3 * i) += dpe * d / r;
                g.segment<3>(3 * j) -= dpe * d / r;
            }
            for (Eigen::Index j = 0; j < nf; ++j) {
                const Eigen::Vector3d d =
                    box.displacement(frozen.segment<3>(3 * j), xi);
                const double r = d.norm();
                if (r >= kCut) continue;
                double pe, dpe, d2;
                morse(r, pe, dpe, d2);
                e += pe;
                g.segment<3>(3 * i) += dpe * d / r;
            }
        }
        return e;
    }
};

}  // namespace

TEST(PairSplineModel, LearnsAMorsePairPotentialFromForces)
{
    Cluster cluster;
    gpr::neb::PairSplineModel model(cluster.n_moving, cluster.frozen,
                                    cluster.cell, 2.0, kCut, 0.2);
    model.setNoise(1e-3, 1e-3);
    std::mt19937 rng(4);
    std::vector<Eigen::VectorXd> configs;
    for (int n = 0; n < 24; ++n) {
        Eigen::VectorXd x =
            cluster.sample(rng, cluster.n_moving, cluster.frozen);
        Eigen::VectorXd g;
        const double e = cluster.energy(x, g);
        model.observe(x, e, g);
        configs.push_back(x);
    }
    ASSERT_TRUE(model.fit());
    EXPECT_LT(model.gradientResidual(), 5e-3);
    // Held-out configuration: energy up to the learned constant and forces.
    Eigen::VectorXd x = cluster.sample(rng, cluster.n_moving, cluster.frozen);
    Eigen::VectorXd g_true, g_model;
    const double e_true = cluster.energy(x, g_true);
    const double e_model = model.energy(x, &g_model);
    EXPECT_NEAR(e_model, e_true, 0.05);
    EXPECT_LT((g_model - g_true).lpNorm<Eigen::Infinity>(), 2e-2);
    // The radial function reproduces the Morse derivative inside the data.
    for (double r = 2.6; r < 5.0; r += 0.3) {
        double pe, dpe, d2, phi, dphi, d2phi;
        morse(r, pe, dpe, d2);
        model.radial(r, phi, dphi, d2phi);
        EXPECT_NEAR(dphi, dpe, 2e-2) << "r=" << r;
    }
}

TEST(PairSplineModel, HessianAndPartialEnergyMatchTheFullModel)
{
    Cluster cluster;
    gpr::neb::PairSplineModel model(cluster.n_moving, cluster.frozen,
                                    cluster.cell, 2.0, kCut, 0.2);
    std::mt19937 rng(8);
    for (int n = 0; n < 24; ++n) {
        Eigen::VectorXd x =
            cluster.sample(rng, cluster.n_moving, cluster.frozen);
        Eigen::VectorXd g;
        const double e = cluster.energy(x, g);
        model.observe(x, e, g);
    }
    ASSERT_TRUE(model.fit());
    Eigen::VectorXd x = cluster.sample(rng, cluster.n_moving, cluster.frozen);
    std::vector<Eigen::Index> dofs;
    for (Eigen::Index k = 0; k < 9; ++k)
        dofs.push_back(k);  // atoms 0..2
    const Eigen::MatrixXd H = model.hessian(x, dofs);
    const double h = 1e-5;
    for (Eigen::Index c = 0; c < 9; ++c) {
        Eigen::VectorXd plus = x, minus = x, gp, gm;
        plus(c) += h;
        minus(c) -= h;
        model.energy(plus, &gp);
        model.energy(minus, &gm);
        for (Eigen::Index r = 0; r < 9; ++r)
            EXPECT_NEAR(H(r, c), (gp(r) - gm(r)) / (2.0 * h), 1e-4)
                << r << "," << c;
    }
    // Moving atom 0 alone changes the full energy by the partial difference.
    std::vector<char> mask(static_cast<std::size_t>(cluster.n_moving), 0);
    mask[0] = 1;
    Eigen::VectorXd moved = x;
    moved(1) += 0.07;
    Eigen::VectorXd gp_full, gp_part;
    const double de_full =
        model.energy(moved, &gp_full) - model.energy(x, nullptr);
    const double de_part = model.partialEnergy(moved, mask, &gp_part) -
                           model.partialEnergy(x, mask, nullptr);
    EXPECT_NEAR(de_full, de_part, 1e-10);
    EXPECT_NEAR(gp_part(1), gp_full(1), 1e-10);
}

TEST(PairSplineModel, LocalRebuildMatchesFreshListsAcrossPeriodicMotion)
{
    Cluster cluster;
    gpr::neb::PairSplineModel model(cluster.n_moving, cluster.frozen,
                                    cluster.cell, 2.0, kCut, 0.2);
    std::mt19937 rng(8);
    for (int n = 0; n < 24; ++n) {
        const Eigen::VectorXd x =
            cluster.sample(rng, cluster.n_moving, cluster.frozen);
        Eigen::VectorXd gradient;
        const double energy = cluster.energy(x, gradient);
        model.observe(x, energy, gradient);
    }
    ASSERT_TRUE(model.fit());
    Eigen::VectorXd x = cluster.sample(rng, cluster.n_moving, cluster.frozen);
    model.energy(x, nullptr);
    const std::vector<Eigen::Index> dofs = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int step = 0; step < 3; ++step) {
        x(3 * step) += step == 1 ? cluster.cell[0] : 0.7;
        auto reference = model;
        reference.setTailSplit(0.0, 0.0);
        Eigen::VectorXd expected_gradient, actual_gradient;
        const double expected = reference.energy(x, &expected_gradient);
        const int builds = model.listBuilds();
        const double actual = model.energy(x, &actual_gradient);
        EXPECT_EQ(model.listBuilds(), builds + 1);
        EXPECT_NEAR(actual, expected, 1e-12);
        EXPECT_LT((actual_gradient - expected_gradient).norm(), 1e-12);
        EXPECT_LT((model.hessian(x, dofs) - reference.hessian(x, dofs)).norm(),
                  1e-12);
    }
}

TEST(PairSplineModel, LinkCellListMatchesTheDirectPairSum)
{
    Cluster cluster;
    gpr::neb::PairSplineModel model(cluster.n_moving, cluster.frozen,
                                    cluster.cell, 2.0, kCut, 0.2);
    std::mt19937 rng(8);
    for (int n = 0; n < 8; ++n) {
        Eigen::VectorXd x =
            cluster.sample(rng, cluster.n_moving, cluster.frozen);
        Eigen::VectorXd g;
        model.observe(x, cluster.energy(x, g), g);
    }
    ASSERT_TRUE(model.fit());
    Eigen::VectorXd x = cluster.sample(rng, cluster.n_moving, cluster.frozen);
    Eigen::VectorXd g_model;
    model.energy(x, &g_model);
    Eigen::VectorXd g_ref = Eigen::VectorXd::Zero(x.size());
    const Eigen::Index nf = cluster.frozen.size() / 3;
    for (Eigen::Index i = 0; i < cluster.n_moving; ++i) {
        const Eigen::Vector3d xi = x.segment<3>(3 * i);
        auto add = [&](const Eigen::Vector3d& xj, Eigen::Index j, bool frozen) {
            const Eigen::Vector3d d = cluster.box.displacement(xj, xi);
            const double r = d.norm();
            if (r < 2.0 || r >= kCut) return;
            double phi, dphi, d2;
            model.radial(r, phi, dphi, d2);
            const Eigen::Vector3d g = (dphi / r) * d;
            g_ref.segment<3>(3 * i) += g;
            if (!frozen) g_ref.segment<3>(3 * j) -= g;
        };
        for (Eigen::Index j = i + 1; j < cluster.n_moving; ++j)
            add(x.segment<3>(3 * j), j, false);
        for (Eigen::Index j = 0; j < nf; ++j)
            add(cluster.frozen.segment<3>(3 * j), j, true);
    }
    EXPECT_LT((g_model - g_ref).lpNorm<Eigen::Infinity>(), 1e-9);

    // A dilute cell makes the direct double loop the cost and the cell
    // list the neighbour work. Several forced rebuilds have to beat it.
    constexpr int n_moving = 240;
    constexpr int n_frozen = 80;
    std::array<double, 9> cell = {80, 0, 0, 0, 80, 0, 0, 0, 80};
    std::mt19937 dilute_rng(19);
    std::uniform_real_distribution<double> u(0.0, 80.0);
    Eigen::VectorXd frozen(3 * n_frozen), moving(3 * n_moving);
    for (int i = 0; i < frozen.size(); ++i)
        frozen[i] = u(dilute_rng);
    for (int i = 0; i < moving.size(); ++i)
        moving[i] = u(dilute_rng);
    gpr::neb::PairSplineModel dilute(n_moving, frozen, cell, 1.0, 4.0, 0.5);
    dilute.setTailSplit(0.0, 0.0);
    // One observation so the radial table exists and energy walks the list.
    Eigen::VectorXd g0 = Eigen::VectorXd::Zero(moving.size());
    dilute.observe(moving, 0.0, g0);
    ASSERT_TRUE(dilute.fit());
    const double before = dilute.listSeconds();
    const int builds_before = dilute.listBuilds();
    Eigen::VectorXd gsum = Eigen::VectorXd::Zero(moving.size());
    for (int rep = 0; rep < 6; ++rep) {
        moving[0] += 0.6;  // past half the skin, so the list is rebuilt
        Eigen::VectorXd g;
        gsum +=
            Eigen::VectorXd::Constant(moving.size(), dilute.energy(moving, &g));
    }
    EXPECT_TRUE(gsum.allFinite());
    EXPECT_EQ(dilute.listBuilds() - builds_before, 6);
    const double listed = dilute.listSeconds() - before;
    gpr::geometry::PairBox box(cell);
    const auto t0 = std::chrono::steady_clock::now();
    double touch = 0.0;
    for (int rep = 0; rep < 6; ++rep) {
        for (int i = 0; i < n_moving; ++i) {
            const Eigen::Vector3d xi = moving.segment<3>(3 * i);
            for (int j = i + 1; j < n_moving; ++j)
                touch += box.dist2(xi, moving.segment<3>(3 * j));
            for (int j = 0; j < n_frozen; ++j)
                touch += box.dist2(xi, frozen.segment<3>(3 * j));
        }
    }
    const double brute =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    EXPECT_TRUE(std::isfinite(touch));
    // The direct double loop is the cost this list replaces. A list that
    // still walks every pair does not clear twice that loop.
    EXPECT_LT(listed * 2.0, brute) << "list " << listed << " direct " << brute;
}
