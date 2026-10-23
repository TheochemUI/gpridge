// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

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
