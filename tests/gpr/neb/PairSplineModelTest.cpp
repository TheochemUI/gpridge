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

// Orthorhombic minimum image, independent of PairBox. Valid off a half edge,
// where std::round and the library agree on the representative.
Eigen::Vector3d roundMinimumImage(const Eigen::Vector3d& from,
                                  const Eigen::Vector3d& to, double edge)
{
    Eigen::Vector3d delta = to - from;
    for (int axis = 0; axis < 3; ++axis)
        delta[axis] -= std::round(delta[axis] / edge) * edge;
    return delta;
}

// A step shorter than half the skin crosses the Wigner-Seitz face. The
// reused list must still report the new minimum image: the radial value at
// that distance, and the force along that vector. The list is not rebuilt.
TEST(PairSplineModel, ReusedListKeepsMinimumImageAcrossAShortStep)
{
    constexpr double edge = 10.0;
    const std::array<double, 9> cell = {edge, 0, 0, 0, edge, 0, 0, 0, edge};
    gpr::neb::PairSplineModel model(2, Eigen::VectorXd(), cell, 1.0, 8.0, 0.2);
    model.setNoise(1e-4, 1e-4);

    for (int n = 0; n < 16; ++n) {
        const double separation = 2.1 + 0.3 * static_cast<double>(n);
        const double origin = static_cast<double>(n);
        Eigen::VectorXd x(6);
        x << origin, 0.0, 0.0, origin + separation, 0.0, 0.0;
        const Eigen::Vector3d image =
            roundMinimumImage(x.segment<3>(3), x.segment<3>(0), edge);
        const double radius = image.norm();
        double energy, slope, curvature;
        morse(radius, energy, slope, curvature);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(6);
        const Eigen::Vector3d force = (slope / radius) * image;
        gradient.segment<3>(0) = force;
        gradient.segment<3>(3) = -force;
        model.observe(x, energy, gradient);
    }
    ASSERT_TRUE(model.fit());

    auto check = [&](gpr::neb::PairSplineModel& fitted) {
        Eigen::VectorXd warm(6);
        warm << 0.0, 0.0, 0.0, 4.75, 0.0, 0.0;
        Eigen::VectorXd gradient_warm;
        const double energy_warm = fitted.energy(warm, &gradient_warm);
        const int builds = fitted.listBuilds();

        Eigen::VectorXd stepped = warm;
        stepped[3] = 5.125;
        ASSERT_LT((stepped - warm).lpNorm<Eigen::Infinity>(), 0.5);
        Eigen::VectorXd gradient_step;
        const double energy_step = fitted.energy(stepped, &gradient_step);
        EXPECT_EQ(fitted.listBuilds(), builds);

        const Eigen::Vector3d image_warm =
            roundMinimumImage(warm.segment<3>(3), warm.segment<3>(0), edge);
        const Eigen::Vector3d image_step = roundMinimumImage(
            stepped.segment<3>(3), stepped.segment<3>(0), edge);
        EXPECT_NEAR(image_warm.norm(), 4.75, 1e-12);
        EXPECT_NEAR(image_step.norm(), 4.875, 1e-12);
        double value_warm, slope_warm, curve_warm;
        double value_step, slope_step, curve_step;
        fitted.radial(image_warm.norm(), value_warm, slope_warm, curve_warm);
        fitted.radial(image_step.norm(), value_step, slope_step, curve_step);
        ASSERT_GT(std::abs(slope_step), 1e-3);
        EXPECT_NEAR(energy_step - energy_warm, value_step - value_warm, 1e-8);
        const Eigen::Vector3d force =
            (slope_step / image_step.norm()) * image_step;
        EXPECT_NEAR(gradient_step(0), force(0), 1e-8);
        EXPECT_NEAR(gradient_step(1), force(1), 1e-8);
        EXPECT_NEAR(gradient_step(2), force(2), 1e-8);
        EXPECT_NEAR(gradient_step(3), -force(0), 1e-8);
        EXPECT_NEAR(gradient_step(4), -force(1), 1e-8);
        EXPECT_NEAR(gradient_step(5), -force(2), 1e-8);
    };

    check(model);
    // The pair sits past the split, so the second evaluation is the tail's
    // linear model unless a changed image forces that sum to be taken again.
    model.setTailSplit(3.0, 1.0);
    check(model);
}

namespace {

double maxAtomMove(const Eigen::VectorXd& a, const Eigen::VectorXd& b)
{
    double moved = 0.0;
    for (Eigen::Index i = 0; i < a.size() / 3; ++i) {
        const double step = (a.segment<3>(3 * i) - b.segment<3>(3 * i)).norm();
        if (step > moved) moved = step;
    }
    return moved;
}

double minimumImageRadius(const gpr::geometry::PairBox& box,
                          const Eigen::VectorXd& x, Eigen::Index i,
                          Eigen::Index j)
{
    return box.displacement(x.segment<3>(3 * j), x.segment<3>(3 * i)).norm();
}

// Energy and gradient of one reused evaluation, against a list built at x.
void expectMatchesFreshRebuild(gpr::neb::PairSplineModel& model,
                               const Eigen::VectorXd& x, double split,
                               double refresh)
{
    Eigen::VectorXd gradient;
    const double energy = model.energy(x, &gradient);
    auto reference = model;
    reference.setTailSplit(split, refresh);
    Eigen::VectorXd gradient_fresh;
    const double energy_fresh = reference.energy(x, &gradient_fresh);
    EXPECT_NEAR(energy, energy_fresh, 1e-8);
    EXPECT_LT((gradient - gradient_fresh).lpNorm<Eigen::Infinity>(), 1e-8);
}

void observeMorsePairs(gpr::neb::PairSplineModel& model,
                       const gpr::geometry::PairBox& box,
                       const Eigen::VectorXd& x, double r_min, double r_cut)
{
    const Eigen::Index n = x.size() / 3;
    double energy = 0.0;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(x.size());
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i + 1; j < n; ++j) {
            const Eigen::Vector3d image =
                box.displacement(x.segment<3>(3 * j), x.segment<3>(3 * i));
            const double radius = image.norm();
            if (radius < r_min || radius >= r_cut) continue;
            double value, slope, curvature;
            morse(radius, value, slope, curvature);
            energy += value;
            const Eigen::Vector3d force = (slope / radius) * image;
            gradient.segment<3>(3 * i) += force;
            gradient.segment<3>(3 * j) -= force;
        }
    }
    model.observe(x, energy, gradient);
}

void trainOrthorhombicLine(gpr::neb::PairSplineModel& model, double edge)
{
    for (int n = 0; n < 16; ++n) {
        const double separation = 2.1 + 0.3 * static_cast<double>(n);
        const double origin = static_cast<double>(n);
        Eigen::VectorXd x(6);
        x << origin, 0.0, 0.0, origin + separation, 0.0, 0.0;
        const Eigen::Vector3d image =
            roundMinimumImage(x.segment<3>(3), x.segment<3>(0), edge);
        const double radius = image.norm();
        double energy, slope, curvature;
        morse(radius, energy, slope, curvature);
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(6);
        const Eigen::Vector3d force = (slope / radius) * image;
        gradient.segment<3>(0) = force;
        gradient.segment<3>(3) = -force;
        model.observe(x, energy, gradient);
    }
}

}  // namespace

// Triclinic cell. The pair is near the split at the origin, a tail pair on
// the next image, then back inside the split on that same image. Both steps
// stay inside half the skin of the origin. The tail model built on the
// middle geometry must not be reused for the last one.
TEST(PairSplineModel, TriclinicTailIsRebuiltWhenThePairRecrossesTheSplit)
{
    const std::array<double, 9> cell = {14, 0, 0, 6, 3.5, 0, 0.4, 0.2, 10};
    const gpr::geometry::PairBox box(cell);
    gpr::neb::PairSplineModel model(2, Eigen::VectorXd(), cell, 1.0, 8.0, 0.2);
    model.setNoise(1e-4, 1e-4);
    for (int n = 0; n < 24; ++n) {
        const double separation = 1.8 + 0.22 * static_cast<double>(n);
        Eigen::VectorXd x(6);
        x << 0.15 * n, 0.05 * n, 0.02 * n, separation, 0.08 * n, 0.04 * n;
        observeMorsePairs(model, box, x, 1.0, 8.0);
    }
    ASSERT_TRUE(model.fit());
    model.setTailSplit(3.0, 0.0);

    const Eigen::Vector3d sep0(2.59583855, 2.21303796, -1.53096846);
    const Eigen::Vector3d step_b(0.24912338, 0.25169215, -0.80988163);
    const Eigen::Vector3d step_c(0.73157214, 0.52346908, 0.4284491);
    auto place = [&](const Eigen::Vector3d& step) {
        const Eigen::Vector3d ai = sep0 + 0.5 * step;
        const Eigen::Vector3d aj = -0.5 * step;
        Eigen::VectorXd x(6);
        x << ai[0], ai[1], ai[2], aj[0], aj[1], aj[2];
        return x;
    };
    const Eigen::VectorXd origin = place(Eigen::Vector3d::Zero());
    const Eigen::VectorXd middle = place(step_b);
    const Eigen::VectorXd crossed = place(step_c);
    EXPECT_NEAR(minimumImageRadius(box, origin, 0, 1), 3.7389542943959393,
                1e-9);
    EXPECT_NEAR(minimumImageRadius(box, middle, 0, 1), 4.0627119159673315,
                1e-9);
    EXPECT_NEAR(minimumImageRadius(box, crossed, 0, 1), 2.9901846195629207,
                1e-9);
    ASSERT_LT(maxAtomMove(middle, origin), 0.5);
    ASSERT_LT(maxAtomMove(crossed, origin), 0.5);

    expectMatchesFreshRebuild(model, origin, 3.0, 0.0);
    expectMatchesFreshRebuild(model, middle, 3.0, 0.0);
    expectMatchesFreshRebuild(model, crossed, 3.0, 0.0);
}

// The crossed geometry updates the stored shift. Returning to the rebuild
// origin moves no atom relative to that origin, so the list must still
// restore the shift it held there.
TEST(PairSplineModel, ReturnToTheRebuildOriginRestoresTheMinimumImage)
{
    constexpr double edge = 10.0;
    const std::array<double, 9> cell = {edge, 0, 0, 0, edge, 0, 0, 0, edge};
    gpr::neb::PairSplineModel model(2, Eigen::VectorXd(), cell, 1.0, 8.0, 0.2);
    model.setNoise(1e-4, 1e-4);
    trainOrthorhombicLine(model, edge);
    ASSERT_TRUE(model.fit());

    Eigen::VectorXd origin(6);
    origin << 0.0, 0.0, 0.0, 4.75, 0.0, 0.0;
    Eigen::VectorXd crossed = origin;
    crossed[3] = 5.125;
    ASSERT_LT(maxAtomMove(crossed, origin), 0.5);

    auto round_trip = [&](double split, double refresh) {
        model.setTailSplit(split, refresh);
        expectMatchesFreshRebuild(model, origin, split, refresh);
        expectMatchesFreshRebuild(model, crossed, split, refresh);
        expectMatchesFreshRebuild(model, origin, split, refresh);
    };
    round_trip(0.0, 0.0);
    round_trip(3.0, 0.0);
}

// Four atoms on a 10 Å cell. The victim pair crosses split+skin while
// another pair changes image, then the victim returns inside the split.
// Every atom is still inside half the skin of the rebuild origin.
TEST(PairSplineModel, PartitionCrossingMatchesAFreshRebuild)
{
    constexpr double edge = 10.0;
    const std::array<double, 9> cell = {edge, 0, 0, 0, edge, 0, 0, 0, edge};
    const gpr::geometry::PairBox box(cell);
    gpr::neb::PairSplineModel model(4, Eigen::VectorXd(), cell, 1.0, 8.0, 0.2);
    model.setNoise(1e-4, 1e-4);
    for (int n = 0; n < 24; ++n) {
        const double s = 1.7 + 0.24 * static_cast<double>(n);
        Eigen::VectorXd x(12);
        x << 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.1, s, 0.2, 0.2, 0.15, s;
        observeMorsePairs(model, box, x, 1.0, 8.0);
    }
    ASSERT_TRUE(model.fit());
    model.setTailSplit(3.0, 0.0);

    Eigen::VectorXd origin(12), middle(12), later(12);
    origin << 0, 2, 2, 3.6, 2, 2, 2, 0, 7, 2, 4.75, 7;
    middle << -0.2, 2, 2, 3.9, 2, 2, 2, -0.15, 7, 2, 5.20, 7;
    later << 0.45, 2, 2, 3.15, 2, 2, 2, -0.15, 7, 2, 5.20, 7;
    EXPECT_NEAR(minimumImageRadius(box, origin, 0, 1), 3.6, 1e-12);
    EXPECT_NEAR(minimumImageRadius(box, middle, 0, 1), 4.1, 1e-12);
    EXPECT_NEAR(minimumImageRadius(box, later, 0, 1), 2.7, 1e-12);
    EXPECT_GT(minimumImageRadius(box, origin, 2, 3), 4.0);
    const Eigen::Vector3d trigger_origin =
        box.displacement(origin.segment<3>(9), origin.segment<3>(6));
    const Eigen::Vector3d trigger_middle =
        box.displacement(middle.segment<3>(9), middle.segment<3>(6));
    EXPECT_GT((trigger_middle - trigger_origin).norm(), 1.0);
    ASSERT_LT(maxAtomMove(middle, origin), 0.5);
    ASSERT_LT(maxAtomMove(later, origin), 0.5);

    expectMatchesFreshRebuild(model, origin, 3.0, 0.0);
    expectMatchesFreshRebuild(model, middle, 3.0, 0.0);
    expectMatchesFreshRebuild(model, later, 3.0, 0.0);
}

// Atom 1 crosses the cell face and returns to the same coordinates, while
// atom 2 moves far enough that the rebuild keeps pairs which do not touch
// atom 2. Those retained shifts must be the minimum image at the new point.
TEST(PairSplineModel, LocalRebuildRecomputesAShiftLeftByAnExcursion)
{
    constexpr double edge = 10.0;
    const std::array<double, 9> cell = {edge, 0, 0, 0, edge, 0, 0, 0, edge};
    const gpr::geometry::PairBox box(cell);
    gpr::neb::PairSplineModel model(4, Eigen::VectorXd(), cell, 1.0, 8.0, 0.2);
    model.setNoise(1e-4, 1e-4);
    for (int n = 0; n < 24; ++n) {
        const double s = 1.7 + 0.24 * static_cast<double>(n);
        Eigen::VectorXd x(12);
        x << 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.1, s, 0.2, 0.2, 0.15, s;
        observeMorsePairs(model, box, x, 1.0, 8.0);
    }
    ASSERT_TRUE(model.fit());
    model.setTailSplit(3.0, 0.0);

    Eigen::VectorXd origin(12);
    origin << 0.0, 0.0, 0.0, 4.75, 0.0, 0.0, 4.75, 3.5, 0.0, 4.75, 0.0, 3.5;
    Eigen::VectorXd crossed = origin;
    crossed[3] = 5.125;
    Eigen::VectorXd returned = origin;
    returned[6] += 0.6;

    EXPECT_NEAR(minimumImageRadius(box, origin, 0, 1), 4.75, 1e-12);
    EXPECT_NEAR(minimumImageRadius(box, crossed, 0, 1), 4.875, 1e-12);
    ASSERT_LT(maxAtomMove(crossed, origin), 0.5);
    ASSERT_GE(maxAtomMove(returned, origin), 0.5);
    for (int axis = 0; axis < 3; ++axis)
        EXPECT_EQ(returned[3 + axis], origin[3 + axis]);

    expectMatchesFreshRebuild(model, origin, 3.0, 0.0);
    const int builds = model.listBuilds();
    expectMatchesFreshRebuild(model, crossed, 3.0, 0.0);
    EXPECT_EQ(model.listBuilds(), builds);
    expectMatchesFreshRebuild(model, returned, 3.0, 0.0);
}

// Quintic that is 0 at u = 0 and 1 at u = 1, with zero slope and curvature
// at both ends. This is the cutoff envelope, written here as the reference
// rather than taken from the model.
double cutoffQuintic(double u)
{
    if (!(u > 0.0)) return 0.0;
    if (u >= 1.0) return 1.0;
    const double v = 1.0 - u;
    return u * u * u * (6.0 * v * v + 3.0 * v + 1.0);
}

// A pair whose radial target is V(r) = r cannot vanish at both ends of an
// interval while keeping unit slope. The predicted energy's central
// difference is the force reference. The quintic endpoint is the energy
// reference: the pair term is zero, with zero slope, on each closed end.
TEST(PairSplineModel, EnergyAndForceStayContinuousAcrossTheCutoff)
{
    constexpr double r_min = 1.0;
    constexpr double r_cut = 4.0;
    constexpr double spacing = 0.5;
    const std::array<double, 9> cell{};
    gpr::neb::PairSplineModel model(2, Eigen::VectorXd(), cell, r_min, r_cut,
                                    spacing);
    model.setNoise(1e-8, 1e-8);
    model.setPrior(1e6, 1e6);
    model.setTailSplit(0.0, 0.0);
    const auto geometry = [](double r) {
        Eigen::VectorXd x(6);
        x << 0.0, 0.0, 0.0, r, 0.0, 0.0;
        return x;
    };
    Eigen::VectorXd slope(6);
    slope << -1.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    for (double r = 1.6; r < 3.21; r += 0.4)
        model.observe(geometry(r), r, slope);
    ASSERT_TRUE(model.fit());

    double phi = 0.0, dphi = 0.0, d2phi = 0.0;
    model.radial(2.4, phi, dphi, d2phi);
    ASSERT_NEAR(dphi, 1.0, 0.2) << "interior slope " << dphi;

    constexpr double step = 1e-5;
    const auto straddling = [&](double radius) {
        Eigen::VectorXd at_plus, at_minus;
        const double left = model.energy(geometry(radius - step), &at_minus);
        const double right = model.energy(geometry(radius + step), &at_plus);
        Eigen::VectorXd analytic;
        const double centre = model.energy(geometry(radius), &analytic);
        const double finite = (right - left) / (2.0 * step);
        EXPECT_NEAR(analytic(3), finite, 1e-4)
            << "radius " << radius << " energy " << centre << " finite dE "
            << finite << " analytic dE " << analytic(3);
        double value, first, second;
        model.radial(radius, value, first, second);
        double above = 0.0, below = 0.0, extra = 0.0, curve = 0.0;
        model.radial(radius + step, above, extra, curve);
        model.radial(radius - step, below, extra, curve);
        (void)extra;
        (void)curve;
        EXPECT_NEAR(first, (above - below) / (2.0 * step), 1e-4)
            << "radial slope at " << radius;
        // The envelope reference is zero on the closed end.
        EXPECT_NEAR(value, cutoffQuintic(0.0), 1e-12) << "radius " << radius;
        EXPECT_NEAR(first, 0.0, 1e-8) << "radius " << radius;
        EXPECT_NEAR(second, 0.0, 1e-6) << "radius " << radius;
    };
    straddling(r_min);
    straddling(r_cut);

    const auto jump = [&](double inside, double outside) {
        const double near = model.energy(geometry(inside), nullptr);
        const double far = model.energy(geometry(outside), nullptr);
        EXPECT_NEAR(near, far, 1e-6) << "inside " << inside << " " << near
                                     << " outside " << outside << " " << far;
    };
    jump(r_min + 1e-4, r_min - 1e-4);
    jump(r_cut - 1e-4, r_cut + 1e-4);

    // Split 2.5 with the default skin of 1 keeps pairs inside 3.5 exact.
    // A step that crosses the split stays on that exact sum. A pair parked
    // in the tail, then moved across the cutoff by less than half the skin,
    // stays on the frozen linear model, whose force is constant.
    gpr::neb::PairSplineModel tail = model;
    tail.setTailSplit(2.5, 0.0);
    const auto matches_difference = [&](double radius) {
        Eigen::VectorXd analytic;
        (void)tail.energy(geometry(radius), &analytic);
        const double right = tail.energy(geometry(radius + step), nullptr);
        const double left = tail.energy(geometry(radius - step), nullptr);
        EXPECT_NEAR(analytic(3), (right - left) / (2.0 * step), 1e-4)
            << "tail radius " << radius;
    };
    matches_difference(2.5);
    Eigen::VectorXd frozen_tail;
    (void)tail.energy(geometry(3.8), &frozen_tail);
    matches_difference(r_cut);
    Eigen::VectorXd across;
    (void)tail.energy(geometry(r_cut), &across);
    EXPECT_LT((across - frozen_tail).norm(), 1e-8);
}
