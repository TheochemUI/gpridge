// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "../../../gpr/neb/IDPP.h"

namespace {

void expectVectorNear(const Eigen::VectorXd& actual,
                      const Eigen::VectorXd& expected, double tol)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (Eigen::Index i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual(i), expected(i), tol) << "at component " << i;
    }
}

TEST(IDPPTest, PairwiseDistancesAreSymmetricWithZeroDiagonal)
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 12.0;

    Eigen::MatrixXd distances = gpr::neb::pairwiseDistances(x, 3);

    ASSERT_EQ(distances.rows(), 3);
    ASSERT_EQ(distances.cols(), 3);
    EXPECT_NEAR(distances(0, 0), 0.0, 1e-15);
    EXPECT_NEAR(distances(1, 1), 0.0, 1e-15);
    EXPECT_NEAR(distances(2, 2), 0.0, 1e-15);
    EXPECT_NEAR(distances(0, 1), 5.0, 1e-15);
    EXPECT_NEAR(distances(0, 2), 12.0, 1e-15);
    EXPECT_NEAR(distances(1, 2), 13.0, 1e-15);
    EXPECT_NEAR(distances(1, 0), distances(0, 1), 1e-15);
    EXPECT_NEAR(distances(2, 0), distances(0, 2), 1e-15);
    EXPECT_NEAR(distances(2, 1), distances(1, 2), 1e-15);
}

TEST(IDPPTest, EnergyIsZeroWhenCurrentDistancesMatchTarget)
{
    Eigen::VectorXd x(6);
    x << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    Eigen::MatrixXd target = gpr::neb::pairwiseDistances(x, 2);

    EXPECT_NEAR(gpr::neb::idppEnergy(x, target, 2), 0.0, 1e-15);
}

TEST(IDPPTest, GradientMatchesCentralFiniteDifference)
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.2, 0.3, 0.1, -0.4, 1.1, 0.2;
    Eigen::MatrixXd target = gpr::neb::pairwiseDistances(x, 3);
    target(0, 1) += 0.20;
    target(1, 0) = target(0, 1);
    target(0, 2) -= 0.10;
    target(2, 0) = target(0, 2);
    target(1, 2) += 0.15;
    target(2, 1) = target(1, 2);

    Eigen::VectorXd analytical = gpr::neb::idppGradient(x, target, 3);
    constexpr double h = 1e-6;

    for (Eigen::Index i = 0; i < x.size(); ++i) {
        Eigen::VectorXd x_plus = x;
        Eigen::VectorXd x_minus = x;
        x_plus(i) += h;
        x_minus(i) -= h;
        const double finite_difference =
            (gpr::neb::idppEnergy(x_plus, target, 3) -
             gpr::neb::idppEnergy(x_minus, target, 3)) /
            (2.0 * h);
        EXPECT_NEAR(analytical(i), finite_difference, 1e-6)
            << "at component " << i;
    }
}

TEST(IDPPTest, PerImageInterpolationPreservesRigidTranslation)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd final_state(6);
    final_state << 1.0, 1.0, 0.0, 2.0, 1.0, 0.0;

    const int n_images = 3;
    std::vector<Eigen::VectorXd> images = gpr::neb::idppInterpolation(
        initial, final_state, n_images, 2, 5, 1e-12, 0.1);

    ASSERT_EQ(images.size(), static_cast<std::size_t>(n_images));
    for (int img = 0; img < n_images; ++img) {
        const double t = static_cast<double>(img + 1) / (n_images + 1);
        Eigen::VectorXd expected = (1.0 - t) * initial + t * final_state;
        expectVectorNear(images[img], expected, 1e-14);
    }
}

TEST(IDPPTest, CollectiveInterpolationPreservesRigidTranslation)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd final_state(6);
    final_state << 1.0, 1.0, 0.0, 2.0, 1.0, 0.0;

    const int n_images = 2;
    std::vector<Eigen::VectorXd> images = gpr::neb::collectiveIdppInterpolation(
        initial, final_state, n_images, 2, 0.1, 5, 1e-12, 0.05);

    ASSERT_EQ(images.size(), static_cast<std::size_t>(n_images));
    for (int img = 0; img < n_images; ++img) {
        const double t = static_cast<double>(img + 1) / (n_images + 1);
        Eigen::VectorXd expected = (1.0 - t) * initial + t * final_state;
        expectVectorNear(images[img], expected, 1e-14);
    }
}

TEST(IDPPTest, GeodesicSidppProjectsOutFixedAtoms)
{
    Eigen::VectorXd initial(9);
    initial << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 1.0, 1.0;
    const std::vector<char> moving_atoms = {0, 0, 1};

    std::vector<Eigen::VectorXd> images = gpr::neb::geodesicSidppInterpolation(
        initial, final_state, 2, 3, moving_atoms);

    ASSERT_EQ(images.size(), 2u);
    for (const auto& image: images) {
        expectVectorNear(image.head<6>(), initial.head<6>(),
                         std::sqrt(std::numeric_limits<double>::epsilon()));
    }
}

namespace {
double minOffDiagonalDistance(const Eigen::VectorXd& x, int n_atoms)
{
    const Eigen::MatrixXd d = gpr::neb::pairwiseDistances(x, n_atoms);
    double m = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_atoms; ++i)
        for (int j = i + 1; j < n_atoms; ++j)
            m = std::min(m, d(i, j));
    return m;
}
}  // namespace

TEST(IDPPTest, GeodesicSidppSeedIsClashFreeWhereCartesianCollapses)
{
    // Cold-start fix: a sequential-IDPP + geodesic seed band is clash-free,
    // while a linear Cartesian interpolation can collapse a pair (an atom
    // passing through a spectator). Proof:
    // scripts/derive_geodesic_idpp_clash_free.py. Here atom 1 approaches atom 0
    // (forming bond, r01 4->1) and sweeps past spectator atom 2.
    Eigen::VectorXd initial(9);
    initial << 0.0, 5.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.1, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, -0.1, 0.0;

    // Linear Cartesian midpoint collapses the 1-2 pair (atom 1 sweeps through
    // it).
    const Eigen::VectorXd cartesian_mid = 0.5 * (initial + final_state);
    EXPECT_LT(minOffDiagonalDistance(cartesian_mid, 3), 0.2);

    // The endpoints themselves are clash-free; record their floor.
    const double endpoint_floor =
        std::min(minOffDiagonalDistance(initial, 3),
                 minOffDiagonalDistance(final_state, 3));
    EXPECT_GT(endpoint_floor, 0.9);

    // Geodesic SIDPP keeps every interior image clash-free (no pair collapses
    // far below the endpoint floor), unlike the Cartesian midpoint above.
    const std::vector<Eigen::VectorXd> images =
        gpr::neb::geodesicSidppInterpolation(initial, final_state,
                                             /*n_images=*/5, /*n_atoms=*/3);
    ASSERT_EQ(images.size(), 5u);
    for (const auto& image: images) {
        EXPECT_GT(minOffDiagonalDistance(image, 3), 0.8)
            << "geodesic SIDPP seed image collapsed a pair";
    }
}

namespace {
std::vector<Eigen::VectorXd> fullBand(const Eigen::VectorXd& a,
                                      const std::vector<Eigen::VectorXd>& mid,
                                      const Eigen::VectorXd& b)
{
    std::vector<Eigen::VectorXd> band;
    band.push_back(a);
    for (const auto& m: mid)
        band.push_back(m);
    band.push_back(b);
    return band;
}

double maxAdjacentDistJump(const std::vector<Eigen::VectorXd>& band,
                           int n_atoms)
{
    double m = 0.0;
    for (std::size_t i = 1; i < band.size(); ++i) {
        const Eigen::MatrixXd da =
            gpr::neb::pairwiseDistances(band[i - 1], n_atoms);
        const Eigen::MatrixXd db =
            gpr::neb::pairwiseDistances(band[i], n_atoms);
        m = std::max(m, (db - da).norm());
    }
    return m;
}

// Decimate a fine band (endpoints included) to keep_interior interior images,
// chosen at uniform Cartesian arc length -- the geometry-preserving downsample.
std::vector<Eigen::VectorXd> decimateByArcLength(
    const std::vector<Eigen::VectorXd>& band, int keep_interior)
{
    const int M = static_cast<int>(band.size());
    std::vector<double> s(M, 0.0);
    for (int i = 1; i < M; ++i)
        s[i] = s[i - 1] + (band[i] - band[i - 1]).norm();
    const double total = s[M - 1];
    std::vector<Eigen::VectorXd> out;
    out.push_back(band.front());
    int last = 0;
    for (int k = 1; k <= keep_interior; ++k) {
        const double target = total * k / (keep_interior + 1);
        int best = last + 1;
        double bd = std::numeric_limits<double>::infinity();
        for (int i = last + 1; i < M - 1; ++i) {
            const double d = std::abs(s[i] - target);
            if (d < bd) {
                bd = d;
                best = i;
            }
        }
        out.push_back(band[best]);
        last = best;
    }
    out.push_back(band.back());
    return out;
}
}  // namespace

TEST(IDPPTest, DirectGeodesicSidppIsSmootherThanOversampleDecimate)
{
    // Finding (negative result): oversampling a fine geodesic SIDPP band and
    // decimating to the requested count by arc length is NOT smoother than
    // direct generation -- a subset of a fine geodesic is rougher at the coarse
    // spacing because its kept images were never relaxed at that spacing,
    // whereas direct generation relaxes at the target resolution. Metric: max
    // adjacent pairwise-distance jump along the band (lower = smoother seed).
    Eigen::VectorXd initial(9);
    initial << 0.0, 5.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.1, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, -0.1, 0.0;

    const int N = 5;
    const std::vector<Eigen::VectorXd> direct = fullBand(
        initial,
        gpr::neb::geodesicSidppInterpolation(initial, final_state, N, 3),
        final_state);

    const int M = 21;
    const std::vector<Eigen::VectorXd> fine = fullBand(
        initial,
        gpr::neb::geodesicSidppInterpolation(initial, final_state, M, 3),
        final_state);
    const std::vector<Eigen::VectorXd> decimated = decimateByArcLength(fine, N);

    ASSERT_EQ(direct.size(), static_cast<std::size_t>(N + 2));
    ASSERT_EQ(decimated.size(), static_cast<std::size_t>(N + 2));

    const double jump_direct = maxAdjacentDistJump(direct, 3);
    const double jump_decimated = maxAdjacentDistJump(decimated, 3);
    std::cout << "[oversample-decimate] direct max-jump=" << jump_direct
              << "  oversample(" << M
              << ")->decimate max-jump=" << jump_decimated
              << "  ratio=" << jump_decimated / jump_direct << "\n";

    for (const auto& image: decimated)
        EXPECT_GT(minOffDiagonalDistance(image, 3), 0.8) << "decimated clash";
    // Finding: direct generation is at least as smooth as oversample+decimate
    // (measured ratio ~1.13, decimate is rougher), so the oversample-decimate
    // idea does not improve the seed; direct geodesic SIDPP already relaxes at
    // the target resolution.
    EXPECT_LE(jump_direct, jump_decimated);
}

namespace {
double pathL1(const std::vector<Eigen::VectorXd>& a,
              const std::vector<Eigen::VectorXd>& b)
{
    double s = 0.0;
    const std::size_t n = a.size() < b.size() ? a.size() : b.size();
    for (std::size_t i = 0; i < n; ++i)
        s += (a[i] - b[i]).norm();
    return s;
}
}  // namespace

TEST(IDPPTest, SidppHugeForceTolStopsImmediately)
{
    Eigen::VectorXd initial(9);
    initial << 0.0, 5.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.1, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, -0.1, 0.0;

    const int n_images = 3;
    const int n_atoms = 3;
    const double spring_constant = 0.1;
    const double alpha = 0.33;
    const int relax_steps = 0;
    const int max_iter_long = 200;
    const double huge_tol = 1e30;
    const double tiny_tol = 1e-12;
    const double step_size = 0.05;

    const std::vector<Eigen::VectorXd> huge =
        gpr::neb::sidppInterpolation(initial, final_state, n_images, n_atoms,
                                     spring_constant, alpha, relax_steps,
                                     max_iter_long, huge_tol, step_size);
    const std::vector<Eigen::VectorXd> first_step =
        gpr::neb::sidppInterpolation(initial, final_state, n_images, n_atoms,
                                     spring_constant, alpha, relax_steps, 1,
                                     tiny_tol, step_size);
    const std::vector<Eigen::VectorXd> long_run =
        gpr::neb::sidppInterpolation(initial, final_state, n_images, n_atoms,
                                     spring_constant, alpha, relax_steps,
                                     max_iter_long, tiny_tol, step_size);

    ASSERT_EQ(huge.size(), static_cast<std::size_t>(n_images));
    ASSERT_EQ(first_step.size(), static_cast<std::size_t>(n_images));
    ASSERT_EQ(long_run.size(), static_cast<std::size_t>(n_images));

    const double huge_vs_first = pathL1(huge, first_step);
    const double huge_vs_long = pathL1(huge, long_run);
    const double long_vs_first = pathL1(long_run, first_step);

    EXPECT_NEAR(huge_vs_first, 0.0, 1e-12);
    EXPECT_GT(long_vs_first, 1e-6);
    EXPECT_LT(huge_vs_first, huge_vs_long);
}

}  // namespace
