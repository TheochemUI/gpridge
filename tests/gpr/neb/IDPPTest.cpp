// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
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
    initial << 0.0, 0.0, 0.0,
        2.0, 0.0, 0.0,
        1.0, 1.0, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 0.0, 0.0,
        2.0, 0.0, 0.0,
        1.0, 1.0, 1.0;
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
        for (int j = i + 1; j < n_atoms; ++j) m = std::min(m, d(i, j));
    return m;
}
}  // namespace

TEST(IDPPTest, GeodesicSidppSeedIsClashFreeWhereCartesianCollapses)
{
    // Cold-start fix: a sequential-IDPP + geodesic seed band is clash-free, while a
    // linear Cartesian interpolation can collapse a pair (an atom passing through a
    // spectator). Proof: scripts/derive_geodesic_idpp_clash_free.py. Here atom 1
    // approaches atom 0 (forming bond, r01 4->1) and sweeps past spectator atom 2.
    Eigen::VectorXd initial(9);
    initial << 0.0, 5.0, 0.0,
        4.0, 0.0, 0.0,
        2.0, 0.1, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 5.0, 0.0,
        0.0, 0.0, 0.0,
        2.0, -0.1, 0.0;

    // Linear Cartesian midpoint collapses the 1-2 pair (atom 1 sweeps through it).
    const Eigen::VectorXd cartesian_mid = 0.5 * (initial + final_state);
    EXPECT_LT(minOffDiagonalDistance(cartesian_mid, 3), 0.2);

    // The endpoints themselves are clash-free; record their floor.
    const double endpoint_floor = std::min(minOffDiagonalDistance(initial, 3),
                                           minOffDiagonalDistance(final_state, 3));
    EXPECT_GT(endpoint_floor, 0.9);

    // Geodesic SIDPP keeps every interior image clash-free (no pair collapses far
    // below the endpoint floor), unlike the Cartesian midpoint above.
    const std::vector<Eigen::VectorXd> images =
        gpr::neb::geodesicSidppInterpolation(initial, final_state,
                                             /*n_images=*/5, /*n_atoms=*/3);
    ASSERT_EQ(images.size(), 5u);
    for (const auto& image: images) {
        EXPECT_GT(minOffDiagonalDistance(image, 3), 0.8)
            << "geodesic SIDPP seed image collapsed a pair";
    }
}

}  // namespace
