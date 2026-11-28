// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "../../../gpr/neb/NEBPath.h"

namespace {

void expectVectorNear(const Eigen::VectorXd& actual,
                      const Eigen::VectorXd& expected, double tol)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (Eigen::Index i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual(i), expected(i), tol) << "at component " << i;
    }
}

double pairDistance(const Eigen::VectorXd& x, int i, int j)
{
    const Eigen::Vector3d d = x.segment<3>(3 * i) - x.segment<3>(3 * j);
    return d.norm();
}

Eigen::MatrixXd pairwiseDistances(const Eigen::VectorXd& x, int n_atoms)
{
    Eigen::MatrixXd distances = Eigen::MatrixXd::Zero(n_atoms, n_atoms);
    for (int i = 0; i < n_atoms; ++i)
        for (int j = i + 1; j < n_atoms; ++j) {
            const double d = pairDistance(x, i, j);
            distances(i, j) = d;
            distances(j, i) = d;
        }
    return distances;
}

double minOffDiagonalDistance(const Eigen::VectorXd& x, int n_atoms)
{
    double m = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_atoms; ++i)
        for (int j = i + 1; j < n_atoms; ++j)
            m = std::min(m, pairDistance(x, i, j));
    return m;
}

std::vector<Eigen::VectorXd> interiors(gpr::neb::NEBPath& path)
{
    std::vector<Eigen::VectorXd> images;
    for (int i = 1; i < path.numImages() - 1; ++i)
        images.push_back(path.image(i).positions);
    return images;
}

}  // namespace

TEST(IDPPTest, PerImageInterpolationPreservesRigidTranslation)
{
    Eigen::VectorXd initial(6);
    initial << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    Eigen::VectorXd final_state(6);
    final_state << 1.0, 1.0, 0.0, 2.0, 1.0, 0.0;

    const int n_images = 3;
    gpr::neb::NEBPath path(initial, final_state, n_images);
    path.initializeIDPP(2, false);
    const auto images = interiors(path);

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
    gpr::neb::NEBPath path(initial, final_state, n_images, 0.1);
    path.initializeIDPP(2, true);
    const auto images = interiors(path);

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

    gpr::neb::NEBPath path(initial, final_state, 2);
    path.initializeSIDPPGeodesic(3, moving_atoms);
    const auto images = interiors(path);

    ASSERT_EQ(images.size(), 2u);
    for (const auto& image: images) {
        expectVectorNear(image.head<6>(), initial.head<6>(),
                         std::sqrt(std::numeric_limits<double>::epsilon()));
    }
}

TEST(IDPPTest, GeodesicSidppSeedIsClashFreeWhereCartesianCollapses)
{
    // Atom 1 approaches atom 0 (r01 4->1) and sweeps past spectator atom 2.
    // A linear Cartesian midpoint collapses that pair; the inverse-distance
    // S-IDPP seed must not.
    Eigen::VectorXd initial(9);
    initial << 0.0, 5.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.1, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, -0.1, 0.0;

    const Eigen::VectorXd cartesian_mid = 0.5 * (initial + final_state);
    EXPECT_LT(minOffDiagonalDistance(cartesian_mid, 3), 0.2);

    const double endpoint_floor =
        std::min(minOffDiagonalDistance(initial, 3),
                 minOffDiagonalDistance(final_state, 3));
    EXPECT_GT(endpoint_floor, 0.9);

    gpr::neb::NEBPath path(initial, final_state, 5);
    path.initializeSIDPPGeodesic(3);
    const auto images = interiors(path);
    ASSERT_EQ(images.size(), 5u);
    for (const auto& image: images) {
        EXPECT_GT(minOffDiagonalDistance(image, 3), 0.8)
            << "inverse-distance S-IDPP seed image collapsed a pair";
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
        const Eigen::MatrixXd da = pairwiseDistances(band[i - 1], n_atoms);
        const Eigen::MatrixXd db = pairwiseDistances(band[i], n_atoms);
        m = std::max(m, (db - da).norm());
    }
    return m;
}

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

std::vector<Eigen::VectorXd> geodesicInteriors(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    int n_images)
{
    gpr::neb::NEBPath path(initial, final_state, n_images);
    path.initializeSIDPPGeodesic(3);
    return interiors(path);
}
}  // namespace

TEST(IDPPTest, DirectGeodesicSidppIsSmootherThanOversampleDecimate)
{
    Eigen::VectorXd initial(9);
    initial << 0.0, 5.0, 0.0, 4.0, 0.0, 0.0, 2.0, 0.1, 0.0;
    Eigen::VectorXd final_state(9);
    final_state << 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 2.0, -0.1, 0.0;

    const int N = 5;
    const std::vector<Eigen::VectorXd> direct = fullBand(
        initial, geodesicInteriors(initial, final_state, N), final_state);

    const int M = 21;
    const std::vector<Eigen::VectorXd> fine = fullBand(
        initial, geodesicInteriors(initial, final_state, M), final_state);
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
    EXPECT_LE(jump_direct, jump_decimated);
}
