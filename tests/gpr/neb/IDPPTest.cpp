// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <array>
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

TEST(IDPPTest, CoordinatesFillEitherStorageOrderWithoutPartialWrites)
{
    const auto points = Eigen::MatrixXd::Random(5, 6).eval();
    gpr::neb::NEBPath path(points);
    EXPECT_EQ(path.positionsMatrix(), points);
    EXPECT_EQ(path.coordinates(), points);
    EXPECT_EQ(path.intermediatePositions(), points.middleRows(1, 3));
    std::array<double, 30> buffer{};
    Eigen::Map<gpr::Coord> packed(buffer.data(), 5, 6);
    ASSERT_TRUE(path.copyPositions(packed));
    EXPECT_EQ(packed, points);
    packed.setConstant(11.0);
    EXPECT_FALSE(path.copyPositions(packed, -1));
    EXPECT_FALSE(path.copyPositions(packed, 1));
    path.image(4).positions.conservativeResize(5);
    EXPECT_FALSE(path.copyPositions(packed));
    EXPECT_TRUE(packed.isConstant(11.0, 0.0));
    EXPECT_THROW(path.positionsMatrix(), std::invalid_argument);
}

TEST(IDPPTest, ReseedingInvalidatesInteriorMeasurementsAndForces)
{
    const Eigen::VectorXd start =
        (Eigen::VectorXd(6) << 0, 0, 0, 1, 0, 0).finished();
    const Eigen::VectorXd end =
        (Eigen::VectorXd(6) << 0, 0, 0, 2, 1, 0).finished();
    for (int seed = 0; seed < 5; ++seed) {
        SCOPED_TRACE(seed);
        gpr::neb::NEBPath path(start, end, 3);
        for (int i = 0; i < path.numImages(); ++i) {
            auto& image = path.image(i);
            if (!image.is_endpoint) image.positions(2) += 0.125;
            image.evaluated = true;
            image.gradient.setOnes();
            image.posterior_variance = 0.25;
            image.energy = 3.0 + i;
            path.setForceVariance(i, Eigen::VectorXd::Ones(6));
        }
        path.computeNEBForces();
        ASSERT_GT(path.nebForce(1).norm(), 0.0);
        switch (seed) {
            case 0:
                path.interpolateFromEndpoints();
                break;
            case 1:
            case 2:
                path.initializeIDPP(2, seed == 2);
                break;
            case 3:
                path.initializeSIDPP(2);
                break;
            case 4:
                path.initializeSIDPPGeodesic(2);
                break;
        }
        for (int i = 0; i < path.numImages(); ++i) {
            const auto& image = path.image(i);
            SCOPED_TRACE(i);
            const bool endpoint = i == 0 || i == path.numImages() - 1;
            EXPECT_EQ(image.is_endpoint, endpoint);
            EXPECT_EQ(image.evaluated, endpoint);
            EXPECT_EQ(image.energy, endpoint ? 3.0 + i : 0.0);
            EXPECT_EQ(image.gradient.size(), 6);
            EXPECT_TRUE(image.gradient.isConstant(endpoint ? 1.0 : 0.0, 0.0));
            EXPECT_EQ(
                image.posterior_variance,
                endpoint ? 0.25 : std::numeric_limits<double>::infinity());
            EXPECT_EQ(path.hasForceVariance(i), endpoint);
            if (!endpoint) EXPECT_TRUE(path.nebForce(i).isZero(0.0));
        }
    }
}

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

namespace {

std::array<double, 9> cellRows(double ax, double ay, double az, double bx,
                               double by, double bz, double cx, double cy,
                               double cz)
{
    return {ax, ay, az, bx, by, bz, cx, cy, cz};
}

double micBond(const gpr::geometry::PairBox& box, const Eigen::VectorXd& x)
{
    return box.displacement(x.segment<3>(0), x.segment<3>(3)).norm();
}

void expectOpenAxisUnwrapped(const gpr::geometry::PairBox& box,
                             const Eigen::VectorXd& image, int open)
{
    const Eigen::Vector3d mic =
        box.displacement(image.segment<3>(0), image.segment<3>(3));
    const Eigen::Vector3d cartesian = image.segment<3>(3) - image.segment<3>(0);
    EXPECT_NEAR(mic(open), cartesian(open), 1e-9);
}

void expectWireBond(const gpr::geometry::PairBox& box,
                    const Eigen::VectorXd& reactant,
                    const Eigen::VectorXd& product,
                    const Eigen::VectorXd& image)
{
    const Eigen::Vector3d step =
        box.displacement(reactant.segment<3>(3), product.segment<3>(3));
    const Eigen::Vector3d mid = reactant.segment<3>(3) + 0.5 * step;
    const double mic = 0.5 * (micBond(box, reactant) + micBond(box, product));
    const double cartesian =
        0.5 * (pairDistance(reactant, 0, 1) + pairDistance(product, 0, 1));
    const Eigen::Vector3d bond =
        box.displacement(image.segment<3>(0), image.segment<3>(3));
    EXPECT_NEAR(bond.norm(), mic, 0.6);
    EXPECT_GT(cartesian - bond.norm(), 1.5);
    EXPECT_LT(std::abs(bond(0)), 2.0);
    expectOpenAxisUnwrapped(box, image, 1);
    expectOpenAxisUnwrapped(box, image, 2);
    const Eigen::Vector3d open = image.segment<3>(3) - image.segment<3>(0);
    EXPECT_NEAR(open(1), mid(1), 1.0);
    EXPECT_NEAR(open(2), mid(2), 1.0);
}

}  // namespace

// A zero row is an open axis. The slab bond crosses the periodic boundary.
TEST(IDPPTest, PeriodicSlabIdppUsesTheMinimumImage)
{
    Eigen::VectorXd reactant(6);
    Eigen::VectorXd product(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    product << 0.0, 0.0, 0.0, 9.2, 0.0, 0.2;
    const std::array<double, 9> cell = cellRows(10, 0, 0, 0, 10, 0, 0, 0, 0);
    const gpr::geometry::PairBox box(cell);
    const double mic = 0.5 * (micBond(box, reactant) + micBond(box, product));
    const double cartesian =
        0.5 * (pairDistance(reactant, 0, 1) + pairDistance(product, 0, 1));
    ASSERT_GT(cartesian - mic, 3.0);

    gpr::neb::NEBPath path(reactant, product, 1);
    path.setPeriodicCell(cell);
    path.initializeIDPP(2, false);
    const Eigen::VectorXd& image = path.image(1).positions;
    const Eigen::Vector3d bond =
        box.displacement(image.segment<3>(0), image.segment<3>(3));
    EXPECT_NEAR(bond.norm(), mic, 0.05);
    EXPECT_GT(std::abs(bond.norm() - cartesian), 2.0);
    EXPECT_LT(std::abs(bond(0)), 2.0);
    EXPECT_LT(std::abs(bond(1)), 0.05);
    expectOpenAxisUnwrapped(box, image, 2);
    EXPECT_GT(bond(2), 0.0);
    EXPECT_LT(bond(2), 1.2);
}

// Two open rows. The periodic component is the short image.
TEST(IDPPTest, PeriodicWireIdppUsesTheMinimumImage)
{
    Eigen::VectorXd reactant(6);
    Eigen::VectorXd product(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    product << 0.0, 0.0, 0.0, 9.2, 3.0, -4.0;
    const std::array<double, 9> cell = cellRows(10, 0, 0, 0, 0, 0, 0, 0, 0);
    const gpr::geometry::PairBox box(cell);
    const Eigen::Vector3d step =
        box.displacement(reactant.segment<3>(3), product.segment<3>(3));
    ASSERT_GT(std::abs(0.5 * (reactant(3) + product(3)) -
                       (reactant(3) + 0.5 * step(0))),
              2.0);

    gpr::neb::NEBPath path(reactant, product, 1);
    path.setPeriodicCell(cell);
    path.initializeIDPP(2, false);
    expectWireBond(box, reactant, product, path.image(1).positions);
}

TEST(IDPPTest, PeriodicWireSidppUsesTheMinimumImage)
{
    Eigen::VectorXd reactant(6);
    Eigen::VectorXd product(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    product << 0.0, 0.0, 0.0, 9.2, 3.0, -4.0;
    const std::array<double, 9> cell = cellRows(10, 0, 0, 0, 0, 0, 0, 0, 0);
    const gpr::geometry::PairBox box(cell);

    gpr::neb::NEBPath path(reactant, product, 1);
    path.setPeriodicCell(cell);
    path.initializeSIDPP(2);
    expectWireBond(box, reactant, product, path.image(1).positions);
}

TEST(IDPPTest, PeriodicBulkIdppUsesTheMinimumImage)
{
    Eigen::VectorXd reactant(6);
    Eigen::VectorXd product(6);
    reactant << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    product << 0.0, 0.0, 0.0, 9.2, 0.0, 0.2;
    const std::array<double, 9> cell = cellRows(10, 0, 0, 0, 10, 0, 0, 0, 10);
    const gpr::geometry::PairBox box(cell);
    const double mic = 0.5 * (micBond(box, reactant) + micBond(box, product));

    gpr::neb::NEBPath path(reactant, product, 1);
    path.setPeriodicCell(cell);
    path.initializeIDPP(2, false);
    EXPECT_NEAR(pairDistance(path.image(1).positions, 0, 1), mic, 0.05);
}
