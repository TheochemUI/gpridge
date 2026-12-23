// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Band forces through NEBPath and through rgsaddle_band_project on the
// same inputs. The largest absolute difference is printed. The classical
// comparison turns energy weighting off and keeps the mean Cartesian
// force: that is the nudged elastic band, and the library drops the mean
// unless the caller sets the keep-translation flag.
//
// EnergyWeightedEndpointMaximumDiffers and PeriodicChordSlideDiffers record
// the inputs on which the two disagree. Each one fails as soon as the library
// returns the force of NEBPath, and NEBPath can then call the library there.

#include <gtest/gtest.h>
#include <rgsaddle.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "../../../gpr/neb/NEBPath.h"

namespace {

double roundingBound(Eigen::Index n, double scale)
{
    // Twenty passes over the coordinates: two chords, two norms, the
    // energy mix, the normalization, the force dot, the perpendicular
    // update, two spring lengths and the spring update. A pass adds
    // at most n terms, each uncertain by one ulp of the scale.
    const double passes = 20.0;
    return passes * static_cast<double>(n) *
           std::numeric_limits<double>::epsilon() * std::max(scale, 1.0);
}

void fillBox(std::mt19937& rng, std::vector<double>& values, double half)
{
    std::uniform_real_distribution<double> box(-half, half);
    for (double& value: values)
        value = box(rng);
}

double scaleOf(const std::vector<double>& values, double floor)
{
    double scale = floor;
    for (double value: values)
        scale = std::max(scale, std::abs(value));
    return scale;
}

rgsaddle_band_config_t bandConfig(double spring_k, bool climbing,
                                  bool keep_mean)
{
    rgsaddle_band_config_t config{};
    config.version.major = RGSADDLE_ABI_MAJOR;
    config.version.minor = 0;
    config.tangent = RGSADDLE_TANGENT_IMPROVED;
    config.spring = RGSADDLE_SPRING_UNIFORM;
    config.projection = RGSADDLE_PROJECTION_NEB;
    config.method = RGSADDLE_METHOD_FIRE;
    config.spring_k = spring_k;
    config.ci_trigger_factor = climbing ? 1.0 : 0.0;
    config.force_tol = 1.0e-3;
    config.max_move = 0.2;
    config.memory = 1;
    if (keep_mean) config.flags = RGSADDLE_BAND_KEEP_TRANSLATION;
    return config;
}

struct Band {
    int n_images = 0;
    int n_atoms = 0;
    std::vector<double> positions;
    std::vector<double> gradients;
    std::vector<double> energies;
    std::vector<double> masses;
};

Band drawBand(std::mt19937& rng, int sample, bool linear, bool coincident)
{
    Band band;
    band.n_atoms = 2 + (sample % 59);
    band.n_images = 3 + (sample % 6);
    const int dof = 3 * band.n_atoms;
    const int total = dof * band.n_images;
    band.positions.resize(static_cast<std::size_t>(total));
    band.gradients.resize(band.positions.size());
    band.energies.resize(static_cast<std::size_t>(band.n_images));
    band.masses.resize(static_cast<std::size_t>(band.n_atoms));
    fillBox(rng, band.positions, 1.0);
    fillBox(rng, band.gradients, 0.5);
    fillBox(rng, band.energies, 1.0);
    std::uniform_real_distribution<double> mass(0.5, 20.0);
    for (double& value: band.masses)
        value = mass(rng);
    if (linear) {
        for (int image = 0; image < band.n_images; ++image) {
            for (int atom = 0; atom < band.n_atoms; ++atom) {
                const std::size_t base =
                    static_cast<std::size_t>((image * band.n_atoms + atom) * 3);
                band.positions[base] = static_cast<double>(atom) +
                                       0.05 * static_cast<double>(image);
                band.positions[base + 1] = 0.0;
                band.positions[base + 2] = 0.0;
            }
        }
    }
    if (coincident) {
        const std::size_t row = static_cast<std::size_t>(dof);
        std::copy_n(band.positions.begin(), static_cast<std::size_t>(dof),
                    band.positions.begin() + static_cast<std::ptrdiff_t>(row));
    }
    // The middle image is the unique interior maximum, above both ends.
    band.energies[static_cast<std::size_t>(band.n_images / 2)] = 3.0;
    return band;
}

gpr::neb::NEBPath makePath(const Band& band, double spring_k, bool weighting)
{
    const Eigen::Index dof = 3 * band.n_atoms;
    gpr::EigenMatrix rows(band.n_images, dof);
    for (int i = 0; i < band.n_images * static_cast<int>(dof); ++i)
        rows(i / static_cast<int>(dof), i % static_cast<int>(dof)) =
            band.positions[static_cast<std::size_t>(i)];
    gpr::neb::NEBPath path(rows, spring_k);
    path.setEnergyWeightedSprings(weighting);
    for (int image = 0; image < band.n_images; ++image) {
        path.image(image).energy =
            band.energies[static_cast<std::size_t>(image)];
        path.image(image).gradient = Eigen::Map<const Eigen::VectorXd>(
            band.gradients.data() + static_cast<std::ptrdiff_t>(image * dof),
            dof);
        path.image(image).evaluated = true;
    }
    return path;
}

void readPositions(const gpr::neb::NEBPath& path,
                   std::vector<double>& positions)
{
    const Eigen::Index dof = path.image(0).positions.size();
    positions.resize(static_cast<std::size_t>(path.numImages() * dof));
    for (int image = 0; image < path.numImages(); ++image) {
        for (Eigen::Index c = 0; c < dof; ++c) {
            positions[static_cast<std::size_t>(image * dof + c)] =
                path.image(image).positions(c);
        }
    }
}

double compareInterior(const gpr::neb::NEBPath& path,
                       const std::vector<double>& forces)
{
    const Eigen::Index dof = path.image(0).positions.size();
    double largest = 0.0;
    for (int image = 1; image < path.numImages() - 1; ++image) {
        const Eigen::VectorXd library = Eigen::Map<const Eigen::VectorXd>(
            forces.data() + static_cast<std::ptrdiff_t>(image * dof), dof);
        largest = std::max(
            largest, (path.nebForce(image) - library).cwiseAbs().maxCoeff());
    }
    return largest;
}

}  // namespace

TEST(BandForceParity, ClassicalBandsMatch)
{
    std::mt19937 rng(5);
    double largest = 0.0;
    int bands = 0;
    int linear_bands = 0;
    int coincident_bands = 0;
    const double spring_k = 0.37;
    for (int sample = 0; sample < 220; ++sample) {
        const bool linear = sample % 7 == 0;
        const bool coincident = sample % 11 == 0;
        const bool climbing = sample % 3 == 0;
        Band band = drawBand(rng, sample, linear, coincident);
        gpr::neb::NEBPath path = makePath(band, spring_k, false);
        if (climbing) path.enableClimbingImage();
        path.computeNEBForces();

        const rgsaddle_band_config_t config =
            bandConfig(spring_k, climbing, true);
        std::vector<double> forces(band.positions.size(), 0.0);
        int64_t ci = -2;
        ASSERT_EQ(
            rgsaddle_band_project(&config, band.n_images, band.n_atoms,
                                  band.positions.data(), band.energies.data(),
                                  band.gradients.data(), forces.data(), &ci),
            RGSADDLE_OK);
        if (climbing) {
            ASSERT_GE(ci, 1);
            ASSERT_LT(ci, band.n_images - 1);
            EXPECT_TRUE(path.image(static_cast<int>(ci)).is_climbing);
        } else {
            EXPECT_EQ(ci, -1);
        }
        const double scale = std::max(scaleOf(band.positions, spring_k),
                                      scaleOf(band.gradients, spring_k));
        const double difference = compareInterior(path, forces);
        largest = std::max(largest, difference);
        EXPECT_LE(difference, roundingBound(3 * band.n_atoms, scale));
        for (int image: {0, band.n_images - 1}) {
            const Eigen::VectorXd library = Eigen::Map<const Eigen::VectorXd>(
                forces.data() +
                    static_cast<std::ptrdiff_t>(image * 3 * band.n_atoms),
                3 * band.n_atoms);
            EXPECT_EQ(library.norm(), 0.0);
        }
        if (linear) ++linear_bands;
        if (coincident) ++coincident_bands;
        ++bands;
    }
    std::cout << "classical bands " << bands << " linear " << linear_bands
              << " coincident " << coincident_bands << " largest difference "
              << largest << " masses drawn and unread by either force\n";
    EXPECT_GE(bands, 200);
    EXPECT_GT(linear_bands, 0);
    EXPECT_GT(coincident_bands, 0);
}

TEST(BandForceParity, DroppedMeanIsNotTheNebForce)
{
    // A uniform perpendicular force is the nudged elastic band's
    // perpendicular part. The library's default drops that mean.
    const int n_atoms = 13;
    const int n_images = 3;
    const int dof = 3 * n_atoms;
    Band band;
    band.n_atoms = n_atoms;
    band.n_images = n_images;
    band.positions.assign(static_cast<std::size_t>(dof * n_images), 0.0);
    band.gradients.assign(band.positions.size(), 0.0);
    band.energies = {0.0, 1.0, 0.0};
    // The images have to differ. Identical neighbours have no tangent,
    // and the library then rejects the band.
    for (int image = 0; image < n_images; ++image) {
        for (int atom = 0; atom < n_atoms; ++atom) {
            band.positions[static_cast<std::size_t>((image * n_atoms + atom) *
                                                    3)] =
                static_cast<double>(atom) + 0.2 * static_cast<double>(image);
        }
    }
    for (int atom = 0; atom < n_atoms; ++atom)
        band.gradients[static_cast<std::size_t>(dof + atom * 3 + 1)] = 0.4;
    const double spring_k = 0.37;
    gpr::neb::NEBPath path = makePath(band, spring_k, false);
    path.computeNEBForces();
    const double scale = 1.0;
    const double bound = roundingBound(dof, scale);

    auto project = [&](bool keep_mean, std::vector<double>& forces) {
        const rgsaddle_band_config_t config =
            bandConfig(spring_k, false, keep_mean);
        int64_t ci = -2;
        ASSERT_EQ(
            rgsaddle_band_project(&config, n_images, n_atoms,
                                  band.positions.data(), band.energies.data(),
                                  band.gradients.data(), forces.data(), &ci),
            RGSADDLE_OK);
    };
    std::vector<double> kept(band.positions.size(), 0.0);
    std::vector<double> dropped(band.positions.size(), 0.0);
    project(true, kept);
    project(false, dropped);
    const double kept_gap = compareInterior(path, kept);
    const double dropped_gap = compareInterior(path, dropped);
    std::cout << "translation kept difference " << kept_gap
              << " translation dropped difference " << dropped_gap << '\n';
    EXPECT_LE(kept_gap, bound);
    EXPECT_GT(dropped_gap, bound);
}

TEST(BandForceParity, EnergyWeightedInteriorPeakMatches)
{
    std::mt19937 rng(11);
    double largest = 0.0;
    int bands = 0;
    const double spring_k = 0.37;
    const double k_min = 0.1 * spring_k;
    for (int sample = 0; sample < 200; ++sample) {
        Band band = drawBand(rng, sample, sample % 7 == 0, sample % 11 == 0);
        gpr::neb::NEBPath path = makePath(band, spring_k, true);
        path.computeNEBForces();

        std::vector<double> ks(static_cast<std::size_t>(band.n_images - 1));
        ASSERT_EQ(rgsaddle_energy_weighted_spring_ks(
                      band.energies.data(), band.n_images, k_min, spring_k,
                      RGSADDLE_ENERGY_REFERENCE_LOWER_ENDPOINT, ks.data()),
                  RGSADDLE_OK);
        rgsaddle_band_config_t config = bandConfig(spring_k, false, true);
        config.spring = RGSADDLE_SPRING_WEIGHTED;
        config.spring_ks = ks.data();
        std::vector<double> forces(band.positions.size(), 0.0);
        int64_t ci = -2;
        ASSERT_EQ(
            rgsaddle_band_project(&config, band.n_images, band.n_atoms,
                                  band.positions.data(), band.energies.data(),
                                  band.gradients.data(), forces.data(), &ci),
            RGSADDLE_OK);
        const double scale = std::max(scaleOf(band.positions, spring_k),
                                      scaleOf(band.gradients, spring_k));
        const double difference = compareInterior(path, forces);
        largest = std::max(largest, difference);
        EXPECT_LE(difference, roundingBound(3 * band.n_atoms, scale));
        ++bands;
    }
    std::cout << "energy-weighted interior peaks " << bands
              << " largest difference " << largest << '\n';
    EXPECT_GE(bands, 200);
}

TEST(BandForceParity, EnergyWeightedEndpointMaximumDiffers)
{
    // The copy's E_max runs over the whole path. The library's E_max
    // is the highest interior image, so a band whose maximum sits on
    // an endpoint gets k_min on every spring.
    const int n_atoms = 4;
    const int n_images = 4;
    const int dof = 3 * n_atoms;
    Band band;
    band.n_atoms = n_atoms;
    band.n_images = n_images;
    band.positions.resize(static_cast<std::size_t>(dof * n_images));
    band.gradients.assign(band.positions.size(), 0.0);
    band.energies = {5.0, 0.0, 0.0, 0.0};
    for (int image = 0; image < n_images; ++image) {
        for (int atom = 0; atom < n_atoms; ++atom) {
            const std::size_t base =
                static_cast<std::size_t>((image * n_atoms + atom) * 3);
            band.positions[base] = 0.2 * static_cast<double>(image) +
                                   0.05 * static_cast<double>(atom);
        }
    }
    const double spring_k = 0.37;
    gpr::neb::NEBPath path = makePath(band, spring_k, true);
    path.computeNEBForces();
    std::vector<double> ks(static_cast<std::size_t>(n_images - 1));
    ASSERT_EQ(rgsaddle_energy_weighted_spring_ks(
                  band.energies.data(), n_images, 0.1 * spring_k, spring_k,
                  RGSADDLE_ENERGY_REFERENCE_LOWER_ENDPOINT, ks.data()),
              RGSADDLE_OK);
    rgsaddle_band_config_t config = bandConfig(spring_k, false, true);
    config.spring = RGSADDLE_SPRING_WEIGHTED;
    config.spring_ks = ks.data();
    std::vector<double> forces(band.positions.size(), 0.0);
    int64_t ci = -2;
    ASSERT_EQ(rgsaddle_band_project(&config, n_images, n_atoms,
                                    band.positions.data(), band.energies.data(),
                                    band.gradients.data(), forces.data(), &ci),
              RGSADDLE_OK);
    const double difference = compareInterior(path, forces);
    std::cout << "energy-weighted endpoint maximum difference " << difference
              << '\n';
    EXPECT_GT(difference, roundingBound(dof, spring_k));
}

TEST(BandForceParity, FixedAtomsMatch)
{
    std::mt19937 rng(19);
    double largest = 0.0;
    int bands = 0;
    const double spring_k = 0.37;
    for (int sample = 0; sample < 200; ++sample) {
        Band band = drawBand(rng, sample, sample % 9 == 0, false);
        const int dof = 3 * band.n_atoms;
        std::vector<char> moving(static_cast<std::size_t>(band.n_atoms), 1);
        moving[0] = 0;
        if (sample % 5 == 0 && band.n_atoms > 2) moving[1] = 0;
        // Fixed atoms sit at the reactant's coordinates on every image.
        // The library rejects a band whose endpoints differ there.
        for (int image = 1; image < band.n_images; ++image) {
            for (int atom = 0; atom < band.n_atoms; ++atom) {
                if (moving[static_cast<std::size_t>(atom)]) continue;
                for (int c = 0; c < 3; ++c) {
                    band.positions[static_cast<std::size_t>(
                        (image * band.n_atoms + atom) * 3 + c)] =
                        band.positions[static_cast<std::size_t>(atom * 3 + c)];
                }
            }
        }
        gpr::neb::NEBPath path = makePath(band, spring_k, false);
        path.setMovingAtoms(moving);
        path.computeNEBForces();
        readPositions(path, band.positions);

        std::vector<uint8_t> fixed(static_cast<std::size_t>(band.n_atoms), 0);
        for (int atom = 0; atom < band.n_atoms; ++atom)
            fixed[static_cast<std::size_t>(atom)] =
                moving[static_cast<std::size_t>(atom)] ? 0 : 1;
        const rgsaddle_band_config_t config = bandConfig(spring_k, false, true);
        std::vector<double> forces(band.positions.size(), 0.0);
        int64_t ci = -2;
        ASSERT_EQ(rgsaddle_band_project_fixed(
                      &config, band.n_images, band.n_atoms,
                      band.positions.data(), band.energies.data(),
                      band.gradients.data(), fixed.data(), forces.data(), &ci),
                  RGSADDLE_OK);
        const double scale = std::max(scaleOf(band.positions, spring_k),
                                      scaleOf(band.gradients, spring_k));
        const double difference = compareInterior(path, forces);
        largest = std::max(largest, difference);
        EXPECT_LE(difference, roundingBound(dof, scale));
        ++bands;
    }
    std::cout << "fixed-atom bands " << bands << " largest difference "
              << largest << '\n';
    EXPECT_GE(bands, 200);
}

TEST(BandForceParity, PeriodicChordSlideDiffers)
{
    std::mt19937 rng(23);
    double largest = 0.0;
    int bands = 0;
    const double spring_k = 0.37;
    const std::array<double, 9> cell = {10.0, 0.0, 0.0, 0.0, 10.0,
                                        0.0,  0.0, 0.0, 10.0};
    for (int sample = 0; sample < 200; ++sample) {
        Band band = drawBand(rng, sample, false, sample % 13 == 0);
        gpr::neb::NEBPath path = makePath(band, spring_k, false);
        path.setPeriodicCell(cell);
        path.computeNEBForces();

        rgsaddle_band_config_t config = bandConfig(spring_k, false, true);
        config.cell = cell.data();
        std::vector<double> forces(band.positions.size(), 0.0);
        int64_t ci = -2;
        ASSERT_EQ(
            rgsaddle_band_project(&config, band.n_images, band.n_atoms,
                                  band.positions.data(), band.energies.data(),
                                  band.gradients.data(), forces.data(), &ci),
            RGSADDLE_OK);
        largest = std::max(largest, compareInterior(path, forces));
        ++bands;
    }
    std::cout << "periodic bands " << bands << " largest difference " << largest
              << '\n';
    EXPECT_GE(bands, 200);
    EXPECT_GT(largest, roundingBound(3 * 60, 1.0));

    // A free crystal's minimum-image chord can be a pure slide of some
    // atoms. The copy removes that mean before the tangent. The library
    // keeps it when the mean of the force is kept.
    const int n_atoms = 4;
    const int n_images = 3;
    const int dof = 3 * n_atoms;
    Band slide;
    slide.n_atoms = n_atoms;
    slide.n_images = n_images;
    slide.positions.assign(static_cast<std::size_t>(dof * n_images), 0.0);
    slide.gradients.assign(slide.positions.size(), 0.0);
    slide.energies = {0.0, 1.0, 2.0};
    for (int atom = 1; atom < n_atoms; ++atom)
        slide.positions[static_cast<std::size_t>(2 * dof + atom * 3)] = 0.4;
    gpr::neb::NEBPath local = makePath(slide, spring_k, false);
    local.setPeriodicCell(cell);
    local.computeNEBForces();
    rgsaddle_band_config_t config = bandConfig(spring_k, false, true);
    config.cell = cell.data();
    std::vector<double> forces(slide.positions.size(), 0.0);
    int64_t ci = -2;
    ASSERT_EQ(
        rgsaddle_band_project(&config, n_images, n_atoms,
                              slide.positions.data(), slide.energies.data(),
                              slide.gradients.data(), forces.data(), &ci),
        RGSADDLE_OK);
    const double gap = compareInterior(local, forces);
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (int atom = 0; atom < n_atoms; ++atom)
        mean += local.nebForce(1).segment<3>(3 * atom);
    mean /= static_cast<double>(n_atoms);
    std::cout << "periodic slide difference " << gap << " copy mean "
              << mean.norm() << '\n';
    EXPECT_GT(gap, roundingBound(dof, 1.0));
    EXPECT_LE(mean.norm(), roundingBound(dof, 1.0));
}
