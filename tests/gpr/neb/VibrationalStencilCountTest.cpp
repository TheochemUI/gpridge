// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The default true-oracle Hessian stencil displaces every Cartesian
// coordinate: 2 * 3N calls when the center gradient is already known, and
// the resolution is that of the full stencil. Full measures all 3
// coordinates for N=1, and measureVibrationalIndex(frozen, Full) probes
// all 3N. The vibrational stencil is opt-in. It displaces 2 (3N-6)
// directions, 2 (3N-5) for a linear molecule, and only the moving
// coordinates when an atom is frozen. Its resolution is the measured
// block and can call a borderline mode resolved where the full stencil
// leaves it unresolved.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/NEBPath.h"
#include "../../../gpr/neb/VibrationalIndexGate.h"
#include "../../../gpr/optimization/VibrationalStencil.h"

namespace {

constexpr double kStep = 1.0e-4;
constexpr double kMove = 0.05;

/// Harmonic springs between atom pairs: invariant under rigid motion.
struct PairSurface {
    Eigen::VectorXd reference;
    std::vector<std::array<int, 2>> pairs;
    std::vector<double> stiffness;
    std::vector<double> rest;

    Eigen::VectorXd gradient(const Eigen::VectorXd& x) const
    {
        Eigen::VectorXd g = Eigen::VectorXd::Zero(x.size());
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            const auto [i, j] = pairs[p];
            const Eigen::Vector3d bond =
                x.segment<3>(3 * j) - x.segment<3>(3 * i);
            const double length = bond.norm();
            const Eigen::Vector3d pull =
                stiffness[p] * (length - rest[p]) * bond / length;
            g.segment<3>(3 * j) += pull;
            g.segment<3>(3 * i) -= pull;
        }
        return g;
    }

    double energy(const Eigen::VectorXd& x) const
    {
        double e = 0.0;
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            const auto [i, j] = pairs[p];
            const double stretch =
                (x.segment<3>(3 * j) - x.segment<3>(3 * i)).norm() - rest[p];
            e += 0.5 * stiffness[p] * stretch * stretch;
        }
        return e;
    }
};

/// A distorted tetrahedron at rest, with one inverted spring: index one.
PairSurface tetrahedron()
{
    PairSurface surface;
    surface.reference.resize(12);
    surface.reference << 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.3, 1.2, 0.0, 0.4, 0.5,
        1.3;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            surface.pairs.push_back({i, j});
            surface.stiffness.push_back(i == 0 && j == 1 ? -1.5 : 2.0 + i + j);
            surface.rest.push_back((surface.reference.segment<3>(3 * j) -
                                    surface.reference.segment<3>(3 * i))
                                       .norm());
        }
    }
    return surface;
}

/// Four collinear atoms under tension, the middle bond inverted.
PairSurface chain()
{
    PairSurface surface;
    surface.reference.resize(12);
    surface.reference << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.1, 0.0, 0.0, 3.0, 0.0,
        0.0;
    const std::array<std::array<int, 2>, 5> pairs{
        {{0, 1}, {1, 2}, {2, 3}, {0, 2}, {1, 3}}};
    for (const auto& pair: pairs) {
        surface.pairs.push_back(pair);
        surface.stiffness.push_back(pair[0] == 1 && pair[1] == 2 ? -1.0 : 2.0);
        surface.rest.push_back(0.9 *
                               (surface.reference.segment<3>(3 * pair[1]) -
                                surface.reference.segment<3>(3 * pair[0]))
                                   .norm());
    }
    return surface;
}

Eigen::VectorXd masses()
{
    Eigen::VectorXd m(4);
    m << 1.008, 12.011, 14.007, 15.999;
    return m;
}

gpr::AtomsConfiguration frameOf(const Eigen::VectorXd& m)
{
    gpr::AtomsConfiguration atoms;
    atoms.atomic_masses = m;
    return atoms;
}

/// The stencil along every Cartesian coordinate, as each check measured it
/// before: two calls per coordinate.
gpr::neb::VibrationalIndexMeasurement cartesianReference(
    const PairSurface& surface, const Eigen::VectorXd& m,
    const Eigen::VectorXi* frozen = nullptr)
{
    const Eigen::VectorXd& x = surface.reference;
    Eigen::MatrixXd columns(x.size(), x.size());
    for (Eigen::Index k = 0; k < x.size(); ++k) {
        Eigen::VectorXd plus = x;
        Eigen::VectorXd minus = x;
        plus(k) += kStep;
        minus(k) -= kStep;
        columns.col(k) =
            (surface.gradient(plus) - surface.gradient(minus)) / (2.0 * kStep);
    }
    const Eigen::VectorXd g = surface.gradient(x);
    return gpr::neb::indexFromCartesianColumns(columns, x, m, kMove, &g,
                                               frozen);
}

struct Counted {
    int calls = 0;
    gpr::neb::NEBOracle oracle;
};

std::unique_ptr<Counted> counting(const PairSurface& surface)
{
    auto counted = std::make_unique<Counted>();
    Counted* raw = counted.get();
    counted->oracle = [raw, &surface](const Eigen::VectorXd& x) {
        ++raw->calls;
        return std::pair<double, Eigen::VectorXd>{surface.energy(x),
                                                  surface.gradient(x)};
    };
    return counted;
}

gpr::neb::VibrationalIndexDecision decide(const PairSurface& surface,
                                          const gpr::AtomsConfiguration& atoms,
                                          Counted& counted,
                                          gpr::optim::VibrationalStencil mode)
{
    const Eigen::VectorXd& x = surface.reference;
    return gpr::neb::decideVibrationalIndex(
        x, surface.gradient(x), &atoms, nullptr,
        std::numeric_limits<double>::quiet_NaN(), 1.0e-6, kMove, kStep,
        &counted.oracle, nullptr, 0, mode);
}

void expectSameSpectrum(const Eigen::VectorXd& got, const Eigen::VectorXd& want)
{
    ASSERT_EQ(got.size(), want.size());
    for (Eigen::Index k = 0; k < want.size(); ++k)
        EXPECT_LE(std::abs(got(k) - want(k)), 1.0e-6 * std::abs(want(k)))
            << "mode " << k << ": " << got(k) << " vs " << want(k);
}

}  // namespace

TEST(VibrationalStencilCount, FreeMoleculeDisplacesOnlyItsVibrations)
{
    const PairSurface surface = tetrahedron();
    const Eigen::VectorXd m = masses();
    const gpr::AtomsConfiguration atoms = frameOf(m);
    const auto counted = counting(surface);
    const auto decision = decide(surface, atoms, *counted,
                                 gpr::optim::VibrationalStencil::Vibrational);
    ASSERT_TRUE(decision.checked);
    EXPECT_STREQ(decision.source, "true");
    // Six vibrations of four free atoms, each displaced both ways. The
    // center gradient was supplied. The full stencil costs 24.
    EXPECT_EQ(decision.true_calls, 2 * (3 * 4 - 6));
    EXPECT_EQ(counted->calls, 2 * (3 * 4 - 6));

    const auto full = cartesianReference(surface, m);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(full.negative, 1);
    EXPECT_EQ(decision.negative, full.negative);
    EXPECT_EQ(decision.unresolved, full.unresolved);
    EXPECT_TRUE(decision.accept);
    expectSameSpectrum(decision.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, FrozenAtomDisplacesOnlyTheMovingAtoms)
{
    const PairSurface surface = tetrahedron();
    const Eigen::VectorXd m = masses();
    gpr::AtomsConfiguration atoms = frameOf(m);
    atoms.is_frozen.resize(1, 4);
    atoms.is_frozen.setConstant(MOVING_ATOM);
    atoms.is_frozen(0, 3) = FROZEN_ATOM;
    const auto counted = counting(surface);
    const auto decision = decide(surface, atoms, *counted,
                                 gpr::optim::VibrationalStencil::Vibrational);
    ASSERT_TRUE(decision.checked);
    // The frozen atom anchors every rigid motion and never moves: each
    // coordinate of the three moving atoms is displaced both ways.
    EXPECT_EQ(decision.true_calls, 2 * 3 * 3);
    EXPECT_EQ(counted->calls, 2 * 3 * 3);

    Eigen::VectorXi frozen = Eigen::VectorXi::Zero(4);
    frozen(3) = 1;
    const auto full = cartesianReference(surface, m, &frozen);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(decision.negative, full.negative);
    EXPECT_EQ(decision.unresolved, full.unresolved);
    expectSameSpectrum(decision.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, LinearMoleculeDisplacesOnlyItsVibrations)
{
    const PairSurface surface = chain();
    const Eigen::VectorXd m = masses();
    const gpr::AtomsConfiguration atoms = frameOf(m);
    const auto counted = counting(surface);
    const auto decision = decide(surface, atoms, *counted,
                                 gpr::optim::VibrationalStencil::Vibrational);
    ASSERT_TRUE(decision.checked);
    // A linear molecule has two rotations: 3N-5 vibrations.
    EXPECT_EQ(decision.true_calls, 2 * (3 * 4 - 5));
    EXPECT_EQ(counted->calls, 2 * (3 * 4 - 5));

    const auto full = cartesianReference(surface, m);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(decision.negative, full.negative);
    EXPECT_EQ(decision.unresolved, full.unresolved);
    expectSameSpectrum(decision.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, PeriodicCellKeepsTheRotations)
{
    const PairSurface surface = tetrahedron();
    const Eigen::VectorXd m = masses();
    gpr::AtomsConfiguration atoms = frameOf(m);
    atoms.cell[0] = atoms.cell[4] = atoms.cell[8] = 12.0;
    const auto counted = counting(surface);
    const auto decision = decide(surface, atoms, *counted,
                                 gpr::optim::VibrationalStencil::Vibrational);
    ASSERT_TRUE(decision.checked);
    // Rotations are not symmetries of a periodic cell, so they are measured;
    // only the three translations are rebuilt.
    EXPECT_EQ(decision.true_calls, 2 * (3 * 4 - 3));
    EXPECT_EQ(counted->calls, 2 * (3 * 4 - 3));

    // The spectrum still leaves the rotations out, as the stencil along
    // every coordinate does.
    const auto full = cartesianReference(surface, m);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(decision.negative, full.negative);
    EXPECT_EQ(decision.unresolved, full.unresolved);
    expectSameSpectrum(decision.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, MeasureIndexKeepsPeriodicRotations)
{
    const PairSurface surface = tetrahedron();
    const Eigen::VectorXd m = masses();
    const Eigen::VectorXd center = surface.gradient(surface.reference);
    const auto force = [&](const Eigen::VectorXd& x) {
        return surface.gradient(x);
    };
    const auto periodic = gpr::neb::measureVibrationalIndex(
        surface.reference, m, kStep, kMove, force, &center, nullptr,
        gpr::optim::VibrationalStencil::Vibrational, true);
    ASSERT_TRUE(periodic.measured) << periodic.reason;
    // The same count decideVibrationalIndex reports for a periodic cell.
    EXPECT_EQ(periodic.force_calls, 2 * (3 * 4 - 3));

    const auto molecule = gpr::neb::measureVibrationalIndex(
        surface.reference, m, kStep, kMove, force, &center, nullptr,
        gpr::optim::VibrationalStencil::Vibrational);
    ASSERT_TRUE(molecule.measured) << molecule.reason;
    EXPECT_EQ(molecule.force_calls, 2 * (3 * 4 - 6));

    const auto full = cartesianReference(surface, m);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(periodic.negative, full.negative);
    EXPECT_EQ(periodic.unresolved, full.unresolved);
    expectSameSpectrum(periodic.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, BandForceStopCertificateDisplacesOnlyVibrations)
{
    gpr::neb::resetForceStopStencilCache();
    const PairSurface surface = tetrahedron();
    const Eigen::VectorXd m = masses();
    const gpr::AtomsConfiguration atoms = frameOf(m);
    const Eigen::VectorXd& saddle = surface.reference;
    Eigen::VectorXd shift = Eigen::VectorXd::Zero(saddle.size());
    shift(3) = 0.3;

    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path =
        std::make_unique<gpr::neb::NEBPath>(saddle - shift, saddle + shift, 1);
    auto& climbing = result.path->image(1);
    climbing.positions = saddle;
    climbing.energy = surface.energy(saddle);
    climbing.gradient = surface.gradient(saddle);
    climbing.evaluated = true;

    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.vibrational_stencil = gpr::optim::VibrationalStencil::Vibrational;
    config.saddle_stage_follows = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = kStep;
    const auto counted = counting(surface);
    gpr::neb::certifyForceStoppedNeb(result, counted->oracle, config, &atoms);
    EXPECT_TRUE(result.force_stop_certified);
    EXPECT_EQ(result.index_negative, 1);
    // The climbing image holds its gradient: the six vibrations, both ways.
    EXPECT_EQ(result.force_stop_certificate_calls, 2 * (3 * 4 - 6));
    EXPECT_EQ(counted->calls, 2 * (3 * 4 - 6));
}

void expectFullMatchesCartesian(const PairSurface& surface,
                                const gpr::AtomsConfiguration& atoms,
                                const Eigen::VectorXi* frozen = nullptr)
{
    const auto counted = counting(surface);
    const auto decision =
        decide(surface, atoms, *counted, gpr::optim::VibrationalStencil::Full);
    ASSERT_TRUE(decision.checked);
    EXPECT_STREQ(decision.source, "true");
    EXPECT_EQ(decision.true_calls, 2 * surface.reference.size());
    EXPECT_EQ(counted->calls, 2 * surface.reference.size());

    const auto full = cartesianReference(surface, masses(), frozen);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(decision.negative, full.negative);
    EXPECT_EQ(decision.unresolved, full.unresolved);
    EXPECT_DOUBLE_EQ(decision.resolution, full.resolution);
    expectSameSpectrum(decision.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, DefaultFullMatchesTheCartesianStencil)
{
    // Omitting the stencil selects full: the same calls, classification
    // and resolution as the stencil along every coordinate.
    const Eigen::VectorXd m = masses();
    {
        const PairSurface surface = tetrahedron();
        const gpr::AtomsConfiguration atoms = frameOf(m);
        const auto counted = counting(surface);
        const auto decision = gpr::neb::decideVibrationalIndex(
            surface.reference, surface.gradient(surface.reference), &atoms,
            nullptr, std::numeric_limits<double>::quiet_NaN(), 1.0e-6, kMove,
            kStep, &counted->oracle);
        const auto full = cartesianReference(surface, m);
        ASSERT_TRUE(decision.checked);
        ASSERT_TRUE(full.measured) << full.reason;
        EXPECT_EQ(decision.true_calls, 24);
        EXPECT_EQ(counted->calls, 24);
        EXPECT_EQ(decision.negative, full.negative);
        EXPECT_EQ(decision.unresolved, full.unresolved);
        EXPECT_DOUBLE_EQ(decision.resolution, full.resolution);
    }
    expectFullMatchesCartesian(tetrahedron(), frameOf(m));
    {
        gpr::AtomsConfiguration atoms = frameOf(m);
        atoms.is_frozen.resize(1, 4);
        atoms.is_frozen.setConstant(MOVING_ATOM);
        atoms.is_frozen(0, 3) = FROZEN_ATOM;
        Eigen::VectorXi frozen = Eigen::VectorXi::Zero(4);
        frozen(3) = 1;
        expectFullMatchesCartesian(tetrahedron(), atoms, &frozen);
    }
    expectFullMatchesCartesian(chain(), frameOf(m));
    gpr::AtomsConfiguration periodic = frameOf(m);
    periodic.cell[0] = periodic.cell[4] = periodic.cell[8] = 12.0;
    expectFullMatchesCartesian(tetrahedron(), periodic);
}

TEST(VibrationalStencilCount, BandForceStopDefaultMatchesTheCartesianStencil)
{
    gpr::neb::resetForceStopStencilCache();
    const PairSurface surface = tetrahedron();
    const Eigen::VectorXd m = masses();
    const gpr::AtomsConfiguration atoms = frameOf(m);
    const Eigen::VectorXd& saddle = surface.reference;
    Eigen::VectorXd shift = Eigen::VectorXd::Zero(saddle.size());
    shift(3) = 0.3;

    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path =
        std::make_unique<gpr::neb::NEBPath>(saddle - shift, saddle + shift, 1);
    auto& climbing = result.path->image(1);
    climbing.positions = saddle;
    climbing.energy = surface.energy(saddle);
    climbing.gradient = surface.gradient(saddle);
    climbing.evaluated = true;

    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.saddle_stage_follows = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = kStep;
    const auto counted = counting(surface);
    gpr::neb::certifyForceStoppedNeb(result, counted->oracle, config, &atoms);
    const auto full = cartesianReference(surface, m);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(result.index_negative, full.negative);
    EXPECT_EQ(result.index_unresolved, full.unresolved);
    EXPECT_DOUBLE_EQ(result.index_resolution, full.resolution);
    EXPECT_EQ(result.force_stop_certificate_calls, 2 * saddle.size());
    EXPECT_EQ(counted->calls, 2 * saddle.size());
}

TEST(VibrationalStencilCount, LoneAtomCertificateDisplacesEveryCoordinate)
{
    // One atom moves only in an external field: its three coordinates are
    // its frame, and both stencils displace each of them.
    for (const auto mode: {gpr::optim::VibrationalStencil::Full,
                           gpr::optim::VibrationalStencil::Vibrational}) {
        gpr::neb::resetForceStopStencilCache();
        const Eigen::Vector3d minimum(0.1, -0.2, 0.3);
        int calls = 0;
        gpr::neb::NEBOracle bowl = [&](const Eigen::VectorXd& x) {
            ++calls;
            const Eigen::VectorXd d = x - minimum;
            return std::pair<double, Eigen::VectorXd>{0.5 * d.squaredNorm(), d};
        };
        const Eigen::VectorXd centre = minimum;
        Eigen::VectorXd shift = Eigen::VectorXd::Zero(3);
        shift(0) = 0.3;

        gpr::neb::GPNEBResult result;
        result.converged = true;
        result.max_energy_image = 1;
        result.path = std::make_unique<gpr::neb::NEBPath>(centre - shift,
                                                          centre + shift, 1);
        auto& climbing = result.path->image(1);
        climbing.positions = centre;
        climbing.energy = 0.0;
        climbing.gradient = Eigen::VectorXd::Zero(3);
        climbing.evaluated = true;

        gpr::neb::GPNEBConfig config;
        config.force_stop_certificate = true;
        config.vibrational_stencil = mode;
        config.saddle_stage_follows = false;
        config.conv_tol = 0.05;
        config.ci_stencil_step = kStep;
        gpr::neb::certifyForceStoppedNeb(result, bowl, config, nullptr);
        EXPECT_EQ(result.force_stop_certificate_calls, 2 * 3);
        EXPECT_EQ(calls, 2 * 3);
        EXPECT_FALSE(result.force_stop_certified);
    }
}

namespace {

/// Two-atom harmonic bond, stationary at separation re. A single atom has
/// no vibrational complement, so the force-stop cache does not store its
/// stencil. This molecule has one vibration, and the cache does.
struct HarmonicWell {
    double k = 4.0;
    double re = 1.0;
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(6);
    HarmonicWell()
    {
        x0(3) = re;
    }
    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        const Eigen::Vector3d d(x(3) - x(0), x(4) - x(1), x(5) - x(2));
        const double r = d.norm();
        const double stretch = r - re;
        const double energy = 0.5 * k * stretch * stretch;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(x.size());
        if (r > 0.0) {
            const Eigen::Vector3d unit = (k * stretch / r) * d;
            gradient.head<3>() = -unit;
            gradient.tail<3>() = unit;
        }
        return {energy, gradient};
    }
};

/// Morse bond with the same stationary geometry. Its curvature at the
/// minimum is 2 De a^2, which is not the harmonic k above.
struct MorseWell {
    double de = 1.0;
    double a = 1.7;
    double re = 1.0;
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(6);
    MorseWell()
    {
        x0(3) = re;
    }
    std::pair<double, Eigen::VectorXd> operator()(
        const Eigen::VectorXd& x) const
    {
        const Eigen::Vector3d d(x(3) - x(0), x(4) - x(1), x(5) - x(2));
        const double r = d.norm();
        const double stretch = r - re;
        const double ex = std::exp(-a * stretch);
        const double one_minus = 1.0 - ex;
        const double energy = de * one_minus * one_minus;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(x.size());
        if (r > 0.0) {
            const Eigen::Vector3d unit =
                (2.0 * de * a * ex * one_minus / r) * d;
            gradient.head<3>() = -unit;
            gradient.tail<3>() = unit;
        }
        return {energy, gradient};
    }
};

template <class Potential>
gpr::neb::GPNEBResult certifyWell(const Potential& potential, int* calls)
{
    const Eigen::VectorXd centre = potential.x0;
    Eigen::VectorXd shift = Eigen::VectorXd::Zero(centre.size());
    shift(0) = 0.3;
    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path =
        std::make_unique<gpr::neb::NEBPath>(centre - shift, centre + shift, 1);
    auto& climbing = result.path->image(1);
    const auto held = potential(centre);
    climbing.positions = centre;
    climbing.energy = held.first;
    climbing.gradient = held.second;
    climbing.evaluated = true;
    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.vibrational_stencil = gpr::optim::VibrationalStencil::Full;
    config.saddle_stage_follows = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = kStep;
    gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        if (calls != nullptr) ++*calls;
        return potential(x);
    };
    gpr::neb::certifyForceStoppedNeb(result, oracle, config, nullptr);
    return result;
}

template <class Potential>
void expectStencilFrom(const gpr::neb::GPNEBResult& result,
                       const Potential& potential)
{
    ASSERT_GT(result.force_stop_positions.cols(), 1);
    ASSERT_EQ(result.force_stop_gradients.rows(),
              result.force_stop_positions.cols());
    ASSERT_EQ(result.force_stop_gradients.cols(),
              result.force_stop_positions.rows());
    for (Eigen::Index j = 0; j < result.force_stop_positions.cols(); ++j) {
        const auto sample = potential(result.force_stop_positions.col(j));
        ASSERT_EQ(sample.second.size(), result.force_stop_gradients.cols());
        for (Eigen::Index k = 0; k < sample.second.size(); ++k) {
            EXPECT_DOUBLE_EQ(result.force_stop_gradients(j, k),
                             sample.second(k))
                << "point " << j << " component " << k;
        }
    }
}

}  // namespace

TEST(VibrationalStencilCount, SecondPotentialDoesNotReuseTheFirstHessian)
{
    // Each search owns its stencil cache. The key names the geometry, the
    // step and the masses and not the potential, so two results at this
    // geometry each measure their own Hessian.
    gpr::neb::resetForceStopStencilCache();
    const HarmonicWell harmonic;
    const MorseWell morse;
    int harmonic_calls = 0;
    int morse_calls = 0;
    const auto first = certifyWell(harmonic, &harmonic_calls);
    const auto second = certifyWell(morse, &morse_calls);
    EXPECT_GT(harmonic_calls, 0);
    EXPECT_EQ(morse_calls, harmonic_calls);
    expectStencilFrom(first, harmonic);
    expectStencilFrom(second, morse);
}

TEST(VibrationalStencilCount, TwoThreadsMeasureTheirOwnPotentials)
{
    gpr::neb::resetForceStopStencilCache();
    const HarmonicWell harmonic;
    const MorseWell morse;
    gpr::neb::GPNEBResult harmonic_result;
    gpr::neb::GPNEBResult morse_result;
    int harmonic_calls = 0;
    int morse_calls = 0;
    std::thread harmonic_thread(
        [&] { harmonic_result = certifyWell(harmonic, &harmonic_calls); });
    std::thread morse_thread(
        [&] { morse_result = certifyWell(morse, &morse_calls); });
    harmonic_thread.join();
    morse_thread.join();
    EXPECT_GT(harmonic_calls, 0);
    EXPECT_GT(morse_calls, 0);
    expectStencilFrom(harmonic_result, harmonic);
    expectStencilFrom(morse_result, morse);
}
