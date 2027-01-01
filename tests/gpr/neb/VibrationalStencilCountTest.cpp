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

#include "../../../gpr/auxiliary/MinImage.h"
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/NEBPath.h"
#include "../../../gpr/neb/VibrationalIndexGate.h"
#include "../../../gpr/optimization/VibrationalStencil.h"

namespace {

constexpr double kStep = 1.0e-4;
constexpr double kMove = 0.05;

/// Central springs, with an optional vector spring relative to the lattice.
struct PairSurface {
    Eigen::VectorXd reference;
    std::vector<std::array<int, 2>> pairs;
    std::vector<double> stiffness;
    std::vector<double> rest;
    double lattice = 0.0;

    Eigen::Vector3d offset(int i, int j, const Eigen::Vector3d& bond) const
    {
        return bond -
               (reference.segment<3>(3 * j) - reference.segment<3>(3 * i));
    }

    Eigen::VectorXd gradient(const Eigen::VectorXd& x) const
    {
        Eigen::VectorXd g = Eigen::VectorXd::Zero(x.size());
        for (std::size_t p = 0; p < pairs.size(); ++p) {
            const auto [i, j] = pairs[p];
            const Eigen::Vector3d bond =
                x.segment<3>(3 * j) - x.segment<3>(3 * i);
            const double length = bond.norm();
            const Eigen::Vector3d pull =
                stiffness[p] * (length - rest[p]) * bond / length +
                lattice * offset(i, j, bond);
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
            const Eigen::Vector3d bond =
                x.segment<3>(3 * j) - x.segment<3>(3 * i);
            const double stretch = bond.norm() - rest[p];
            e += 0.5 * stiffness[p] * stretch * stretch;
            e += 0.5 * lattice * offset(i, j, bond).squaredNorm();
        }
        return e;
    }
};

/// A distorted tetrahedron at rest, with one inverted spring: index one.
PairSurface tetrahedron(double lattice = 0.0)
{
    PairSurface surface;
    surface.lattice = lattice;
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
    const Eigen::VectorXi* frozen = nullptr, bool periodic = false)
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
    return gpr::neb::indexFromCartesianColumns(columns, x, m, kMove, &g, frozen,
                                               false, nullptr, periodic);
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

/// A band that met its force tolerance at `saddle`, where the gradient is
/// zero.
gpr::neb::GPNEBResult stoppedAt(const Eigen::VectorXd& saddle)
{
    Eigen::VectorXd shift = Eigen::VectorXd::Zero(saddle.size());
    shift(0) = 0.3;
    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path =
        std::make_unique<gpr::neb::NEBPath>(saddle - shift, saddle + shift, 1);
    auto& climbing = result.path->image(1);
    climbing.positions = saddle;
    climbing.energy = 0.0;
    climbing.gradient = Eigen::VectorXd::Zero(saddle.size());
    climbing.evaluated = true;
    return result;
}

/// Four atoms of unit mass, the second one frozen, on a surface whose
/// modes are the coordinate axes. The first axis is the negative mode and
/// the second is softer than the stencil resolves: an antisymmetric part of
/// the gradient between two stiff coordinates of the last atom sets that
/// resolution. The frozen atom's coordinates have negative curvatures of
/// their own, which no search can follow.
struct HeldSurface {
    static constexpr Eigen::Index kFrozen = 1;
    static constexpr double kResolution = 0.01;
    Eigen::VectorXd reference = tetrahedron().reference;
    Eigen::VectorXd curvature;
    gpr::AtomsConfiguration atoms = frameOf(Eigen::VectorXd::Ones(4));
    int calls = 0;

    explicit HeldSurface(double second)
    {
        curvature.resize(12);
        curvature << -1.0, second, 1.0, -0.5, -0.003, 0.2, 2.0, 3.0, 4.0, 5.0,
            6.0, 7.0;
        atoms.is_frozen.resize(1, 4);
        atoms.is_frozen.setConstant(MOVING_ATOM);
        atoms.is_frozen(0, kFrozen) = FROZEN_ATOM;
    }

    /// The coordinates of a band row that holds every atom, or only those
    /// that move.
    Eigen::VectorXd row(const Eigen::VectorXd& whole, bool every_atom) const
    {
        if (every_atom) return whole;
        Eigen::VectorXd moving(9);
        moving << whole.head(3 * kFrozen), whole.tail(12 - 3 * (kFrozen + 1));
        return moving;
    }

    gpr::neb::NEBOracle oracle(bool every_atom)
    {
        const Eigen::VectorXd centre = row(reference, every_atom);
        const Eigen::VectorXd k = row(curvature, every_atom);
        return [this, centre, k](const Eigen::VectorXd& x) {
            ++calls;
            const Eigen::VectorXd d = x - centre;
            Eigen::VectorXd g = k.cwiseProduct(d);
            const Eigen::Index last = d.size() - 1;
            g(last - 1) += kResolution * d(last);
            g(last) -= kResolution * d(last - 1);
            return std::pair<double, Eigen::VectorXd>{
                0.5 * d.dot(k.cwiseProduct(d)), g};
        };
    }
};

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
    const PairSurface surface = tetrahedron(0.2);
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

    ASSERT_EQ(decision.curvatures.size(), 9);
    const auto full = cartesianReference(surface, m, nullptr, true);
    ASSERT_TRUE(full.measured) << full.reason;
    EXPECT_EQ(decision.negative, full.negative);
    EXPECT_EQ(decision.unresolved, full.unresolved);
    expectSameSpectrum(decision.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, MeasureIndexKeepsPeriodicRotations)
{
    const PairSurface surface = tetrahedron(0.2);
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

    const auto full = cartesianReference(surface, m, nullptr, true);
    ASSERT_TRUE(full.measured) << full.reason;
    ASSERT_EQ(periodic.curvatures.size(), 9);
    ASSERT_EQ(molecule.curvatures.size(), 6);
    EXPECT_EQ(periodic.negative, full.negative);
    EXPECT_EQ(periodic.unresolved, full.unresolved);
    expectSameSpectrum(periodic.curvatures, full.curvatures);
}

TEST(VibrationalStencilCount, AFixedCellRetainsAnUnstableRotation)
{
    using gpr::optim::VibrationalStencil;
    // Three atoms form an equilateral triangle about the origin. The
    // stretch is orthogonal to rigid motion. Rotation about z is a second
    // instability only when the orientation relative to the lattice matters.
    Eigen::VectorXd x(9);
    const double height = std::sqrt(0.75);
    x << 1, 0, 0, -0.5, height, 0, -0.5, -height, 0;
    const Eigen::VectorXd stretch = x.normalized();
    Eigen::VectorXd turn(9);
    turn << 0, 1, 0, -height, -0.5, 0, height, -0.5, 0;
    turn.normalize();
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(3);
    const Eigen::VectorXd center = Eigen::VectorXd::Zero(9);
    const Eigen::VectorXi free = Eigen::VectorXi::Zero(3);
    const auto gradient = [&](const Eigen::VectorXd& point) {
        Eigen::VectorXd d = point - x;
        const Eigen::Vector3d mean =
            (d.head<3>() + d.segment<3>(3) + d.tail<3>()) / 3.0;
        for (int i = 0; i < 3; ++i)
            d.segment<3>(3 * i) -= mean;
        return Eigen::VectorXd(2.0 * d - 6.0 * stretch.dot(d) * stretch -
                               4.0 * turn.dot(d) * turn);
    };
    for (auto mode: {VibrationalStencil::Full, VibrationalStencil::Vibrational,
                     VibrationalStencil::Lanczos}) {
        SCOPED_TRACE(static_cast<int>(mode));
        for (bool periodic: {false, true}) {
            SCOPED_TRACE(periodic);
            const auto result = gpr::neb::measureVibrationalIndex(
                x, masses, kStep, kMove, gradient, &center, &free, mode,
                periodic);
            ASSERT_TRUE(result.measured) << result.reason;
            EXPECT_EQ(result.negative, periodic ? 2 : 1);
            EXPECT_EQ(result.unresolved, 0);
            EXPECT_EQ(result.pass, !periodic);
            ASSERT_GE(result.curvatures.size(), 2);
            EXPECT_NEAR(result.curvatures(0), -4.0, 1e-8);
            EXPECT_NEAR(result.curvatures(1), periodic ? -2.0 : 2.0, 1e-8);
        }
    }
    const auto molecular = gpr::optim::vibrationalComplement(x, masses);
    const auto missing = gpr::optim::analyzeStencilIndex(
        Eigen::MatrixXd::Identity(9, 9), x, masses, &molecular, false, true);
    EXPECT_FALSE(missing.valid);
}

TEST(VibrationalStencilCount, BandForceStopCertificateDisplacesOnlyVibrations)
{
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

    const auto full = cartesianReference(
        surface, masses(), frozen, gpr::geometry::cellIsMicLattice(atoms.cell));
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
    expectFullMatchesCartesian(tetrahedron(0.2), periodic);
}

TEST(VibrationalStencilCount, BandForceStopDefaultMatchesTheCartesianStencil)
{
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

TEST(VibrationalStencilCount, FrozenAtomsHaveNoPartInTheCertificate)
{
    // The second mode is unresolved by the stencil, and its probes find it
    // negative: the band leaves along it. The step, the probes and the
    // count of either stencil belong to the moving atoms, whether the row
    // of the band holds the frozen atom or not.
    for (const auto mode: {gpr::optim::VibrationalStencil::Full,
                           gpr::optim::VibrationalStencil::Vibrational}) {
        for (const bool every_atom: {true, false}) {
            SCOPED_TRACE(::testing::Message()
                         << "full="
                         << (mode == gpr::optim::VibrationalStencil::Full)
                         << " every_atom=" << every_atom);
            HeldSurface surface(-0.004);
            const Eigen::VectorXd saddle =
                surface.row(surface.reference, every_atom);
            gpr::neb::GPNEBResult result = stoppedAt(saddle);
            gpr::neb::GPNEBConfig config;
            config.force_stop_certificate = true;
            config.vibrational_stencil = mode;
            config.saddle_stage_follows = false;
            config.conv_tol = 0.05;
            config.ci_stencil_step = kStep;
            config.lbfgs_max_move = 0.2;
            gpr::neb::NEBOracle oracle = surface.oracle(every_atom);
            gpr::neb::certifyForceStoppedNeb(result, oracle, config,
                                             &surface.atoms);

            EXPECT_EQ(result.index_negative, 1);
            EXPECT_EQ(result.index_unresolved, 1);
            EXPECT_TRUE(result.force_stop_refinement_higher_order);
            EXPECT_TRUE(result.index_continue);
            EXPECT_FALSE(result.converged);
            // Both ways along each displaced coordinate, four probes of the
            // second mode, and the image the band goes on from.
            const int displaced =
                mode == gpr::optim::VibrationalStencil::Full && every_atom ? 12
                                                                           : 9;
            EXPECT_EQ(result.force_stop_certificate_calls,
                      2 * displaced + 4 + 1);
            EXPECT_EQ(surface.calls, 2 * displaced + 4 + 1);

            const Eigen::VectorXd moved =
                result.path->image(1).positions - saddle;
            Eigen::VectorXd along = Eigen::VectorXd::Zero(saddle.size());
            along(1) = std::copysign(config.lbfgs_max_move, moved(1));
            EXPECT_LT((moved - along).norm(), 1.0e-12);
            Eigen::MatrixXd places =
                result.force_stop_refinement_positions.transpose();
            ASSERT_EQ(places.rows(), saddle.size());
            ASSERT_EQ(places.cols(), 4);
            places.conservativeResize(Eigen::NoChange, 5);
            places.col(4) = result.path->image(1).positions;
            if (!every_atom) continue;
            const Eigen::Vector3d frozen =
                saddle.segment<3>(3 * HeldSurface::kFrozen);
            for (Eigen::Index j = 0; j < places.cols(); ++j)
                EXPECT_TRUE((places.col(j)
                                 .segment<3>(3 * HeldSurface::kFrozen)
                                 .array() == frozen.array())
                                .all())
                    << "measured geometry " << j;
        }
    }
}

TEST(VibrationalStencilCount, FrozenAtomsDoNotWithdrawACertificate)
{
    // The second mode is unresolved by the stencil, and its probes find it
    // positive: the moving atoms are at a saddle of index one.
    for (const bool every_atom: {true, false}) {
        SCOPED_TRACE(every_atom);
        HeldSurface surface(0.004);
        const Eigen::VectorXd saddle =
            surface.row(surface.reference, every_atom);
        gpr::neb::GPNEBResult result = stoppedAt(saddle);
        gpr::neb::GPNEBConfig config;
        config.force_stop_certificate = true;
        config.saddle_stage_follows = false;
        config.conv_tol = 0.05;
        config.ci_stencil_step = kStep;
        gpr::neb::NEBOracle oracle = surface.oracle(every_atom);
        gpr::neb::certifyForceStoppedNeb(result, oracle, config,
                                         &surface.atoms);
        EXPECT_TRUE(result.converged);
        EXPECT_TRUE(result.force_stop_certified);
        EXPECT_FALSE(result.force_stop_inconclusive);
        EXPECT_LT(result.force_stop_negative_upper, 0.0);
        EXPECT_NEAR(result.force_stop_positive_lower, 0.004, 1.0e-6);
        EXPECT_TRUE(
            (result.path->image(1).positions.array() == saddle.array()).all());
    }
}

TEST(VibrationalStencilCount, HandedModesLeaveFrozenAtomsInPlace)
{
    // A saddle stage starts from the modes of a stencil this geometry
    // already has.
    for (const bool every_atom: {true, false}) {
        SCOPED_TRACE(every_atom);
        HeldSurface surface(0.004);
        const Eigen::VectorXd saddle =
            surface.row(surface.reference, every_atom);
        gpr::neb::GPNEBConfig config;
        config.force_stop_certificate = true;
        config.saddle_stage_follows = false;
        config.conv_tol = 0.05;
        config.ci_stencil_step = kStep;
        gpr::neb::NEBOracle oracle = surface.oracle(every_atom);
        gpr::neb::GPNEBResult measured = stoppedAt(saddle);
        gpr::neb::ActiveLearningSession session;
        gpr::neb::shareForceStopStencilCache(&session, measured);
        gpr::neb::certifyForceStoppedNeb(measured, oracle, config,
                                         &surface.atoms);
        ASSERT_GT(measured.force_stop_certificate_calls, 0);

        config.saddle_stage_follows = true;
        gpr::neb::GPNEBResult independent = stoppedAt(saddle);
        gpr::neb::ActiveLearningSession other;
        gpr::neb::shareForceStopStencilCache(&other, independent);
        gpr::neb::certifyForceStoppedNeb(independent, oracle, config,
                                         &surface.atoms);
        EXPECT_TRUE(independent.force_stop_deferred);
        EXPECT_EQ(independent.force_stop_modes.size(), 0);
        EXPECT_EQ(independent.force_stop_certificate_calls, 0);

        gpr::neb::GPNEBResult handed = stoppedAt(saddle);
        gpr::neb::shareForceStopStencilCache(&session, handed);
        gpr::neb::certifyForceStoppedNeb(handed, oracle, config,
                                         &surface.atoms);
        EXPECT_FALSE(handed.force_stop_deferred);
        EXPECT_EQ(handed.force_stop_certificate_calls, 0);
        ASSERT_EQ(handed.force_stop_modes.rows(), saddle.size());
        ASSERT_EQ(handed.force_stop_modes.cols(), 4);
        // The four softest moving coordinates, in their order.
        const std::array<Eigen::Index, 4> axes =
            every_atom ? std::array<Eigen::Index, 4>{0, 1, 2, 6}
                       : std::array<Eigen::Index, 4>{0, 1, 2, 3};
        for (Eigen::Index j = 0; j < 4; ++j)
            for (Eigen::Index k = 0; k < saddle.size(); ++k)
                EXPECT_NEAR(std::abs(handed.force_stop_modes(k, j)),
                            k == axes[static_cast<std::size_t>(j)] ? 1.0 : 0.0,
                            1.0e-12)
                    << "mode " << j << " coordinate " << k;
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

TEST(VibrationalStencilCount, LanczosCertifiesLargeSystemWithFewerCalls)
{
    // Ten free atoms (30 Cartesian coordinates, 24 vibrational modes): full
    // stencil needs 60 calls and vibrational needs 48. Block-Lanczos certifies
    // the single negative vibrational mode in O(1) actions with strictly fewer
    // calls than either.
    constexpr int kAtoms = 10;
    constexpr int kDof = 3 * kAtoms;
    Eigen::VectorXd center = Eigen::VectorXd::Zero(kDof);
    for (int i = 0; i < kAtoms; ++i) {
        center(3 * i) = 1.5 * i;
        center(3 * i + 1) = 0.2 * (i % 3);
        center(3 * i + 2) = 0.1 * (i % 2);
    }
    const Eigen::VectorXd m = Eigen::VectorXd::Ones(kAtoms);
    const Eigen::MatrixXd basis = gpr::optim::vibrationalComplement(center, m);
    ASSERT_EQ(basis.rows(), kDof);
    ASSERT_EQ(basis.cols(), kDof - 6);
    Eigen::VectorXd diag_vib(basis.cols());
    diag_vib(0) = -1.5;
    for (Eigen::Index i = 1; i < basis.cols(); ++i)
        diag_vib(i) = 2.0 + 0.15 * static_cast<double>(i);
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    const Eigen::VectorXd u0 = basis.col(0).normalized();

    int calls = 0;
    const auto grad_fn = [&](const Eigen::VectorXd& x) {
        ++calls;
        return Eigen::VectorXd(H * (x - center));
    };
    const Eigen::VectorXd g0 = Eigen::VectorXd::Zero(kDof);
    const auto measured = gpr::neb::measureVibrationalIndex(
        center, m, kStep, kMove, grad_fn, &g0, nullptr,
        gpr::optim::VibrationalStencil::Lanczos);
    ASSERT_TRUE(measured.measured) << measured.reason;
    EXPECT_TRUE(measured.pass);
    EXPECT_EQ(measured.negative, 1);
    EXPECT_EQ(measured.unresolved, 0);
    EXPECT_EQ(measured.force_calls, calls);
    EXPECT_LT(calls, 2 * (kDof - 6));

    // Verify certifyForceStoppedNeb with Lanczos certifies and hands over
    // the Cartesian Ritz mode, and leaves a minimum without dense columns.
    int neb_calls = 0;
    gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
        ++neb_calls;
        const Eigen::VectorXd dx = x - center;
        const Eigen::VectorXd g = H * dx;
        return std::pair<double, Eigen::VectorXd>{0.5 * dx.dot(g), g};
    };
    gpr::AtomsConfiguration atoms = frameOf(m);
    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.saddle_stage_follows = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = kStep;
    config.vibrational_stencil = gpr::optim::VibrationalStencil::Lanczos;

    const Eigen::VectorXd shift = 0.5 * u0;

    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path = std::make_unique<gpr::neb::NEBPath>(center - shift,
                                                      center + shift, 1);
    result.path->image(0).energy = -0.2;
    result.path->image(0).gradient = Eigen::VectorXd::Zero(kDof);
    result.path->image(0).evaluated = true;
    result.path->image(1).energy = 0.0;
    result.path->image(1).gradient = g0;
    result.path->image(1).evaluated = true;
    result.path->image(2).energy = -0.2;
    result.path->image(2).gradient = Eigen::VectorXd::Zero(kDof);
    result.path->image(2).evaluated = true;

    gpr::neb::certifyForceStoppedNeb(result, oracle, config, &atoms);
    EXPECT_TRUE(result.converged);
    EXPECT_TRUE(result.force_stop_certified);
    EXPECT_EQ(result.index_negative, 1);
    EXPECT_EQ(result.index_unresolved, 0);
    EXPECT_EQ(result.force_stop_certificate_calls, neb_calls);
    EXPECT_LT(neb_calls, 2 * (kDof - 6));
    ASSERT_EQ(result.force_stop_modes.rows(), kDof);
    ASSERT_GE(result.force_stop_modes.cols(), 1);
    EXPECT_GT(std::abs(result.force_stop_modes.col(0).dot(u0)), 0.99);

    // Minimum (index 0) leaves via leaveMinimum using Ritz Hessian approximation.
    const Eigen::MatrixXd H_pos =
        basis * diag_vib.cwiseAbs().asDiagonal() * basis.transpose();
    gpr::neb::NEBOracle min_oracle = [&](const Eigen::VectorXd& x) {
        const Eigen::VectorXd dx = x - center;
        const Eigen::VectorXd g = H_pos * dx;
        return std::pair<double, Eigen::VectorXd>{0.5 * dx.dot(g), g};
    };
    gpr::neb::GPNEBResult min_result;
    min_result.converged = true;
    min_result.max_energy_image = 1;
    min_result.path = std::make_unique<gpr::neb::NEBPath>(center - shift,
                                                          center + shift, 1);
    min_result.path->image(0).energy = 0.5;
    min_result.path->image(0).gradient = Eigen::VectorXd::Zero(kDof);
    min_result.path->image(0).evaluated = true;
    min_result.path->image(1).energy = 0.0;
    min_result.path->image(1).gradient = g0;
    min_result.path->image(1).evaluated = true;
    min_result.path->image(2).energy = 0.5;
    min_result.path->image(2).gradient = Eigen::VectorXd::Zero(kDof);
    min_result.path->image(2).evaluated = true;

    gpr::neb::certifyForceStoppedNeb(min_result, min_oracle, config, &atoms);
    EXPECT_FALSE(min_result.converged);
    EXPECT_FALSE(min_result.force_stop_certified);
    EXPECT_EQ(min_result.index_negative, 0);
    EXPECT_EQ(min_result.index_unresolved, 0);
}

TEST(VibrationalStencilCount,
     LanczosForceStopCertifySeedsWithClimbingTangent)
{
    constexpr int kAtoms = 12;
    constexpr int kDof = 3 * kAtoms;
    Eigen::VectorXd center = Eigen::VectorXd::Zero(kDof);
    for (int i = 0; i < kAtoms; ++i) {
        center(3 * i) = 1.5 * i;
        center(3 * i + 1) = 0.25 * (i % 3);
        center(3 * i + 2) = 0.15 * (i % 2);
    }
    const Eigen::VectorXd m = Eigen::VectorXd::Ones(kAtoms);
    const Eigen::MatrixXd basis = gpr::optim::vibrationalComplement(center, m);
    ASSERT_EQ(basis.rows(), kDof);
    const Eigen::Index n_vib = basis.cols();
    ASSERT_EQ(n_vib, kDof - 6);

    const Eigen::Index neg_idx = n_vib - 5;
    Eigen::VectorXd diag_vib(n_vib);
    for (Eigen::Index i = 0; i < n_vib; ++i)
        diag_vib(i) = 5.0 + 2.5 * static_cast<double>(i);
    diag_vib(neg_idx) = -0.25;
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    const Eigen::VectorXd u_neg = basis.col(neg_idx).normalized();
    const Eigen::VectorXd g0 = Eigen::VectorXd::Zero(kDof);

    gpr::AtomsConfiguration atoms = frameOf(m);
    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.saddle_stage_follows = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = kStep;
    config.vibrational_stencil = gpr::optim::VibrationalStencil::Lanczos;

    const auto run_with_endpoints = [&](const Eigen::VectorXd& left,
                                        const Eigen::VectorXd& right,
                                        int& calls_out) {
        calls_out = 0;
        gpr::neb::NEBOracle oracle = [&](const Eigen::VectorXd& x) {
            ++calls_out;
            const Eigen::VectorXd dx = x - center;
            const Eigen::VectorXd g = H * dx;
            return std::pair<double, Eigen::VectorXd>{0.5 * dx.dot(g), g};
        };
        gpr::neb::GPNEBResult res;
        res.converged = true;
        res.max_energy_image = 1;
        res.path = std::make_unique<gpr::neb::NEBPath>(left, right, 1);
        res.path->image(0).energy = -0.2;
        res.path->image(0).gradient = g0;
        res.path->image(0).evaluated = true;
        res.path->image(1).positions = center;
        res.path->image(1).energy = 0.0;
        res.path->image(1).gradient = g0;
        res.path->image(1).evaluated = true;
        res.path->image(2).energy = -0.2;
        res.path->image(2).gradient = g0;
        res.path->image(2).evaluated = true;
        gpr::neb::certifyForceStoppedNeb(res, oracle, config, &atoms);
        return res;
    };

    int aligned_calls = 0;
    const auto aligned =
        run_with_endpoints(center - 0.5 * u_neg, center + 0.5 * u_neg,
                           aligned_calls);
    ASSERT_TRUE(aligned.converged);
    ASSERT_TRUE(aligned.force_stop_certified);
    EXPECT_EQ(aligned.index_negative, 1);
    EXPECT_EQ(aligned.index_unresolved, 0);
    EXPECT_EQ(aligned.force_stop_certificate_calls, aligned_calls);
    ASSERT_EQ(aligned.force_stop_modes.rows(), kDof);
    ASSERT_GE(aligned.force_stop_modes.cols(), 1);
    EXPECT_GT(std::abs(aligned.force_stop_modes.col(0).dot(u_neg)), 0.99);
    // Column 0 is the reused center; column 1 is the first Lanczos probe,
    // which must align with the seeded climbing-image band tangent.
    ASSERT_GE(aligned.force_stop_positions.cols(), 2);
    const Eigen::VectorXd first_probe =
        (aligned.force_stop_positions.col(1) - center).normalized();
    EXPECT_GT(std::abs(first_probe.dot(u_neg)), 0.999);

    int unseeded_calls = 0;
    const auto unseeded = run_with_endpoints(center, center, unseeded_calls);
    ASSERT_TRUE(unseeded.converged);
    ASSERT_TRUE(unseeded.force_stop_certified);
    EXPECT_EQ(unseeded.index_negative, 1);
    EXPECT_LE(aligned_calls, unseeded_calls);
    EXPECT_LT(aligned_calls, 2 * n_vib);
}

TEST(VibrationalStencilCount,
     LanczosAnalyticHvpUsesExactActionsWithoutForceProbes)
{
    constexpr int kAtoms = 10;
    constexpr int kDof = 3 * kAtoms;
    Eigen::VectorXd center = Eigen::VectorXd::Zero(kDof);
    for (int i = 0; i < kAtoms; ++i) {
        center(3 * i) = 1.5 * i;
        center(3 * i + 1) = 0.2 * (i % 3);
        center(3 * i + 2) = 0.1 * (i % 2);
    }
    const Eigen::VectorXd m = Eigen::VectorXd::Ones(kAtoms);
    const Eigen::MatrixXd basis = gpr::optim::vibrationalComplement(center, m);
    ASSERT_EQ(basis.rows(), kDof);
    const Eigen::Index n_vib = basis.cols();
    ASSERT_EQ(n_vib, kDof - 6);

    Eigen::VectorXd diag_vib(n_vib);
    diag_vib(0) = -1.5;
    for (Eigen::Index i = 1; i < n_vib; ++i)
        diag_vib(i) = 2.0 + 0.15 * static_cast<double>(i);
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    const Eigen::VectorXd u0 = basis.col(0).normalized();
    const Eigen::VectorXd g0 = Eigen::VectorXd::Zero(kDof);

    int force_calls = 0;
    int hvp_calls = 0;
    const auto grad_fn = [&](const Eigen::VectorXd& x) {
        ++force_calls;
        return Eigen::VectorXd(H * (x - center));
    };
    const gpr::neb::NEBHvpOracle hvp_oracle =
        [&](const Eigen::VectorXd&, const Eigen::VectorXd& dir) {
            ++hvp_calls;
            return Eigen::VectorXd(H * dir);
        };

    const auto measured = gpr::neb::detail::measureLanczosIndex(
        center, m, kStep, kMove, grad_fn, &g0, nullptr, nullptr, nullptr, false,
        false, &hvp_oracle);
    ASSERT_TRUE(measured.measurement.measured) << measured.measurement.reason;
    EXPECT_TRUE(measured.measurement.pass);
    EXPECT_EQ(measured.measurement.negative, 1);
    EXPECT_EQ(measured.measurement.unresolved, 0);
    EXPECT_EQ(force_calls, 0);
    EXPECT_GT(hvp_calls, 0);
    EXPECT_EQ(measured.measurement.force_calls, hvp_calls);
    EXPECT_LT(hvp_calls, 2 * n_vib);
    ASSERT_GE(measured.measurement.curvatures.size(), 1);
    EXPECT_NEAR(measured.measurement.curvatures(0), -1.5, 1.0e-8);

    // decideVibrationalIndex with Lanczos and analytic HVP uses zero force
    // probes when the center gradient is supplied.
    int decide_force_calls = 0;
    int decide_hvp_calls = 0;
    gpr::neb::NEBOracle decide_oracle = [&](const Eigen::VectorXd& x) {
        ++decide_force_calls;
        const Eigen::VectorXd dx = x - center;
        const Eigen::VectorXd g = H * dx;
        return std::pair<double, Eigen::VectorXd>{0.5 * dx.dot(g), g};
    };
    gpr::neb::NEBHvpOracle decide_hvp =
        [&](const Eigen::VectorXd&, const Eigen::VectorXd& dir) {
            ++decide_hvp_calls;
            return Eigen::VectorXd(H * dir);
        };
    gpr::AtomsConfiguration atoms = frameOf(m);
    const auto decision = gpr::neb::decideVibrationalIndex(
        center, g0, &atoms, nullptr, std::numeric_limits<double>::quiet_NaN(),
        1.0e-6, kMove, kStep, &decide_oracle, nullptr, 0,
        gpr::optim::VibrationalStencil::Lanczos, &decide_hvp);
    ASSERT_TRUE(decision.checked);
    EXPECT_TRUE(decision.accept);
    EXPECT_EQ(decision.negative, 1);
    EXPECT_EQ(decide_force_calls, 0);
    EXPECT_GT(decide_hvp_calls, 0);
    EXPECT_EQ(decision.true_calls, decide_hvp_calls);

    // certifyForceStoppedNeb with config.hvp_oracle uses zero force probes.
    int cert_force_calls = 0;
    int cert_hvp_calls = 0;
    gpr::neb::NEBOracle cert_oracle = [&](const Eigen::VectorXd& x) {
        ++cert_force_calls;
        const Eigen::VectorXd dx = x - center;
        const Eigen::VectorXd g = H * dx;
        return std::pair<double, Eigen::VectorXd>{0.5 * dx.dot(g), g};
    };
    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.saddle_stage_follows = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = kStep;
    config.vibrational_stencil = gpr::optim::VibrationalStencil::Lanczos;
    config.has_hvp_oracle = []() { return true; };
    config.hvp_oracle = [&](const Eigen::VectorXd&,
                            const Eigen::VectorXd& dir) {
        ++cert_hvp_calls;
        return Eigen::VectorXd(H * dir);
    };

    const Eigen::VectorXd shift = 0.5 * u0;
    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path = std::make_unique<gpr::neb::NEBPath>(center - shift,
                                                      center + shift, 1);
    result.path->image(0).energy = -0.2;
    result.path->image(0).gradient = g0;
    result.path->image(0).evaluated = true;
    result.path->image(1).energy = 0.0;
    result.path->image(1).gradient = g0;
    result.path->image(1).evaluated = true;
    result.path->image(2).energy = -0.2;
    result.path->image(2).gradient = g0;
    result.path->image(2).evaluated = true;

    gpr::neb::certifyForceStoppedNeb(result, cert_oracle, config, &atoms);
    EXPECT_TRUE(result.converged);
    EXPECT_TRUE(result.force_stop_certified);
    EXPECT_EQ(result.index_negative, 1);
    EXPECT_EQ(result.index_unresolved, 0);
    EXPECT_EQ(cert_force_calls, 0);
    EXPECT_GT(cert_hvp_calls, 0);
    EXPECT_EQ(result.force_stop_certificate_calls, cert_hvp_calls);
    ASSERT_EQ(result.force_stop_modes.rows(), kDof);
    ASSERT_GE(result.force_stop_modes.cols(), 1);
    EXPECT_GT(std::abs(result.force_stop_modes.col(0).dot(u0)), 0.999);
}

TEST(VibrationalStencilCountTest, LanczosBatchedSurfaceAndBatchedHvpParity)
{
    constexpr Eigen::Index kAtoms = 12;
    constexpr Eigen::Index kDof = 3 * kAtoms;
    constexpr double kStep = 1.0e-3;
    constexpr double kMove = 0.05;

    Eigen::VectorXd center(kDof);
    for (Eigen::Index i = 0; i < kAtoms; ++i) {
        const double a = 0.61 * static_cast<double>(i);
        center(3 * i) = 1.3 * std::cos(a) + 0.25 * static_cast<double>(i % 4);
        center(3 * i + 1) =
            1.3 * std::sin(a) + 0.31 * static_cast<double>((i + 1) % 3);
        center(3 * i + 2) = 0.85 * static_cast<double>(i / 3);
    }
    const Eigen::VectorXd m = Eigen::VectorXd::Ones(kAtoms);
    const Eigen::MatrixXd basis = gpr::optim::vibrationalComplement(center, m);
    ASSERT_EQ(basis.rows(), kDof);
    const Eigen::Index n_vib = basis.cols();
    ASSERT_EQ(n_vib, kDof - 6);

    Eigen::VectorXd diag_vib(n_vib);
    diag_vib(0) = -1.75;
    for (Eigen::Index i = 1; i < n_vib; ++i)
        diag_vib(i) = 1.8 + 0.12 * static_cast<double>(i);
    const Eigen::MatrixXd H = basis * diag_vib.asDiagonal() * basis.transpose();
    const Eigen::VectorXd u0 = basis.col(0).normalized();
    const Eigen::VectorXd g0 = Eigen::VectorXd::Zero(kDof);

    // 1. Batched finite-difference surface callback receives multi-point
    //    batches (2 * block probes per Lanczos block step) and matches the
    //    unbatched eigenvalues, mode, and evaluation count.
    int single_calls = 0;
    const auto grad_single = [&](const Eigen::VectorXd& x) {
        ++single_calls;
        return Eigen::VectorXd(H * (x - center));
    };
    const auto unbatched = gpr::neb::detail::measureLanczosIndex(
        center, m, kStep, kMove, grad_single, &g0);
    ASSERT_TRUE(unbatched.measurement.measured)
        << unbatched.measurement.reason;

    int fallback_calls = 0;
    int batch_invocations = 0;
    Eigen::Index max_batch_size = 0;
    int batched_points = 0;
    const auto grad_fallback = [&](const Eigen::VectorXd& x) {
        ++fallback_calls;
        return Eigen::VectorXd(H * (x - center));
    };
    const gpr::neb::detail::LanczosForceBatchFn grad_batch =
        [&](const Eigen::MatrixXd& points) {
            ++batch_invocations;
            max_batch_size = std::max(max_batch_size, points.cols());
            batched_points += static_cast<int>(points.cols());
            Eigen::MatrixXd grads(points.cols(), kDof);
            for (Eigen::Index k = 0; k < points.cols(); ++k)
                grads.row(k) = (H * (points.col(k) - center)).transpose();
            return grads;
        };
    const auto batched = gpr::neb::detail::measureLanczosIndex(
        center, m, kStep, kMove, grad_fallback, &g0, nullptr, nullptr, nullptr,
        false, false, nullptr, &grad_batch);
    ASSERT_TRUE(batched.measurement.measured) << batched.measurement.reason;
    EXPECT_TRUE(batched.measurement.pass);
    EXPECT_EQ(batched.measurement.negative, 1);
    EXPECT_EQ(fallback_calls, 0);
    EXPECT_GT(batch_invocations, 0);
    EXPECT_GT(max_batch_size, 1);
    EXPECT_EQ(batched_points, single_calls);
    EXPECT_EQ(batched.measurement.force_calls, unbatched.measurement.force_calls);
    ASSERT_GE(batched.measurement.curvatures.size(), 1);
    EXPECT_NEAR(batched.measurement.curvatures(0),
                unbatched.measurement.curvatures(0), 1.0e-10);
    EXPECT_GT(std::abs(batched.modes.col(0).dot(u0)), 0.999);

    // 2. decideVibrationalIndex and certifyForceStoppedNeb route block-Lanczos
    //    probes through NEBBatchOracle in multi-point batches.
    gpr::AtomsConfiguration atoms = frameOf(m);
    int neb_single_calls = 0;
    int neb_batch_calls = 0;
    std::size_t neb_max_batch = 0;
    gpr::neb::NEBOracle neb_oracle = [&](const Eigen::VectorXd& x) {
        ++neb_single_calls;
        const Eigen::VectorXd dx = x - center;
        const Eigen::VectorXd g = H * dx;
        return std::pair<double, Eigen::VectorXd>{0.5 * dx.dot(g), g};
    };
    gpr::neb::NEBBatchOracle neb_batch =
        [&](const std::vector<Eigen::VectorXd>& pts) {
            ++neb_batch_calls;
            neb_max_batch = std::max(neb_max_batch, pts.size());
            std::vector<std::pair<double, Eigen::VectorXd>> out;
            out.reserve(pts.size());
            for (const auto& x: pts) {
                const Eigen::VectorXd dx = x - center;
                const Eigen::VectorXd g = H * dx;
                out.emplace_back(0.5 * dx.dot(g), g);
            }
            return out;
        };
    const auto decision = gpr::neb::decideVibrationalIndex(
        center, g0, &atoms, nullptr, std::numeric_limits<double>::quiet_NaN(),
        1.0e-6, kMove, kStep, &neb_oracle, &neb_batch, 0,
        gpr::optim::VibrationalStencil::Lanczos);
    ASSERT_TRUE(decision.checked);
    EXPECT_TRUE(decision.accept);
    EXPECT_EQ(decision.negative, 1);
    EXPECT_EQ(neb_single_calls, 0);
    EXPECT_GT(neb_batch_calls, 0);
    EXPECT_GT(neb_max_batch, 1u);

    neb_single_calls = 0;
    neb_batch_calls = 0;
    neb_max_batch = 0;
    gpr::neb::GPNEBConfig config;
    config.force_stop_certificate = true;
    config.saddle_stage_follows = false;
    config.conv_tol = 0.05;
    config.ci_stencil_step = kStep;
    config.vibrational_stencil = gpr::optim::VibrationalStencil::Lanczos;
    config.batch_oracle = neb_batch;

    const Eigen::VectorXd shift = 0.5 * u0;
    gpr::neb::GPNEBResult result;
    result.converged = true;
    result.max_energy_image = 1;
    result.path = std::make_unique<gpr::neb::NEBPath>(center - shift,
                                                      center + shift, 1);
    result.path->image(0).energy = -0.2;
    result.path->image(0).gradient = g0;
    result.path->image(0).evaluated = true;
    result.path->image(1).energy = 0.0;
    result.path->image(1).gradient = g0;
    result.path->image(1).evaluated = true;
    result.path->image(2).energy = -0.2;
    result.path->image(2).gradient = g0;
    result.path->image(2).evaluated = true;

    gpr::neb::certifyForceStoppedNeb(result, neb_oracle, config, &atoms);
    EXPECT_TRUE(result.converged);
    EXPECT_TRUE(result.force_stop_certified);
    EXPECT_EQ(result.index_negative, 1);
    EXPECT_EQ(neb_single_calls, 0);
    EXPECT_GT(neb_batch_calls, 0);
    EXPECT_GT(neb_max_batch, 1u);
    EXPECT_GT(result.force_stop_positions.cols(), 1);

    // 3. Batched analytic HVP callback receives multi-direction blocks with
    //    zero force evaluations and exact eigenvalue parity.
    int hvp_batch_calls = 0;
    Eigen::Index max_hvp_dirs = 0;
    int total_hvp_dirs = 0;
    int zero_force_calls = 0;
    gpr::neb::NEBOracle zero_oracle = [&](const Eigen::VectorXd& x) {
        ++zero_force_calls;
        const Eigen::VectorXd dx = x - center;
        const Eigen::VectorXd g = H * dx;
        return std::pair<double, Eigen::VectorXd>{0.5 * dx.dot(g), g};
    };
    gpr::neb::NEBHvpBatchOracle hvp_batch =
        [&](const Eigen::VectorXd&, const Eigen::MatrixXd& dirs) {
            ++hvp_batch_calls;
            max_hvp_dirs = std::max(max_hvp_dirs, dirs.cols());
            total_hvp_dirs += static_cast<int>(dirs.cols());
            return Eigen::MatrixXd(H * dirs);
        };
    gpr::neb::GPNEBConfig hvp_cfg;
    hvp_cfg.force_stop_certificate = true;
    hvp_cfg.saddle_stage_follows = false;
    hvp_cfg.conv_tol = 0.05;
    hvp_cfg.ci_stencil_step = kStep;
    hvp_cfg.vibrational_stencil = gpr::optim::VibrationalStencil::Lanczos;
    hvp_cfg.has_hvp_oracle = []() { return true; };
    hvp_cfg.hvp_batch_oracle = hvp_batch;

    gpr::neb::GPNEBResult hvp_result;
    hvp_result.converged = true;
    hvp_result.max_energy_image = 1;
    hvp_result.path = std::make_unique<gpr::neb::NEBPath>(center - shift,
                                                          center + shift, 1);
    hvp_result.path->image(0).energy = -0.2;
    hvp_result.path->image(0).gradient = g0;
    hvp_result.path->image(0).evaluated = true;
    hvp_result.path->image(1).energy = 0.0;
    hvp_result.path->image(1).gradient = g0;
    hvp_result.path->image(1).evaluated = true;
    hvp_result.path->image(2).energy = -0.2;
    hvp_result.path->image(2).gradient = g0;
    hvp_result.path->image(2).evaluated = true;

    gpr::neb::certifyForceStoppedNeb(hvp_result, zero_oracle, hvp_cfg, &atoms);
    EXPECT_TRUE(hvp_result.converged);
    EXPECT_TRUE(hvp_result.force_stop_certified);
    EXPECT_EQ(hvp_result.index_negative, 1);
    EXPECT_EQ(zero_force_calls, 0);
    EXPECT_GT(hvp_batch_calls, 0);
    EXPECT_GT(max_hvp_dirs, 1);
    EXPECT_EQ(hvp_result.force_stop_certificate_calls, total_hvp_dirs);
    ASSERT_GE(hvp_result.force_stop_modes.cols(), 1);
    EXPECT_GT(std::abs(hvp_result.force_stop_modes.col(0).dot(u0)), 0.999);
}
