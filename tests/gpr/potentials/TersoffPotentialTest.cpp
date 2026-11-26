// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "gpr/potentials/TersoffPotential.h"

namespace {

using gpr::potentials::munetohTersoffParameters;
using gpr::potentials::TersoffAtoms;
using gpr::potentials::TersoffElement;
using gpr::potentials::tersoffEnergy;
using gpr::potentials::tersoffForces;
using gpr::potentials::TersoffParameters;

TersoffAtoms dimer(double distance)
{
    TersoffAtoms atoms;
    atoms.elements = {TersoffElement::Silicon, TersoffElement::Oxygen};
    atoms.positions = {0.0, 0.0, 0.0, distance, 0.0, 0.0};
    return atoms;
}

double pairEnergy(double distance, double A, double B, double lambda1,
                  double lambda2)
{
    return A * std::exp(-lambda1 * distance) -
           B * std::exp(-lambda2 * distance);
}

}  // namespace

TEST(TersoffPotential, DimerMatchesClosedPair)
{
    const TersoffParameters parameters = munetohTersoffParameters();
    const double distance = 1.6;
    const double expected = pairEnergy(
        distance, parameters.silicon_oxygen.A, parameters.silicon_oxygen.B,
        parameters.silicon_oxygen.lambda1, parameters.silicon_oxygen.lambda2);
    EXPECT_NEAR(tersoffEnergy(parameters, dimer(distance)), expected, 1e-9);
}

TEST(TersoffPotential, SeparatedPairIsZero)
{
    const TersoffParameters parameters = munetohTersoffParameters();
    EXPECT_DOUBLE_EQ(tersoffEnergy(parameters, dimer(5.0)), 0.0);
}

TEST(TersoffPotential, TrimerBondOrderChangesThePairSum)
{
    const TersoffParameters parameters = munetohTersoffParameters();
    TersoffAtoms atoms;
    atoms.elements = {TersoffElement::Silicon, TersoffElement::Oxygen,
                      TersoffElement::Silicon};
    atoms.positions = {0.0, 0.0, 0.0, 1.6, 0.0, 0.0, 1.6, 1.5, 0.0};

    const double with_angles = tersoffEnergy(parameters, atoms);
    TersoffParameters bare = parameters;
    bare.silicon.beta = 0.0;
    bare.oxygen.beta = 0.0;
    const double pairs_only = tersoffEnergy(bare, atoms);
    EXPECT_GT(std::abs(with_angles - pairs_only), 1e-3);
    EXPECT_TRUE(std::isfinite(with_angles));
}

TEST(TersoffPotential, ForcesMatchEnergyDifference)
{
    const TersoffParameters parameters = munetohTersoffParameters();
    TersoffAtoms atoms = dimer(1.6);
    const std::vector<double> forces = tersoffForces(parameters, atoms);
    const double step = 1e-4;
    atoms.positions[3] += step;
    const double ahead = tersoffEnergy(parameters, atoms);
    atoms.positions[3] -= 2.0 * step;
    const double behind = tersoffEnergy(parameters, atoms);
    const double directional = -(ahead - behind) / (2.0 * step);
    EXPECT_NEAR(forces[3], directional, 1e-4);
    EXPECT_NEAR(forces[0], -forces[3], 1e-8);
    EXPECT_NEAR(forces[1], 0.0, 1e-8);
    EXPECT_NEAR(forces[4], 0.0, 1e-8);
}

namespace {

// Six atoms inside both Si-Si and Si-O cutoffs, with angles away from the
// clamp, so every bond, angle and cutoff-switching term contributes.
TersoffAtoms cluster()
{
    TersoffAtoms atoms;
    atoms.elements = {TersoffElement::Silicon, TersoffElement::Oxygen,
                      TersoffElement::Silicon, TersoffElement::Oxygen,
                      TersoffElement::Silicon, TersoffElement::Oxygen};
    atoms.positions = {0.00, 0.00, 0.00, 1.62, 0.11, -0.05, 2.71, 1.34,  0.20,
                       0.35, 1.58, 0.12, 1.48, 2.51, 0.93,  2.05, -0.21, 1.37};
    return atoms;
}

// Central difference of the energy at step h, the independent check.
double energyDifference(const TersoffParameters& parameters, TersoffAtoms atoms,
                        std::size_t coordinate, double h)
{
    atoms.positions[coordinate] += h;
    const double ahead = tersoffEnergy(parameters, atoms);
    atoms.positions[coordinate] -= 2.0 * h;
    const double behind = tersoffEnergy(parameters, atoms);
    return -(ahead - behind) / (2.0 * h);
}

}  // namespace

TEST(TersoffPotential, ClusterForcesMatchRichardsonEnergyDifference)
{
    const TersoffParameters parameters = munetohTersoffParameters();
    const TersoffAtoms atoms = cluster();
    const std::vector<double> forces = tersoffForces(parameters, atoms);
    double scale = 0.0;
    for (double f: forces)
        scale = std::max(scale, std::abs(f));
    ASSERT_GT(scale, 1.0);
    for (std::size_t c = 0; c < forces.size(); ++c) {
        const double h = 1e-3;
        const double coarse = energyDifference(parameters, atoms, c, h);
        const double fine = energyDifference(parameters, atoms, c, 0.5 * h);
        // Richardson removes the h^2 term; h^4 and roundoff stay below 1e-8.
        const double extrapolated = (4.0 * fine - coarse) / 3.0;
        EXPECT_NEAR(forces[c], extrapolated, 1e-8 * scale)
            << "coordinate " << c;
    }
}

TEST(TersoffPotential, ExactForcesConserveMomentum)
{
    // A translation leaves the energy unchanged, so the exact forces sum to
    // zero up to the rounding of the force accumulation. Central differences
    // of the energy at the former 1e-5 step carry eps |E| / h ~ 1e-9
    // independent errors per coordinate and fail this bound.
    const TersoffParameters parameters = munetohTersoffParameters();
    const TersoffAtoms atoms = cluster();
    const std::vector<double> forces = tersoffForces(parameters, atoms);
    double scale = 0.0;
    for (double f: forces)
        scale = std::max(scale, std::abs(f));
    for (int c = 0; c < 3; ++c) {
        double total = 0.0;
        for (std::size_t a = 0; a < atoms.elements.size(); ++a)
            total += forces[3 * a + static_cast<std::size_t>(c)];
        EXPECT_LE(std::abs(total), 1e-13 * scale) << "component " << c;
    }
}
