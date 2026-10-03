// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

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
    const std::vector<double> forces = tersoffForces(parameters, atoms, 1e-5);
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
