// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// UA-Dimer through Dimer::rotateForce (Yu and Wang,
// DOI 10.48550/arxiv.2605.24401). The rotational force is what steers the
// dimer, so these go through the real method rather than the projection
// helper: the classical result must be untouched by default, a uniform
// variance must reproduce it, and an anisotropic one must actually change it.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/dimer/Dimer.h"

namespace {

gpr::Coord makeGradients(gpr::Index_t d)
{
    gpr::Coord g(2, d);
    for (gpr::Index_t j = 0; j < d; ++j) {
        g(0, j) = 0.15 * static_cast<double>(j + 1) - 0.4;
        g(1, j) = -0.22 * static_cast<double>(j + 1) + 0.3;
    }
    return g;
}

gpr::Coord makeUnitAxis(gpr::Index_t d)
{
    gpr::Coord o(1, d);
    double norm = 0.0;
    for (gpr::Index_t j = 0; j < d; ++j) {
        o(0, j) = std::sin(0.7 * static_cast<double>(j + 1));
        norm += o(0, j) * o(0, j);
    }
    norm = std::sqrt(norm);
    for (gpr::Index_t j = 0; j < d; ++j)
        o(0, j) /= norm;
    return o;
}

/// rotateForce divides by the separation, so it has to be a real value;
/// the comparisons below are all relative, so the choice only sets scale.
constexpr double kDimerSeparation = 0.01;

}  // namespace

TEST(DimerUncertaintyAware, DefaultRotationIsUnchanged)
{
    const gpr::Index_t d = 6;
    dimer::Dimer dimer(kDimerSeparation);
    EXPECT_FALSE(dimer.hasForceVariance());

    const gpr::Coord g = makeGradients(d);
    const gpr::Coord axis = makeUnitAxis(d);
    gpr::Coord before, after;
    dimer.rotateForce(g, axis, before);

    // An all-zero variance carries no information and must not switch the
    // anisotropic branch on.
    dimer.setForceVariance(Eigen::VectorXd::Zero(d));
    EXPECT_FALSE(dimer.hasForceVariance());
    dimer.rotateForce(g, axis, after);
    for (gpr::Index_t j = 0; j < d; ++j) {
        EXPECT_EQ(after(0, j), before(0, j)) << "component " << j;
    }
}

TEST(DimerUncertaintyAware, UniformVarianceReproducesTheClassicalRotation)
{
    const gpr::Index_t d = 6;
    dimer::Dimer dimer(kDimerSeparation);
    const gpr::Coord g = makeGradients(d);
    const gpr::Coord axis = makeUnitAxis(d);
    gpr::Coord classical, uniform;
    dimer.rotateForce(g, axis, classical);

    dimer.setForceVariance(Eigen::VectorXd::Constant(d, 0.25));
    ASSERT_TRUE(dimer.hasForceVariance());
    dimer.rotateForce(g, axis, uniform);
    for (gpr::Index_t j = 0; j < d; ++j) {
        EXPECT_NEAR(uniform(0, j), classical(0, j), 1e-12) << "component " << j;
    }
}

TEST(DimerUncertaintyAware, AnisotropicVarianceChangesTheRotation)
{
    const gpr::Index_t d = 6;
    dimer::Dimer dimer(kDimerSeparation);
    const gpr::Coord g = makeGradients(d);
    const gpr::Coord axis = makeUnitAxis(d);
    gpr::Coord classical, aware;
    dimer.rotateForce(g, axis, classical);

    Eigen::VectorXd variance(d);
    variance << 1.0, 1e-3, 1e2, 1.0, 1e-2, 5.0;
    dimer.setForceVariance(variance);
    dimer.rotateForce(g, axis, aware);

    double diff = 0.0, scale = 0.0;
    for (gpr::Index_t j = 0; j < d; ++j) {
        diff +=
            (aware(0, j) - classical(0, j)) * (aware(0, j) - classical(0, j));
        scale += classical(0, j) * classical(0, j);
    }
    EXPECT_GT(std::sqrt(diff / scale), 1e-3)
        << "anisotropy must steer the rotation";

    // Clearing restores the classical rotation bit for bit.
    dimer.clearForceVariance();
    gpr::Coord restored;
    dimer.rotateForce(g, axis, restored);
    for (gpr::Index_t j = 0; j < d; ++j) {
        EXPECT_EQ(restored(0, j), classical(0, j)) << "component " << j;
    }
}

TEST(DimerUncertaintyAware, MismatchedVarianceLengthIsIgnored)
{
    const gpr::Index_t d = 6;
    dimer::Dimer dimer(kDimerSeparation);
    const gpr::Coord g = makeGradients(d);
    const gpr::Coord axis = makeUnitAxis(d);
    gpr::Coord classical, after;
    dimer.rotateForce(g, axis, classical);

    dimer.setForceVariance(Eigen::VectorXd::Constant(d + 3, 1.0));
    dimer.rotateForce(g, axis, after);
    for (gpr::Index_t j = 0; j < d; ++j) {
        EXPECT_EQ(after(0, j), classical(0, j)) << "component " << j;
    }
}
