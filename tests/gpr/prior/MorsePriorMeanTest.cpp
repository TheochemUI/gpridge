// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>

#include "../../../gpr/prior/MorsePriorMean.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {
namespace {

gpr::AtomsConfiguration make_h2_config()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type(0, 0) = 0;
    cfg.atoms_mov.type(0, 1) = 0;
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs(0, 0) = 1;
    cfg.atomicNrs(0, 1) = 1;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

gpr::AtomsConfiguration make_unknown_dimer_config()
{
    gpr::AtomsConfiguration cfg = make_h2_config();
    cfg.atomicNrs.setZero();
    return cfg;
}

Eigen::RowVectorXd h2_positions(double distance_angstrom)
{
    Eigen::RowVectorXd positions(6);
    positions << 0.0, 0.0, 0.0, distance_angstrom, 0.0, 0.0;
    return positions;
}

gpr::Observation make_observation(const Eigen::RowVectorXd& positions,
                                  double energy,
                                  const Eigen::RowVectorXd& gradient)
{
    gpr::Observation obs;
    obs.R.resize(1, positions.cols());
    obs.R.row(0) = positions;
    obs.E.resize(1, 1);
    obs.E(0, 0) = energy;
    obs.G.resize(1, gradient.cols());
    obs.G.row(0) = gradient;
    return obs;
}

}  // namespace

TEST(MorsePriorMean, EquilibriumIsZeroAndChemicalScale)
{
    const gpr::priors::MorsePriorMean prior(make_h2_config());
    const double r_e = gpr::priors::MorsePriorMean::equilibriumBondLength(1, 1);
    EXPECT_NEAR(r_e, 0.62, 1e-12);

    const auto at_eq = prior.evaluate(h2_positions(r_e));
    EXPECT_NEAR(at_eq.energy, 0.0, 1e-12);
    EXPECT_NEAR(at_eq.gradient.norm(), 0.0, 1e-8);

    // Compressed H-H is eV, not the nuclear keV ZBL wall.
    const double compressed = prior.evaluate(h2_positions(0.40)).energy;
    EXPECT_GT(compressed, 0.1);
    EXPECT_LT(compressed, 20.0);

    // Beyond 1.5 r_e the pair is switched off: no long-range collapse.
    const double separated = prior.evaluate(h2_positions(3.0)).energy;
    EXPECT_EQ(separated, 0.0);
}

TEST(MorsePriorMean, CartesianGradientMatchesCentralDifference)
{
    const gpr::priors::MorsePriorMean prior(make_h2_config());
    const double h = std::cbrt(std::numeric_limits<double>::epsilon());
    const double r_e = gpr::priors::MorsePriorMean::equilibriumBondLength(1, 1);
    for (const double distance: {0.45, r_e + 0.05, 1.30 * r_e}) {
        Eigen::RowVectorXd positions = h2_positions(distance);
        const auto analytic = prior.evaluate(positions);

        Eigen::RowVectorXd right = positions;
        Eigen::RowVectorXd left = positions;
        right(3) += h;
        left(3) -= h;
        const double finite_difference =
            (prior.evaluate(right).energy - prior.evaluate(left).energy) /
            (2.0 * h);

        EXPECT_NEAR(analytic.gradient(3), finite_difference,
                    std::max(1.0e-6, std::abs(finite_difference) * 1.0e-5));
        EXPECT_NEAR(analytic.gradient(0), -analytic.gradient(3),
                    std::abs(analytic.gradient(3)) * 1.0e-12);
    }
}

TEST(MorsePriorMean, TargetSubtractAndPredictionRestoreRoundTrips)
{
    const gpr::priors::MorsePriorMean prior(make_h2_config());
    const Eigen::RowVectorXd positions = h2_positions(0.50);
    Eigen::RowVectorXd gradient(6);
    gradient << 0.3, 0.2, 0.1, -0.3, -0.2, -0.1;
    const gpr::Observation raw = make_observation(positions, 4.2, gradient);

    Eigen::VectorXd target(7);
    target(0) = raw.E(0, 0);
    target.tail(6) = raw.G.row(0).transpose();
    prior.subtractFromTargets(raw.R, 1, target);

    gpr::Observation residual = raw;
    residual.E(0, 0) = target(0);
    residual.G.row(0) = target.tail(6).transpose();
    prior.addToObservation(residual);

    EXPECT_NEAR(residual.E(0, 0), raw.E(0, 0), std::abs(raw.E(0, 0)) * 1.0e-12);
    EXPECT_TRUE(residual.G.isApprox(raw.G, raw.G.norm() * 1.0e-12));
}

TEST(MorsePriorMean, UnknownAtomicNumbersDoNotContribute)
{
    const gpr::priors::MorsePriorMean prior(make_unknown_dimer_config());
    const auto evaluation = prior.evaluate(h2_positions(0.74));
    EXPECT_FALSE(prior.active());
    EXPECT_EQ(evaluation.energy, 0.0);
    EXPECT_TRUE(evaluation.gradient.isZero(0.0));
}

}  // namespace tests
}  // namespace gpr
