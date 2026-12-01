// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

// calculatePotential writes every geometry energy into one row, then adds
// the prior. A column check drops that prior for more than one geometry
// while a single geometry, where the two shapes coincide, still receives it.
TEST(MorsePriorMean, RestoresPriorOnABatchEnergyRow)
{
    const gpr::priors::MorsePriorMean prior(make_h2_config());
    gpr::Observation batch;
    batch.R.resize(2, 6);
    batch.R.row(0) = h2_positions(0.40);
    batch.R.row(1) = h2_positions(0.50);
    batch.E = gpr::FieldMatrixd::Zero(1, 2);
    batch.G = gpr::FieldMatrixd::Zero(2, 6);

    prior.addToObservation(batch);

    const auto first = prior.evaluate(batch.R.row(0));
    const auto second = prior.evaluate(batch.R.row(1));
    ASSERT_GT(first.energy, 0.1);
    ASSERT_GT(second.energy, 0.1);
    EXPECT_NEAR(batch.E(0, 0), first.energy, std::abs(first.energy) * 1.0e-12);
    EXPECT_NEAR(batch.E(0, 1), second.energy,
                std::abs(second.energy) * 1.0e-12);
    EXPECT_TRUE(batch.G.row(0).isApprox(first.gradient,
                                        first.gradient.norm() * 1.0e-12));
    EXPECT_TRUE(batch.G.row(1).isApprox(second.gradient,
                                        second.gradient.norm() * 1.0e-12));
}

TEST(MorsePriorMean, UnknownAtomicNumbersDoNotContribute)
{
    const gpr::priors::MorsePriorMean prior(make_unknown_dimer_config());
    const auto evaluation = prior.evaluate(h2_positions(0.74));
    EXPECT_FALSE(prior.active());
    EXPECT_EQ(evaluation.energy, 0.0);
    EXPECT_TRUE(evaluation.gradient.isZero(0.0));
}

// A band of the two moving Si atoms of a three-atom periodic frame. Moving
// atom 0 bonds to moving atom 1 directly and to fixed atom 2 across the
// boundary of the 10 A box, both at 2.5 A. The prior evaluates the 6 band
// coordinates, counts both bonds, and its gradient and Hessian action are
// the derivatives of that energy.
TEST(MorsePriorMean, FrozenShellBandUsesFixedAtomsAndMinimumImage)
{
    gpr::AtomsConfiguration cfg;
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs << 14, 14, 14;
    cfg.is_frozen.resize(1, 3);
    cfg.is_frozen(0, 0) = MOVING_ATOM;
    cfg.is_frozen(0, 1) = MOVING_ATOM;
    cfg.is_frozen(0, 2) = FROZEN_ATOM;
    cfg.positions.resize(1, 9);
    cfg.positions << 0.5, 5.0, 5.0, 3.0, 5.0, 5.0, 8.0, 5.0, 5.0;
    cfg.cell[0] = cfg.cell[4] = cfg.cell[8] = 10.0;
    const gpr::priors::MorsePriorMean prior(cfg);
    ASSERT_TRUE(prior.active());

    gpr::AtomsConfiguration dimer;
    dimer.atomicNrs.resize(1, 2);
    dimer.atomicNrs << 14, 14;
    const double bond =
        gpr::priors::MorsePriorMean(dimer)
            .evaluate(Eigen::RowVectorXd(
                (Eigen::RowVectorXd(6) << 0, 0, 0, 2.5, 0, 0).finished()))
            .energy;
    ASSERT_GT(bond, 0.0);

    Eigen::RowVectorXd band(6);
    band << 0.5, 5.0, 5.0, 3.0, 5.0, 5.0;
    const auto at = prior.evaluate(band);
    EXPECT_NEAR(at.energy, 2.0 * bond, 1e-12);
    ASSERT_EQ(at.gradient.size(), 6);

    const double h = 1e-6;
    for (Eigen::Index k = 0; k < 6; ++k) {
        Eigen::RowVectorXd plus = band, minus = band;
        plus(k) += h;
        minus(k) -= h;
        EXPECT_NEAR(at.gradient(k),
                    (prior.energy(plus) - prior.energy(minus)) / (2.0 * h),
                    1e-6);
    }
    Eigen::MatrixXd direction(6, 1);
    direction << 0.3, -0.2, 0.1, -0.4, 0.25, 0.05;
    const Eigen::MatrixXd action =
        gpr::priors::MorsePriorMean::applyHessianPairs(prior.hessianPairs(band),
                                                       direction);
    const Eigen::RowVectorXd step = direction.col(0).transpose();
    const Eigen::RowVectorXd fd =
        (prior.evaluate(Eigen::RowVectorXd(band + h * step)).gradient -
         prior.evaluate(Eigen::RowVectorXd(band - h * step)).gradient) /
        (2.0 * h);
    EXPECT_LT((action.col(0).transpose() - fd).norm(), 1e-5);
}

}  // namespace tests
}  // namespace gpr
