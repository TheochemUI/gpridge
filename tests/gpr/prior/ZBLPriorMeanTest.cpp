// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../gpr/prior/ZBLPriorMean.h"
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

gpr::FieldMatrixd seeded_gradient(Eigen::Index rows, Eigen::Index cols)
{
    gpr::FieldMatrixd gradient(rows, cols);
    for (Eigen::Index row = 0; row < rows; ++row) {
        for (Eigen::Index col = 0; col < cols; ++col) {
            gradient(row, col) = 0.17 * static_cast<double>(row + 1) -
                                 0.05 * static_cast<double>(col + 1);
        }
    }
    return gradient;
}

void expect_seed_plus_prior(double got, double seed, double prior_energy)
{
    EXPECT_NEAR(got, seed + prior_energy, 1.0e-8);
    // Assignment would leave the prior alone and drop the seed.
    EXPECT_GT(std::abs(got - prior_energy), 0.5 * std::abs(seed));
}

void expect_seed_plus_gradient(const gpr::FieldMatrixd& got, Eigen::Index row,
                               const gpr::FieldMatrixd& seed,
                               const Eigen::RowVectorXd& prior_gradient)
{
    const Eigen::RowVectorXd expected = seed.row(row) + prior_gradient;
    EXPECT_LT((got.row(row) - expected).norm(), 1.0e-8);
    EXPECT_GT((got.row(row) - prior_gradient).norm(),
              0.5 * seed.row(row).norm());
}

}  // namespace

// The onset radius is the outer switch edge: the mean is exactly zero at
// and above it and positive just below. Unknown numbers have no onset.
TEST(ZBLPriorMean, RepulsionOnsetRadiusIsTheSwitchEdge)
{
    const double onset = gpr::priors::ZBLPriorMean::repulsionOnsetRadius(1, 1);
    EXPECT_NEAR(onset, 0.75 * 0.62, 1e-12);
    EXPECT_NEAR(gpr::priors::ZBLPriorMean::repulsionOnsetRadius(6, 8),
                0.75 * (0.76 + 0.66), 1e-12);
    EXPECT_DOUBLE_EQ(gpr::priors::ZBLPriorMean::repulsionOnsetRadius(0, 8),
                     0.0);
    const gpr::priors::ZBLPriorMean mean(make_h2_config());
    EXPECT_DOUBLE_EQ(mean.energy(h2_positions(onset)), 0.0);
    EXPECT_DOUBLE_EQ(mean.energy(h2_positions(onset + 1e-9)), 0.0);
    EXPECT_GT(mean.energy(h2_positions(onset - 1e-3)), 0.0);
}

// H-H covalent sum 0.62 A: the switch is one below 0.341, zero above
// 0.465, so the mean walls off compression and is inert on bonding.
TEST(ZBLPriorMean, SwitchedPairEnergyWallsCompressionOnly)
{
    const gpr::priors::ZBLPriorMean prior(make_h2_config());
    const double compressed_energy = prior.evaluate(h2_positions(0.25)).energy;
    const double switch_energy = prior.evaluate(h2_positions(0.40)).energy;
    const double covalent_energy = prior.evaluate(h2_positions(0.74)).energy;
    const double separated_energy = prior.evaluate(h2_positions(3.0)).energy;

    EXPECT_GT(compressed_energy, switch_energy);
    EXPECT_GT(switch_energy, 0.0);
    EXPECT_EQ(covalent_energy, 0.0);
    EXPECT_EQ(separated_energy, 0.0);
}

TEST(ZBLPriorMean, CartesianGradientMatchesCentralDifference)
{
    const gpr::priors::ZBLPriorMean prior(make_h2_config());
    const double h = std::cbrt(std::numeric_limits<double>::epsilon());
    // 0.30 is in the full-ZBL region, 0.40 inside the switch (tests the
    // dS*V product term).
    for (const double distance: {0.30, 0.40}) {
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
                    std::abs(finite_difference) * 1.0e-6);
        EXPECT_NEAR(analytic.gradient(0), -analytic.gradient(3),
                    std::abs(analytic.gradient(3)) * 1.0e-12);
    }
}

TEST(ZBLPriorMean, TargetSubtractAndPredictionRestoreRoundTrips)
{
    const gpr::priors::ZBLPriorMean prior(make_h2_config());
    const Eigen::RowVectorXd positions = h2_positions(0.40);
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

    ASSERT_EQ(residual.R.rows(), raw.R.rows());
    ASSERT_EQ(residual.R.cols(), raw.R.cols());
    ASSERT_EQ(residual.E.rows(), raw.E.rows());
    ASSERT_EQ(residual.G.cols(), raw.G.cols());
    EXPECT_TRUE(residual.R.isApprox(raw.R, 0.0));
    EXPECT_NEAR(residual.E(0, 0), raw.E(0, 0), std::abs(raw.E(0, 0)) * 1.0e-12);
    EXPECT_TRUE(residual.G.isApprox(raw.G, raw.G.norm() * 1.0e-12));
}

// calculatePotential writes every geometry energy into one row, then adds
// the prior. A column check drops that prior for more than one geometry
// while a single geometry, where the two shapes coincide, still receives it.
// The seeds are nonzero so replacing += with = drops them.
TEST(ZBLPriorMean, RestoresPriorOnABatchEnergyRow)
{
    const gpr::priors::ZBLPriorMean prior(make_h2_config());
    gpr::Observation batch;
    batch.R.resize(2, 6);
    batch.R.row(0) = h2_positions(0.30);
    batch.R.row(1) = h2_positions(0.40);
    batch.E = gpr::FieldMatrixd::Zero(1, 2);
    batch.E(0, 0) = 0.75;
    batch.E(0, 1) = -1.25;
    batch.G = seeded_gradient(2, 6);
    const gpr::FieldMatrixd seed_g = batch.G;

    prior.addToObservation(batch);

    const auto first = prior.evaluate(batch.R.row(0));
    const auto second = prior.evaluate(batch.R.row(1));
    ASSERT_GT(std::abs(first.energy), 0.0);
    ASSERT_GT(std::abs(second.energy), 0.0);
    expect_seed_plus_prior(batch.E(0, 0), 0.75, first.energy);
    expect_seed_plus_prior(batch.E(0, 1), -1.25, second.energy);
    expect_seed_plus_gradient(batch.G, 0, seed_g, first.gradient);
    expect_seed_plus_gradient(batch.G, 1, seed_g, second.gradient);
}

TEST(ZBLPriorMean, RestoresPriorOnABatchEnergyColumn)
{
    const gpr::priors::ZBLPriorMean prior(make_h2_config());
    gpr::Observation batch;
    batch.R.resize(2, 6);
    batch.R.row(0) = h2_positions(0.30);
    batch.R.row(1) = h2_positions(0.40);
    batch.E = gpr::FieldMatrixd::Zero(2, 1);
    batch.E(0, 0) = 0.75;
    batch.E(1, 0) = -1.25;
    batch.G = seeded_gradient(2, 6);
    const gpr::FieldMatrixd seed_g = batch.G;

    prior.addToObservation(batch);

    const auto first = prior.evaluate(batch.R.row(0));
    const auto second = prior.evaluate(batch.R.row(1));
    expect_seed_plus_prior(batch.E(0, 0), 0.75, first.energy);
    expect_seed_plus_prior(batch.E(1, 0), -1.25, second.energy);
    expect_seed_plus_gradient(batch.G, 0, seed_g, first.gradient);
    expect_seed_plus_gradient(batch.G, 1, seed_g, second.gradient);
}

// One geometry is both a column and a row. The column write runs once.
TEST(ZBLPriorMean, AddsPriorToASeededScalarOnce)
{
    const gpr::priors::ZBLPriorMean prior(make_h2_config());
    gpr::Observation obs;
    obs.R.resize(1, 6);
    obs.R.row(0) = h2_positions(0.30);
    obs.E.resize(1, 1);
    obs.E(0, 0) = 0.75;
    obs.G = seeded_gradient(1, 6);
    const gpr::FieldMatrixd seed_g = obs.G;

    prior.addToObservation(obs);

    const auto evaluation = prior.evaluate(obs.R.row(0));
    ASSERT_GT(std::abs(evaluation.energy), 1.0);
    expect_seed_plus_prior(obs.E(0, 0), 0.75, evaluation.energy);
    EXPECT_GT(std::abs(obs.E(0, 0) - (0.75 + 2.0 * evaluation.energy)),
              0.5 * std::abs(evaluation.energy));
    expect_seed_plus_gradient(obs.G, 0, seed_g, evaluation.gradient);
}

// E (2, 3) with two position rows is a column when the gradient matches,
// because the energy check accepts any positive column count: only column
// 0 moves. The guard returns, and both matrices stay at the seed, when
// the gradient is not (N, D). An energy that is neither shape is left
// alone even if G matches.
TEST(ZBLPriorMean, LeavesAMismatchedLayoutUntouched)
{
    const gpr::priors::ZBLPriorMean prior(make_h2_config());
    gpr::Observation wide;
    wide.R.resize(2, 6);
    wide.R.row(0) = h2_positions(0.30);
    wide.R.row(1) = h2_positions(0.40);
    wide.E.resize(2, 3);
    wide.E << 0.75, 0.40, -0.20, -1.25, 1.50, 0.80;
    wide.G = seeded_gradient(2, 6);
    const gpr::FieldMatrixd wide_seed_g = wide.G;

    prior.addToObservation(wide);

    const auto first = prior.evaluate(wide.R.row(0));
    const auto second = prior.evaluate(wide.R.row(1));
    expect_seed_plus_prior(wide.E(0, 0), 0.75, first.energy);
    expect_seed_plus_prior(wide.E(1, 0), -1.25, second.energy);
    EXPECT_DOUBLE_EQ(wide.E(0, 1), 0.40);
    EXPECT_DOUBLE_EQ(wide.E(0, 2), -0.20);
    EXPECT_DOUBLE_EQ(wide.E(1, 1), 1.50);
    EXPECT_DOUBLE_EQ(wide.E(1, 2), 0.80);
    expect_seed_plus_gradient(wide.G, 0, wide_seed_g, first.gradient);
    expect_seed_plus_gradient(wide.G, 1, wide_seed_g, second.gradient);

    gpr::Observation guarded = wide;
    guarded.E << 0.75, 0.40, -0.20, -1.25, 1.50, 0.80;
    guarded.G = seeded_gradient(2, 4);
    const gpr::FieldMatrixd guarded_e = guarded.E;
    const gpr::FieldMatrixd guarded_g = guarded.G;
    prior.addToObservation(guarded);
    EXPECT_TRUE(guarded.E.isApprox(guarded_e, 0.0));
    EXPECT_TRUE(guarded.G.isApprox(guarded_g, 0.0));

    gpr::Observation neither;
    neither.R = wide.R;
    neither.E.resize(3, 2);
    neither.E << 0.75, -1.25, 0.40, 1.50, -0.20, 0.80;
    neither.G = seeded_gradient(2, 6);
    const gpr::FieldMatrixd neither_e = neither.E;
    const gpr::FieldMatrixd neither_g = neither.G;

    prior.addToObservation(neither);

    EXPECT_TRUE(neither.E.isApprox(neither_e, 0.0));
    EXPECT_TRUE(neither.G.isApprox(neither_g, 0.0));
}

TEST(ZBLPriorMean, UnknownAtomicNumbersDoNotContribute)
{
    const gpr::priors::ZBLPriorMean prior(make_unknown_dimer_config());
    const auto evaluation = prior.evaluate(h2_positions(0.74));
    EXPECT_FALSE(prior.active());
    EXPECT_EQ(evaluation.energy, 0.0);
    EXPECT_TRUE(evaluation.gradient.isZero(0.0));
}

}  // namespace tests
}  // namespace gpr
