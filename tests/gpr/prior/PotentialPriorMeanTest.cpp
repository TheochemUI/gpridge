// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../../gpr/Enums.h"
#include "../../../gpr/potentials/PotentialWrapper.h"
#include "../../../gpr/potentials/RgpotFactory.h"
#include "../../../gpr/prior/PotentialPriorMean.h"
#include "../../../structures/Structures.h"

namespace gpr {
namespace tests {
namespace {

gpr::AtomsConfiguration make_dimer(int atomic_number)
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs(0, 0) = atomic_number;
    cfg.atomicNrs(0, 1) = atomic_number;
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

Eigen::RowVectorXd dimer_positions(double distance)
{
    Eigen::RowVectorXd positions(6);
    positions << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return positions;
}

pot::PotentialWrapper make_lj(
    const std::string& name, const std::map<std::string, std::string>& literals)
{
    pot::RgpotRequest request;
    request.potential = name;
    request.parameters = literals;
    return pot::PotentialWrapper::from_rgpot(
        std::shared_ptr<rgpot::PotentialBase>(
            pot::makeRgpotPotential(request)));
}

void oracle_energy_and_forces(pot::PotentialWrapper& oracle, long n,
                              const double* coordinates, const int* numbers,
                              double& energy, std::vector<double>& forces)
{
    forces.assign(static_cast<std::size_t>(3 * n), 0.0);
    energy = 0.0;
    const pot::OracleEvaluationScope suppress(0);
    oracle.force(n, coordinates, numbers, forces.data(), &energy, nullptr,
                 nullptr);
}

}  // namespace

// The mean is the potential: energy and the energy gradient match the
// wrapper the oracle already uses, and the call is not an oracle call.
TEST(PotentialPriorMean, EnergyAndGradientMatchThePotential)
{
    const gpr::AtomsConfiguration cfg = make_dimer(1);
    const gpr::priors::PotentialPriorMean mean(cfg, "lj");
    ASSERT_TRUE(mean.active());
    EXPECT_EQ(mean.canonicalName(), "lj");
    const Eigen::RowVectorXd positions = dimer_positions(1.2);
    pot::resetOracleEvaluations();
    const auto evaluation = mean.evaluate(positions);
    EXPECT_EQ(pot::oracleEvaluations(), 0);
    EXPECT_EQ(mean.evaluations(), 1u);

    pot::PotentialWrapper oracle = make_lj("lj", {});
    double energy = 0.0;
    std::vector<double> forces;
    int numbers[2] = {1, 1};
    oracle_energy_and_forces(oracle, 2, positions.data(), numbers, energy,
                             forces);
    EXPECT_EQ(evaluation.energy, energy);
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(evaluation.gradient(i), -forces[static_cast<std::size_t>(i)]);
}

TEST(PotentialPriorMean, CartesianGradientMatchesCentralDifference)
{
    const gpr::priors::PotentialPriorMean mean(make_dimer(1), "lj");
    const double step = std::cbrt(std::numeric_limits<double>::epsilon());
    const Eigen::RowVectorXd positions = dimer_positions(1.2);
    const auto analytic = mean.evaluate(positions);
    Eigen::RowVectorXd right = positions;
    Eigen::RowVectorXd left = positions;
    right(3) += step;
    left(3) -= step;
    const double finite_difference =
        (mean.evaluate(right).energy - mean.evaluate(left).energy) /
        (2.0 * step);
    EXPECT_NEAR(analytic.gradient(3), finite_difference,
                std::abs(finite_difference) * 1.0e-6);
    EXPECT_NEAR(analytic.gradient(0), -analytic.gradient(3),
                std::abs(analytic.gradient(3)) * 1.0e-12);
}

TEST(PotentialPriorMean, TargetSubtractAndPredictionRestoreRoundTrips)
{
    const gpr::priors::PotentialPriorMean mean(make_dimer(6), "morse");
    const Eigen::RowVectorXd positions = dimer_positions(1.4);
    gpr::Observation raw;
    raw.R.resize(1, 6);
    raw.R.row(0) = positions;
    raw.E.resize(1, 1);
    raw.E(0, 0) = 4.2;
    raw.G.resize(1, 6);
    raw.G.row(0) << 0.3, 0.2, 0.1, -0.3, -0.2, -0.1;

    Eigen::VectorXd target(7);
    target(0) = raw.E(0, 0);
    target.tail(6) = raw.G.row(0).transpose();
    mean.subtractFromTargets(raw.R, 1, target);

    gpr::Observation residual = raw;
    residual.E(0, 0) = target(0);
    residual.G.row(0) = target.tail(6).transpose();
    mean.addToObservation(residual);

    EXPECT_NEAR(residual.E(0, 0), raw.E(0, 0), std::abs(raw.E(0, 0)) * 1.0e-12);
    EXPECT_TRUE(residual.G.isApprox(raw.G, raw.G.norm() * 1.0e-12));
    const auto prior = mean.evaluate(positions);
    EXPECT_NE(target(0), raw.E(0, 0));
    EXPECT_NEAR(raw.E(0, 0) - target(0), prior.energy,
                std::abs(prior.energy) * 1.0e-12);
}

TEST(PotentialPriorMean, RestoresPriorOnABatchEnergyRow)
{
    const gpr::priors::PotentialPriorMean mean(make_dimer(1), "lj");
    gpr::Observation batch;
    batch.R.resize(2, 6);
    batch.R.row(0) = dimer_positions(1.1);
    batch.R.row(1) = dimer_positions(1.6);
    batch.E = gpr::FieldMatrixd::Zero(1, 2);
    batch.E(0, 0) = 0.75;
    batch.E(0, 1) = -1.25;
    batch.G.resize(2, 6);
    batch.G.setConstant(0.2);
    const gpr::FieldMatrixd seed = batch.G;
    mean.addToObservation(batch);
    const auto first = mean.evaluate(batch.R.row(0));
    const auto second = mean.evaluate(batch.R.row(1));
    EXPECT_NEAR(batch.E(0, 0), 0.75 + first.energy, 1.0e-8);
    EXPECT_NEAR(batch.E(0, 1), -1.25 + second.energy, 1.0e-8);
    EXPECT_LT((batch.G.row(0) - seed.row(0) - first.gradient).norm(), 1.0e-8);
    EXPECT_LT((batch.G.row(1) - seed.row(1) - second.gradient).norm(), 1.0e-8);
}

TEST(PotentialPriorMean, LeavesAMismatchedLayoutUntouched)
{
    const gpr::priors::PotentialPriorMean mean(make_dimer(1), "lj");
    Eigen::VectorXd short_targets(3);
    short_targets << 1.0, 2.0, 3.0;
    gpr::Coord positions(1, 3);
    positions.setZero();
    mean.subtractFromTargets(positions, 1, short_targets);
    EXPECT_EQ(short_targets(0), 1.0);
    EXPECT_EQ(short_targets(1), 2.0);
    EXPECT_EQ(short_targets(2), 3.0);

    gpr::Observation observation;
    observation.R.resize(1, 6);
    observation.R.row(0) = dimer_positions(1.2);
    observation.E.resize(2, 2);
    observation.E.setConstant(5.0);
    observation.G.resize(1, 6);
    observation.G.setConstant(7.0);
    mean.addToObservation(observation);
    EXPECT_EQ(observation.E(0, 0), 5.0);
    EXPECT_EQ(observation.G(0, 0), 7.0);
}

TEST(PotentialPriorMean, ParametersChangeThePotential)
{
    const gpr::AtomsConfiguration cfg = make_dimer(1);
    const gpr::priors::PotentialPriorMean plain(cfg, "lj");
    const gpr::priors::PotentialPriorMean scaled(cfg, "lj:u0=2");
    const Eigen::RowVectorXd positions = dimer_positions(1.2);
    EXPECT_NE(plain.energy(positions), scaled.energy(positions));
    EXPECT_EQ(scaled.parameters().at("u0"), "2");
}

TEST(PotentialPriorMean, RejectsAnUnknownParameterAndAnUnknownName)
{
    const gpr::AtomsConfiguration cfg = make_dimer(1);
    EXPECT_THROW(gpr::priors::PotentialPriorMean(cfg, "lj:not_a_parameter=1"),
                 std::invalid_argument);
    EXPECT_THROW(gpr::priors::PotentialPriorMean(cfg, "not-a-potential"),
                 std::invalid_argument);
    EXPECT_THROW(gpr::priors::PotentialPriorMean(cfg, "lj:u0=1,u0=2"),
                 std::invalid_argument);
    EXPECT_THROW(gpr::priors::PotentialPriorMean(cfg, ""),
                 std::invalid_argument);
}

TEST(PotentialPriorMean, FrozenAtomStaysAtItsFramePosition)
{
    gpr::AtomsConfiguration cfg = make_dimer(1);
    cfg.atomicNrs.resize(1, 3);
    cfg.atomicNrs.setConstant(1);
    cfg.positions.resize(1, 9);
    cfg.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.2, 0.0, 0.0;
    cfg.is_frozen.resize(1, 3);
    cfg.is_frozen(0, 0) = MOVING_ATOM;
    cfg.is_frozen(0, 1) = FROZEN_ATOM;
    cfg.is_frozen(0, 2) = MOVING_ATOM;

    const gpr::priors::PotentialPriorMean mean(cfg, "lj");
    Eigen::VectorXd moving(6);
    moving << 0.0, 0.0, 0.0, 2.2, 0.0, 0.0;
    const auto evaluation = mean.evaluate(moving);

    pot::PotentialWrapper oracle = make_lj("lj", {});
    double energy = 0.0;
    std::vector<double> forces;
    int numbers[3] = {1, 1, 1};
    Eigen::VectorXd full(9);
    full << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.2, 0.0, 0.0;
    oracle_energy_and_forces(oracle, 3, full.data(), numbers, energy, forces);
    EXPECT_EQ(evaluation.energy, energy);
    EXPECT_EQ(evaluation.gradient(0), -forces[0]);
    EXPECT_EQ(evaluation.gradient(3), -forces[6]);
    EXPECT_TRUE(mean.matchesOracle(oracle, moving));
}

TEST(PotentialPriorMean, RepeatsTheOracleOnlyWhenTheSurfaceAgrees)
{
    gpr::AtomsConfiguration cfg = make_dimer(1);
    cfg.positions.resize(1, 6);
    cfg.positions << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    pot::PotentialWrapper oracle = make_lj("lj", {});
    const long before = pot::oracleEvaluations();
    EXPECT_TRUE(gpr::priors::priorMeanRepeatsOracle(cfg, "lj", "lj", oracle));
    EXPECT_EQ(pot::oracleEvaluations(), before + 1);
    EXPECT_FALSE(
        gpr::priors::priorMeanRepeatsOracle(cfg, "lj:u0=2", "lj", oracle));
    EXPECT_FALSE(
        gpr::priors::priorMeanRepeatsOracle(cfg, "morse", "lj", oracle));
    EXPECT_EQ(pot::oracleEvaluations(), before + 2);
}

TEST(PotentialPriorMean, HessianActionMatchesCentralDifference)
{
    const gpr::priors::PotentialPriorMean mean(make_dimer(1), "lj");
    const Eigen::RowVectorXd positions = dimer_positions(1.2);
    const auto pairs = mean.hessianPairs(positions);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
    direction(3) = 1.0;
    const Eigen::MatrixXd action =
        gpr::priors::PotentialPriorMean::applyHessianPairs(pairs, direction);

    // The same displacement the mean uses for its curvature.
    constexpr double step = 1e-4;
    Eigen::RowVectorXd right = positions;
    Eigen::RowVectorXd left = positions;
    right(3) += step;
    left(3) -= step;
    const auto upper = mean.evaluate(right);
    const auto lower = mean.evaluate(left);
    for (int i = 0; i < 6; ++i) {
        const double finite_difference =
            (upper.gradient(i) - lower.gradient(i)) / (2.0 * step);
        EXPECT_NEAR(action(i, 0), finite_difference,
                    std::abs(finite_difference) * 1.0e-6);
    }
}

}  // namespace tests
}  // namespace gpr
