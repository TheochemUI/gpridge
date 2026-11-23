// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <memory>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/prior/CheapPotentialPriorMean.h"

namespace gpr::tests {
namespace {

AtomsConfiguration oneAtomConfiguration()
{
    AtomsConfiguration cfg;
    cfg.atomicNrs.resize(1, 1);
    cfg.atomicNrs << 1;
    cfg.is_frozen.resize(1, 1);
    cfg.is_frozen << MOVING_ATOM;
    cfg.positions = Coord::Zero(1, 3);
    return cfg;
}

std::shared_ptr<pot::PotentialWrapper> harmonicPotential(bool analytic_hessian)
{
    auto potential =
        std::make_shared<pot::PotentialWrapper>(pot::PotentialWrapper::ForceFn(
            [](long atoms, const double* positions, const int*, double* forces,
               double* energy, double*, const double*) {
                *energy = 0.0;
                for (long component = 0; component < 3 * atoms; ++component) {
                    *energy +=
                        0.5 * positions[component] * positions[component];
                    forces[component] = -positions[component];
                }
            }));
    if (analytic_hessian)
        potential->setHessianVector([](long atoms, const double*, const int*,
                                       const double* direction, double* action,
                                       const double*) {
            for (long component = 0; component < 3 * atoms; ++component)
                action[component] = direction[component];
        });
    return potential;
}

Observation scaledHarmonicObservations(double scale)
{
    Observation observation;
    observation.R.resize(3, 3);
    observation.R << 0.2, -0.4, 0.1, -0.3, 0.5, 0.7, 0.8, 0.2, -0.6;
    observation.E.resize(3, 1);
    observation.G.resize(3, 3);
    for (Eigen::Index row = 0; row < observation.R.rows(); ++row) {
        observation.E(row, 0) =
            0.5 * scale * observation.R.row(row).squaredNorm();
        observation.G.row(row) = scale * observation.R.row(row);
    }
    return observation;
}

}  // namespace

TEST(CheapPotentialPriorMean, FittedRhoRecoversKnownScaleAndResidual)
{
    constexpr double scale = 2.75;
    priors::CheapPotentialPriorMean prior(oneAtomConfiguration(),
                                          harmonicPotential(false));
    const Observation oracle = scaledHarmonicObservations(scale);
    prior.fitRho(oracle);
    EXPECT_NEAR(prior.rho(), scale, 2e-15);

    Eigen::VectorXd targets(oracle.R.rows() +
                            oracle.R.rows() * oracle.R.cols());
    targets.head(oracle.R.rows()) = oracle.E.col(0);
    for (Eigen::Index component = 0; component < oracle.R.cols(); ++component)
        targets.segment(oracle.R.rows() * (component + 1), oracle.R.rows()) =
            oracle.G.col(component);
    const double original_norm = targets.norm();
    prior.subtractFromTargets(oracle.R, oracle.R.rows(), targets);
    EXPECT_LT(targets.norm(), 2e-15 * original_norm);

    const Eigen::RowVector3d query(0.45, -0.25, 0.35);
    const double oracle_energy = 0.5 * scale * query.squaredNorm();
    const double no_prior_error = std::abs(oracle_energy);
    const double delta_prediction_error =
        std::abs(prior.energy(query) - oracle_energy);
    EXPECT_LT(delta_prediction_error, no_prior_error);
    EXPECT_LT(delta_prediction_error, 1e-15);
}

TEST(CheapPotentialPriorMean, FixedRhoIsNotRefitted)
{
    priors::CheapPotentialPriorMean prior(oneAtomConfiguration(),
                                          harmonicPotential(false), 1.25, true);
    prior.fitRho(scaledHarmonicObservations(3.0));
    EXPECT_DOUBLE_EQ(prior.rho(), 1.25);
}

TEST(CheapPotentialPriorMean, PriorChangeReleasesFrozenResidualMean)
{
    GaussianProcessRegression model;
    model.restoreOutputTransform(17.0, 1.0, true);
    ASSERT_TRUE(model.outputMeanFrozen());

    model.setCheapPotentialPriorMean(harmonicPotential(false), 1.25, true);
    EXPECT_FALSE(model.outputMeanFrozen());

    model.restoreOutputTransform(9.0, 1.0, true);
    model.setCheapPotentialPriorRho(2.5);
    EXPECT_DOUBLE_EQ(model.getCheapPotentialPriorRho(), 2.5);
    EXPECT_FALSE(model.outputMeanFrozen());
}

TEST(CheapPotentialPriorMean, RestoresColumnAndRowEnergyLayouts)
{
    constexpr double scale = 1.6;
    priors::CheapPotentialPriorMean prior(
        oneAtomConfiguration(), harmonicPotential(false), scale, true);
    Observation columns = scaledHarmonicObservations(0.0);
    columns.E = Eigen::MatrixXd::Zero(1, columns.R.rows());
    columns.G.setZero();
    prior.addToObservation(columns);

    Observation rows = scaledHarmonicObservations(0.0);
    rows.E.setZero();
    rows.G.setZero();
    prior.addToObservation(rows);
    EXPECT_TRUE(columns.E.row(0).transpose().isApprox(rows.E.col(0), 0.0));
    EXPECT_TRUE(columns.G.isApprox(rows.G, 0.0));
}

TEST(CheapPotentialPriorMean, FittedRhoIgnoresEnergyZero)
{
    constexpr double scale = 2.2;
    Observation oracle = scaledHarmonicObservations(scale);
    oracle.E.array() += 37.0;
    priors::CheapPotentialPriorMean prior(oneAtomConfiguration(),
                                          harmonicPotential(false));
    prior.fitRho(oracle);
    EXPECT_NEAR(prior.rho(), scale, 2e-15);
}

TEST(CheapPotentialPriorMean, FitsRowEnergyLayoutAndRetainsUnidentifiedScale)
{
    constexpr double scale = 2.2;
    Observation oracle = scaledHarmonicObservations(scale);
    oracle.E.transposeInPlace();
    priors::CheapPotentialPriorMean prior(oneAtomConfiguration(),
                                          harmonicPotential(false));
    prior.fitRho(oracle);
    EXPECT_NEAR(prior.rho(), scale, 2e-15);

    Observation stationary;
    stationary.R = Coord::Zero(1, 3);
    stationary.E = Eigen::MatrixXd::Constant(1, 1, 37.0);
    stationary.G = Coord::Zero(1, 3);
    prior.fitRho(stationary);
    EXPECT_NEAR(prior.rho(), scale, 2e-15);
}

TEST(CheapPotentialPriorMean, FiniteDifferenceHessianMatchesAnalyticAction)
{
    constexpr double rho = 1.7;
    priors::CheapPotentialPriorMean finite_difference(
        oneAtomConfiguration(), harmonicPotential(false), rho, true, 1e-4);
    priors::CheapPotentialPriorMean analytic(
        oneAtomConfiguration(), harmonicPotential(true), rho, true, 1e-4);
    const Eigen::RowVector3d point(0.4, -0.2, 0.7);
    Eigen::MatrixXd directions(3, 2);
    directions << 0.3, -0.4, 0.5, 0.2, -0.7, 0.6;
    const Eigen::MatrixXd expected =
        analytic.prepareHessianAction(point)(directions);
    const Eigen::MatrixXd actual =
        finite_difference.prepareHessianAction(point)(directions);
    EXPECT_TRUE(actual.isApprox(expected, 2e-12));
}

}  // namespace gpr::tests
