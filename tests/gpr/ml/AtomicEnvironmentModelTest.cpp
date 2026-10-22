// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"

namespace gpr::tests {

TEST(AtomicEnvironmentModelTest, RequiresExplicitSelection)
{
    GaussianProcessRegression model;
    EXPECT_FALSE(model.atomicEnvironmentModelEnabled());
    EXPECT_FALSE(model.atomicEnvironmentPosteriorBuilt());
    EXPECT_EQ(model.atomicEnvironmentInducingCount(), 0);
#ifndef GPR_USE_FEATOMIC
    EXPECT_THROW(model.setAtomicEnvironmentModel(true), std::invalid_argument);
    EXPECT_FALSE(model.atomicEnvironmentModelEnabled());
#endif
}

#ifdef GPR_USE_FEATOMIC
namespace {
AtomsConfiguration configuration()
{
    AtomsConfiguration cfg;
    cfg.positions.resize(1, 9);
    cfg.positions << 0, 0, 0, 1.3, 0, 0, 0.2, 1.4, 0;
    cfg.atomicNrs = FieldMatrixi::Constant(1, 3, 6);
    cfg.type.setZero(1, 3);
    cfg.atoms_mov.positions = cfg.positions;
    cfg.atoms_mov.type = cfg.type;
    cfg.pairtype = FieldMatrixi::Zero(1, 1);
    cfg.n_pt = 1;
    return cfg;
}

Observation training()
{
    Observation data;
    data.R.resize(3, 9);
    data.E.resize(3, 1);
    data.G = Coord::Zero(3, 9);
    for (Eigen::Index row = 0; row < 3; ++row) {
        data.R.row(row) = configuration().positions;
        data.R(row, 3) += 0.06 * row;
        data.R(row, 7) -= 0.04 * row;
        data.E(row, 0) = -7.0;
        for (Eigen::Index a = 0; a < 3; ++a) {
            for (Eigen::Index b = 0; b < a; ++b) {
                const Eigen::Vector3d delta =
                    data.R.row(row).segment<3>(3 * a).transpose() -
                    data.R.row(row).segment<3>(3 * b).transpose();
                const double distance = delta.norm();
                const double displacement = distance - 1.5;
                data.E(row, 0) += 0.1 * displacement * displacement;
                const Eigen::RowVector3d gradient =
                    (0.2 * displacement / distance) * delta.transpose();
                data.G.row(row).segment<3>(3 * a) += gradient;
                data.G.row(row).segment<3>(3 * b) -= gradient;
            }
        }
    }
    return data;
}

std::unique_ptr<GaussianProcessRegression> model()
{
    auto result = std::make_unique<GaussianProcessRegression>();
    InputParameters parameters;
    parameters.actdist_fro.value = 4.0;
    parameters.magnSigma2.value = 1.2;
    parameters.sigma2.value = 1e-4;
    parameters.gp_sigma2.value = 1e-4;
    result->initialize(parameters, configuration());
    result->setUseZBLPriorMean(false);
    result->setUseFFPriorMean(false);
    result->setUncertaintyMode(UncertaintyMode::MAP);
    result->setHyperparameterOptimizationMode(
        HyperparameterOptimizationMode::SCG);
    result->setAtomicEnvironmentModel(true);
    return result;
}
}  // namespace

TEST(AtomicEnvironmentModelTest, InitialFitAvoidsTheObservationMatrix)
{
    auto gp = model();
    const auto data = training();
    gp->setHyperparameters(data, configuration(), true, true, true);
    gp->setScgMaxIterationsForTesting(3);
    gp->resetDistributedTrainingCovarianceAssemblyCallsForTesting();
    gp->optimize(data);
    ASSERT_TRUE(gp->hasBeenOptimized());
    ASSERT_TRUE(gp->atomicEnvironmentPosteriorBuilt());
    EXPECT_GT(gp->atomicEnvironmentInducingCount(), 0);
    EXPECT_LT(gp->atomicEnvironmentInducingCount(),
              data.R.rows() * (1 + data.R.cols()));
    EXPECT_EQ(gp->distributedTrainingCovarianceAssemblyCallsForTesting(), 0);
    Observation query;
    query.R = data.R.row(1);
    gp->calculatePotentialDispatched(query);
    ASSERT_EQ(query.G.cols(), data.R.cols());
    EXPECT_TRUE(query.G.allFinite());
}

TEST(AtomicEnvironmentModelTest, MeanPreservesCartesianDerivativesAndBatchOrder)
{
    auto gp = model();
    const auto data = training();
    gp->updateModelWithFullData(data);
    ASSERT_TRUE(gp->atomicEnvironmentPosteriorBuilt());
    Observation query;
    query.R = 0.5 * (data.R.row(0) + data.R.row(1));
    gp->calculatePotentialDispatched(query);
    constexpr double step = 1e-5;
    for (Eigen::Index d = 0; d < query.R.cols(); ++d) {
        Observation plus, minus;
        plus.R = minus.R = query.R;
        plus.R(0, d) += step;
        minus.R(0, d) -= step;
        gp->calculatePotential(plus);
        gp->calculatePotential(minus);
        EXPECT_NEAR(query.G(0, d), (plus.E(0, 0) - minus.E(0, 0)) / (2 * step),
                    2e-6);
    }
    for (Eigen::Index axis = 0; axis < 3; ++axis)
        EXPECT_NEAR(
            query.G(0, axis) + query.G(0, axis + 3) + query.G(0, axis + 6), 0.0,
            1e-10);
    Observation first, second, expected;
    first.R = query.R;
    second.R = data.R.row(2);
    expected.R = second.R;
    gp->calculatePotentialDispatched(expected);
    gp->calculatePotentialBatch({&first, &second});
    EXPECT_TRUE(first.E.isApprox(query.E, 1e-12));
    EXPECT_TRUE(first.G.isApprox(query.G, 1e-12));
    EXPECT_TRUE(second.E.isApprox(expected.E, 1e-12));
    EXPECT_TRUE(second.G.isApprox(expected.G, 1e-12));
}

TEST(AtomicEnvironmentModelTest, UncertaintyAgreesAcrossPublicQueries)
{
    auto gp = model();
    gp->setVarianceConvention(
        GaussianProcessRegression::VarianceConvention::Latent);
    const auto data = training();
    gp->updateModelWithFullData(data);
    const EigenMatrix positions = data.R.topRows(2);
    EigenMatrix covariance;
    gp->calculateObservationPosteriorCovariance(positions, covariance);
    ASSERT_EQ(covariance.rows(), 20);
    EXPECT_LT((covariance - covariance.transpose()).norm(), 1e-10);
    Eigen::SelfAdjointEigenSolver<EigenMatrix> eigenvalues(covariance);
    ASSERT_EQ(eigenvalues.info(), Eigen::Success);
    EXPECT_GE(eigenvalues.eigenvalues().minCoeff(), -1e-10);
    Observation first, second;
    first.R = positions.row(0);
    second.R = positions.row(1);
    gp->calculateVarianceBatch({&first, &second});
    for (Eigen::Index row = 0; row < 2; ++row) {
        const auto& query = row == 0 ? first : second;
        EXPECT_NEAR(query.E(0, 0), covariance(row, row), 1e-10);
        for (Eigen::Index d = 0; d < 9; ++d)
            EXPECT_NEAR(query.G(0, d),
                        covariance(2 * (d + 1) + row, 2 * (d + 1) + row),
                        1e-10);
    }
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.3, 0.7);
    EXPECT_NEAR(gp->calculateObservationFunctionalVariance(positions, weights),
                weights.dot(covariance * weights), 1e-9);

    gp->setVarianceConvention(
        GaussianProcessRegression::VarianceConvention::Predictive);
    Observation predictive;
    predictive.R = first.R;
    gp->calculateVarianceDispatched(predictive);
    EXPECT_NEAR(predictive.E(0, 0) - first.E(0, 0), gp->getSigma2(), 1e-10);
    for (Eigen::Index d = 0; d < 9; ++d)
        EXPECT_NEAR(predictive.G(0, d) - first.G(0, d), gp->getSigma2(), 1e-10);
    EXPECT_NEAR(gp->calculateObservationFunctionalVariance(positions, weights),
                weights.dot(covariance * weights), 1e-9);
}

TEST(AtomicEnvironmentModelTest, EnergyGateMatchesJointMarginalAndNoise)
{
    auto gp = model();
    const auto data = training();
    gp->updateModelWithFullData(data);
    Observation query;
    query.R = data.R;
    query.R(1, 3) += 0.025;
    Eigen::RowVectorXd latent;
    for (const auto convention: {
             GaussianProcessRegression::VarianceConvention::Latent,
             GaussianProcessRegression::VarianceConvention::Predictive}) {
        gp->setVarianceConvention(convention);
        Eigen::RowVectorXd energy;
        ASSERT_TRUE(gp->tryGateEnergyVariance(query, energy));
        Observation joint;
        joint.R = query.R;
        gp->calculateVarianceDispatched(joint);
        ASSERT_EQ(energy.size(), query.R.rows());
        for (Eigen::Index row = 0; row < energy.size(); ++row)
            EXPECT_NEAR(energy(row), joint.E(0, row), 1e-10);
        if (convention == GaussianProcessRegression::VarianceConvention::Latent)
            latent = energy;
        else
            for (Eigen::Index row = 0; row < energy.size(); ++row)
                EXPECT_NEAR(energy(row) - latent(row),
                            gp->getSigma2() *
                                gp->reportedVarianceCalibrationFactor(),
                            1e-10);
    }
}

TEST(AtomicEnvironmentModelTest, EnergyGateRejectsStalePosterior)
{
    auto gp = model();
    const auto data = training();
    Observation query;
    query.R = data.R.row(0);
    Eigen::RowVectorXd energy;
    EXPECT_THROW(gp->tryGateEnergyVariance(query, energy), std::logic_error);
    gp->updateModelWithFullData(data);
    ASSERT_TRUE(gp->tryGateEnergyVariance(query, energy));
    ASSERT_EQ(gp->setLikelihoodNoiseVariance(0.02),
              GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    EXPECT_THROW(gp->tryGateEnergyVariance(query, energy), std::logic_error);
    gp->updateModelWithFullData(data);
    ASSERT_TRUE(gp->tryGateEnergyVariance(query, energy));
    auto changed = configuration();
    changed.atomicNrs(0, 2) = 8;
    gp->updateConfiguration(changed);
    EXPECT_THROW(gp->tryGateEnergyVariance(query, energy), std::logic_error);
}

TEST(AtomicEnvironmentModelTest, NoiseAndConfigurationChangesInvalidateTheFit)
{
    auto gp = model();
    const auto data = training();
    gp->updateModelWithFullData(data);
    const auto epoch = gp->factorEpoch();
    ASSERT_EQ(
        gp->setLikelihoodNoiseVariance(0.02),
        GaussianProcessRegression::LikelihoodNoiseVarianceUpdate::Updated);
    EXPECT_FALSE(gp->atomicEnvironmentPosteriorBuilt());
    gp->updateModelWithFullData(data);
    EXPECT_TRUE(gp->atomicEnvironmentPosteriorBuilt());
    EXPECT_GT(gp->factorEpoch(), epoch);
    auto changed = configuration();
    changed.atomicNrs(0, 2) = 8;
    gp->updateConfiguration(changed);
    EXPECT_FALSE(gp->atomicEnvironmentPosteriorBuilt());
}

TEST(AtomicEnvironmentModelTest, HessianUsesTheFittedAtomicMetric)
{
    auto gp = model();
    const auto data = training();
    gp->updateModelWithFullData(data);
    const Coord position = 0.5 * (data.R.row(0) + data.R.row(1));
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.7);
    Eigen::VectorXd action;
    ASSERT_TRUE(gp->calculateMeanHessianVectorDispatched(position, direction,
                                                        action));
    constexpr double step = 1e-6;
    Observation plus, minus;
    plus.R = position + step * direction.transpose();
    minus.R = position - step * direction.transpose();
    gp->calculatePotentialDispatched(plus);
    gp->calculatePotentialDispatched(minus);
    const Eigen::VectorXd expected =
        ((plus.G - minus.G) / (2.0 * step)).transpose();
    EXPECT_LE((action - expected).norm(),
              2e-5 * std::max(1.0, expected.norm()));

    gp->getSexpAtCovarianceFunction().setLengthScale(1e-12);
    Eigen::VectorXd changed_pair_metric;
    ASSERT_TRUE(gp->calculateMeanHessianVectorDispatched(
        position, direction, changed_pair_metric));
    EXPECT_TRUE(changed_pair_metric.isApprox(action, 1e-12));
    gp->setRobustNu(4.0);
    EXPECT_FALSE(gp->calculateMeanHessianVectorDispatched(position, direction,
                                                         action));
}

TEST(AtomicEnvironmentModelTest, RobustNoiseCannotReuseTheGaussianPosterior)
{
    auto gp = model();
    const auto data = training();
    gp->updateModelWithFullData(data);
    Observation expected;
    expected.R = data.R.row(1);
    gp->calculatePotentialDispatched(expected);
    gp->setRobustNu(4.0);
    EXPECT_FALSE(gp->atomicEnvironmentPosteriorBuilt());
    Observation query;
    query.R = expected.R;
    EXPECT_THROW(gp->calculatePotential(query), std::logic_error);
    EXPECT_THROW(gp->calculateVarianceDispatched(query), std::logic_error);
    EXPECT_THROW(gp->updateModelWithFullData(data), std::invalid_argument);
    gp->setRobustNu(0.0);
    gp->updateModelWithFullData(data);
    ASSERT_TRUE(gp->atomicEnvironmentPosteriorBuilt());
    gp->calculatePotentialDispatched(query);
    EXPECT_TRUE(query.E.isApprox(expected.E, 1e-12));
    EXPECT_TRUE(query.G.isApprox(expected.G, 1e-12));
}

TEST(AtomicEnvironmentModelTest, PriorMeanStatisticControlsAtomicExtrapolation)
{
    auto gp = model();
    const auto data = training();
    gp->updateModelWithFullData(data);
    auto state = gp->atomicEnvironmentParameterState();
    ASSERT_FALSE(state.species.empty());
    for (Eigen::Index species = 0;
         species < static_cast<Eigen::Index>(state.species.size()); ++species)
        state.theta(1 + species) = std::log(1e-4);
    gp->restoreAtomicEnvironmentParameterState(state);
    gp->setPriorMeanStatistic(PriorMeanStatistic::Mean);
    gp->updateModelWithFullData(data);
    Observation query;
    query.R.resize(1, 9);
    query.R << 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 8.0, 0.0;
    gp->calculatePotentialDispatched(query);
    EXPECT_NEAR(query.E(0, 0), data.E.mean(), 1e-10);
    EXPECT_LE(query.G.norm(), 1e-10);

    gp->setPriorMeanStatistic(PriorMeanStatistic::Maximum);
    EXPECT_FALSE(gp->atomicEnvironmentPosteriorBuilt());
    EXPECT_THROW(gp->calculatePotentialDispatched(query), std::logic_error);
    gp->updateModelWithFullData(data);
    ASSERT_TRUE(gp->atomicEnvironmentPosteriorBuilt());
    gp->calculatePotentialDispatched(query);
    EXPECT_NEAR(query.E(0, 0), data.E.maxCoeff(), 1e-10);
    EXPECT_LE(query.G.norm(), 1e-10);
}

TEST(AtomicEnvironmentModelTest, ChemistryFactorizationIsExplicitlyUnsupported)
{
    auto gp = model();
    EXPECT_FALSE(gp->getChemFactorizedHyperparameters());
    const auto data = training();
    gp->updateModelWithFullData(data);
    ASSERT_TRUE(gp->atomicEnvironmentPosteriorBuilt());
    Observation query;
    query.R = data.R.row(1);
    gp->setChemFactorizedHyperparameters(true);
    EXPECT_FALSE(gp->atomicEnvironmentPosteriorBuilt());
    EXPECT_THROW(gp->calculatePotentialDispatched(query), std::logic_error);
    EXPECT_THROW(gp->calculateVariance(query), std::logic_error);
    EXPECT_THROW(gp->optimize(data), std::invalid_argument);
    gp->setChemFactorizedHyperparameters(false);
    gp->updateModelWithFullData(data);
    EXPECT_TRUE(gp->atomicEnvironmentPosteriorBuilt());
}
#endif
}  // namespace gpr::tests
