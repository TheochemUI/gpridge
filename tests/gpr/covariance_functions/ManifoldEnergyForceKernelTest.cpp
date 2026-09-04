// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"

namespace {

Eigen::VectorXd anchorPositions()
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    return x;
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart> makeChart()
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<PrimitiveInternal>{
            PrimitiveInternal::bond(0, 1),
            PrimitiveInternal::bond(1, 2),
            PrimitiveInternal::angle(0, 1, 2),
        });
    return std::make_shared<InternalCoordinateChart>(internals,
                                                     anchorPositions());
}

gpr::AtomsConfiguration makeDiatomicConfiguration()
{
    gpr::AtomsConfiguration configuration;
    configuration.positions.resize(1, 6);
    configuration.positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    configuration.is_frozen.resize(1, 2);
    configuration.is_frozen.setConstant(MOVING_ATOM);
    configuration.id.resize(1, 2);
    configuration.id << 0, 1;
    configuration.type.resize(1, 2);
    configuration.type.setZero();
    configuration.atoms_mov.resize(2);
    configuration.atoms_mov.type.resize(1, 2);
    configuration.atoms_mov.type.setZero();
    for (gpr::Index_t atom = 0; atom < 2; ++atom) {
        gpr::coord::set(configuration.atoms_mov.positions, 0, atom,
                        gpr::coord::at(configuration.positions, atom));
    }
    configuration.atomicNrs.resize(1, 2);
    configuration.atomicNrs.setConstant(1);
    configuration.pairtype.resize(1, 1);
    configuration.pairtype(0, 0) = 0;
    configuration.n_pt = 1;
    return configuration;
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart>
makeDiatomicChart()
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;

    Eigen::VectorXd anchor(6);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    auto internals = std::make_shared<InternalCoordinateSet>(
        2, std::vector<char>{},
        std::vector<PrimitiveInternal>{PrimitiveInternal::bond(0, 1)});
    return std::make_shared<InternalCoordinateChart>(internals, anchor);
}

gpr::Observation makeDiatomicHarmonicObservations()
{
    constexpr double equilibrium = 1.0;
    constexpr double spring = 4.0;
    const std::array<double, 3> distances = {0.9, 1.0, 1.1};
    gpr::Observation observation;
    observation.R.resize(3, 6);
    observation.E.resize(3, 1);
    observation.G = Eigen::MatrixXd::Zero(3, 6);
    for (Eigen::Index row = 0; row < 3; ++row) {
        const double distance = distances[static_cast<std::size_t>(row)];
        observation.R.row(row) << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
        const double displacement = distance - equilibrium;
        observation.E(row, 0) = 0.5 * spring * displacement * displacement;
        observation.G(row, 0) = -spring * displacement;
        observation.G(row, 3) = spring * displacement;
    }
    return observation;
}

Eigen::MatrixXd queryPositions()
{
    Eigen::MatrixXd positions(2, 9);
    positions.row(0) = anchorPositions().transpose();
    positions.row(1) = anchorPositions().transpose();
    positions(1, 0) -= 0.03;
    positions(1, 3) += 0.02;
    positions(1, 4) -= 0.01;
    positions(1, 6) += 0.01;
    positions(1, 7) += 0.04;
    return positions;
}

TEST(ManifoldEnergyForceKernelTest, JointTensorIsSymmetricPositiveSemidefinite)
{
    const gpr::ManifoldEnergyForceKernel kernel(makeChart(), 2.5, 0.7);
    const Eigen::MatrixXd positions = queryPositions();

    const Eigen::MatrixXd covariance =
        kernel.jointEnergyGradientCovariance(positions);

    const Eigen::Index expected = positions.rows() * (positions.cols() + 1);
    ASSERT_EQ(covariance.rows(), expected);
    ASSERT_EQ(covariance.cols(), expected);
    EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1.0e-12));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(covariance);
    ASSERT_EQ(eigensolver.info(), Eigen::Success);
    const double roundoff = std::numeric_limits<double>::epsilon() *
                            covariance.norm() * expected;
    EXPECT_GE(eigensolver.eigenvalues().minCoeff(), -roundoff);
}

TEST(ManifoldEnergyForceKernelTest,
     TaggedCoordinateBookIsReadAsCartesianGeometry)
{
    const gpr::ManifoldEnergyForceKernel kernel(makeChart(), 1.3, 0.8);
    const Eigen::MatrixXd positions = queryPositions();
    Eigen::MatrixXd tagged(positions.rows(), positions.cols() + 1);
    tagged.leftCols(positions.cols()) = positions;
    tagged.col(positions.cols()).setZero();
    Eigen::MatrixXd block;
    ASSERT_NO_THROW(block = kernel.covarianceBlock(tagged, tagged, -1, -1));
    ASSERT_EQ(block.rows(), positions.rows());
    ASSERT_EQ(block.cols(), positions.rows());
    EXPECT_TRUE(block.isApprox(
        kernel.covarianceBlock(positions, positions, -1, -1), 1.0e-13));
}

TEST(ManifoldEnergyForceKernelTest, JointTensorUsesObservationChannelOrdering)
{
    const gpr::ManifoldEnergyForceKernel kernel(makeChart(), 1.3, 0.8);
    const Eigen::MatrixXd positions = queryPositions();
    const Eigen::MatrixXd covariance =
        kernel.jointEnergyGradientCovariance(positions);
    const Eigen::Index n = positions.rows();
    const Eigen::Index dimensions = positions.cols();

    for (Eigen::Index left = -1; left < dimensions; ++left) {
        for (Eigen::Index right = -1; right < dimensions; ++right) {
            const Eigen::MatrixXd block =
                kernel.covarianceBlock(positions, positions, left, right);
            const Eigen::Index row0 = left < 0 ? 0 : n + left * n;
            const Eigen::Index col0 = right < 0 ? 0 : n + right * n;
            EXPECT_TRUE(covariance.block(row0, col0, n, n)
                            .isApprox(block, 1.0e-13));
        }
    }
}

TEST(ManifoldEnergyForceKernelTest, DifferentialBlocksMatchFiniteDifference)
{
    const gpr::ManifoldEnergyForceKernel kernel(makeChart(), 1.7, 0.6);
    Eigen::MatrixXd x = queryPositions().topRows(1);
    Eigen::MatrixXd y = queryPositions().bottomRows(1);
    const Eigen::Index dx = 3;
    const Eigen::Index dy = 7;
    const double eps = std::cbrt(std::numeric_limits<double>::epsilon());

    Eigen::MatrixXd yp = y;
    Eigen::MatrixXd ym = y;
    yp(0, dy) += eps;
    ym(0, dy) -= eps;
    const double energy_gradient_fd =
        (kernel.covarianceBlock(x, yp, -1, -1)(0, 0) -
         kernel.covarianceBlock(x, ym, -1, -1)(0, 0)) /
        (2.0 * eps);
    EXPECT_NEAR(kernel.covarianceBlock(x, y, -1, dy)(0, 0),
                energy_gradient_fd, 2.0e-8);

    const double gradient_gradient_fd =
        (kernel.covarianceBlock(x, yp, dx, -1)(0, 0) -
         kernel.covarianceBlock(x, ym, dx, -1)(0, 0)) /
        (2.0 * eps);
    EXPECT_NEAR(kernel.covarianceBlock(x, y, dx, dy)(0, 0),
                gradient_gradient_fd, 2.0e-7);
}

TEST(ManifoldEnergyForceKernelTest, AnchorForcePriorRejectsRigidDirections)
{
    const auto chart = makeChart();
    const gpr::ManifoldEnergyForceKernel kernel(chart, 2.0, 0.5);
    Eigen::MatrixXd anchor(1, anchorPositions().size());
    anchor.row(0) = anchorPositions().transpose();
    const Eigen::Index dimensions = anchor.cols();
    Eigen::MatrixXd gradient_covariance(dimensions, dimensions);
    for (Eigen::Index i = 0; i < dimensions; ++i) {
        for (Eigen::Index j = 0; j < dimensions; ++j) {
            gradient_covariance(i, j) =
                kernel.covarianceBlock(anchor, anchor, i, j)(0, 0);
        }
    }

    Eigen::VectorXd translation = Eigen::VectorXd::Zero(dimensions);
    for (Eigen::Index atom = 0; atom < 3; ++atom) {
        translation.segment<3>(3 * atom) << 0.2, -0.3, 0.4;
    }
    EXPECT_TRUE((gradient_covariance * translation).isZero(1.0e-11));
    EXPECT_TRUE(gradient_covariance.isApprox(
        (2.0 / (0.5 * 0.5)) * chart->tangentProjector(), 1.0e-11));
}

TEST(ManifoldEnergyForceKernelTest, LinearMoleculeUsesFrozenCartesianTangent)
{
    Eigen::VectorXd x(12);
    x << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 2.4, 0.0, 0.0, 3.6, 0.0, 0.0;
    const auto primitives =
        gpr::geometry::primitiveTopologyFromGeometry(4, x);
    auto coords = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        4, std::vector<char>{}, primitives);
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        coords, x);
    ASSERT_TRUE(chart->valid());

    const gpr::ManifoldEnergyForceKernel kernel(chart, 1.4, 0.8);
    Eigen::MatrixXd positions(2, 12);
    positions.row(0) = x.transpose();
    positions.row(1) = x.transpose();
    positions(1, 0) += 0.01;
    Eigen::MatrixXd block;
    ASSERT_NO_THROW(block = kernel.covarianceBlock(positions, positions, -1, -1));
    ASSERT_EQ(block.rows(), 2);
    ASSERT_EQ(block.cols(), 2);
    EXPECT_TRUE(block.allFinite());
    EXPECT_GT(block(0, 0), 0.0);
}

TEST(ManifoldEnergyForceKernelTest, SexpatRoutesEveryJointBlockThroughChart)
{
    const auto chart = makeChart();
    constexpr double magnitude = 1.9;
    constexpr double length = 0.65;
    const gpr::ManifoldEnergyForceKernel expected(chart, magnitude, length);
    gpr::SexpatCF covariance;
    covariance.setManifoldChart(chart, length);
    covariance.setMagnSigma2(magnitude);

    EXPECT_TRUE(covariance.usesManifoldChart());
    ASSERT_EQ(covariance.getLengthScaleRef().size(), 1);
    EXPECT_DOUBLE_EQ(covariance.getLengthScaleRef()(0, 0), length);

    gpr::Coord x = queryPositions().topRows(1);
    gpr::Coord y = queryPositions().bottomRows(1);
    gpr::FieldMatrixd block;
    covariance.calculateCovarianceMatrix(x, y, block);
    EXPECT_TRUE(block.isApprox(expected.covarianceBlock(x, y, -1, -1),
                               1.0e-13));

    gpr::FieldMatrixIdx left_dimension(1, 1);
    gpr::FieldMatrixIdx right_dimension(1, 1);
    left_dimension(0, 0) = 4;   // Cartesian gradient component 3
    right_dimension(0, 0) = 8;  // Cartesian gradient component 7
    std::vector<gpr::FieldMatrixd> blocks;

    covariance.ginput4(x, y, left_dimension, blocks);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_TRUE(blocks[0].isApprox(expected.covarianceBlock(x, y, 3, -1),
                                   1.0e-13));

    covariance.ginput2(x, y, left_dimension, blocks);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_TRUE(blocks[0].isApprox(expected.covarianceBlock(x, y, 3, 3),
                                   1.0e-13));

    covariance.ginput3(x, y, left_dimension, right_dimension, blocks);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_TRUE(blocks[0].isApprox(expected.covarianceBlock(x, y, 3, 7),
                                   1.0e-13));
}

TEST(ManifoldEnergyForceKernelTest,
     JointAssemblyEvaluatesEachGeometryOncePerOperand)
{
    const gpr::AtomsConfiguration configuration = makeDiatomicConfiguration();
    const gpr::Observation observations = makeDiatomicHarmonicObservations();
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 1.0;
    parameters.constSigma2.value = 0.0;
    parameters.sigma2.value = 1.0e-10;
    parameters.jitter_sigma2.value = 1.0e-12;

    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    model.setHyperparameters(observations, configuration, false, false, false);
    model.setInternalCoordinateChart(makeDiatomicChart(), 0.2);

    Eigen::MatrixXd rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        observations.R, rows, indices);
    auto& covariance = model.getSexpAtCovarianceFunction();
    covariance.resetManifoldGeometryRowsEvaluatedForTesting();

    Eigen::MatrixXd joint;
    model.evaluateCovarianceMatrix(rows, rows, indices, indices, joint,
                                   /*serial_per_rank=*/true);

    ASSERT_EQ(joint.rows(), rows.rows());
    ASSERT_EQ(joint.cols(), rows.rows());
    EXPECT_EQ(covariance.manifoldGeometryRowsEvaluatedForTesting(),
              static_cast<std::size_t>(2 * observations.R.rows()));
}

TEST(ManifoldEnergyForceKernelTest,
     EnergyOnlySubsetDoesNotAbortCompositeAssembly)
{
    const gpr::AtomsConfiguration configuration = makeDiatomicConfiguration();
    const gpr::Observation observations = makeDiatomicHarmonicObservations();
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 1.0;
    parameters.constSigma2.value = 0.0;
    parameters.sigma2.value = 1.0e-10;
    parameters.jitter_sigma2.value = 1.0e-12;

    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    model.setHyperparameters(observations, configuration, false, false, false);
    model.setInternalCoordinateChart(makeDiatomicChart(), 0.2);

    Eigen::MatrixXd rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        observations.R, rows, indices);
    const Eigen::Index n_geom = observations.R.rows();
    const Eigen::MatrixXd energy_rows = rows.topRows(n_geom);
    const Eigen::VectorXd energy_indices = indices.head(n_geom);

    Eigen::MatrixXd energy_block;
    ASSERT_NO_THROW(model.evaluateCovarianceMatrix(
        energy_rows, energy_rows, energy_indices, energy_indices, energy_block,
        /*serial_per_rank=*/true));
    ASSERT_EQ(energy_block.rows(), n_geom);
    ASSERT_EQ(energy_block.cols(), n_geom);
    EXPECT_TRUE(energy_block.allFinite());
}

TEST(ManifoldEnergyForceKernelTest,
     JointMatvecEvaluatesEachGeometryOncePerOperand)
{
    constexpr double magnitude = 1.4;
    constexpr double length = 0.3;
    const auto chart = makeDiatomicChart();
    const gpr::Observation observations = makeDiatomicHarmonicObservations();
    const Eigen::MatrixXd query_positions = observations.R.topRows(2);
    Eigen::MatrixXd training_rows;
    Eigen::MatrixXd query_rows;
    Eigen::VectorXd training_indices;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        observations.R, training_rows, training_indices);
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        query_positions, query_rows, query_indices);
    Eigen::VectorXd gradient_channels(observations.R.cols());
    for (Eigen::Index channel = 0; channel < gradient_channels.size();
         ++channel) {
        gradient_channels(channel) = static_cast<double>(channel + 1);
    }
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(
        training_rows.rows(), -0.7, 1.1);

    gpr::SexpatCF covariance;
    covariance.setManifoldChart(chart, length);
    covariance.setMagnSigma2(magnitude);
    covariance.resetManifoldGeometryRowsEvaluatedForTesting();
    gpr::GaussianProcessRegression model;
    Eigen::VectorXd output;
    model.accumulateCrossCovarianceMatVecLocal(
        training_rows, query_rows, training_indices, gradient_channels,
        query_indices, gradient_channels, covariance, weights, output,
        /*do_reduce=*/false);

    const gpr::ManifoldEnergyForceKernel kernel(chart, magnitude, length);
    const Eigen::VectorXd expected =
        kernel
            .jointEnergyGradientCrossCovariance(observations.R,
                                                query_positions)
            .transpose() *
        weights;
    EXPECT_TRUE(output.isApprox(expected, 1.0e-12));
    EXPECT_EQ(covariance.manifoldGeometryRowsEvaluatedForTesting(),
              static_cast<std::size_t>(observations.R.rows() +
                                       query_positions.rows()));
}

TEST(ManifoldEnergyForceKernelTest,
     RegressionConditionsOnCompleteEnergyGradientRows)
{
    const gpr::AtomsConfiguration configuration = makeDiatomicConfiguration();
    const gpr::Observation training = makeDiatomicHarmonicObservations();
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 1.0;
    parameters.constSigma2.value = 0.0;
    parameters.sigma2.value = 1.0e-10;
    parameters.jitter_sigma2.value = 1.0e-12;

    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    model.setDisableOutputNormalization(true);
    model.setHyperparameters(training, configuration, false, false, false);
    model.setInternalCoordinateChart(makeDiatomicChart(), 0.2);
    model.getSexpAtCovarianceFunction().setMagnSigma2(1.0);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    model.getLikGaussian().setSigma2(1.0e-10);
    model.setJitterSigma2(1.0e-12);
    model.updateModelWithFullData(training);

    ASSERT_EQ(training.E.rows(), training.R.rows());
    ASSERT_EQ(training.E.cols(), 1);
    ASSERT_EQ(training.G.rows(), training.R.rows());
    ASSERT_EQ(training.G.cols(), training.R.cols());
    EXPECT_TRUE(model.getSexpAtCovarianceFunction().usesManifoldChart());
    EXPECT_FALSE(model.getHssvdBackend());
    EXPECT_FALSE(model.getUseAlphaKPredictMean());
    EXPECT_FALSE(model.getUseAlphaKLaplaceMean());
    EXPECT_FALSE(model.getUseTrainingGeometryHandle());
    EXPECT_EQ(model.getRFFFeaturesRequested(), 0);

    gpr::Observation prediction;
    prediction.R = training.R;
    model.calculatePotentialDispatched(prediction);
    ASSERT_EQ(prediction.E.rows(), 1);
    ASSERT_EQ(prediction.E.cols(), training.E.rows());
    ASSERT_EQ(prediction.G.rows(), training.G.rows());
    ASSERT_EQ(prediction.G.cols(), training.G.cols());
    EXPECT_TRUE(prediction.E.transpose().isApprox(training.E, 2.0e-6));
    EXPECT_TRUE(prediction.G.isApprox(training.G, 2.0e-5));

    Eigen::MatrixXd posterior;
    model.calculateObservationPosteriorCovariance(training.R.middleRows(1, 1),
                                                   posterior,
                                                   /*allow_hssvd_local=*/false);
    ASSERT_EQ(posterior.rows(), 7);
    ASSERT_EQ(posterior.cols(), 7);
    EXPECT_TRUE(posterior.allFinite());
    EXPECT_LT(posterior(0, 0), 1.0e-8);
    EXPECT_LT(posterior.diagonal().minCoeff(), 1.0e-8);
}

TEST(ManifoldEnergyForceKernelTest,
     GlobalTangentForceMetricDefinesIntrinsicLength)
{
    const gpr::AtomsConfiguration configuration = makeDiatomicConfiguration();
    const gpr::Observation training = makeDiatomicHarmonicObservations();
    const auto chart = makeDiatomicChart();
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 3.0;
    parameters.constSigma2.value = 0.0;
    parameters.sigma2.value = 1.0e-10;
    parameters.jitter_sigma2.value = 1.0e-12;

    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    EXPECT_FALSE(model.inferInternalCoordinateLengthScale(*chart).has_value());
    model.setHyperparameters(training, configuration, true, false, false);
    model.getSexpAtCovarianceFunction().setMagnSigma2(3.0);
    model.getSexpAtCovarianceFunction().setLengthScale(0.4);

    const std::optional<double> inherited =
        model.inferInternalCoordinateLengthScale(*chart);
    ASSERT_TRUE(inherited.has_value());

    Eigen::MatrixXd positions(1, chart->anchor().size());
    positions.row(0) = chart->anchor().transpose();
    Eigen::MatrixXd query_rows;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, query_rows, query_indices);
    Eigen::MatrixXd prior;
    model.evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                                   query_indices, prior,
                                   /*serial_per_rank=*/true);
    const Eigen::Index dimensions = chart->anchor().size();
    const Eigen::MatrixXd force_covariance =
        prior.block(1, 1, dimensions, dimensions);
    const Eigen::MatrixXd& tangent = chart->tangentBasis();
    const double tangent_trace =
        (tangent.transpose() * force_covariance * tangent).trace();
    const double expected = std::sqrt(
        model.getSexpAtCovarianceFunction().getMagnSigma2() * chart->rank() /
        tangent_trace);
    EXPECT_NEAR(*inherited, expected, 1.0e-13);

    model.getSexpAtCovarianceFunction().setLengthScale(0.8);
    const std::optional<double> rescaled =
        model.inferInternalCoordinateLengthScale(*chart);
    ASSERT_TRUE(rescaled.has_value());
    EXPECT_NEAR(*rescaled / *inherited, 2.0, 1.0e-12);
}

}  // namespace
