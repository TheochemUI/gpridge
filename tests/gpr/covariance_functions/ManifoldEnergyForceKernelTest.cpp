// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "gpr/linalg/LocalExecutor.h"
#include "gpr/linalg/MpiCollectives.h"
#include "gpr/linalg/MpiContext.h"
#ifdef GPR_LINALG_SCALAPACK
#include "gpr/linalg/DistributedState.h"
#endif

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
    const double roundoff =
        std::numeric_limits<double>::epsilon() * covariance.norm() * expected;
    EXPECT_GE(eigensolver.eigenvalues().minCoeff(), -roundoff);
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
            EXPECT_TRUE(
                covariance.block(row0, col0, n, n).isApprox(block, 1.0e-13));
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
    EXPECT_NEAR(kernel.covarianceBlock(x, y, -1, dy)(0, 0), energy_gradient_fd,
                2.0e-8);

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
    EXPECT_TRUE(
        block.isApprox(expected.covarianceBlock(x, y, -1, -1), 1.0e-13));

    gpr::FieldMatrixIdx left_dimension(1, 1);
    gpr::FieldMatrixIdx right_dimension(1, 1);
    left_dimension(0, 0) = 4;   // Cartesian gradient component 3
    right_dimension(0, 0) = 8;  // Cartesian gradient component 7
    std::vector<gpr::FieldMatrixd> blocks;

    covariance.ginput4(x, y, left_dimension, blocks);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_TRUE(
        blocks[0].isApprox(expected.covarianceBlock(x, y, 3, -1), 1.0e-13));

    covariance.ginput2(x, y, left_dimension, blocks);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_TRUE(
        blocks[0].isApprox(expected.covarianceBlock(x, y, 3, 3), 1.0e-13));

    covariance.ginput3(x, y, left_dimension, right_dimension, blocks);
    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_TRUE(
        blocks[0].isApprox(expected.covarianceBlock(x, y, 3, 7), 1.0e-13));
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
    const Eigen::VectorXd weights =
        Eigen::VectorXd::LinSpaced(training_rows.rows(), -0.7, 1.1);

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
            .jointEnergyGradientCrossCovariance(observations.R, query_positions)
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
    const double expected =
        std::sqrt(model.getSexpAtCovarianceFunction().getMagnSigma2() *
                  chart->rank() / tangent_trace);
    EXPECT_NEAR(*inherited, expected, 1.0e-13);

    model.getSexpAtCovarianceFunction().setLengthScale(0.8);
    const std::optional<double> rescaled =
        model.inferInternalCoordinateLengthScale(*chart);
    ASSERT_TRUE(rescaled.has_value());
    EXPECT_NEAR(*rescaled / *inherited, 2.0, 1.0e-12);
}

TEST(ManifoldEnergyForceKernelTest,
     CartesianPullbackPreservesTranslationAndPlanarNormalMotion)
{
    Eigen::VectorXd anchor(12);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.5, 0.8, 0.0, -0.5, -0.8, 0.0;
    Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(3, 12);
    for (Eigen::Index atom = 0; atom < 4; ++atom)
        constraints.middleCols(3 * atom, 3).setIdentity();
    auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchor, constraints);
    ASSERT_EQ(chart->rank(), 9);
    EXPECT_LT((constraints * chart->tangentBasis()).norm(), 1e-14);
    const gpr::ManifoldEnergyForceKernel kernel(chart, 0.3, 0.7);
    Eigen::MatrixXd positions(2, 12);
    positions.row(0) = anchor.transpose();
    positions.row(1) = anchor.transpose();
    positions(1, 2) += 0.03;
    const Eigen::MatrixXd covariance =
        kernel.jointEnergyGradientCovariance(positions);
    EXPECT_GT(covariance(6, 6), 0.1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(covariance);
    ASSERT_EQ(eig.info(), Eigen::Success);
    EXPECT_GE(eig.eigenvalues().minCoeff(),
              -26 * std::numeric_limits<double>::epsilon() * covariance.norm());
    for (Eigen::Index channel = -1; channel < 12; ++channel) {
        for (Eigen::Index axis = 0; axis < 3; ++axis) {
            Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(2, 2);
            for (Eigen::Index atom = 0; atom < 4; ++atom)
                sum += kernel.covarianceBlock(positions, positions, channel,
                                              3 * atom + axis);
            EXPECT_LT(sum.norm(), 2e-14);
        }
    }
    Eigen::MatrixXd translated = positions;
    for (Eigen::Index atom = 0; atom < 4; ++atom)
        translated.middleCols(3 * atom, 3).rowwise() +=
            Eigen::RowVector3d(2.0, -3.0, 4.0);
    EXPECT_LT(
        (kernel.jointEnergyGradientCovariance(translated) - covariance).norm(),
        2e-13);
}

TEST(ManifoldEnergyForceKernelTest,
     CartesianPullbackKeepsFrozenCoordinatesAndLinearBendingDistinct)
{
    Eigen::VectorXd anchor(9);
    anchor << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0;
    Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(3, 9);
    constraints.leftCols(3).setIdentity();
    auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchor, constraints);
    ASSERT_EQ(chart->rank(), 6);
    const gpr::ManifoldEnergyForceKernel kernel(chart, 0.5, 0.8);
    const Eigen::MatrixXd positions = anchor.transpose();
    const Eigen::MatrixXd covariance =
        kernel.jointEnergyGradientCovariance(positions);
    for (Eigen::Index frozen = 1; frozen <= 3; ++frozen) {
        EXPECT_EQ(covariance.row(frozen).norm(), 0.0);
        EXPECT_EQ(covariance.col(frozen).norm(), 0.0);
    }
    EXPECT_NEAR(covariance(5, 5), 0.5 / (0.8 * 0.8), 1e-14);
    EXPECT_NEAR(covariance(6, 6), 0.5 / (0.8 * 0.8), 1e-14);
}

TEST(ManifoldEnergyForceKernelTest,
     CartesianPullbackForceAndHyperparameterDerivativesMatchScalarEnergy)
{
    const Eigen::VectorXd anchor = Eigen::VectorXd::Zero(3);
    Eigen::MatrixXd constraints(1, 3);
    constraints << 1.0, 1.0, 1.0;
    auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchor, constraints);
    gpr::ManifoldEnergyForceKernel kernel(chart, 0.6, 0.7);
    Eigen::MatrixXd left(1, 3), right(1, 3);
    left << 0.2, -0.1, 0.3;
    right << -0.1, 0.2, 0.1;
    constexpr double step = 1e-5;
    for (Eigen::Index i = 0; i < 3; ++i) {
        auto plus = right, minus = right;
        plus(0, i) += step;
        minus(0, i) -= step;
        for (Eigen::Index j = -1; j < 3; ++j) {
            const double fd =
                (kernel.covarianceBlock(left, plus, j, -1)(0, 0) -
                 kernel.covarianceBlock(left, minus, j, -1)(0, 0)) /
                (2 * step);
            EXPECT_NEAR(kernel.covarianceBlock(left, right, j, i)(0, 0), fd,
                        2e-9);
        }
    }
    Eigen::MatrixXd positions(2, 3);
    positions << left, right;
    using Derivative = gpr::ManifoldEnergyForceKernel::Derivative;
    kernel.setDerivative(Derivative::LogLengthScale);
    const auto derivative = kernel.jointEnergyGradientCovariance(positions);
    kernel.setDerivative(Derivative::Value);
    kernel.setLengthScale(0.7 * std::exp(step));
    const auto plus = kernel.jointEnergyGradientCovariance(positions);
    kernel.setLengthScale(0.7 * std::exp(-step));
    const auto minus = kernel.jointEnergyGradientCovariance(positions);
    EXPECT_LT((derivative - (plus - minus) / (2 * step)).norm(), 2e-8);
}

TEST(ManifoldEnergyForceKernelTest,
     RectangularJointDerivativesPreserveEveryScalarChannel)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    Eigen::MatrixXd left = queryPositions();
    Eigen::MatrixXd right(3, left.cols());
    right.topRows(2) = left;
    right.row(2) = left.row(0);
    right(2, 4) += 0.07;
    right(2, 8) -= 0.04;
    Kernel kernel(makeChart(), 1.3, 0.8);
    for (const auto mode:
         {Kernel::Derivative::Value, Kernel::Derivative::LogMagnitudeVariance,
          Kernel::Derivative::LogLengthScale,
          Kernel::Derivative::LogLengthScale2}) {
        kernel.setDerivative(mode);
        const auto joint =
            kernel.jointEnergyGradientCrossCovariance(left, right);
        for (Eigen::Index a = -1; a < left.cols(); ++a)
            for (Eigen::Index b = -1; b < right.cols(); ++b) {
                const auto expected = kernel.covarianceBlock(left, right, a, b);
                EXPECT_TRUE(
                    (joint
                         .block((a + 1) * left.rows(), (b + 1) * right.rows(),
                                left.rows(), right.rows())
                         .array() == expected.array())
                        .all());
            }
    }
}

TEST(ManifoldEnergyForceKernelTest,
     AffineJointDerivativesPreserveEveryScalarChannel)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    const Eigen::MatrixXd left = queryPositions();
    Eigen::MatrixXd right = left.topRows(1);
    right(0, 4) += 0.07;
    Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(3, left.cols());
    for (Eigen::Index atom = 0; atom < left.cols() / 3; ++atom)
        constraints.middleCols(3 * atom, 3).setIdentity();
    auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        left.row(0).transpose(), constraints);
    Kernel kernel(chart, 1.3, 0.8);
    for (const auto mode:
         {Kernel::Derivative::Value, Kernel::Derivative::LogMagnitudeVariance,
          Kernel::Derivative::LogLengthScale,
          Kernel::Derivative::LogLengthScale2}) {
        kernel.setDerivative(mode);
        const auto joint =
            kernel.jointEnergyGradientCrossCovariance(left, right);
        for (Eigen::Index a = -1; a < left.cols(); ++a)
            for (Eigen::Index b = -1; b < right.cols(); ++b) {
                const auto expected = kernel.covarianceBlock(left, right, a, b);
                EXPECT_TRUE(
                    (joint
                         .block((a + 1) * left.rows(), (b + 1) * right.rows(),
                                left.rows(), right.rows())
                         .array() == expected.array())
                        .all());
            }
    }
}

TEST(ManifoldEnergyForceKernelTest, DirectContractionsPreserveDenseDerivatives)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    Eigen::MatrixXd left = queryPositions();
    Eigen::MatrixXd right(3, left.cols());
    right.topRows(2) = left;
    right.row(2) = left.row(0);
    right(2, 4) += 0.07;
    right(2, 8) -= 0.04;
    Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(3, left.cols());
    for (Eigen::Index atom = 0; atom < left.cols() / 3; ++atom)
        constraints.middleCols(3 * atom, 3).setIdentity();
    const std::vector<std::shared_ptr<const gpr::geometry::CoordinateChart>>
        charts{makeChart(),
               std::make_shared<gpr::geometry::AffineCoordinateChart>(
                   left.row(0).transpose(), constraints)};
    Eigen::MatrixXd weight(left.rows() * (left.cols() + 1),
                           right.rows() * (right.cols() + 1));
    for (Eigen::Index j = 0; j < weight.cols(); ++j)
        for (Eigen::Index i = 0; i < weight.rows(); ++i)
            weight(i, j) = std::sin(0.3 * i - 0.7 * j);
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    for (const auto& chart: charts) {
        Kernel kernel(chart, 1.3, 0.8);
        for (const auto mode: {Kernel::Derivative::Value,
                               Kernel::Derivative::LogMagnitudeVariance,
                               Kernel::Derivative::LogLengthScale,
                               Kernel::Derivative::LogLengthScale2}) {
            kernel.setDerivative(mode);
            double expected = 0.0;
            for (Eigen::Index a = -1; a < left.cols(); ++a)
                for (Eigen::Index b = -1; b < right.cols(); ++b)
                    expected +=
                        (weight
                             .block((a + 1) * left.rows(),
                                    (b + 1) * right.rows(), left.rows(),
                                    right.rows())
                             .array() *
                         kernel.covarianceBlock(left, right, a, b).array())
                            .sum();
            std::optional<std::uint64_t> reference_bits;
            for (int threads: {1, 2, 4, 8}) {
                if (threads > 1 &&
                    !gpr::linalg::LocalExecutor::parallelAvailable()) {
                    EXPECT_THROW(
                        kernel.contractJointEnergyGradientCrossCovariance(
                            left, right, weight, context,
                            gpr::linalg::LocalExecutor(threads)),
                        std::invalid_argument);
                } else {
                    const double actual =
                        kernel.contractJointEnergyGradientCrossCovariance(
                            left, right, weight, context,
                            gpr::linalg::LocalExecutor(threads));
                    EXPECT_NEAR(actual, expected,
                                5e-13 * (1.0 + std::abs(expected)));
                    const auto bits = std::bit_cast<std::uint64_t>(actual);
                    if (reference_bits.has_value())
                        EXPECT_EQ(bits, *reference_bits)
                            << threads << " contraction threads";
                    else
                        reference_bits = bits;
                }
            }
        }
        const Eigen::MatrixXd empty(0, left.cols());
        EXPECT_EQ(kernel.contractJointEnergyGradientCrossCovariance(
                      empty, right, Eigen::MatrixXd(0, weight.cols()), context,
                      gpr::linalg::LocalExecutor(1)),
                  0.0);
        Eigen::MatrixXd invalid = weight;
        if (context.rank == 0)
            invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW(
            kernel.contractJointEnergyGradientCrossCovariance(
                left, right, invalid, context, gpr::linalg::LocalExecutor(1)),
            std::exception);
    }
}

TEST(ManifoldEnergyForceKernelTest, PreparedContractionsReuseChartGeometry)
{
    class CountingChart final : public gpr::geometry::CoordinateChart {
    public:
        explicit CountingChart(
            std::shared_ptr<const gpr::geometry::CoordinateChart> chart)
            : chart_(std::move(chart))
        {
        }
        Eigen::Index rank() const noexcept override
        {
            return chart_->rank();
        }
        const Eigen::VectorXd& anchor() const noexcept override
        {
            return chart_->anchor();
        }
        const Eigen::MatrixXd& tangentBasis() const noexcept override
        {
            return chart_->tangentBasis();
        }
        const Eigen::MatrixXd& tangentProjector() const noexcept override
        {
            return chart_->tangentProjector();
        }
        Eigen::VectorXd coordinates(const Eigen::VectorXd& x) const override
        {
            ++coordinate_calls;
            return chart_->coordinates(x);
        }
        Eigen::MatrixXd jacobian(const Eigen::VectorXd& x) const override
        {
            ++jacobian_calls;
            return chart_->jacobian(x);
        }
        mutable std::size_t coordinate_calls = 0, jacobian_calls = 0;

    private:
        std::shared_ptr<const gpr::geometry::CoordinateChart> chart_;
    };
    using Kernel = gpr::ManifoldEnergyForceKernel;
    Eigen::MatrixXd positions(3, 9);
    positions.topRows(2) = queryPositions();
    positions.row(2) = positions.row(0);
    positions(2, 4) += 0.07;
    const auto source_chart = makeChart();
    const auto chart = std::make_shared<CountingChart>(source_chart);
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    Kernel kernel(chart, 1.3, 0.8), reference(source_chart, 1.3, 0.8);
    const auto contract = kernel.prepareJointContraction(
        positions, context, gpr::linalg::LocalExecutor(1));
    std::vector<Kernel::JointContraction> threaded_contracts;
    const std::vector<int> contraction_threads =
        gpr::linalg::LocalExecutor::parallelAvailable()
            ? std::vector<int>{1, 2, 4, 8}
            : std::vector<int>{1};
    for (const int threads: contraction_threads) {
        Kernel threaded(source_chart, 1.3, 0.8);
        threaded_contracts.push_back(threaded.prepareJointContraction(
            positions, context, gpr::linalg::LocalExecutor(threads)));
    }
    EXPECT_EQ(chart->coordinate_calls, 3);
    EXPECT_EQ(chart->jacobian_calls, 3);
    kernel.setLengthScale(1.7);
    for (const auto mode:
         {Kernel::Derivative::Value, Kernel::Derivative::LogMagnitudeVariance,
          Kernel::Derivative::LogLengthScale,
          Kernel::Derivative::LogLengthScale2}) {
        reference.setDerivative(mode);
        const auto joint = reference.jointEnergyGradientCovariance(positions);
        for (Eigen::Index first = 0; first < 3; ++first) {
            const Eigen::Index count = 3 - first;
            Eigen::MatrixXd weight(10 * count, 30), selected(10 * count, 30);
            for (Eigen::Index col = 0; col < weight.cols(); ++col)
                for (Eigen::Index row = 0; row < weight.rows(); ++row)
                    weight(row, col) = std::sin(0.3 * row - 0.7 * col);
            for (Eigen::Index channel = 0; channel < 10; ++channel)
                selected.middleRows(channel * count, count) =
                    joint.middleRows(channel * 3 + first, count);
            const double expected = (weight.array() * selected.array()).sum();
            const double actual = contract(first, weight, mode);
            EXPECT_NEAR(actual, expected, 5e-13 * (1.0 + std::abs(expected)));
            const auto expected_bits = std::bit_cast<std::uint64_t>(actual);
            for (std::size_t i = 0; i < threaded_contracts.size(); ++i) {
                EXPECT_EQ(std::bit_cast<std::uint64_t>(
                              threaded_contracts[i](first, weight, mode)),
                          expected_bits)
                    << contraction_threads[i] << " prepared threads";
            }
        }
    }
    EXPECT_EQ(chart->coordinate_calls, 3);
    EXPECT_EQ(chart->jacobian_calls, 3);
    EXPECT_EQ(contract(3, Eigen::MatrixXd(0, 30), Kernel::Derivative::Value),
              0.0);
    Eigen::MatrixXd invalid = Eigen::MatrixXd::Zero(10, 30);
    if (context.rank == 0)
        invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(contract(0, invalid, Kernel::Derivative::Value),
                 std::exception);
    EXPECT_THROW(
        contract(-1, Eigen::MatrixXd::Zero(10, 30), Kernel::Derivative::Value),
        std::exception);
    EXPECT_THROW(
        contract(2, Eigen::MatrixXd::Zero(20, 30), Kernel::Derivative::Value),
        std::exception);
}

TEST(ManifoldEnergyForceKernelTest,
     OwnedWeightRowsMatchFiniteDifferenceAndCoverEveryGeometryOnce)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    constexpr Eigen::Index rows = 35, channels = 10;
    Eigen::MatrixXd positions(rows, channels - 1);
    for (Eigen::Index row = 0; row < rows; ++row) {
        positions.row(row) = anchorPositions().transpose();
        positions(row, 3) += 0.003 * row;
        positions(row, 7) -= 0.001 * row;
    }
    Eigen::MatrixXd weight(rows * channels, rows * channels);
    for (Eigen::Index col = 0; col < weight.cols(); ++col)
        for (Eigen::Index row = 0; row < weight.rows(); ++row)
            weight(row, col) = std::sin(0.17 * row + 0.13 * col);
    const std::vector<std::shared_ptr<const gpr::geometry::CoordinateChart>>
        charts{makeChart(),
               std::make_shared<gpr::geometry::AffineCoordinateChart>(
                   anchorPositions(), Eigen::MatrixXd(0, channels - 1))};
    for (const auto& chart: charts) {
        Kernel kernel(chart, 1.3, 0.8);
        Eigen::VectorXd visits = Eigen::VectorXd::Zero(rows);
        Eigen::Index local_rows = 0;
        const auto derivative =
            kernel.contractJointLogHyperparameterDerivatives(
                positions,
                [&](Eigen::Index first, Eigen::Index count) {
                    EXPECT_GT(count, 0);
                    EXPECT_LE(count, 16);
                    visits.segment(first, count).array() += 1.0;
                    local_rows += count;
                    Eigen::MatrixXd selected(count * channels, weight.cols());
                    for (Eigen::Index channel = 0; channel < channels;
                         ++channel)
                        selected.middleRows(channel * count, count) =
                            weight.middleRows(channel * rows + first, count);
                    return selected;
                },
                context, gpr::linalg::LocalExecutor(1));
        EXPECT_GE(local_rows, rows / context.nprocs);
        EXPECT_LE(local_rows, (rows + context.nprocs - 1) / context.nprocs);
        gpr::linalg::ordered_sum_bcast(visits.data(), rows, context);
        EXPECT_EQ(visits, Eigen::VectorXd::Ones(rows));
        constexpr double h = 1e-5;
        for (Eigen::Index parameter = 0; parameter < 2; ++parameter) {
            Kernel plus(chart, 1.3, 0.8), minus(chart, 1.3, 0.8);
            if (parameter == 0) {
                plus.setMagnitudeVariance(1.3 * std::exp(h));
                minus.setMagnitudeVariance(1.3 * std::exp(-h));
            } else {
                plus.setLengthScale(0.8 * std::exp(h));
                minus.setLengthScale(0.8 * std::exp(-h));
            }
            const Eigen::MatrixXd difference =
                (plus.jointEnergyGradientCovariance(positions) -
                 minus.jointEnergyGradientCovariance(positions)) /
                (2.0 * h);
            const double expected = (weight.array() * difference.array()).sum();
            EXPECT_NEAR(derivative(parameter), expected,
                        2e-7 * (1.0 + std::abs(expected)));
        }
    }
}

TEST(ManifoldEnergyForceKernelTest, OwnedWeightRowsCompensateCancellation)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    constexpr Eigen::Index rows = 35;
    const Eigen::MatrixXd positions =
        queryPositions().topRows(1).replicate(rows, 1);
    const Eigen::Index channels = positions.cols() + 1;
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    Kernel kernel(makeChart(), 1.0, 0.8);
    Eigen::MatrixXd weights =
        Eigen::MatrixXd::Zero(rows * channels, rows * channels);
    // Identical geometries have unit energy covariance and zero log-length
    // derivative. Both the column and row reductions must retain the units
    // between opposite large terms: (1e16 + 1 - 1e16) + (1e16 + 2 - 1e16).
    weights(0, 0) = 1e16;
    weights(0, 1) = 1.0;
    weights(0, 2) = -1e16;
    weights(1, 0) = 1e16;
    weights(2, 0) = 2.0;
    weights(3, 0) = -1e16;
    const auto select = [&](Eigen::Index first, Eigen::Index count) {
        Eigen::MatrixXd block(count * channels, rows * channels);
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            block.middleRows(channel * count, count) =
                weights.middleRows(channel * rows + first, count);
        return block;
    };
    const auto derivative = kernel.contractJointLogHyperparameterDerivatives(
        positions, select, context, gpr::linalg::LocalExecutor(1));
    EXPECT_DOUBLE_EQ(derivative(0), 3.0);
    EXPECT_DOUBLE_EQ(derivative(1), 0.0);
}

TEST(ManifoldEnergyForceKernelTest,
     OwnedWeightRowsAreReproducibleAcrossExecutionPartitions)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    constexpr Eigen::Index rows = 35;
    Eigen::MatrixXd positions = queryPositions().topRows(1).replicate(rows, 1);
    for (Eigen::Index i = 0; i < rows; ++i)
        positions(i, 4) += 0.003 * i;
    const Eigen::Index channels = positions.cols() + 1;
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    Kernel kernel(makeChart(), 1.3, 0.8);
    const auto select = [&](Eigen::Index first, Eigen::Index count) {
        Eigen::MatrixXd block(count * channels, rows * channels);
        for (Eigen::Index column = 0; column < block.cols(); ++column)
            for (Eigen::Index channel = 0; channel < channels; ++channel)
                for (Eigen::Index row = 0; row < count; ++row)
                    block(channel * count + row, column) = std::sin(
                        0.1 * (channel * rows + first + row) - 0.3 * column);
        return block;
    };
    const auto expected = kernel.contractJointLogHyperparameterDerivatives(
        positions, select, gpr::linalg::MpiContext::local(),
        gpr::linalg::LocalExecutor(1));
    std::vector<int> workers{1};
    if (gpr::linalg::LocalExecutor::parallelAvailable()) workers.push_back(3);
    for (const int threads: workers) {
        const auto actual = kernel.contractJointLogHyperparameterDerivatives(
            positions, select, context, gpr::linalg::LocalExecutor(threads));
        EXPECT_DOUBLE_EQ(actual(0), expected(0));
        EXPECT_DOUBLE_EQ(actual(1), expected(1));
    }
}

TEST(ManifoldEnergyForceKernelTest,
     OwnedWeightRowsPropagateFailuresAndPermitIdleRanks)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    Kernel kernel(makeChart(), 1.3, 0.8);
    const Eigen::MatrixXd positions = queryPositions();
    const Eigen::Index channels = positions.cols() + 1;
    Eigen::Index calls = 0;
    const auto weights = [&](Eigen::Index, Eigen::Index count) {
        ++calls;
        return Eigen::MatrixXd::Ones(count * channels,
                                     positions.rows() * channels)
            .eval();
    };
    const auto result = kernel.contractJointLogHyperparameterDerivatives(
        positions, weights, context, gpr::linalg::LocalExecutor(1));
    EXPECT_TRUE(result.allFinite());
    if (context.nprocs > positions.rows()) EXPECT_LE(calls, 1);
    calls = 0;
    EXPECT_EQ(kernel.contractJointLogHyperparameterDerivatives(
                  Eigen::MatrixXd(0, positions.cols()), weights, context,
                  gpr::linalg::LocalExecutor(1)),
              Eigen::Vector2d::Zero());
    EXPECT_EQ(calls, 0);
    const auto failing = [&](Eigen::Index first, Eigen::Index count) {
        if (context.rank == context.nprocs - 1)
            throw std::runtime_error("weight construction failed");
        return weights(first, count);
    };
    EXPECT_THROW(
        kernel.contractJointLogHyperparameterDerivatives(
            positions, failing, context, gpr::linalg::LocalExecutor(1)),
        std::exception);
    const auto malformed = [&](Eigen::Index first, Eigen::Index count) {
        Eigen::MatrixXd matrix = weights(first, count);
        if (context.rank == context.nprocs - 1)
            matrix.conservativeResize(matrix.rows() - 1, matrix.cols());
        return matrix;
    };
    EXPECT_THROW(
        kernel.contractJointLogHyperparameterDerivatives(
            positions, malformed, context, gpr::linalg::LocalExecutor(1)),
        std::exception);
}

TEST(ManifoldEnergyForceKernelTest,
     FactoredWeightsMatchIndependentChannelBlocks)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    constexpr Eigen::Index rows = 19, channels = 10, columns = 7;
    Eigen::MatrixXd positions =
        anchorPositions().transpose().replicate(rows, 1);
    for (Eigen::Index i = 0; i < rows; ++i) {
        positions(i, 3) += 0.021 * i;
        positions(i, 7) -= 0.013 * i;
    }
    Eigen::MatrixXd constraints = Eigen::MatrixXd::Zero(3, channels - 1);
    for (Eigen::Index atom = 0; atom < 3; ++atom)
        constraints.middleCols(3 * atom, 3).setIdentity();
    auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchorPositions(), constraints);
    Eigen::MatrixXd left(rows * channels, columns), right(left.rows(), columns);
    for (Eigen::Index j = 0; j < columns; ++j)
        for (Eigen::Index i = 0; i < left.rows(); ++i) {
            left(i, j) = std::sin(0.17 * i + 0.23 * j);
            right(i, j) = std::cos(0.13 * i - 0.31 * j);
        }
    const Eigen::MatrixXd weight = left * right.transpose();
    const auto select = [&](const Eigen::MatrixXd& factor, Eigen::Index first,
                            Eigen::Index count) {
        Eigen::MatrixXd block(count * channels, columns);
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            block.middleRows(channel * count, count) =
                factor.middleRows(channel * rows + first, count);
        return block;
    };
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    for (const double length: {0.8, 1e80}) {
        Kernel kernel(chart, 1.3, length);
        Eigen::VectorXd visits = Eigen::VectorXd::Zero(rows);
        const auto result = kernel.contractJointLogHyperparameterDerivatives(
            positions,
            [&](Eigen::Index first, Eigen::Index count) {
                EXPECT_EQ(count, 1);
                visits.segment(first, count).array() += 1.0;
                return select(left, first, count);
            },
            [&](Eigen::Index first, Eigen::Index count) {
                EXPECT_EQ(count, 1);
                return select(right, first, count);
            },
            context, gpr::linalg::LocalExecutor(1));
        gpr::linalg::ordered_sum_bcast(visits.data(), visits.size(), context);
        EXPECT_EQ(visits, Eigen::VectorXd::Ones(rows));
        for (Eigen::Index parameter = 0; parameter < 2; ++parameter) {
            Kernel reference(chart, 1.3, length);
            reference.setDerivative(
                parameter == 0 ? Kernel::Derivative::LogMagnitudeVariance
                               : Kernel::Derivative::LogLengthScale);
            long double expected = 0.0L;
            for (Eigen::Index a = -1; a < channels - 1; ++a)
                for (Eigen::Index b = -1; b < channels - 1; ++b) {
                    const auto block =
                        reference.covarianceBlock(positions, positions, a, b);
                    for (Eigen::Index j = 0; j < rows; ++j)
                        for (Eigen::Index i = 0; i < rows; ++i)
                            expected +=
                                static_cast<long double>(block(i, j)) *
                                weight((a + 1) * rows + i, (b + 1) * rows + j);
                }
            EXPECT_NEAR(
                result(parameter), static_cast<double>(expected),
                5e-11 * (1.0 + std::abs(static_cast<double>(expected))));
        }
    }
}

TEST(ManifoldEnergyForceKernelTest,
     FactoredWeightsPreserveCompensatedCancellation)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    constexpr Eigen::Index rows = 35, channels = 10;
    const Eigen::MatrixXd positions =
        anchorPositions().transpose().replicate(rows, 1);
    const auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        anchorPositions(), Eigen::MatrixXd(0, channels - 1));
    Kernel kernel(chart, 1.0, 0.8);
    Eigen::MatrixXd left = Eigen::MatrixXd::Zero(rows * channels, 3);
    Eigen::MatrixXd right = left;
    left.row(0) << 1e16, 1.0, -1e16;
    left.row(1) << 1e16, 2.0, -1e16;
    right.row(0).setOnes();
    const auto select = [&](const Eigen::MatrixXd& factor, Eigen::Index first,
                            Eigen::Index count) {
        Eigen::MatrixXd block(count * channels, factor.cols());
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            block.middleRows(channel * count, count) =
                factor.middleRows(channel * rows + first, count);
        return block;
    };
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    const auto result = kernel.contractJointLogHyperparameterDerivatives(
        positions,
        [&](Eigen::Index first, Eigen::Index count) {
            return select(left, first, count);
        },
        [&](Eigen::Index first, Eigen::Index count) {
            return select(right, first, count);
        },
        context, gpr::linalg::LocalExecutor(1));
    EXPECT_DOUBLE_EQ(result(0), 3.0);
    EXPECT_DOUBLE_EQ(result(1), 0.0);
}

TEST(ManifoldEnergyForceKernelTest,
     FactoredWeightsCompensateMixedAndGradientChannels)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    Eigen::MatrixXd positions(2, 1);
    positions << 1.0, 0.0;
    const auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        Eigen::VectorXd::Zero(1), Eigen::MatrixXd(0, 1));
    Kernel kernel(chart, 1.0, 1.0);
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    const double k = std::exp(-0.5);
    for (const bool gradient_only: {false, true}) {
        const Eigen::Index columns = gradient_only ? 3 : 2;
        Eigen::MatrixXd left = Eigen::MatrixXd::Zero(4, columns);
        Eigen::MatrixXd right = left;
        if (gradient_only) {
            // GG's metric and directional factors each contain the unit
            // between opposite large terms. At delta=1 the magnitude
            // derivative cancels, and the log-length derivative is 2*k.
            left.row(2) << 1e16, 1.0, -1e16;
            right.row(3).setOnes();
        } else {
            // EE contributes one unit; opposite EG and GE terms of size
            // 1e16 cancel in both parameter derivatives.
            left.row(0) << 1.0, 1e16;
            left.row(2) << 1e16, 0.0;
            right.row(1) << 1.0, 0.0;
            right.row(3) << 0.0, 1.0;
        }
        const auto select = [&](const Eigen::MatrixXd& factor,
                                Eigen::Index first, Eigen::Index count) {
            Eigen::MatrixXd block(2 * count, columns);
            block.topRows(count) = factor.middleRows(first, count);
            block.bottomRows(count) = factor.middleRows(2 + first, count);
            return block;
        };
        const auto result = kernel.contractJointLogHyperparameterDerivatives(
            positions,
            [&](Eigen::Index first, Eigen::Index count) {
                return select(left, first, count);
            },
            [&](Eigen::Index first, Eigen::Index count) {
                return select(right, first, count);
            },
            context, gpr::linalg::LocalExecutor(1));
        EXPECT_DOUBLE_EQ(result(0), gradient_only ? 0.0 : k);
        EXPECT_DOUBLE_EQ(result(1), gradient_only ? 2.0 * k : k);
    }
}

TEST(ManifoldEnergyForceKernelTest,
     FactoredWeightsRetainUnderflowRescuedDirectionalTerm)
{
    using Kernel = gpr::ManifoldEnergyForceKernel;
    Eigen::MatrixXd positions(2, 2);
    positions << 1.0, 1.0, 0.0, 0.0;
    const auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        Eigen::Vector2d::Zero(), Eigen::MatrixXd(0, 2));
    const double length = std::ldexp(1.0, 300);
    const double a = std::ldexp(1.0, -600);
    EXPECT_EQ(a * a, 0.0);
    Kernel kernel(chart, 1.0, length);
    Eigen::MatrixXd left = Eigen::MatrixXd::Zero(6, 1);
    Eigen::MatrixXd right = left;
    left(2, 0) = length;
    right(5, 0) = length;
    // The metric contraction vanishes. The directional factor product is
    // 2^600, so its weighted contribution is -2^-600 even though a^2 alone
    // is unrepresentable. Inward scaling retains both log derivatives.
    const auto select = [&](const Eigen::MatrixXd& factor, Eigen::Index first,
                            Eigen::Index count) {
        Eigen::MatrixXd block(3 * count, 1);
        for (Eigen::Index channel = 0; channel < 3; ++channel)
            block.middleRows(channel * count, count) =
                factor.middleRows(2 * channel + first, count);
        return block;
    };
    auto context = gpr::linalg::MpiContext::local();
#ifdef GPR_LINALG_SCALAPACK
    auto& runtime = gpr::linalg::DistributedState::instance();
    runtime.initialize();
    context = runtime.communication()->view();
#endif
    const auto result = kernel.contractJointLogHyperparameterDerivatives(
        positions,
        [&](Eigen::Index first, Eigen::Index count) {
            return select(left, first, count);
        },
        [&](Eigen::Index first, Eigen::Index count) {
            return select(right, first, count);
        },
        context, gpr::linalg::LocalExecutor(1));
    EXPECT_DOUBLE_EQ(result(0), -a);
    EXPECT_DOUBLE_EQ(result(1), 4.0 * a);
}

}  // namespace
