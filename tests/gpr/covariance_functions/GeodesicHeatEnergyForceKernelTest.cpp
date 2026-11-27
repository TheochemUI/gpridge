// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>

#include "../../../gpr/auxiliary/AdditionalFunctionality.h"
#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/GeodesicCovarianceEvidence.h"
#include "../../../gpr/covariance_functions/GeodesicHeatEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"

namespace {

gpr::AtomsConfiguration makeTriatomicConfiguration()
{
    gpr::AtomsConfiguration configuration;
    configuration.positions.resize(1, 9);
    configuration.positions << -1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0;
    configuration.is_frozen.resize(1, 3);
    configuration.is_frozen.setConstant(MOVING_ATOM);
    configuration.id.resize(1, 3);
    configuration.id << 0, 1, 2;
    configuration.type.resize(1, 3);
    configuration.type.setZero();
    configuration.atoms_mov.resize(3);
    configuration.atoms_mov.type.resize(1, 3);
    configuration.atoms_mov.type.setZero();
    for (gpr::Index_t atom = 0; atom < 3; ++atom) {
        gpr::coord::set(configuration.atoms_mov.positions, 0, atom,
                        gpr::coord::at(configuration.positions, atom));
    }
    configuration.atomicNrs.resize(1, 3);
    configuration.atomicNrs << 1, 6, 7;
    configuration.pairtype.resize(1, 1);
    configuration.pairtype(0, 0) = 0;
    configuration.n_pt = 1;
    return configuration;
}

gpr::Coord linearReferencePath()
{
    gpr::Coord path(5, 9);
    path.row(0) << -1.25, 0.0, 0.0, 0.0, 0.0, 0.0, 1.05, 0.0, 0.0;
    path.row(1) << -1.20, 0.0, 0.0, 0.0, 0.0, 0.0, 1.08, 0.0, 0.0;
    path.row(2) << -1.15, 0.0, 0.0, 0.0, 0.0, 0.0, 1.12, 0.0, 0.0;
    path.row(3) << -1.10, 0.0, 0.0, 0.0, 0.0, 0.0, 1.17, 0.0, 0.0;
    path.row(4) << -1.06, 0.0, 0.0, 0.0, 0.0, 0.0, 1.23, 0.0, 0.0;
    return path;
}

gpr::FieldMatrixd unitLengthScale()
{
    gpr::FieldMatrixd length_scale(1, 1);
    length_scale(0, 0) = 1.0;
    return length_scale;
}

gpr::Coord queryPositions()
{
    gpr::Coord query(2, 9);
    query.row(0) = linearReferencePath().row(1);
    query.row(1) = linearReferencePath().row(3);
    query(0, 1) = 0.02;
    query(1, 4) = -0.03;
    return query;
}

gpr::Observation linearHarmonicObservations(double spring)
{
    const gpr::Coord path = linearReferencePath();
    gpr::Observation observation;
    observation.R = path;
    observation.E.resize(path.rows(), 1);
    observation.G = Eigen::MatrixXd::Zero(path.rows(), path.cols());
    constexpr double equilibrium_left = 1.15;
    constexpr double equilibrium_right = 1.12;
    for (Eigen::Index row = 0; row < path.rows(); ++row) {
        const double left = path(row, 3) - path(row, 0);
        const double right = path(row, 6) - path(row, 3);
        const double left_displacement = left - equilibrium_left;
        const double right_displacement = right - equilibrium_right;
        observation.E(row, 0) = 0.5 * spring *
                                (left_displacement * left_displacement +
                                 right_displacement * right_displacement);
        observation.G(row, 0) = -spring * left_displacement;
        observation.G(row, 3) =
            spring * (left_displacement - right_displacement);
        observation.G(row, 6) = spring * right_displacement;
    }
    return observation;
}

gpr::InputParameters weakAtomisticParameters()
{
    gpr::InputParameters parameters;
    parameters.magnSigma2.value = 1.0e-8;
    parameters.constSigma2.value = 0.0;
    parameters.sigma2.value = 1.0e-10;
    parameters.jitter_sigma2.value = 1.0e-12;
    return parameters;
}

gpr::Coord rigidlyTransform(const gpr::Coord& positions)
{
    gpr::Coord transformed = positions;
    Eigen::Matrix3d rotation;
    rotation << 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    const Eigen::Vector3d translation(0.7, -0.4, 0.2);
    for (Eigen::Index row = 0; row < transformed.rows(); ++row) {
        for (Eigen::Index atom = 0; atom < 3; ++atom) {
            transformed.row(row).segment<3>(3 * atom) =
                (rotation *
                     positions.row(row).segment<3>(3 * atom).transpose() +
                 translation)
                    .transpose();
        }
    }
    return transformed;
}

TEST(GeodesicHeatEnergyForceKernelTest,
     JointTensorIsSymmetricPositiveSemidefiniteAtLinearPath)
{
    const gpr::GeodesicHeatEnergyForceKernel kernel(
        linearReferencePath(), makeTriatomicConfiguration(), unitLengthScale(),
        /*covariance_weight=*/0.8);
    const gpr::Coord query = queryPositions();

    const Eigen::MatrixXd covariance =
        kernel.jointEnergyGradientCovariance(query);

    const Eigen::Index expected = query.rows() * (query.cols() + 1);
    ASSERT_EQ(covariance.rows(), expected);
    ASSERT_EQ(covariance.cols(), expected);
    EXPECT_TRUE(covariance.allFinite());
    EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1.0e-12));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(covariance);
    ASSERT_EQ(eigensolver.info(), Eigen::Success);
    const double roundoff =
        std::numeric_limits<double>::epsilon() * covariance.norm() * expected;
    EXPECT_GE(eigensolver.eigenvalues().minCoeff(), -roundoff);
}

TEST(GeodesicHeatEnergyForceKernelTest,
     JointTensorUsesObservationChannelOrdering)
{
    const gpr::GeodesicHeatEnergyForceKernel kernel(
        linearReferencePath(), makeTriatomicConfiguration(), unitLengthScale(),
        /*covariance_weight=*/1.1);
    const gpr::Coord positions = queryPositions();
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
                covariance.block(row0, col0, n, n).isApprox(block, 1.0e-12));
        }
    }
}

TEST(GeodesicHeatEnergyForceKernelTest,
     JointFeatureFactorReconstructsCovariance)
{
    const gpr::GeodesicHeatEnergyForceKernel kernel(
        linearReferencePath(), makeTriatomicConfiguration(), unitLengthScale(),
        /*covariance_weight=*/0.9);
    const gpr::Coord positions = queryPositions();

    const Eigen::MatrixXd features =
        kernel.jointEnergyGradientFeatures(positions);
    const Eigen::MatrixXd covariance =
        kernel.jointEnergyGradientCovariance(positions);

    ASSERT_EQ(features.rows(), covariance.rows());
    ASSERT_EQ(features.cols(), kernel.referenceSize());
    EXPECT_TRUE(covariance.isApprox(features * features.transpose(), 1.0e-14));
}

TEST(GeodesicHeatEnergyForceKernelTest, DifferentialBlocksMatchFiniteDifference)
{
    const gpr::GeodesicHeatEnergyForceKernel kernel(
        linearReferencePath(), makeTriatomicConfiguration(), unitLengthScale(),
        /*covariance_weight=*/0.9);
    gpr::Coord x = queryPositions().topRows(1);
    gpr::Coord y = queryPositions().bottomRows(1);
    const Eigen::Index dx = 3;
    const Eigen::Index dy = 7;
    const double eps = std::cbrt(std::numeric_limits<double>::epsilon());

    gpr::Coord yp = y;
    gpr::Coord ym = y;
    yp(0, dy) += eps;
    ym(0, dy) -= eps;
    const double energy_gradient_fd =
        (kernel.covarianceBlock(x, yp, -1, -1)(0, 0) -
         kernel.covarianceBlock(x, ym, -1, -1)(0, 0)) /
        (2.0 * eps);
    EXPECT_NEAR(kernel.covarianceBlock(x, y, -1, dy)(0, 0), energy_gradient_fd,
                3.0e-7);

    const double gradient_gradient_fd =
        (kernel.covarianceBlock(x, yp, dx, -1)(0, 0) -
         kernel.covarianceBlock(x, ym, dx, -1)(0, 0)) /
        (2.0 * eps);
    EXPECT_NEAR(kernel.covarianceBlock(x, y, dx, dy)(0, 0),
                gradient_gradient_fd, 3.0e-6);
}

TEST(GeodesicHeatEnergyForceKernelTest, EnergyCovarianceIsRigidMotionInvariant)
{
    const gpr::Coord reference = linearReferencePath();
    const gpr::Coord query = queryPositions();
    const gpr::GeodesicHeatEnergyForceKernel original(
        reference, makeTriatomicConfiguration(), unitLengthScale(),
        /*covariance_weight=*/0.8);
    const gpr::GeodesicHeatEnergyForceKernel transformed(
        rigidlyTransform(reference), makeTriatomicConfiguration(),
        unitLengthScale(), /*covariance_weight=*/0.8);

    EXPECT_TRUE(original.covarianceBlock(query, query, -1, -1)
                    .isApprox(transformed.covarianceBlock(
                                  rigidlyTransform(query),
                                  rigidlyTransform(query), -1, -1),
                              1.0e-12));
}

TEST(GeodesicHeatEnergyForceKernelTest, ZeroWeightIsZeroComponent)
{
    const gpr::GeodesicHeatEnergyForceKernel kernel(
        linearReferencePath(), makeTriatomicConfiguration(), unitLengthScale(),
        /*covariance_weight=*/0.0);
    const gpr::Coord query = queryPositions();

    EXPECT_TRUE(kernel.jointEnergyGradientCovariance(query).isZero(0.0));
}

TEST(GeodesicHeatEnergyForceKernelTest,
     SexpatAddsGeodesicComponentToEveryJointBlock)
{
    const gpr::AtomsConfiguration configuration = makeTriatomicConfiguration();
    const gpr::FieldMatrixd length_scale = unitLengthScale();
    const gpr::Coord reference = linearReferencePath();
    gpr::Coord x = queryPositions().topRows(1);
    gpr::Coord y = queryPositions().bottomRows(1);
    constexpr double magnitude = 1.4;
    constexpr double geodesic_weight = 0.7;

    gpr::SexpatCF atomistic;
    atomistic.setConfInfo(configuration);
    atomistic.setMagnSigma2(magnitude);
    atomistic.setLengthScale(length_scale(0, 0));

    gpr::SexpatCF soft;
    soft.setConfInfo(configuration);
    soft.setMagnSigma2(magnitude);
    soft.setLengthScale(length_scale(0, 0));
    soft.setGeodesicHeatReferencePath(reference, geodesic_weight);
    ASSERT_TRUE(soft.usesGeodesicHeatKernel());

    const gpr::GeodesicHeatEnergyForceKernel geodesic(
        reference, configuration, length_scale, geodesic_weight);
    gpr::FieldMatrixd atomistic_ee;
    gpr::FieldMatrixd soft_ee;
    atomistic.calculateCovarianceMatrix(x, y, atomistic_ee);
    soft.calculateCovarianceMatrix(x, y, soft_ee);
    EXPECT_TRUE(soft_ee.isApprox(
        atomistic_ee + geodesic.covarianceBlock(x, y, -1, -1), 1.0e-12));

    gpr::FieldMatrixIdx dx(1, 1);
    gpr::FieldMatrixIdx dy(1, 1);
    dx(0, 0) = 4;
    dy(0, 0) = 8;
    std::vector<gpr::FieldMatrixd> atomistic_blocks;
    std::vector<gpr::FieldMatrixd> soft_blocks;

    atomistic.ginput4(x, y, dx, atomistic_blocks);
    soft.ginput4(x, y, dx, soft_blocks);
    ASSERT_EQ(atomistic_blocks.size(), 1U);
    ASSERT_EQ(soft_blocks.size(), 1U);
    EXPECT_TRUE(soft_blocks[0].isApprox(
        atomistic_blocks[0] + geodesic.covarianceBlock(x, y, 3, -1), 1.0e-12));

    atomistic.ginput3(x, y, dx, dy, atomistic_blocks);
    soft.ginput3(x, y, dx, dy, soft_blocks);
    ASSERT_EQ(atomistic_blocks.size(), 1U);
    ASSERT_EQ(soft_blocks.size(), 1U);
    EXPECT_TRUE(soft_blocks[0].isApprox(
        atomistic_blocks[0] + geodesic.covarianceBlock(x, y, 3, 7), 1.0e-12));
}

TEST(GeodesicHeatEnergyForceKernelTest,
     SexpatZeroGeodesicWeightIsExactAtomisticFallback)
{
    const gpr::AtomsConfiguration configuration = makeTriatomicConfiguration();
    gpr::Coord x = queryPositions().topRows(1);
    gpr::Coord y = queryPositions().bottomRows(1);

    gpr::SexpatCF atomistic;
    atomistic.setConfInfo(configuration);
    atomistic.setMagnSigma2(1.4);
    atomistic.setLengthScale(1.0);

    gpr::SexpatCF fallback;
    fallback.setConfInfo(configuration);
    fallback.setMagnSigma2(1.4);
    fallback.setLengthScale(1.0);
    fallback.setGeodesicHeatReferencePath(linearReferencePath(),
                                          /*covariance_weight=*/0.0);

    gpr::FieldMatrixd atomistic_covariance;
    gpr::FieldMatrixd fallback_covariance;
    atomistic.calculateCovarianceMatrix(x, y, atomistic_covariance);
    fallback.calculateCovarianceMatrix(x, y, fallback_covariance);
    EXPECT_EQ(fallback_covariance, atomistic_covariance);
}

TEST(GeodesicHeatEnergyForceKernelTest,
     HeatOnlyUsesJointCovarianceAssemblyForBothRowLayouts)
{
    const auto configuration = makeTriatomicConfiguration();
    const auto training = linearHarmonicObservations(8.0);
    gpr::GaussianProcessRegression model;
    model.initialize(weakAtomisticParameters(), configuration);
    auto& covariance = model.getSexpAtCovarianceFunction();
    covariance.setMagnSigma2(1.3);
    covariance.setLengthScale(0.4);
    model.setGeodesicHeatPrior(
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            linearReferencePath(), configuration,
            covariance.getAtomisticLengthScaleRef(), 0.7));
    const auto kernel = covariance.assembledOperator();
    const gpr::Coord query = queryPositions();
    aux::AuxiliaryFunctionality auxiliary;
    gpr::EigenMatrix rows, queries;
    Eigen::VectorXd indices, query_indices;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(training.R, rows, indices);
    auxiliary.assembleMatrixOfRepetitiveCoordinates(query, queries,
                                                    query_indices);
    const gpr::EigenMatrix expected_training =
        kernel->jointEnergyGradientCovariance(training.R);
    const gpr::EigenMatrix expected_cross =
        kernel->jointEnergyGradientCrossCovariance(training.R, query);
    for (const bool interleaved: {false, true}) {
        SCOPED_TRACE(interleaved);
        const auto permutation = [interleaved](Eigen::Index count,
                                               Eigen::Index channels) {
            std::vector<Eigen::Index> order(count * channels);
            for (Eigen::Index row = 0; row < count * channels; ++row)
                order[row] = interleaved
                                 ? (row % channels) * count + row / channels
                                 : row;
            return order;
        };
        const auto left = permutation(training.R.rows(), training.R.cols() + 1);
        const auto right = permutation(query.rows(), query.cols() + 1);
        const gpr::EigenMatrix ordered_rows =
            rows(left, Eigen::placeholders::all);
        const gpr::EigenMatrix ordered_queries =
            queries(right, Eigen::placeholders::all);
        const Eigen::VectorXd ordered_indices = indices(left);
        const Eigen::VectorXd ordered_query_indices = query_indices(right);
        gpr::EigenMatrix actual;
        ASSERT_TRUE(model.assembleCompositeJointCovariance(
            ordered_rows, ordered_indices, covariance, actual));
        EXPECT_TRUE(actual.isApprox(expected_training(left, left), 1.0e-12));
        ASSERT_TRUE(model.assembleCompositeJointCrossCovariance(
            ordered_rows, ordered_queries, ordered_indices,
            ordered_query_indices, covariance, actual));
        EXPECT_TRUE(actual.isApprox(expected_cross(left, right), 1.0e-12));
    }
}

TEST(GeodesicHeatEnergyForceKernelTest,
     DenseComposedTrainingCovarianceDoesNotMultiplyByMpiRanks)
{
    const auto configuration = makeTriatomicConfiguration();
    const auto training = linearHarmonicObservations(8.0);
    for (const bool charted: {false, true}) {
        SCOPED_TRACE(charted);
        auto parameters = weakAtomisticParameters();
        parameters.magnSigma2.value = 1.3;
        parameters.constSigma2.value = 0.4;
        parameters.sigma2.value = 0.03;
        parameters.jitter_sigma2.value = 0.0;
        gpr::GaussianProcessRegression model;
        model.initialize(parameters, configuration);
        model.setDisableOutputNormalization(true);
        model.setPrincipledNugget(false);
        auto& covariance = model.getSexpAtCovarianceFunction();
        covariance.setLengthScale(0.4);
        if (charted) {
            auto internals =
                std::make_shared<gpr::geometry::InternalCoordinateSet>(
                    3, std::vector<char>{},
                    std::vector<gpr::geometry::PrimitiveInternal>{
                        gpr::geometry::PrimitiveInternal::bond(0, 1),
                        gpr::geometry::PrimitiveInternal::bond(1, 2)});
            auto chart =
                std::make_shared<gpr::geometry::InternalCoordinateChart>(
                    internals, training.R.row(2).transpose());
            model.setInternalCoordinateChart(chart, 0.65);
        }
        model.setGeodesicHeatPrior(
            std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
                linearReferencePath(), configuration,
                covariance.getAtomisticLengthScaleRef(), 0.7));
        gpr::EigenMatrix expected =
            covariance.assembledOperator()->jointEnergyGradientCovariance(
                training.R);
        expected.topLeftCorner(training.R.rows(), training.R.rows()).array() +=
            0.4;
        expected.diagonal().array() += 0.03;
        gpr::EigenMatrix rows, local, collective;
        Eigen::VectorXd indices;
        aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
            training.R, rows, indices);
        model.evaluateTrainingCovarianceMatrix(rows, indices, local, true);
        model.evaluateTrainingCovarianceMatrix(rows, indices, collective,
                                               false);
        EXPECT_TRUE(local.isApprox(expected, 1.0e-12));
        EXPECT_TRUE(collective.isApprox(expected, 1.0e-12));
        EXPECT_TRUE(collective.isApprox(local, 1.0e-12));
    }
}

TEST(GeodesicHeatEnergyForceKernelTest,
     HeatParameterBlocksPreserveIndexedObservationRows)
{
    const auto configuration = makeTriatomicConfiguration();
    gpr::SexpatCF base;
    base.setConfInfo(configuration);
    base.setMagnSigma2(1.4);
    base.setLengthScale(0.4);
    gpr::SexpatCF composed;
    composed.setConfInfo(configuration);
    composed.setMagnSigma2(1.4);
    composed.setLengthScale(0.4);
    for (const double heat_weight: {0.7, 1.0e20}) {
        SCOPED_TRACE(heat_weight);
        composed.setGeodesicHeatReferencePath(linearReferencePath(),
                                              heat_weight);
        for (const bool indexed: {false, true}) {
            SCOPED_TRACE(indexed);
            gpr::Coord left(2, indexed ? 10 : 9);
            gpr::Coord right(3, indexed ? 10 : 9);
            left.leftCols(9) = queryPositions();
            right.leftCols(9) = linearReferencePath().topRows(3);
            if (indexed) {
                left.col(9) << 0.0, 1.0;
                right.col(9) << 2.0, 3.0, 4.0;
            }
            gpr::FieldMatrixIdx first(1, 1), second(1, 1);
            first(0, 0) = 1;
            std::vector<gpr::FieldMatrixd> expected, actual;
            const auto compare = [&] {
                ASSERT_EQ(actual.size(), expected.size());
                ASSERT_EQ(actual.size(), 2U);
                for (std::size_t parameter = 0; parameter < expected.size();
                     ++parameter) {
                    EXPECT_TRUE(actual[parameter].isApprox(expected[parameter],
                                                           1.0e-12))
                        << "parameter=" << parameter;
                }
            };
            ASSERT_NO_THROW(
                base.calculateGradOfCovMatrix(left, right, expected));
            ASSERT_NO_THROW(
                composed.calculateGradOfCovMatrix(left, right, actual));
            compare();
            ASSERT_NO_THROW(base.calculateGradOfCovMatrixWithDerivatives(
                left, right, first, expected));
            ASSERT_NO_THROW(composed.calculateGradOfCovMatrixWithDerivatives(
                left, right, first, actual));
            compare();
            for (const gpr::Index_t channel: {1U, 4U}) {
                second(0, 0) = channel;
                ASSERT_NO_THROW(base.calculateGradOfCovMatrixWithDerivatives2(
                    left, right, first, second, expected));
                ASSERT_NO_THROW(
                    composed.calculateGradOfCovMatrixWithDerivatives2(
                        left, right, first, second, actual));
                compare();
            }
        }
    }
}

TEST(GeodesicHeatEnergyForceKernelTest,
     HeatOnlyLikelihoodGradientMatchesTheComposedObjective)
{
    const auto configuration = makeTriatomicConfiguration();
    const auto training = linearHarmonicObservations(8.0);
    auto parameters = weakAtomisticParameters();
    parameters.magnSigma2.value = 1.3;
    parameters.constSigma2.value = 0.4;
    parameters.sigma2.value = 0.03;
    parameters.jitter_sigma2.value = 0.0;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    model.setDisableOutputNormalization(true);
    model.setPrincipledNugget(false);
    model.getSexpAtCovarianceFunction().setLengthScale(0.4);
    model.setGeodesicHeatPrior(
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            linearReferencePath(), configuration,
            model.getSexpAtCovarianceFunction().getAtomisticLengthScaleRef(),
            0.7));
    const Eigen::VectorXd theta =
        model.getSexpAtCovarianceFunction().combineParameters();
    aux::AuxiliaryFunctionality auxiliary;
    gpr::EigenMatrix coordinates;
    Eigen::VectorXd indices, targets;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(training.R, coordinates,
                                                    indices);
    auxiliary.assembleVectorFromEnergyAndGradient(training, targets);
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient value(energy, gradient);
    ASSERT_NO_THROW(model.evaluateEnergyAndGradient(theta, coordinates, indices,
                                                    targets, value));
    ASSERT_EQ(gradient.size(), theta.size());
    ASSERT_TRUE(gradient.allFinite());
    for (Eigen::Index parameter = 0; parameter < theta.size(); ++parameter) {
        constexpr double step = 1.0e-5;
        Eigen::VectorXd plus = theta, minus = theta;
        plus(parameter) += step;
        minus(parameter) -= step;
        double positive = 0.0, negative = 0.0;
        Eigen::VectorXd positive_gradient, negative_gradient;
        gpr::EnergyAndGradient upper(positive, positive_gradient),
            lower(negative, negative_gradient);
        ASSERT_NO_THROW(model.evaluateEnergyAndGradient(
            plus, coordinates, indices, targets, upper));
        ASSERT_NO_THROW(model.evaluateEnergyAndGradient(
            minus, coordinates, indices, targets, lower));
        const double numerical = (positive - negative) / (2.0 * step);
        EXPECT_NEAR(gradient(parameter), numerical,
                    2.0e-6 * std::max(1.0, std::abs(numerical)))
            << "parameter=" << parameter;
    }
}

TEST(GeodesicCovarianceEvidenceTest, ZeroTargetSelectsExactFallback)
{
    const Eigen::MatrixXd base = Eigen::MatrixXd::Identity(3, 3);
    Eigen::MatrixXd geodesic = Eigen::MatrixXd::Zero(3, 3);
    geodesic.diagonal() << 0.5, 2.0, 1.0;
    const Eigen::VectorXd target = Eigen::VectorXd::Zero(3);

    EXPECT_EQ(
        gpr::GeodesicCovarianceEvidence::selectWeight(base, geodesic, target),
        0.0);
}

TEST(GeodesicCovarianceEvidenceTest, RankOneRecoversAnalyticWeight)
{
    const Eigen::MatrixXd base = Eigen::MatrixXd::Identity(2, 2);
    Eigen::MatrixXd geodesic = Eigen::MatrixXd::Zero(2, 2);
    geodesic(0, 0) = 2.0;
    Eigen::VectorXd target(2);
    target << 3.0, 0.0;

    const double weight =
        gpr::GeodesicCovarianceEvidence::selectWeight(base, geodesic, target);

    EXPECT_NEAR(weight, 4.0, std::sqrt(std::numeric_limits<double>::epsilon()));
}

TEST(GeodesicCovarianceEvidenceTest,
     WhitenedMultipleModesRecoverSharedAnalyticWeight)
{
    Eigen::MatrixXd lower(3, 3);
    lower << 1.4, 0.0, 0.0, -0.2, 0.9, 0.0, 0.3, 0.1, 1.1;
    const Eigen::MatrixXd base = lower * lower.transpose();

    Eigen::MatrixXd rotation(3, 3);
    rotation << 0.8, -0.6, 0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 1.0;
    Eigen::Vector3d modes;
    modes << 0.5, 2.0, 0.0;
    const Eigen::MatrixXd whitened =
        rotation * modes.asDiagonal() * rotation.transpose();
    const Eigen::MatrixXd geodesic = lower * whitened * lower.transpose();

    constexpr double expected_weight = 3.0;
    Eigen::Vector3d whitened_target;
    whitened_target << std::sqrt(1.0 + expected_weight * modes(0)),
        std::sqrt(1.0 + expected_weight * modes(1)), 0.0;
    const Eigen::VectorXd target = lower * rotation * whitened_target;

    const double weight =
        gpr::GeodesicCovarianceEvidence::selectWeight(base, geodesic, target);

    EXPECT_NEAR(weight, expected_weight,
                4.0 * std::sqrt(std::numeric_limits<double>::epsilon()));
}

TEST(GeodesicCovarianceEvidenceTest,
     FeatureFactorRemainsStableWithIllConditionedBase)
{
    Eigen::Matrix2d base = Eigen::Matrix2d::Zero();
    base(0, 0) = 1.0e-20;
    base(1, 1) = 1.0;
    Eigen::Matrix<double, 2, 1> features;
    features << 2.0e-10, 0.0;
    constexpr double expected_weight = 3.0;
    Eigen::Vector2d target;
    target << 1.0e-10 * std::sqrt(1.0 + 4.0 * expected_weight), 0.0;

    const double weight =
        gpr::GeodesicCovarianceEvidence::selectWeightFromFeatures(
            base, features, target);

    EXPECT_NEAR(weight, expected_weight,
                4.0 * std::sqrt(std::numeric_limits<double>::epsilon()));
}

TEST(GeodesicHeatEnergyForceKernelTest,
     RegressionFitsAndMaterializesSoftPriorAtLinearGeometry)
{
    const gpr::AtomsConfiguration configuration = makeTriatomicConfiguration();
    const gpr::Observation training = linearHarmonicObservations(8.0);
    gpr::GaussianProcessRegression model;
    model.initialize(weakAtomisticParameters(), configuration);
    model.setDisableOutputNormalization(true);
    model.setHyperparameters(training, configuration,
                             /*update_sexpat_cf_param=*/false,
                             /*update_const_cf_param=*/false,
                             /*update_sqrt_prior_param=*/false);
    model.getSexpAtCovarianceFunction().setLengthScale(1.0);
    model.setHssvdBackend(true);

    const double weight =
        model.fitGeodesicHeatPrior(linearReferencePath(), training);

    EXPECT_GT(weight, 0.0);
    EXPECT_TRUE(model.getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
    EXPECT_FALSE(model.getHssvdBackend());

    gpr::Observation query;
    query.R = linearReferencePath().middleRows(2, 1);
    model.calculatePotentialDispatched(query);
    EXPECT_TRUE(query.E.allFinite());
    EXPECT_TRUE(query.G.allFinite());
}

TEST(GeodesicHeatEnergyForceKernelTest,
     HeatAmplitudeRefitPreservesItsIndependentPairMetric)
{
    const auto configuration = makeTriatomicConfiguration();
    const auto training = linearHarmonicObservations(8.0);
    gpr::GaussianProcessRegression model;
    model.initialize(weakAtomisticParameters(), configuration);
    model.setDisableOutputNormalization(true);
    model.setHyperparameters(training, configuration, false, false, false);
    auto& covariance = model.getSexpAtCovarianceFunction();
    covariance.setLengthScale(1.0);
    model.setGeodesicHeatPrior(
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            linearReferencePath(), configuration,
            covariance.getAtomisticLengthScaleRef(), 0.7));
    const gpr::FieldMatrixd heat_metric =
        covariance.geodesicHeatKernel()->atomisticLengthScales();
    covariance.setLengthScale(0.4);
    gpr::Coord reference = linearReferencePath();
    reference(2, 0) -= 0.01;
    const double weight = model.fitGeodesicHeatPrior(reference, training);
    ASSERT_GT(weight, 0.0);
    ASSERT_TRUE(covariance.usesGeodesicHeatKernel());
    EXPECT_EQ(covariance.getAtomisticLengthScaleRef()(0, 0), 0.4);
    EXPECT_EQ(covariance.geodesicHeatKernel()->atomisticLengthScales(),
              heat_metric);
    EXPECT_EQ(covariance.geodesicHeatKernel()->referencePath(), reference);
    const gpr::GeodesicHeatEnergyForceKernel expected(reference, configuration,
                                                      heat_metric, weight);
    EXPECT_TRUE(
        covariance.geodesicHeatJointEnergyGradientCovariance(training.R)
            .isApprox(expected.jointEnergyGradientCovariance(training.R),
                      1.0e-12));
}

TEST(GeodesicHeatEnergyForceKernelTest,
     ComposedPosteriorMatchesJointConditioningAndCartesianCurvature)
{
    const auto configuration = makeTriatomicConfiguration();
    const auto training = linearHarmonicObservations(8.0);
    auto parameters = weakAtomisticParameters();
    parameters.magnSigma2.value = 1.3;
    parameters.constSigma2.value = 0.4;
    parameters.sigma2.value = 0.03;
    parameters.jitter_sigma2.value = 0.0;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    model.setDisableOutputNormalization(true);
    model.setPrincipledNugget(false);
    model.getSexpAtCovarianceFunction().setLengthScale(0.4);
    auto internals = std::make_shared<gpr::geometry::InternalCoordinateSet>(
        3, std::vector<char>{},
        std::vector<gpr::geometry::PrimitiveInternal>{
            gpr::geometry::PrimitiveInternal::bond(0, 1),
            gpr::geometry::PrimitiveInternal::bond(1, 2)});
    auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
        internals, training.R.row(2).transpose());
    ASSERT_TRUE(chart->valid());
    model.setInternalCoordinateChart(chart, 0.65);
    auto& kernel = model.getSexpAtCovarianceFunction();
    kernel.setGeodesicHeatReferencePath(linearReferencePath(), 0.7);
    model.updateModelWithFullData(training);
    const auto composed = kernel.assembledOperator();
    ASSERT_NE(composed, nullptr);
    const Eigen::Index count = training.R.rows();
    gpr::EigenMatrix covariance =
        composed->jointEnergyGradientCovariance(training.R);
    covariance.topLeftCorner(count, count).array() += 0.4;
    covariance.diagonal().array() += 0.03;
    Eigen::VectorXd targets;
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleVectorFromEnergyAndGradient(training, targets);
    const Eigen::LLT<gpr::EigenMatrix> factor(covariance);
    ASSERT_EQ(factor.info(), Eigen::Success);

    gpr::Observation query;
    query.R = queryPositions();
    const Eigen::Index queries = query.R.rows();
    gpr::EigenMatrix cross =
        composed->jointEnergyGradientCrossCovariance(query.R, training.R);
    cross.topLeftCorner(queries, count).array() += 0.4;
    const Eigen::VectorXd expected_mean = cross * factor.solve(targets);
    model.calculatePotentialDispatched(query);
    Eigen::VectorXd actual_mean;
    auxiliary.assembleVectorFromEnergyAndGradient(query, actual_mean);
    EXPECT_LE((actual_mean - expected_mean).norm(),
              1.0e-9 * std::max(1.0, expected_mean.norm()));

    gpr::EigenMatrix prior = composed->jointEnergyGradientCovariance(query.R);
    prior.topLeftCorner(queries, queries).array() += 0.4;
    const gpr::EigenMatrix expected_covariance =
        prior - cross * factor.solve(cross.transpose());
    gpr::EigenMatrix actual_covariance;
    model.calculateObservationPosteriorCovariance(query.R, actual_covariance);
    EXPECT_LE((actual_covariance - expected_covariance).norm(),
              1.0e-9 * std::max(1.0, expected_covariance.norm()));
    model.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    model.calculateVarianceDispatched(query);
    Eigen::VectorXd actual_variance;
    auxiliary.assembleVectorFromEnergyAndGradient(query, actual_variance);
    EXPECT_LE((actual_variance - expected_covariance.diagonal()).norm(),
              1.0e-9 * std::max(1.0, expected_covariance.norm()));

    const gpr::Coord position = query.R.topRows(1);
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.2, 0.4);
    Eigen::VectorXd action;
    const auto calls = model.getNumberOfPotentialCalls();
    ASSERT_TRUE(model.calculateMeanHessianVectorDispatched(position, direction,
                                                           action));
    EXPECT_EQ(model.getNumberOfPotentialCalls(), calls);
    const Eigen::VectorXd reference_weights = factor.solve(targets);
    EXPECT_TRUE(model.getAlpha().isApprox(
        model.rowsInTrainingFactorLayout(reference_weights), 1.0e-10));
    Eigen::VectorXd direct_action;
    ASSERT_TRUE(composed->meanHessianVector(training.R, reference_weights,
                                            position.row(0).transpose(),
                                            direction, direct_action));
    EXPECT_LE((action - direct_action).norm(),
              1.0e-9 * std::max(1.0, direct_action.norm()))
        << "dispatched=" << action.transpose()
        << " direct=" << direct_action.transpose();
    gpr::Observation plus, minus;
    plus.R = position + 1.0e-5 * direction.transpose();
    minus.R = position - 1.0e-5 * direction.transpose();
    model.calculatePotentialDispatched(plus);
    model.calculatePotentialDispatched(minus);
    const Eigen::VectorXd expected_action =
        (plus.G - minus.G).transpose() / 2.0e-5;
    EXPECT_GT(expected_action.norm(), 1.0e-5);
    EXPECT_LE((direct_action - expected_action).norm(),
              2.0e-6 * std::max(1.0, expected_action.norm()));
    EXPECT_LE((action - expected_action).norm(),
              2.0e-6 * std::max(1.0, expected_action.norm()));
}

TEST(GeodesicHeatEnergyForceKernelTest,
     WarmOutputNormalizationPreservesBothCovarianceComponents)
{
    const auto configuration = makeTriatomicConfiguration();
    auto training = linearHarmonicObservations(8.0);
    auto parameters = weakAtomisticParameters();
    parameters.magnSigma2.value = 1.3;
    gpr::GaussianProcessRegression model;
    model.initialize(parameters, configuration);
    model.setDisableOutputNormalization(false);
    model.setHyperparameters(training, configuration, false, false, false);
    auto& kernel = model.getSexpAtCovarianceFunction();
    kernel.setLengthScale(0.4);
    kernel.setGeodesicHeatReferencePath(linearReferencePath(), 0.7);
    const double scale = model.outputScale();
    ASSERT_GT(scale, 0.0);
    const gpr::EigenMatrix expected =
        scale * scale *
        kernel.assembledOperator()->jointEnergyGradientCovariance(training.R);
    const gpr::EigenMatrix expected_heat =
        scale * scale *
        kernel.geodesicHeatJointEnergyGradientCovariance(training.R);
    training.E *= 3.0;
    training.G *= 3.0;
    model.setHyperparameters(training, configuration, false, false, false);
    ASSERT_TRUE(kernel.usesGeodesicHeatKernel());
    const double revised_scale = model.outputScale();
    EXPECT_NEAR(revised_scale, 3.0 * scale, 1.0e-12 * scale);
    const gpr::EigenMatrix actual =
        revised_scale * revised_scale *
        kernel.assembledOperator()->jointEnergyGradientCovariance(training.R);
    const gpr::EigenMatrix actual_heat =
        revised_scale * revised_scale *
        kernel.geodesicHeatJointEnergyGradientCovariance(training.R);
    EXPECT_TRUE(actual.isApprox(expected, 1.0e-12));
    EXPECT_TRUE(actual_heat.isApprox(expected_heat, 1.0e-12));
}

TEST(GeodesicHeatEnergyForceKernelTest,
     EvidenceWeightUsesTheRegularizedTrainingCovariance)
{
    const auto configuration = makeTriatomicConfiguration();
    const auto training = linearHarmonicObservations(8.0);
    gpr::GaussianProcessRegression model;
    model.initialize(weakAtomisticParameters(), configuration);
    model.setDisableOutputNormalization(true);
    model.setHssvdBackend(false);
    model.setHyperparameters(training, configuration, false, false, false);
    model.getSexpAtCovarianceFunction().setLengthScale(1.0);
    model.setPrincipledNugget(true);
    model.setKappaMax(100.0);

    gpr::EigenMatrix rows;
    Eigen::VectorXd indices, targets;
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(training.R, rows, indices);
    auxiliary.assembleVectorFromEnergyAndGradient(training, targets);
    targets.head(training.R.rows()).array() -= model.outputMean();
    targets /= model.outputScale();
    gpr::EigenMatrix base, combined;
    model.evaluateTrainingCovarianceMatrix(rows, indices, base, true);
    model.getSexpAtCovarianceFunction().setGeodesicHeatReferencePath(
        linearReferencePath(), 1.0);
    model.evaluateTrainingCovarianceMatrix(rows, indices, combined, true);
    const gpr::EigenMatrix unit_heat = combined - base;
    const double expected =
        gpr::GeodesicCovarianceEvidence::selectWeight(base, unit_heat, targets);
    ASSERT_GT(expected, 0.0);

    const double fitted =
        model.fitGeodesicHeatPrior(linearReferencePath(), training);
    EXPECT_NEAR(fitted, expected, 1.0e-7 * expected);
    model.evaluateTrainingCovarianceMatrix(rows, indices, combined, true);
    EXPECT_TRUE(combined.isApprox(base + fitted * unit_heat, 1.0e-12));
}

TEST(GeodesicHeatEnergyForceKernelTest,
     RegressionRejectsUnsupportedComponentByExactEvidenceFallback)
{
    const gpr::AtomsConfiguration configuration = makeTriatomicConfiguration();
    gpr::Observation training = linearHarmonicObservations(0.0);
    training.E.setConstant(3.2);
    gpr::GaussianProcessRegression model;
    model.initialize(weakAtomisticParameters(), configuration);
    model.setDisableOutputNormalization(true);
    model.setHyperparameters(training, configuration,
                             /*update_sexpat_cf_param=*/false,
                             /*update_const_cf_param=*/false,
                             /*update_sqrt_prior_param=*/false);
    model.getSexpAtCovarianceFunction().setLengthScale(1.0);

    const double weight =
        model.fitGeodesicHeatPrior(linearReferencePath(), training);

    EXPECT_EQ(weight, 0.0);
    EXPECT_FALSE(model.getSexpAtCovarianceFunction().usesGeodesicHeatKernel());
}

}  // namespace
