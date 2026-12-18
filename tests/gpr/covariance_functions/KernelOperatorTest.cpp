// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ConditionedKernel.h"
#include "../../../gpr/covariance_functions/ConstrainedChartCovariance.h"
#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/linalg/CompensatedSum.h"
#include "../../../structures/Structures.h"
#include "inverse_distance_mean_reference.h"

namespace {

Eigen::VectorXd waterAnchor()
{
    Eigen::VectorXd x(9);
    x << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;
    return x;
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart> makeWaterChart()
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
    return std::make_shared<InternalCoordinateChart>(internals, waterAnchor());
}

Eigen::MatrixXd queryPositions()
{
    Eigen::MatrixXd positions(2, 9);
    positions.row(0) = waterAnchor().transpose();
    positions.row(1) = waterAnchor().transpose();
    positions(1, 0) -= 0.03;
    positions(1, 3) += 0.02;
    positions(1, 4) -= 0.01;
    positions(1, 6) += 0.01;
    positions(1, 7) += 0.04;
    return positions;
}

Eigen::MatrixXd spdLatent(Eigen::Index rank)
{
    Eigen::MatrixXd factor(rank, rank);
    for (Eigen::Index i = 0; i < rank; ++i) {
        for (Eigen::Index j = 0; j < rank; ++j) {
            factor(i, j) = 0.4 + 0.15 * static_cast<double>(i + 1) +
                           0.07 * static_cast<double>(j + 1);
        }
    }
    return factor * factor.transpose() +
           0.25 * Eigen::MatrixXd::Identity(rank, rank);
}

Eigen::VectorXd rigidTranslation(Eigen::Index dimensions)
{
    Eigen::VectorXd translation = Eigen::VectorXd::Zero(dimensions);
    for (Eigen::Index atom = 0; atom < dimensions / 3; ++atom) {
        translation.segment<3>(3 * atom) << 0.2, -0.3, 0.4;
    }
    return translation;
}

void expectSymmetricPositiveSemidefinite(const Eigen::MatrixXd& matrix)
{
    EXPECT_TRUE(matrix.isApprox(matrix.transpose(), 1.0e-12));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(matrix);
    ASSERT_EQ(eigensolver.info(), Eigen::Success);
    const double roundoff = std::numeric_limits<double>::epsilon() *
                            matrix.norm() * static_cast<double>(matrix.rows());
    EXPECT_GE(eigensolver.eigenvalues().minCoeff(), -roundoff);
}

}  // namespace

TEST(KernelOperatorTest, SumIsAdditiveOnJointObservationLayout)
{
    const auto chart = makeWaterChart();
    auto first = std::make_shared<gpr::Pullback>(chart, 2.0, 0.5);
    auto second = std::make_shared<gpr::Pullback>(chart, 1.25, 0.8);
    const gpr::Sum sum({first, second});
    const Eigen::MatrixXd positions = queryPositions();

    const Eigen::MatrixXd assembled =
        sum.jointEnergyGradientCovariance(positions);
    const Eigen::MatrixXd expected =
        first->jointEnergyGradientCovariance(positions) +
        second->jointEnergyGradientCovariance(positions);

    ASSERT_EQ(assembled.rows(), expected.rows());
    EXPECT_TRUE(assembled.isApprox(expected, 1.0e-13));
    EXPECT_TRUE(
        sum.covarianceBlock(positions, positions, -1, -1)
            .isApprox(first->covarianceBlock(positions, positions, -1, -1) +
                          second->covarianceBlock(positions, positions, -1, -1),
                      1.0e-13));
}

TEST(KernelOperatorTest, SumRejectsEmptyOrNullSummands)
{
    EXPECT_THROW((void)gpr::Sum({}), std::invalid_argument);
    EXPECT_THROW((void)gpr::Sum({nullptr}), std::invalid_argument);
}

TEST(KernelOperatorTest, PreparedChartTilesReuseGeometryAndOwnParameters)
{
    class CountingChart final : public gpr::geometry::CoordinateChart {
    public:
        std::shared_ptr<const gpr::geometry::CoordinateChart> source =
            makeWaterChart();
        mutable int coordinates_count = 0, jacobian_count = 0;
        Eigen::Index rank() const noexcept override
        {
            return source->rank();
        }
        const Eigen::VectorXd& anchor() const noexcept override
        {
            return source->anchor();
        }
        const Eigen::MatrixXd& tangentBasis() const noexcept override
        {
            return source->tangentBasis();
        }
        const Eigen::MatrixXd& tangentProjector() const noexcept override
        {
            return source->tangentProjector();
        }
        Eigen::VectorXd coordinates(const Eigen::VectorXd& x) const override
        {
            ++coordinates_count;
            return source->coordinates(x);
        }
        Eigen::MatrixXd jacobian(const Eigen::VectorXd& x) const override
        {
            ++jacobian_count;
            return source->jacobian(x);
        }
    };
    const auto chart = std::make_shared<CountingChart>();
    using Kernel = gpr::ManifoldEnergyForceKernel;
    for (const auto derivative:
         {Kernel::Derivative::Value, Kernel::Derivative::LogMagnitudeVariance,
          Kernel::Derivative::LogLengthScale,
          Kernel::Derivative::LogLengthScale2}) {
        Eigen::MatrixXd positions = queryPositions();
        Kernel reference(chart->source, 1.3, 0.7);
        reference.setDerivative(derivative);
        const Eigen::MatrixXd expected =
            reference.jointEnergyGradientCovariance(positions);
        Kernel::JointCovarianceTileFunction tiles;
        chart->coordinates_count = chart->jacobian_count = 0;
        {
            Kernel kernel(chart, 1.3, 0.7);
            kernel.setDerivative(derivative);
            tiles = kernel.prepareJointCovarianceTiles(positions);
            kernel.setMagnitudeVariance(9.0);
            kernel.setLengthScale(2.0);
            kernel.setDerivative(Kernel::Derivative::Value);
        }
        positions.setZero();
        for (int repeat = 0; repeat < 3; ++repeat)
            for (Eigen::Index i = 1; i >= 0; --i)
                for (Eigen::Index j = 0; j < 2; ++j) {
                    const Eigen::MatrixXd tile = tiles(i, j);
                    ASSERT_EQ(tile.rows(), 10);
                    ASSERT_EQ(tile.cols(), 10);
                    for (Eigen::Index a = 0; a < 10; ++a)
                        for (Eigen::Index b = 0; b < 10; ++b)
                            EXPECT_DOUBLE_EQ(tile(a, b),
                                             expected(2 * a + i, 2 * b + j));
                }
        EXPECT_EQ(chart->coordinates_count, 2);
        EXPECT_EQ(chart->jacobian_count, 2);
        EXPECT_THROW(tiles(-1, 0), std::out_of_range);
        EXPECT_THROW(tiles(0, 2), std::out_of_range);
    }
}

TEST(KernelOperatorTest, MeanProductHandlesEmptyObservationSets)
{
    const gpr::Pullback kernel(makeWaterChart(), 1.3, 0.5);
    const gpr::Coord positions = queryPositions(), empty(0, 9);
    const Eigen::VectorXd weights = Eigen::VectorXd::Ones(20);
    EXPECT_EQ(
        kernel.applyJointCrossCovariance(empty, positions, weights).size(), 0);
    const auto product =
        kernel.applyJointCrossCovariance(positions, empty, Eigen::VectorXd());
    EXPECT_EQ(product.size(), 20);
    EXPECT_EQ(product.norm(), 0.0);
}

TEST(KernelOperatorTest, ProjectSandwichIsNKqNT)
{
    const auto chart = makeWaterChart();
    const gpr::Project project(chart);
    const Eigen::MatrixXd& N = chart->tangentBasis();
    const Eigen::MatrixXd K_q = spdLatent(chart->rank());

    const Eigen::MatrixXd K = project.apply(K_q);

    EXPECT_TRUE(K.isApprox(N * K_q * N.transpose(), 1.0e-13));
    EXPECT_EQ(project.tangentBasis().data(), N.data());
}

TEST(KernelOperatorTest, ProjectSendsOffManifoldDirectionsToZeroVariance)
{
    const auto chart = makeWaterChart();
    const gpr::Project project(chart);
    const Eigen::MatrixXd K_q = spdLatent(chart->rank());
    const Eigen::MatrixXd K = project.apply(K_q);
    const Eigen::VectorXd translation =
        rigidTranslation(project.constrained().ambientDimension());

    EXPECT_TRUE((K * translation).isZero(1.0e-11));
    EXPECT_NEAR(project.ambientVariance(K_q, translation), 0.0, 1.0e-12);
    EXPECT_NEAR(translation.dot(K * translation), 0.0, 1.0e-12);
}

TEST(KernelOperatorTest, PullbackJointTensorIsSymmetricPositiveSemidefinite)
{
    const auto chart = makeWaterChart();
    const gpr::Pullback pullback(chart, 2.5, 0.7);
    const Eigen::MatrixXd positions = queryPositions();

    const Eigen::MatrixXd covariance =
        pullback.jointEnergyGradientCovariance(positions);

    const Eigen::Index expected = positions.rows() * (positions.cols() + 1);
    ASSERT_EQ(covariance.rows(), expected);
    ASSERT_EQ(covariance.cols(), expected);
    expectSymmetricPositiveSemidefinite(covariance);
}

TEST(KernelOperatorTest, PullbackMatchesManifoldEnergyForceKernel)
{
    const auto chart = makeWaterChart();
    constexpr double magnitude = 1.7;
    constexpr double length = 0.6;
    const gpr::ManifoldEnergyForceKernel kernel(chart, magnitude, length);
    const gpr::Pullback pullback(chart, magnitude, length);
    const Eigen::MatrixXd positions = queryPositions();

    EXPECT_TRUE(pullback.jointEnergyGradientCovariance(positions).isApprox(
        kernel.jointEnergyGradientCovariance(positions), 1.0e-13));
    EXPECT_TRUE(
        pullback.covarianceBlock(positions, positions, 0, 2)
            .isApprox(kernel.covarianceBlock(positions, positions, 0, 2),
                      1.0e-13));
}

TEST(KernelOperatorTest, KroneckerIdentityLeavesScalarKernelUnchanged)
{
    Eigen::MatrixXd scalar(2, 2);
    scalar << 1.4, 0.3, 0.3, 0.8;
    const gpr::Kronecker identity = gpr::Kronecker::identity(1);

    const Eigen::MatrixXd K = identity.apply(scalar);

    EXPECT_TRUE(K.isApprox(scalar, 1.0e-15));
}

TEST(KernelOperatorTest, KroneckerAppliesFixedGram)
{
    Eigen::MatrixXd scalar(2, 2);
    scalar << 1.4, 0.3, 0.3, 0.8;
    Eigen::MatrixXd gram(2, 2);
    gram << 2.0, 0.5, 0.5, 1.0;
    const gpr::Kronecker kronecker(gram);

    const Eigen::MatrixXd K = kronecker.apply(scalar);

    ASSERT_EQ(K.rows(), 4);
    EXPECT_TRUE(K.block(0, 0, 2, 2).isApprox(scalar(0, 0) * gram, 1.0e-15));
    EXPECT_TRUE(K.block(0, 2, 2, 2).isApprox(scalar(0, 1) * gram, 1.0e-15));
    EXPECT_TRUE(K.block(2, 2, 2, 2).isApprox(scalar(1, 1) * gram, 1.0e-15));
}

TEST(KernelOperatorTest, KroneckerChartProjectorMatchesConstrainedAmbient)
{
    const auto chart = makeWaterChart();
    const gpr::ConstrainedChartCovariance constrained(chart);
    Eigen::MatrixXd scalar(2, 2);
    scalar << 1.4, 0.3, 0.3, 0.8;
    const gpr::Kronecker kronecker(chart->tangentProjector());

    EXPECT_TRUE(kronecker.apply(scalar).isApprox(
        constrained.kroneckerAmbient(scalar), 1.0e-13));
}

TEST(KernelOperatorTest, KroneckerRejectsInvalidGram)
{
    Eigen::MatrixXd bad(2, 3);
    bad.setOnes();
    EXPECT_THROW((void)gpr::Kronecker(bad), std::invalid_argument);
    EXPECT_THROW((void)gpr::Kronecker::identity(0), std::invalid_argument);
}

TEST(KernelOperatorTest, PullbackRejectsNullSquaredExponential)
{
    EXPECT_THROW((void)gpr::Pullback(nullptr), std::invalid_argument);
}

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

}  // namespace

TEST(KernelOperatorTest, PreparedMixedTilesPreserveAllChannelsAndOwnInputs)
{
    class LinearKernel final : public gpr::KernelOperator {
    public:
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index a,
                                        Eigen::Index b) const override
        {
            if (a < 0 && b < 0) return (left * right.transpose()).array() + 1.0;
            if (a < 0) return left.col(b).replicate(1, right.rows());
            if (b < 0)
                return right.col(a).transpose().replicate(left.rows(), 1);
            return Eigen::MatrixXd::Constant(left.rows(), right.rows(), a == b);
        }
    };
    for (const bool mixed: {false, true}) {
        SCOPED_TRACE(mixed);
        Eigen::MatrixXd positions = linearReferencePath();
        positions(1, 1) = 0.06;
        positions(3, 7) = -0.04;
        const Eigen::Index count = positions.rows();
        gpr::KernelOperator::JointCovarianceTileFunction tiles;
        Eigen::MatrixXd expected;
        {
            auto primitive = std::make_shared<gpr::SexpatCF>();
            primitive->setConfInfo(makeTriatomicConfiguration());
            primitive->setMagnSigma2(1.3);
            primitive->setLengthScale(0.5);
            const auto chart =
                std::make_shared<gpr::geometry::AffineCoordinateChart>(
                    positions.row(0).transpose(), Eigen::MatrixXd(0, 9));
            auto manifold = std::make_shared<gpr::ManifoldEnergyForceKernel>(
                chart, 0.7, 0.9);
            std::shared_ptr<const gpr::KernelOperator> kernel =
                std::make_shared<gpr::Sexpat>(primitive);
            if (mixed)
                kernel = std::make_shared<gpr::Sum>(
                    std::vector<std::shared_ptr<const gpr::KernelOperator>>{
                        kernel, std::make_shared<gpr::Pullback>(manifold),
                        std::make_shared<LinearKernel>()});
            expected = kernel->jointEnergyGradientCovariance(positions);
            tiles = kernel->prepareJointCovarianceTiles(positions);
            ASSERT_TRUE(tiles);
            for (Eigen::Index a = -1; a < 9; ++a)
                for (Eigen::Index b = -1; b < 9; ++b)
                    EXPECT_LT(
                        (expected.block((a + 1) * count, (b + 1) * count, count,
                                        count) -
                         kernel->covarianceBlock(positions, positions, a, b))
                            .norm(),
                        1e-12);
            primitive->setMagnSigma2(200.0);
            primitive->setLengthScale(0.01);
            manifold->setLengthScale(1.7);
        }
        positions.setZero();
        for (Eigen::Index i = count - 1; i >= 0; --i)
            for (Eigen::Index j = 0; j < count; ++j) {
                const Eigen::MatrixXd tile = tiles(i, j);
                ASSERT_EQ(tile.rows(), 10);
                ASSERT_EQ(tile.cols(), 10);
                for (Eigen::Index a = 0; a < 10; ++a)
                    for (Eigen::Index b = 0; b < 10; ++b)
                        EXPECT_DOUBLE_EQ(
                            tile(a, b), expected(a * count + i, b * count + j));
            }
        EXPECT_THROW(tiles(count, 0), std::out_of_range);
        EXPECT_THROW(tiles(0, -1), std::out_of_range);
    }
}

TEST(KernelOperatorTest, FittedSexpatMeanOwnsParametersAndPairCoefficients)
{
    const gpr::Coord training = linearReferencePath();
    const gpr::Coord query = training.bottomRows(2).array() + 0.02;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    gpr::KernelOperator::MeanFunction fitted;
    Eigen::VectorXd expected;
    {
        gpr::SexpatCF primitive;
        primitive.setConfInfo(makeTriatomicConfiguration());
        primitive.setMagnSigma2(1.3);
        primitive.setLengthScale(0.5);
        const gpr::Sexpat kernel(primitive);
        expected = kernel.applyJointCrossCovariance(query, training, weights);
        fitted = kernel.prepareMean(training, weights);
        ASSERT_TRUE(fitted);
        primitive.setMagnSigma2(200.0);
        primitive.setLengthScale(0.01);
    }
    EXPECT_EQ((fitted(query) - expected).norm(), 0.0);
    EXPECT_EQ(fitted(gpr::Coord(0, 9)).size(), 0);
}

TEST(KernelOperatorTest, FittedMeanUsesSelectedPredictionProduct)
{
    const auto configuration = makeTriatomicConfiguration();
    gpr::Coord training(2, 9);
    training.row(0) = linearReferencePath().row(0);
    training.row(1) = training.row(0);
    gpr::SexpatCF primitive;
    primitive.setConfInfo(configuration);
    primitive.setMagnSigma2(0x1.ffffffffffffep-1);
    primitive.setLengthScale(0.5);
    gpr::Sexpat kernel(primitive);
    Eigen::VectorXd weights = Eigen::VectorXd::Zero(20);
    weights(0) = 0x1.0000000000001p0;
    weights(1) = -1.0;
    const auto fitted = kernel.prepareMean(training, weights);
    for (const char* mode: {"scheme1", "scheme2"}) {
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(mode));
        const auto predicted = fitted(training.topRows(1));
        EXPECT_EQ(predicted(0), 0x1.ffffffffffffep-53) << mode;
        EXPECT_EQ(predicted.tail(9).squaredNorm(), 0.0) << mode;
    }
    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
    // Compensated mode keeps the TwoProductFMA residual and rounds once.
    // The rounded-product sum returned 0x1p-52 on this column.
    EXPECT_EQ(fitted(training.topRows(1))(0), 0x1.ffffffffffffep-53);
}

TEST(KernelOperatorTest, FittedSexpatHessianOwnsObservationFunctionals)
{
    gpr::Coord training = linearReferencePath();
    training(1, 1) = 0.06;
    Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    Eigen::VectorXd point = training.row(2).transpose();
    point(7) += 0.03;
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.6);
    Eigen::VectorXd expected;
    gpr::KernelOperator::MeanHessianFunction fitted;
    {
        auto primitive = std::make_shared<gpr::SexpatCF>();
        primitive->setConfInfo(makeTriatomicConfiguration());
        primitive->setMagnSigma2(1.3);
        primitive->setLengthScale(0.5);
        const gpr::Sexpat kernel(primitive);
        ASSERT_TRUE(kernel.meanHessianVector(training, weights, point,
                                             direction, expected));
        fitted = kernel.prepareMeanHessianVector(training, weights);
        ASSERT_TRUE(fitted);
        primitive->setMagnSigma2(200.0);
        primitive->setLengthScale(0.01);
        training.setZero();
        weights.setZero();
    }
    Eigen::VectorXd actual, again;
    ASSERT_TRUE(fitted(point, direction, actual));
    EXPECT_LT((actual - expected).norm(), 1e-12 * expected.norm());
    ASSERT_TRUE(fitted(point, 2.0 * direction, again));
    EXPECT_LT((again - 2.0 * expected).norm(), 2e-12 * expected.norm());
    EXPECT_FALSE(fitted(point.head(6), direction, again));
}

TEST(KernelOperatorTest, ScopedSexpatHessianOwnsGeometryAndMatchesGradient)
{
    gpr::Coord training = linearReferencePath();
    training(1, 1) = 0.06;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    Eigen::VectorXd point = training.row(2).transpose();
    point(7) += 0.03;
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.6);
    gpr::KernelOperator::HessianAction action;
    Eigen::VectorXd reference;
    {
        gpr::SexpatCF primitive;
        primitive.setConfInfo(makeTriatomicConfiguration());
        primitive.setMagnSigma2(1.3);
        primitive.setLengthScale(0.5);
        const gpr::Sexpat kernel(primitive);
        const auto preparation = kernel.prepareMeanHessian(training, weights);
        ASSERT_TRUE(preparation);
        action = preparation(point);
        ASSERT_TRUE(action);
        constexpr double h = 1e-5;
        gpr::Coord plus = (point + h * direction).transpose();
        gpr::Coord minus = (point - h * direction).transpose();
        reference =
            (kernel.applyJointCrossCovariance(plus, training, weights).tail(9) -
             kernel.applyJointCrossCovariance(minus, training, weights)
                 .tail(9)) /
            (2 * h);
        point.setConstant(900.0);
        primitive.setMagnSigma2(200.0);
        primitive.setLengthScale(0.01);
    }
    Eigen::VectorXd actual, twice;
    ASSERT_TRUE(action(direction, actual));
    EXPECT_LT((actual - reference).norm(), 1e-7 * reference.norm());
    ASSERT_TRUE(action(2 * direction, twice));
    EXPECT_LT((twice - 2 * actual).norm(), 1e-13 * actual.norm());
    Eigen::VectorXd translation = Eigen::VectorXd::Zero(9);
    for (int i = 0; i < 3; ++i)
        translation(3 * i + 1) = 1.0;
    ASSERT_TRUE(action(translation, actual));
    EXPECT_EQ(actual.norm(), 0.0);
    EXPECT_FALSE(action(direction.head(6), actual));
}

TEST(KernelOperatorTest, DenseSexpatHessianMatchesActionAndAutoDiff)
{
    gpr::Coord training = linearReferencePath();
    for (Eigen::Index row = 0; row < training.rows(); ++row) {
        training(row, 1) += 0.05 * static_cast<double>(row);
        training(row, 5) -= 0.04 * static_cast<double>(row % 2);
        training(row, 8) += 0.03 * static_cast<double>(row);
    }
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    Eigen::VectorXd point = training.row(2).transpose();
    point(7) += 0.03;
    point(1) -= 0.02;
    gpr::SexpatCF primitive;
    primitive.setConfInfo(makeTriatomicConfiguration());
    primitive.setMagnSigma2(1.3);
    primitive.setLengthScale(0.5);
    const gpr::Sexpat kernel(primitive);
    const auto dense = gpr::makeKernelMeanHessianMatrix(
        std::make_shared<gpr::Sexpat>(primitive), training, weights);
    const auto prepare = kernel.prepareMeanHessian(training, weights);
    ASSERT_TRUE(dense);
    ASSERT_TRUE(prepare);
    using Status = gpr::KernelOperator::MeanHessianStatus;
    Eigen::MatrixXd hessian;
    ASSERT_EQ(dense(point, hessian), Status::Computed);
    const auto action = prepare(point);
    ASSERT_TRUE(action);
    Eigen::MatrixXd columns(9, 9);
    for (Eigen::Index j = 0; j < 9; ++j) {
        Eigen::VectorXd column;
        ASSERT_TRUE(action(Eigen::VectorXd::Unit(9, j), column));
        columns.col(j) = column;
    }
    const double scale = hessian.norm();
    const Eigen::MatrixXd expected =
        inverse_distance_mean_reference::autodiffHessian(training, weights, 1.3,
                                                         0.5, point);
    EXPECT_LT((hessian - expected).norm(), 1e-12 * expected.norm());
    EXPECT_LT((columns - expected).norm(), 1e-12 * expected.norm());
    // Central difference of the joint product's gradient, which shares no
    // code with the prepared Hessian contraction.
    constexpr double step = 1e-5;
    Eigen::MatrixXd finite_difference(9, 9);
    for (Eigen::Index j = 0; j < 9; ++j) {
        const Eigen::VectorXd unit = Eigen::VectorXd::Unit(9, j);
        const gpr::Coord plus = (point + step * unit).transpose();
        const gpr::Coord minus = (point - step * unit).transpose();
        finite_difference.col(j) =
            (kernel.applyJointCrossCovariance(plus, training, weights).tail(9) -
             kernel.applyJointCrossCovariance(minus, training, weights)
                 .tail(9)) /
            (2.0 * step);
    }
    EXPECT_LT((hessian - finite_difference).norm(),
              1e-6 * std::max(scale, 1.0));
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.6);
    const Eigen::VectorXd jet =
        inverse_distance_mean_reference::autodiffHessianVector(
            training, weights, 1.3, 0.5, point, direction);
    EXPECT_LT((jet - expected * direction).norm(),
              1e-14 * (expected * direction).norm());
    EXPECT_LT((hessian - hessian.transpose()).norm(), 1e-13 * scale);
    for (int axis = 0; axis < 3; ++axis) {
        Eigen::VectorXd translation = Eigen::VectorXd::Zero(9);
        for (int atom = 0; atom < 3; ++atom)
            translation(3 * atom + axis) = 1.0;
        EXPECT_LT((hessian * translation).norm(), 1e-14 * scale);
    }
    EXPECT_EQ(dense(point.head(6), hessian), Status::Refused);
    EXPECT_EQ(hessian.size(), 0);
}

// A fitted chart length is not the pair length. The closed-form Hessian
// has to follow the kernel that produced the energy and the gradient.
TEST(KernelOperatorTest, SexpatMeanHessianUsesThePairLengthNotTheChartLength)
{
    gpr::Coord training = linearReferencePath();
    for (Eigen::Index row = 0; row < training.rows(); ++row) {
        training(row, 1) += 0.05 * static_cast<double>(row);
        training(row, 5) -= 0.04 * static_cast<double>(row % 2);
        training(row, 8) += 0.03 * static_cast<double>(row);
    }
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    Eigen::VectorXd point = training.row(2).transpose();
    point(7) += 0.03;
    point(1) -= 0.02;
    constexpr double variance = 1.3;
    constexpr double pair_length = 0.5;
    constexpr double chart_length = 1.7;
    gpr::SexpatCF primitive;
    primitive.setConfInfo(makeTriatomicConfiguration());
    primitive.setMagnSigma2(variance);
    primitive.setLengthScale(pair_length);
    primitive.setManifoldChart(makeWaterChart(), chart_length);
    ASSERT_DOUBLE_EQ(primitive.getLengthScaleRef()(0, 0), chart_length);
    ASSERT_DOUBLE_EQ(primitive.getAtomisticLengthScaleRef()(0, 0), pair_length);
    const gpr::Sexpat kernel(primitive);
    const auto dense = gpr::makeKernelMeanHessianMatrix(
        std::make_shared<gpr::Sexpat>(primitive), training, weights);
    ASSERT_TRUE(dense);
    Eigen::MatrixXd hessian;
    ASSERT_EQ(dense(point, hessian),
              gpr::KernelOperator::MeanHessianStatus::Computed);
    const Eigen::Index dof = point.size();
    const auto gradient_at =
        [&](const Eigen::VectorXd& position) -> Eigen::VectorXd {
        return kernel
            .applyJointCrossCovariance(position.transpose(), training, weights)
            .tail(dof);
    };
    constexpr double step = 1e-5;
    Eigen::MatrixXd finite_difference(dof, dof);
    for (Eigen::Index column = 0; column < dof; ++column) {
        const Eigen::VectorXd direction = Eigen::VectorXd::Unit(dof, column);
        finite_difference.col(column) =
            (gradient_at(point + step * direction) -
             gradient_at(point - step * direction)) /
            (2.0 * step);
    }
    const Eigen::MatrixXd autodiff =
        inverse_distance_mean_reference::autodiffHessian(
            training, weights, variance, pair_length, point);
    const double scale = std::max(autodiff.norm(), 1.0);
    EXPECT_LT((hessian - autodiff).norm(), 1e-12 * scale);
    EXPECT_LT((hessian - finite_difference).norm(), 1e-6 * scale);
}

namespace {

gpr::AtomsConfiguration movingAtoms(int atoms)
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.resize(static_cast<gpr::Index_t>(atoms));
    configuration.atoms_mov.type.setZero();
    configuration.atoms_froz_active.resize(0);
    configuration.pairtype.resize(1, 1);
    configuration.pairtype(0, 0) = 0;
    configuration.n_pt = 1;
    return configuration;
}

// Atoms sit on a helix so every pair distance is distinct and the
// translation frame, when every atom moves, is a real projection.
gpr::Coord helixRows(int rows, int atoms)
{
    gpr::Coord path(rows, 3 * atoms);
    for (int row = 0; row < rows; ++row) {
        for (int atom = 0; atom < atoms; ++atom) {
            const double angle = 0.7 * atom + 0.15 * row;
            path(row, 3 * atom) = 1.35 * atom;
            path(row, 3 * atom + 1) = 0.45 * std::sin(angle);
            path(row, 3 * atom + 2) = 0.38 * std::cos(angle) + 0.02 * row;
        }
    }
    return path;
}

Eigen::VectorXd helixWeights(int rows, int atoms)
{
    return Eigen::VectorXd::LinSpaced(rows * (3 * atoms + 1), -0.65, 1.05);
}

Eigen::VectorXd helixQuery(const gpr::Coord& training)
{
    Eigen::VectorXd point = training.row(0).transpose();
    point(1) += 0.04;
    point(std::min<Eigen::Index>(4, point.size() - 1)) -= 0.03;
    return point;
}

// The matrix returned by makeKernelMeanHessianMatrix, before
// gpr_model_predict_hessian replaces it with (H + H^T) / 2.
void expectRawDenseSexpatHessian(const char* name,
                                 const gpr::AtomsConfiguration& configuration,
                                 const gpr::Coord& training,
                                 const Eigen::VectorXd& weights,
                                 const Eigen::VectorXd& point, double variance,
                                 double length, bool translation_frame,
                                 bool compare_autodiff, bool compare_gradient)
{
    SCOPED_TRACE(name);
    gpr::SexpatCF primitive;
    primitive.setConfInfo(configuration);
    primitive.setMagnSigma2(variance);
    primitive.setLengthScale(length);
    const gpr::Sexpat kernel(primitive);
    const auto dense = gpr::makeKernelMeanHessianMatrix(
        std::make_shared<gpr::Sexpat>(primitive), training, weights);
    const auto prepare = kernel.prepareMeanHessian(training, weights);
    ASSERT_TRUE(dense);
    ASSERT_TRUE(prepare);
    Eigen::MatrixXd hessian;
    ASSERT_EQ(dense(point, hessian),
              gpr::KernelOperator::MeanHessianStatus::Computed);
    const auto action = prepare(point);
    ASSERT_TRUE(action);
    const Eigen::Index dof = point.size();
    ASSERT_EQ(hessian.rows(), dof);
    ASSERT_EQ(hessian.cols(), dof);
    Eigen::MatrixXd columns(dof, dof);
    for (Eigen::Index j = 0; j < dof; ++j) {
        Eigen::VectorXd column;
        ASSERT_TRUE(action(Eigen::VectorXd::Unit(dof, j), column));
        columns.col(j) = column;
    }
    const double scale = hessian.cwiseAbs().maxCoeff();
    ASSERT_GT(scale, 0.0);
    // Roundoff after the extended-precision action is cast to double. The pair
    // blocks are one symmetric 3x3 radial curvature, and the translation frame
    // only rewrites columns by a residual that is
    // already that small, so the raw matrix is symmetric on its own.
    // The action columns are the same products reduced one direction at
    // a time; on a larger molecule that reduction differs in the last
    // bits, still far under this bar.
    EXPECT_LT((hessian - hessian.transpose()).cwiseAbs().maxCoeff(),
              1e-12 * scale);
    EXPECT_LT((hessian - columns).cwiseAbs().maxCoeff(), 1e-12 * scale);
    if (translation_frame) {
        const int atoms = static_cast<int>(dof / 3);
        for (int axis = 0; axis < 3; ++axis) {
            Eigen::VectorXd translation = Eigen::VectorXd::Zero(dof);
            for (int atom = 0; atom < atoms; ++atom)
                translation(3 * atom + axis) = 1.0;
            EXPECT_LT((hessian * translation).cwiseAbs().maxCoeff(),
                      1e-12 * scale);
        }
    }
    if (compare_autodiff) {
        const Eigen::MatrixXd expected =
            inverse_distance_mean_reference::autodiffHessian(
                training, weights, variance, length, point);
        EXPECT_LT((hessian - expected).norm(), 1e-12 * expected.norm());
    }
    if (compare_gradient) {
        const Eigen::VectorXd direction =
            Eigen::VectorXd::LinSpaced(dof, -0.35, 0.55);
        // Copy the gradient out of the joint product. A block into the
        // temporary would dangle once this returns.
        const auto gradient_at =
            [&](const Eigen::VectorXd& position) -> Eigen::VectorXd {
            return kernel
                .applyJointCrossCovariance(position.transpose(), training,
                                           weights)
                .tail(dof);
        };
        constexpr double step = 1e-5;
        const Eigen::VectorXd fine = (gradient_at(point + step * direction) -
                                      gradient_at(point - step * direction)) /
                                     (2.0 * step);
        const Eigen::VectorXd coarse =
            (gradient_at(point + 2.0 * step * direction) -
             gradient_at(point - 2.0 * step * direction)) /
            (4.0 * step);
        constexpr double kFiniteDifferenceSafety = 32.0;
        const double richardson = (fine - coarse).norm() / 3.0;
        const double floor =
            std::pow(std::numeric_limits<double>::epsilon(), 2.0 / 3.0) *
            std::max(1.0, fine.norm());
        const double tolerance = kFiniteDifferenceSafety * (richardson + floor);
        EXPECT_LT((hessian * direction - fine).norm(), tolerance);
    }
}

}  // namespace

TEST(KernelOperatorTest, RawSexpatDenseHessianIsSymmetricBeforeSymmetricPart)
{
    constexpr double variance = 1.3;
    constexpr double length = 0.55;
    const struct {
        const char* name;
        int atoms;
        int rows;
    } molecules[] = {
        {"dimer rows", 2, 8}, {"triatomic rows", 3, 5}, {"four atoms", 4, 4},
        {"five atoms", 5, 3}, {"six atoms", 6, 2},
    };
    for (const auto& molecule: molecules) {
        const gpr::Coord training = helixRows(molecule.rows, molecule.atoms);
        expectRawDenseSexpatHessian(
            molecule.name, movingAtoms(molecule.atoms), training,
            helixWeights(molecule.rows, molecule.atoms), helixQuery(training),
            variance, length, true, true, true);
    }

    // Opposite Hermite weights on nearly repeated rows. The translation
    // residual of the explicit sum is where a one-sided frame would show.
    {
        constexpr int atoms = 4;
        constexpr int rows = 4;
        gpr::Coord training = helixRows(rows, atoms);
        training.bottomRows(2) = training.topRows(2);
        training.bottomRows(2).array() += 1e-5;
        Eigen::VectorXd weights = helixWeights(rows, atoms);
        const Eigen::Index dof = 3 * atoms;
        for (Eigen::Index channel = 0; channel <= dof; ++channel) {
            for (int row = 0; row < 2; ++row) {
                const Eigen::Index source = channel * rows + row;
                weights(channel * rows + row + 2) = -1.0e4 * weights(source);
            }
        }
        expectRawDenseSexpatHessian("cancelling rows", movingAtoms(atoms),
                                    training, weights, helixQuery(training),
                                    variance, length, true, false, false);
    }

    // A fixed atom turns the translation frame off. The raw blocks stay
    // symmetric, and the gradient's finite difference is the reference.
    {
        constexpr int moving = 3;
        constexpr int rows = 4;
        gpr::AtomsConfiguration configuration = movingAtoms(moving);
        configuration.atoms_froz_active.resize(1);
        configuration.atoms_froz_active.type.setZero();
        configuration.atoms_froz_active.positions(0, 0) = 0.25;
        configuration.atoms_froz_active.positions(0, 1) = 2.4;
        configuration.atoms_froz_active.positions(0, 2) = -0.35;
        const gpr::Coord training = helixRows(rows, moving);
        expectRawDenseSexpatHessian("frozen neighbour", configuration, training,
                                    helixWeights(rows, moving),
                                    helixQuery(training), variance, length,
                                    false, false, true);
    }

    // One pair sits in the quintic switching shell.
    {
        constexpr int atoms = 3;
        constexpr int rows = 4;
        gpr::AtomsConfiguration configuration = movingAtoms(atoms);
        configuration.pair_cutoff = 2.2;
        configuration.pair_cutoff_width = 0.5;
        gpr::Coord training(rows, 9);
        for (int row = 0; row < rows; ++row) {
            const double shift = 0.01 * row;
            training.row(row) << 0.0, 0.0, shift, 1.05, 0.2, -0.1 + shift, 2.0,
                -0.15, 0.25 + shift;
        }
        expectRawDenseSexpatHessian(
            "cutoff shell", configuration, training, helixWeights(rows, atoms),
            helixQuery(training), variance, length, true, false, true);
    }
}

TEST(KernelOperatorTest,
     SexpatDoubleAndLongDoubleHessiansMatchAcrossAdversarialGeometries)
{
    gpr::Coord training(19, 9);
    for (Eigen::Index row = 0; row < training.rows(); ++row) {
        training.row(row) = linearReferencePath().row(row % 5);
        training(row, 0) -= 0.015 * static_cast<double>(row);
        training(row, 1) += 0.025 * static_cast<double>((row % 4) + 1);
        training(row, 4) -= 0.018 * static_cast<double>(row % 3);
        training(row, 5) += 0.012 * static_cast<double>((row + 1) % 5);
        training(row, 7) -= 0.020 * static_cast<double>(row % 2);
        training(row, 8) += 0.014 * static_cast<double>(row);
    }
    const Eigen::VectorXd weights =
        Eigen::VectorXd::LinSpaced(19 * 10, -0.85, 1.15);
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.6);

    for (const double length: {0.5, 0.04}) {
        for (const double eta: {1e-2, 1e-8, 1e-14, 0.0}) {
            SCOPED_TRACE(::testing::Message()
                         << "length=" << length << " eta=" << eta);
            Eigen::VectorXd point =
                training.row(2).transpose() + eta * direction.normalized();

            gpr::SexpatCF primitive_double;
            primitive_double.setConfInfo(makeTriatomicConfiguration());
            primitive_double.setMagnSigma2(1.3);
            primitive_double.setLengthScale(length);
            EXPECT_EQ(primitive_double.hessianPrecision(),
                      gpr::Sexpat::HessianPrecision::Double);
            EXPECT_FALSE(primitive_double.useLongDoubleHessian());

            gpr::SexpatCF primitive_long = primitive_double;
            primitive_long.setUseLongDoubleHessian(true);
            EXPECT_EQ(primitive_long.hessianPrecision(),
                      gpr::Sexpat::HessianPrecision::LongDouble);
            EXPECT_TRUE(primitive_long.useLongDoubleHessian());

            const gpr::Sexpat kernel_double(primitive_double);
            const gpr::Sexpat kernel_long(primitive_long);
            EXPECT_EQ(kernel_double.hessianPrecision(),
                      gpr::Sexpat::HessianPrecision::Double);
            EXPECT_EQ(kernel_long.hessianPrecision(),
                      gpr::Sexpat::HessianPrecision::LongDouble);

            Eigen::MatrixXd hessian_double, hessian_long;
            ASSERT_TRUE(kernel_double.prepareMeanHessianMatrix(
                training, weights)(point, hessian_double));
            ASSERT_TRUE(kernel_long.prepareMeanHessianMatrix(training, weights)(
                point, hessian_long));

            const auto action_double =
                kernel_double.prepareMeanHessian(training, weights)(point);
            const auto action_long =
                kernel_long.prepareMeanHessian(training, weights)(point);
            ASSERT_TRUE(action_double);
            ASSERT_TRUE(action_long);

            Eigen::MatrixXd columns_double(9, 9), columns_long(9, 9);
            for (Eigen::Index j = 0; j < 9; ++j) {
                Eigen::VectorXd col_d, col_ld;
                ASSERT_TRUE(action_double(Eigen::VectorXd::Unit(9, j), col_d));
                ASSERT_TRUE(action_long(Eigen::VectorXd::Unit(9, j), col_ld));
                columns_double.col(j) = col_d;
                columns_long.col(j) = col_ld;
            }

            const Eigen::MatrixXd expected =
                inverse_distance_mean_reference::autodiffHessian(
                    training, weights, 1.3, length, point);
            const double scale = expected.norm();
            ASSERT_GT(scale, 0.0);

            EXPECT_LT((hessian_double - columns_double).norm(), 1e-13 * scale);
            EXPECT_LT((hessian_long - columns_long).norm(), 1e-13 * scale);
            EXPECT_LT((hessian_double - expected).norm(), 1e-12 * scale);
            EXPECT_LT((hessian_long - expected).norm(), 1e-12 * scale);
            EXPECT_LT((hessian_double - hessian_long).norm(), 1e-13 * scale);

            Eigen::VectorXd hvp_double, hvp_long;
            ASSERT_TRUE(action_double(direction, hvp_double));
            ASSERT_TRUE(action_long(direction, hvp_long));
            const Eigen::VectorXd jet =
                inverse_distance_mean_reference::autodiffHessianVector(
                    training, weights, 1.3, length, point, direction);
            EXPECT_LT((hvp_double - jet).norm(), 1e-12 * jet.norm());
            EXPECT_LT((hvp_long - jet).norm(), 1e-12 * jet.norm());
            EXPECT_LT((hvp_double - hvp_long).norm(), 1e-13 * jet.norm());
        }
    }

    // Sparse cutoff mode also agrees between Double and LongDouble.
    gpr::AtomsConfiguration cutoff_conf = makeTriatomicConfiguration();
    cutoff_conf.pair_cutoff = 2.2;
    cutoff_conf.pair_cutoff_width = 0.4;
    gpr::SexpatCF cutoff_primitive;
    cutoff_primitive.setConfInfo(cutoff_conf);
    cutoff_primitive.setMagnSigma2(1.3);
    cutoff_primitive.setLengthScale(0.5);
    const gpr::Sexpat cutoff_double(cutoff_primitive,
                                    gpr::Sexpat::HessianPrecision::Double);
    const gpr::Sexpat cutoff_long(cutoff_primitive,
                                  gpr::Sexpat::HessianPrecision::LongDouble);
    Eigen::VectorXd query = training.row(3).transpose();
    query(2) += 0.04;
    Eigen::MatrixXd cutoff_hess_d, cutoff_hess_ld;
    ASSERT_TRUE(cutoff_double.prepareMeanHessianMatrix(training, weights)(
        query, cutoff_hess_d));
    ASSERT_TRUE(cutoff_long.prepareMeanHessianMatrix(training, weights)(
        query, cutoff_hess_ld));
    EXPECT_LT((cutoff_hess_d - cutoff_hess_ld).norm(),
              1e-14 * cutoff_hess_ld.norm());

    // Central differences of the prepared mean gradient are an oracle for the
    // cutoff branch that is independent of both Hessian implementations.
    const auto cutoff_mean = cutoff_double.prepareMean(training, weights);
    constexpr double step = 1e-5;
    Eigen::MatrixXd difference(9, 9);
    for (Eigen::Index j = 0; j < 9; ++j) {
        Eigen::MatrixXd plus = query.transpose(), minus = query.transpose();
        plus(0, j) += step;
        minus(0, j) -= step;
        difference.col(j) =
            (cutoff_mean(plus).tail(9) - cutoff_mean(minus).tail(9)) /
            (2.0 * step);
    }
    EXPECT_LT((cutoff_hess_d - difference).norm(), 1e-7 * cutoff_hess_d.norm());
}

TEST(KernelOperatorTest,
     SexpatHessianRefusesInvalidConfigurationWithoutFallback)
{
    const gpr::Coord training = linearReferencePath();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    const Eigen::VectorXd point = training.row(1).transpose();
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.6);
    Eigen::VectorXd action;

    for (const auto precision: {gpr::Sexpat::HessianPrecision::Double,
                                gpr::Sexpat::HessianPrecision::LongDouble}) {
        gpr::SexpatCF bad_length;
        bad_length.setConfInfo(makeTriatomicConfiguration());
        bad_length.setMagnSigma2(1.3);
        bad_length.setLengthScale(0.0);
        const gpr::Sexpat kernel_zero_length(bad_length, precision);
        EXPECT_FALSE(kernel_zero_length.prepareMeanHessian(training, weights));
        EXPECT_FALSE(
            kernel_zero_length.prepareMeanHessianMatrix(training, weights));
        EXPECT_FALSE(kernel_zero_length.meanHessianVector(
            training, weights, point, direction, action));

        gpr::SexpatCF bad_magn;
        bad_magn.setConfInfo(makeTriatomicConfiguration());
        bad_magn.setMagnSigma2(-1.0);
        bad_magn.setLengthScale(0.5);
        const gpr::Sexpat kernel_neg_magn(bad_magn, precision);
        EXPECT_FALSE(kernel_neg_magn.prepareMeanHessian(training, weights));
        EXPECT_FALSE(
            kernel_neg_magn.prepareMeanHessianMatrix(training, weights));

        constexpr double inf = std::numeric_limits<double>::infinity();
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        for (const double magn: {nan, inf}) {
            gpr::SexpatCF bad_finite_magn = bad_magn;
            bad_finite_magn.setMagnSigma2(magn);
            const gpr::Sexpat kernel(bad_finite_magn, precision);
            EXPECT_FALSE(kernel.prepareMeanHessian(training, weights));
            EXPECT_FALSE(kernel.prepareMeanHessianMatrix(training, weights));
        }
        for (const double length: {nan, inf}) {
            gpr::SexpatCF bad_finite_length = bad_length;
            bad_finite_length.setLengthScale(length);
            const gpr::Sexpat kernel(bad_finite_length, precision);
            EXPECT_FALSE(kernel.prepareMeanHessian(training, weights));
            EXPECT_FALSE(kernel.prepareMeanHessianMatrix(training, weights));
        }

        gpr::AtomsConfiguration cutoff_conf = makeTriatomicConfiguration();
        cutoff_conf.pair_cutoff = 2.2;
        cutoff_conf.pair_cutoff_width = 0.4;
        gpr::SexpatCF conflicting;
        conflicting.setConfInfo(cutoff_conf);
        conflicting.setMagnSigma2(1.3);
        conflicting.setLengthScale(0.5);
        conflicting.setFarFieldRadius(5.0);
        const gpr::Sexpat kernel_conflict(conflicting, precision);
        EXPECT_FALSE(kernel_conflict.prepareMeanHessian(training, weights));
        EXPECT_FALSE(
            kernel_conflict.prepareMeanHessianMatrix(training, weights));
    }

    gpr::SexpatCF valid_primitive;
    valid_primitive.setConfInfo(makeTriatomicConfiguration());
    valid_primitive.setMagnSigma2(1.3);
    valid_primitive.setLengthScale(0.5);
    const gpr::Sexpat invalid_precision(
        valid_primitive, static_cast<gpr::Sexpat::HessianPrecision>(99));
    EXPECT_FALSE(invalid_precision.prepareMeanHessian(training, weights));
    EXPECT_FALSE(invalid_precision.prepareMeanHessianMatrix(training, weights));

    gpr::SexpatCF injected_primitive = valid_primitive;
    injected_primitive.setHessianPrecision(
        static_cast<gpr::Sexpat::HessianPrecision>(99));
    const gpr::Sexpat injected_from_primitive(injected_primitive);
    EXPECT_FALSE(injected_from_primitive.prepareMeanHessian(training, weights));
    EXPECT_FALSE(
        injected_from_primitive.prepareMeanHessianMatrix(training, weights));
    gpr::Sexpat injected_by_setter(valid_primitive);
    injected_by_setter.setHessianPrecision(
        static_cast<gpr::Sexpat::HessianPrecision>(99));
    EXPECT_FALSE(injected_by_setter.prepareMeanHessian(training, weights));
    EXPECT_FALSE(
        injected_by_setter.prepareMeanHessianMatrix(training, weights));
}

namespace {

std::vector<gpr::AtomsConfiguration> sexpatVocabularyAndCutoffConfigurations()
{
    gpr::AtomsConfiguration cutoff = makeTriatomicConfiguration();
    cutoff.pair_cutoff = 2.2;
    cutoff.pair_cutoff_width = 0.4;
    return {makeTriatomicConfiguration(), cutoff};
}

// Neighbouring atoms carry gradient weights of opposite sign at the binary64
// limit, so their pair weight difference overflows though every weight is
// finite.
Eigen::VectorXd extremeSexpatWeights(Eigen::Index n, Eigen::Index dof)
{
    Eigen::VectorXd weights =
        Eigen::VectorXd::LinSpaced(n * (dof + 1), -0.7, 1.1);
    const double big = 0.9 * std::numeric_limits<double>::max();
    for (Eigen::Index channel = 0; channel < dof; ++channel) {
        const double sign = (channel / 3) % 2 == 0 ? 1.0 : -1.0;
        weights.segment((channel + 1) * n, n).setConstant(sign * big);
    }
    return weights;
}

void expectExactZeroSexpatHessian(const gpr::Sexpat& kernel,
                                  const gpr::Coord& training,
                                  const Eigen::VectorXd& weights,
                                  const Eigen::VectorXd& point)
{
    const Eigen::Index dof = training.cols();
    const auto dense = kernel.prepareMeanHessianMatrix(training, weights);
    ASSERT_TRUE(dense);
    Eigen::MatrixXd hessian;
    ASSERT_TRUE(dense(point, hessian));
    EXPECT_EQ(hessian, Eigen::MatrixXd::Zero(dof, dof));
    const auto prepare = kernel.prepareMeanHessian(training, weights);
    ASSERT_TRUE(prepare);
    const auto action = prepare(point);
    ASSERT_TRUE(action);
    Eigen::VectorXd product;
    ASSERT_TRUE(action(Eigen::VectorXd::LinSpaced(dof, -0.4, 0.6), product));
    EXPECT_EQ(product, Eigen::VectorXd::Zero(dof));
    EXPECT_FALSE(dense(point.head(dof - 3), hessian));
    EXPECT_FALSE(prepare(point.head(dof - 3)));
}

}  // namespace

TEST(KernelOperatorTest, SexpatZeroMagnitudeHessianIsExactlyZeroForTinyLength)
{
    const gpr::Coord training = linearReferencePath();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    const Eigen::VectorXd centre = training.row(1).transpose();
    for (const auto& conf: sexpatVocabularyAndCutoffConfigurations()) {
        for (const auto precision:
             {gpr::Sexpat::HessianPrecision::Double,
              gpr::Sexpat::HessianPrecision::LongDouble}) {
            SCOPED_TRACE(::testing::Message()
                         << "cutoff=" << conf.pair_cutoff
                         << " precision=" << static_cast<int>(precision));
            gpr::SexpatCF primitive;
            primitive.setConfInfo(conf);
            primitive.setMagnSigma2(0.0);
            primitive.setLengthScale(1e-160);
            expectExactZeroSexpatHessian(gpr::Sexpat(primitive, precision),
                                         training, weights, centre);
        }
    }
}

TEST(KernelOperatorTest,
     SexpatZeroMagnitudeHessianIsExactlyZeroForExtremeCoefficients)
{
    const gpr::Coord training = linearReferencePath();
    const Eigen::VectorXd weights =
        extremeSexpatWeights(training.rows(), training.cols());
    ASSERT_TRUE(weights.allFinite());
    const Eigen::VectorXd centre = training.row(1).transpose();
    for (const auto& conf: sexpatVocabularyAndCutoffConfigurations()) {
        for (const auto precision:
             {gpr::Sexpat::HessianPrecision::Double,
              gpr::Sexpat::HessianPrecision::LongDouble}) {
            SCOPED_TRACE(::testing::Message()
                         << "cutoff=" << conf.pair_cutoff
                         << " precision=" << static_cast<int>(precision));
            gpr::SexpatCF primitive;
            primitive.setConfInfo(conf);
            primitive.setMagnSigma2(0.0);
            primitive.setLengthScale(0.5);
            expectExactZeroSexpatHessian(gpr::Sexpat(primitive, precision),
                                         training, weights, centre);
        }
    }
}

TEST(KernelOperatorTest,
     SexpatDoubleHessianRejectsUnrepresentableLengthOrContraction)
{
    const gpr::Coord training = linearReferencePath();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    const Eigen::VectorXd extreme =
        extremeSexpatWeights(training.rows(), training.cols());
    const Eigen::VectorXd point = training.row(1).transpose();
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.4, 0.6);
    Eigen::VectorXd action;
    for (const auto& conf: sexpatVocabularyAndCutoffConfigurations()) {
        SCOPED_TRACE(::testing::Message() << "cutoff=" << conf.pair_cutoff);
        for (const double length: {1e-160, 1e160}) {
            gpr::SexpatCF primitive;
            primitive.setConfInfo(conf);
            primitive.setMagnSigma2(1.3);
            primitive.setLengthScale(length);
            const gpr::Sexpat kernel(primitive,
                                     gpr::Sexpat::HessianPrecision::Double);
            EXPECT_THROW((void)kernel.prepareMeanHessian(training, weights),
                         std::range_error);
            EXPECT_THROW(
                (void)kernel.prepareMeanHessianMatrix(training, weights),
                std::range_error);
            EXPECT_THROW((void)kernel.meanHessianVector(
                             training, weights, point, direction, action),
                         std::range_error);
        }

        gpr::SexpatCF primitive;
        primitive.setConfInfo(conf);
        primitive.setMagnSigma2(1.3);
        primitive.setLengthScale(0.5);
        const gpr::Sexpat kernel(primitive,
                                 gpr::Sexpat::HessianPrecision::Double);
        EXPECT_THROW((void)kernel.prepareMeanHessian(training, extreme),
                     std::range_error);
        EXPECT_THROW((void)kernel.prepareMeanHessianMatrix(training, extreme),
                     std::range_error);
    }
}

TEST(KernelOperatorTest, SumOfSexpatAndGeodesicHeatIsAdditive)
{
    const gpr::AtomsConfiguration configuration = makeTriatomicConfiguration();
    gpr::FieldMatrixd length_scale(1, 1);
    length_scale(0, 0) = 1.0;
    const gpr::Coord reference = linearReferencePath();
    gpr::Coord x = reference.row(1);
    gpr::Coord y = reference.row(3);
    x(0, 1) = 0.02;
    y(0, 4) = -0.03;
    constexpr double magnitude = 1.4;
    constexpr double geodesic_weight = 0.7;

    gpr::SexpatCF primitive;
    primitive.setConfInfo(configuration);
    primitive.setMagnSigma2(magnitude);
    primitive.setLengthScale(length_scale(0, 0));

    auto geodesic_kernel =
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            reference, configuration, length_scale, geodesic_weight);
    const gpr::Sum sum({std::make_shared<gpr::Sexpat>(primitive),
                        std::make_shared<gpr::GeodesicHeat>(geodesic_kernel)});

    gpr::SexpatCF assembled;
    assembled.setConfInfo(configuration);
    assembled.setMagnSigma2(magnitude);
    assembled.setLengthScale(length_scale(0, 0));
    assembled.setGeodesicHeatReferencePath(reference, geodesic_weight);

    gpr::FieldMatrixd primitive_ee;
    gpr::FieldMatrixd assembled_ee;
    primitive.calculateCovarianceMatrix(x, y, primitive_ee);
    assembled.calculateCovarianceMatrix(x, y, assembled_ee);

    EXPECT_TRUE(assembled_ee.isApprox(
        primitive_ee + geodesic_kernel->covarianceBlock(x, y, -1, -1),
        1.0e-12));
    EXPECT_TRUE(
        sum.covarianceBlock(x, y, -1, -1).isApprox(assembled_ee, 1.0e-12));
}

TEST(KernelOperatorTest, SexpatManifoldDispatchIsPullback)
{
    const auto chart = makeWaterChart();
    constexpr double magnitude = 1.9;
    constexpr double length = 0.65;
    const gpr::Pullback pullback(chart, magnitude, length);

    gpr::SexpatCF covariance;
    covariance.setManifoldChart(chart, length);
    covariance.setMagnSigma2(magnitude);

    gpr::Coord x = queryPositions().topRows(1);
    gpr::Coord y = queryPositions().bottomRows(1);
    gpr::FieldMatrixd block;
    covariance.calculateCovarianceMatrix(x, y, block);
    EXPECT_TRUE(
        block.isApprox(pullback.covarianceBlock(x, y, -1, -1), 1.0e-13));
}

TEST(KernelOperatorTest, ManifoldAndGeodesicComposeEveryCartesianChannel)
{
    const auto chart = makeWaterChart();
    const auto configuration = makeTriatomicConfiguration();
    const gpr::Coord reference = linearReferencePath();
    const gpr::FieldMatrixd metric = gpr::FieldMatrixd::Constant(1, 1, 1.0);
    auto heat = std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
        reference, configuration, metric, 0.7);
    const gpr::Sum expected({std::make_shared<gpr::Pullback>(chart, 1.4, 0.65),
                             std::make_shared<gpr::GeodesicHeat>(heat)});
    gpr::SexpatCF covariance;
    covariance.setConfInfo(configuration);
    covariance.setMagnSigma2(1.4);
    covariance.setLengthScale(1.0);
    covariance.setManifoldChart(chart, 0.65);
    covariance.setGeodesicHeatReferencePath(reference, 0.7);
    gpr::Coord x = queryPositions().topRows(1);
    gpr::Coord y = queryPositions().bottomRows(1);
    gpr::FieldMatrixd ee;
    ASSERT_NO_THROW(covariance.calculateCovarianceMatrix(x, y, ee));
    EXPECT_TRUE(ee.isApprox(expected.covarianceBlock(x, y, -1, -1), 1e-12));
    for (Eigen::Index i = 0; i < x.cols(); ++i) {
        gpr::FieldMatrixIdx left(1, 1);
        left(0, 0) = i + 1;
        std::vector<gpr::FieldMatrixd> blocks;
        covariance.ginput4(x, y, left, blocks);
        ASSERT_EQ(blocks.size(), 1u);
        EXPECT_TRUE(
            blocks[0].isApprox(expected.covarianceBlock(x, y, i, -1), 1e-12));
        for (Eigen::Index j = 0; j < x.cols(); ++j) {
            gpr::FieldMatrixIdx right(1, 1);
            right(0, 0) = j + 1;
            if (i == j)
                covariance.ginput2(x, y, left, blocks);
            else
                covariance.ginput3(x, y, left, right, blocks);
            ASSERT_EQ(blocks.size(), 1u);
            EXPECT_TRUE(blocks[0].isApprox(expected.covarianceBlock(x, y, i, j),
                                           1e-12));
        }
    }
}

TEST(KernelOperatorTest, ChartParametersPreserveTheIndependentHeatMetric)
{
    auto configuration = makeTriatomicConfiguration();
    configuration.type << 0, 1, 2;
    configuration.atoms_mov.type << 0, 1, 2;
    configuration.pairtype.resize(3, 3);
    configuration.pairtype << 0, 0, 1, 0, 0, 2, 1, 2, 0;
    configuration.n_pt = 3;
    gpr::FieldMatrixd lengths(1, 3);
    lengths << 0.8, 1.1, 1.4;
    gpr::SexpatCF covariance;
    covariance.setConfInfo(configuration);
    covariance.getLengthScaleRef() = lengths;
    covariance.setMagnSigma2(1.4);
    covariance.setManifoldChart(makeWaterChart(), 0.65);
    ASSERT_NO_THROW(
        covariance.setGeodesicHeatReferencePath(linearReferencePath(), 0.7));
    const gpr::Coord positions = queryPositions();
    const auto heat =
        covariance.geodesicHeatJointEnergyGradientCovariance(positions);
    Eigen::VectorXd theta = covariance.combineParameters();
    ASSERT_EQ(theta.size(), 2);
    theta(0) += 0.2;
    theta(1) -= 0.1;
    covariance.setParameters(theta);
    ASSERT_TRUE(covariance.usesGeodesicHeatKernel());
    EXPECT_EQ(covariance.geodesicHeatJointEnergyGradientCovariance(positions),
              heat);
    covariance.clearManifoldChart();
    EXPECT_EQ(covariance.getLengthScaleRef(), lengths);
}

TEST(KernelOperatorTest, EnergyDiagonalsMatchEveryComponentAndHyperderivative)
{
    const auto chart = makeWaterChart();
    const auto configuration = makeTriatomicConfiguration();
    gpr::Coord positions = linearReferencePath();
    positions.col(4).setConstant(0.1);
    auto primitive = std::make_shared<gpr::SexpatCF>();
    primitive->setConfInfo(configuration);
    primitive->setMagnSigma2(1.4);
    primitive->setLengthScale(0.09);
    const auto sexpat = std::make_shared<gpr::Sexpat>(primitive);
    const auto pullback = std::make_shared<gpr::Pullback>(chart, 1.4, 0.23);
    const auto heat = std::make_shared<gpr::GeodesicHeat>(
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            positions, configuration, gpr::FieldMatrixd::Constant(1, 1, 0.09),
            7.0));
    std::vector<std::shared_ptr<const gpr::KernelOperator>> kernels{
        sexpat, pullback, heat,
        std::make_shared<gpr::Sum>(
            std::vector<std::shared_ptr<const gpr::KernelOperator>>{pullback,
                                                                    heat})};
    using Derivative = gpr::ManifoldEnergyForceKernel::Derivative;
    for (const auto derivative:
         {Derivative::LogMagnitudeVariance, Derivative::LogLengthScale,
          Derivative::LogLengthScale2}) {
        auto differentiated =
            std::make_shared<gpr::ManifoldEnergyForceKernel>(chart, 1.4, 0.23);
        differentiated->setDerivative(derivative);
        kernels.push_back(std::make_shared<gpr::Pullback>(differentiated));
    }
    for (const auto& kernel: kernels) {
        const Eigen::VectorXd expected =
            kernel->covarianceBlock(positions, positions, -1, -1).diagonal();
        EXPECT_TRUE(
            kernel->energyDiagonal(positions).isApprox(expected, 1e-13));
        EXPECT_EQ(kernel->energyDiagonal(positions.topRows(0)).size(), 0);
    }
}

TEST(KernelOperatorTest, DefaultEnergyDiagonalUsesOnlyPointwiseSelfCovariances)
{
    class PointwiseKernel final : public gpr::KernelOperator {
    public:
        mutable Eigen::Index evaluations = 0;
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index,
                                        Eigen::Index) const override
        {
            EXPECT_EQ(left.rows(), 1);
            EXPECT_EQ(right.rows(), 1);
            ++evaluations;
            return left * right.transpose();
        }
    } kernel;
    const Eigen::MatrixXd positions = queryPositions();
    EXPECT_TRUE(kernel.energyDiagonal(positions).isApprox(
        positions.rowwise().squaredNorm(), 1e-14));
    EXPECT_EQ(kernel.evaluations, positions.rows());
}

TEST(KernelOperatorTest, EnergyCorrelationSupportHandlesExtremeVarianceScales)
{
    class LinearKernel final : public gpr::KernelOperator {
    public:
        explicit LinearKernel(double scale) : scale_(scale) { }
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index,
                                        Eigen::Index) const override
        {
            return scale_ * (left * right.transpose());
        }

    private:
        double scale_;
    };
    Eigen::MatrixXd positions(4, 2);
    positions << 1.0, 0.0, 3.0, 4.0, -3.0, 4.0, 0.0, 0.0;
    for (const double scale: {1e-300, 1.0, 1e300}) {
        SCOPED_TRACE(::testing::Message() << "scale=" << scale);
        const LinearKernel kernel(scale);
        const auto distances =
            kernel.energyCorrelationDistances(positions, positions);
        EXPECT_NEAR(distances(0, 1), std::sqrt(-2.0 * std::log(0.6)), 1e-14);
        EXPECT_GT(distances(0, 1), 1.0);
        EXPECT_EQ(distances(0, 2), std::numeric_limits<double>::infinity());
        EXPECT_EQ(distances(0, 3), std::numeric_limits<double>::infinity());
        EXPECT_EQ(distances(3, 3), std::numeric_limits<double>::infinity());
        const auto empty =
            kernel.energyCorrelationDistances(positions.topRows(0), positions);
        EXPECT_EQ(empty.rows(), 0);
        EXPECT_EQ(empty.cols(), 4);
    }
}

TEST(KernelOperatorTest, ComposedSupportMatchesNormalizedEnergyCovariance)
{
    const auto configuration = makeTriatomicConfiguration();
    gpr::Coord positions = linearReferencePath();
    positions.col(4).setConstant(0.1);
    for (const bool charted: {false, true}) {
        SCOPED_TRACE(::testing::Message() << "charted=" << charted);
        gpr::SexpatCF covariance;
        covariance.setConfInfo(configuration);
        covariance.setMagnSigma2(0.001);
        covariance.setLengthScale(0.09);
        if (charted) covariance.setManifoldChart(makeWaterChart(), 0.23);
        covariance.setGeodesicHeatReferencePath(positions, 7.0);
        gpr::Coord right = positions;
        gpr::FieldMatrixd gram, distances;
        covariance.calculateCovarianceMatrix(positions, right, gram);
        covariance.correlationDistances(positions, right, configuration,
                                        distances);
        ASSERT_EQ(distances.rows(), positions.rows());
        ASSERT_EQ(distances.cols(), positions.rows());
        bool has_anticorrelation = false;
        for (Eigen::Index i = 0; i < positions.rows(); ++i) {
            for (Eigen::Index j = 0; j < positions.rows(); ++j) {
                SCOPED_TRACE(::testing::Message() << "i=" << i << " j=" << j);
                const double correlation =
                    gram(i, j) / std::sqrt(gram(i, i) * gram(j, j));
                if (correlation <= 0.0) {
                    has_anticorrelation = true;
                    EXPECT_EQ(distances(i, j),
                              std::numeric_limits<double>::infinity());
                } else {
                    ASSERT_TRUE(std::isfinite(distances(i, j)));
                    EXPECT_NEAR(
                        std::exp(-0.5 * distances(i, j) * distances(i, j)),
                        correlation, 1e-12);
                }
            }
        }
        EXPECT_TRUE(has_anticorrelation);
    }
}

TEST(KernelOperatorTest, ChartHeatHessianActionIncludesBothComponents)
{
    using gpr::geometry::InternalCoordinateChart;
    using gpr::geometry::InternalCoordinateSet;
    using gpr::geometry::PrimitiveInternal;
    const Eigen::VectorXd anchor = linearReferencePath().row(2).transpose();
    const std::vector<PrimitiveInternal> topology{
        PrimitiveInternal::bond(0, 1), PrimitiveInternal::bond(1, 2),
        PrimitiveInternal::angle(0, 1, 2)};
    const auto internals = std::make_shared<InternalCoordinateSet>(
        3, std::vector<char>{},
        gpr::geometry::resolveCollinearAngles(topology, anchor));
    const auto chart =
        std::make_shared<InternalCoordinateChart>(internals, anchor);
    ASSERT_TRUE(chart->valid());
    ASSERT_EQ(chart->rank(), 4);
    const auto heat = std::make_shared<gpr::GeodesicHeat>(
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            linearReferencePath(), makeTriatomicConfiguration(),
            gpr::FieldMatrixd::Constant(1, 1, 0.4), 0.7));
    const auto pullback = std::make_shared<gpr::Pullback>(chart, 1.4, 0.65);
    const gpr::Sum sum({pullback, heat});
    const gpr::Coord training = linearReferencePath().middleRows(1, 2);
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.4, 0.5);
    const Eigen::VectorXd point = linearReferencePath().row(2).transpose();
    const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(9, -0.2, 0.4);
    Eigen::VectorXd actual, chart_action, heat_action;
    ASSERT_TRUE(heat->meanHessianVector(training, weights, point, direction,
                                        heat_action));
    EXPECT_GT(heat_action.norm(), 1e-8);
    ASSERT_TRUE(pullback->meanHessianVector(training, weights, point, direction,
                                            chart_action));
    ASSERT_TRUE(
        sum.meanHessianVector(training, weights, point, direction, actual));
    EXPECT_LE((actual - chart_action - heat_action).norm(),
              1e-12 * actual.norm());
    constexpr double step = 1e-5;
    const gpr::Coord plus = (point + step * direction).transpose();
    const gpr::Coord minus = (point - step * direction).transpose();
    const Eigen::VectorXd expected =
        ((sum.jointEnergyGradientCrossCovariance(plus, training) -
          sum.jointEnergyGradientCrossCovariance(minus, training)) *
         weights)
            .tail(9) /
        (2.0 * step);
    EXPECT_LE((actual - expected).norm(),
              2e-6 * std::max(1.0, expected.norm()));
}

TEST(KernelOperatorTest, MeanCurvatureReportsAChartThroughItsWrappers)
{
    class FlatChart final : public gpr::geometry::CoordinateChart {
    public:
        std::shared_ptr<const gpr::geometry::CoordinateChart> source =
            makeWaterChart();
        Eigen::Index rank() const noexcept override
        {
            return source->rank();
        }
        const Eigen::VectorXd& anchor() const noexcept override
        {
            return source->anchor();
        }
        const Eigen::MatrixXd& tangentBasis() const noexcept override
        {
            return source->tangentBasis();
        }
        const Eigen::MatrixXd& tangentProjector() const noexcept override
        {
            return source->tangentProjector();
        }
        Eigen::VectorXd coordinates(const Eigen::VectorXd& x) const override
        {
            return source->coordinates(x);
        }
        Eigen::MatrixXd jacobian(const Eigen::VectorXd& x) const override
        {
            return source->jacobian(x);
        }
    };
    class UndeclaredKernel final : public gpr::KernelOperator {
    public:
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index,
                                        Eigen::Index) const override
        {
            return left * right.transpose();
        }
    };
    using Curvature = gpr::KernelOperator::MeanCurvature;
    const auto exact =
        std::make_shared<gpr::Pullback>(makeWaterChart(), 1.3, 0.5);
    const auto refused = std::make_shared<gpr::Pullback>(
        std::make_shared<FlatChart>(), 1.3, 0.5);
    const auto unknown = std::make_shared<UndeclaredKernel>();
    EXPECT_EQ(exact->meanCurvature(), Curvature::Exact);
    EXPECT_EQ(refused->meanCurvature(), Curvature::Refused);
    EXPECT_EQ(unknown->meanCurvature(), Curvature::Unknown);
    const auto matern = std::make_shared<gpr::Matern52>(
        std::make_shared<gpr::geometry::AffineCoordinateChart>(
            waterAnchor(), Eigen::MatrixXd(0, 9)),
        1.0, 0.5);
    const auto flat_matern = std::make_shared<gpr::Matern52>(
        std::make_shared<FlatChart>(), 1.0, 0.5);
    EXPECT_EQ(matern->meanCurvature(), Curvature::Exact);
    EXPECT_FALSE(flat_matern->chart().providesDirectionalJacobian());
    EXPECT_EQ(flat_matern->meanCurvature(), Curvature::Refused);
    EXPECT_EQ(gpr::Sexpat(std::make_shared<gpr::SexpatCF>()).meanCurvature(),
              Curvature::Exact);

    const auto sum =
        [](std::vector<std::shared_ptr<const gpr::KernelOperator>> summands) {
            return std::make_shared<gpr::Sum>(std::move(summands));
        };
    EXPECT_EQ(sum({exact, exact})->meanCurvature(), Curvature::Exact);
    EXPECT_EQ(sum({flat_matern, exact})->meanCurvature(), Curvature::Refused);
    EXPECT_EQ(sum({exact, unknown})->meanCurvature(), Curvature::Unknown);
    EXPECT_EQ(sum({exact, refused, unknown})->meanCurvature(),
              Curvature::Refused);
    EXPECT_EQ(sum({exact, sum({unknown, refused})})->meanCurvature(),
              Curvature::Refused);

    const gpr::Coord anchors = queryPositions().topRows(2);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(20, 1e-5);
    EXPECT_EQ(gpr::ConditionedKernel(exact, anchors, noise).meanCurvature(),
              Curvature::Exact);
    EXPECT_EQ(gpr::ConditionedKernel(sum({exact, refused}), anchors, noise)
                  .meanCurvature(),
              Curvature::Refused);
}

TEST(KernelOperatorTest, MeanHessianPreparationNeedsAPreparationInEveryKernel)
{
    class FlatChart final : public gpr::geometry::CoordinateChart {
    public:
        std::shared_ptr<const gpr::geometry::CoordinateChart> source =
            makeWaterChart();
        Eigen::Index rank() const noexcept override
        {
            return source->rank();
        }
        const Eigen::VectorXd& anchor() const noexcept override
        {
            return source->anchor();
        }
        const Eigen::MatrixXd& tangentBasis() const noexcept override
        {
            return source->tangentBasis();
        }
        const Eigen::MatrixXd& tangentProjector() const noexcept override
        {
            return source->tangentProjector();
        }
        Eigen::VectorXd coordinates(const Eigen::VectorXd& x) const override
        {
            return source->coordinates(x);
        }
        Eigen::MatrixXd jacobian(const Eigen::VectorXd& x) const override
        {
            return source->jacobian(x);
        }
    };
    const auto exact =
        std::make_shared<gpr::Pullback>(makeWaterChart(), 1.3, 0.5);
    const auto refused = std::make_shared<gpr::Pullback>(
        std::make_shared<FlatChart>(), 1.3, 0.5);
    const auto matern = std::make_shared<gpr::Matern52>(
        std::make_shared<gpr::geometry::AffineCoordinateChart>(
            waterAnchor(), Eigen::MatrixXd(0, 9)),
        1.0, 0.5);
    gpr::SexpatCF primitive;
    primitive.setConfInfo(makeTriatomicConfiguration());
    primitive.setMagnSigma2(1.3);
    primitive.setLengthScale(0.5);
    const auto sexpat = std::make_shared<gpr::Sexpat>(primitive);
    const auto sum =
        [](std::vector<std::shared_ptr<const gpr::KernelOperator>> summands) {
            return std::make_shared<gpr::Sum>(std::move(summands));
        };
    const gpr::Coord training = queryPositions();
    const Eigen::VectorXd weights = Eigen::VectorXd::Constant(20, 0.1);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(20, 1e-5);
    const auto prepares = [&](const gpr::KernelOperator& kernel) {
        return std::make_pair(
            static_cast<bool>(kernel.prepareMeanHessian(training, weights)),
            static_cast<bool>(
                kernel.prepareMeanHessianVector(training, weights)));
    };
    using Prepared = std::pair<bool, bool>;
    const Prepared both(true, true), neither(false, false);
    EXPECT_EQ(prepares(*sum({sexpat, sexpat})), both);
    // Pullback and Matern52 prepare the same product as meanHessianVector.
    // A chart that cannot supply curvature prepares nothing, so a sum that
    // includes it prepares nothing and the posterior probes the sum.
    EXPECT_EQ(prepares(*sum({sexpat, exact})), both);
    EXPECT_EQ(prepares(*sum({exact, exact})), both);
    EXPECT_EQ(prepares(*sum({sexpat, matern})), both);
    EXPECT_EQ(prepares(*sum({exact, matern})), both);
    EXPECT_EQ(prepares(*sum({matern, matern})), both);
    EXPECT_EQ(prepares(*sum({matern})), both);
    EXPECT_EQ(prepares(*sum({refused, sexpat})), neither);
    EXPECT_EQ(sum({refused, sexpat})->meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Refused);
    EXPECT_EQ(prepares(gpr::ConditionedKernel(sexpat, training, noise)), both);
    EXPECT_EQ(prepares(gpr::ConditionedKernel(sum({sexpat, sexpat}), training,
                                              noise)),
              both);
    EXPECT_EQ(prepares(gpr::ConditionedKernel(exact, training, noise)), both);
    EXPECT_EQ(prepares(gpr::ConditionedKernel(matern, training, noise)), both);
    EXPECT_EQ(prepares(gpr::ConditionedKernel(sum({sexpat, matern}), training,
                                              noise)),
              both);
}

// The dense helper keeps a refusal apart from a generic miss. An exact term
// that declines refuses the matrix, alone or in a sum. A kernel without an
// analytic contraction, alone or beside an exact summand, leaves it
// unavailable so the caller's action path can serve it.
TEST(KernelOperatorTest, DenseMeanHessianSeparatesRefusalFromAGenericMiss)
{
    class RefusingKernel final : public gpr::KernelOperator {
    public:
        [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
            const Eigen::MatrixXd&, const Eigen::VectorXd&) const override
        {
            return [](const Eigen::VectorXd&) -> HessianAction {
                return [](const Eigen::VectorXd&, Eigen::VectorXd&) {
                    return false;
                };
            };
        }
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index,
                                        Eigen::Index) const override
        {
            return left * right.transpose();
        }
    };
    class GenericKernel final : public gpr::KernelOperator {
    public:
        Eigen::MatrixXd covarianceBlock(const Eigen::MatrixXd& left,
                                        const Eigen::MatrixXd& right,
                                        Eigen::Index,
                                        Eigen::Index) const override
        {
            return Eigen::MatrixXd::Zero(left.rows(), right.rows());
        }
    };
    gpr::SexpatCF primitive;
    primitive.setConfInfo(makeTriatomicConfiguration());
    primitive.setMagnSigma2(1.3);
    primitive.setLengthScale(0.5);
    const auto sexpat = std::make_shared<gpr::Sexpat>(primitive);
    const auto matern = std::make_shared<gpr::Matern52>(
        std::make_shared<gpr::geometry::AffineCoordinateChart>(
            waterAnchor(), Eigen::MatrixXd(0, 9)),
        1.0, 0.5);
    const auto refusing = std::make_shared<RefusingKernel>();
    const auto generic = std::make_shared<GenericKernel>();
    ASSERT_EQ(matern->meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Exact);
    const auto sum =
        [](std::vector<std::shared_ptr<const gpr::KernelOperator>> summands) {
            return std::make_shared<gpr::Sum>(std::move(summands));
        };
    const gpr::Coord training = queryPositions();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.4, 0.6);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(20, 1e-5);
    Eigen::VectorXd point = training.row(0).transpose();
    point(1) += 0.03;
    point(7) -= 0.02;
    using Status = gpr::KernelOperator::MeanHessianStatus;
    const auto status = [&](std::shared_ptr<const gpr::KernelOperator> kernel) {
        Eigen::MatrixXd hessian = Eigen::MatrixXd::Ones(2, 2);
        const Status result = gpr::makeKernelMeanHessianMatrix(
            std::move(kernel), training, weights)(point, hessian);
        if (result == Status::Computed) {
            EXPECT_EQ(hessian.rows(), 9);
            EXPECT_EQ(hessian.cols(), 9);
        } else {
            EXPECT_EQ(hessian.size(), 0);
        }
        return result;
    };
    EXPECT_EQ(status(sexpat), Status::Computed);
    EXPECT_EQ(status(sum({sexpat, sexpat})), Status::Computed);
    EXPECT_EQ(status(matern), Status::Computed);
    EXPECT_EQ(status(sum({sexpat, matern})), Status::Computed);
    EXPECT_EQ(status(sum({matern, sexpat})), Status::Computed);
    EXPECT_EQ(status(std::make_shared<gpr::ConditionedKernel>(
                  sum({sexpat, matern}), training, noise)),
              Status::Computed);
    EXPECT_EQ(status(generic), Status::Unavailable);
    EXPECT_EQ(status(sum({sexpat, generic})), Status::Unavailable);
    EXPECT_EQ(status(sum({generic, sexpat})), Status::Unavailable);
    EXPECT_EQ(status(std::make_shared<gpr::ConditionedKernel>(
                  sum({sexpat, generic}), training, noise)),
              Status::Unavailable);
    EXPECT_EQ(status(refusing), Status::Refused);
    EXPECT_EQ(status(sum({refusing, matern})), Status::Refused);
    EXPECT_EQ(status(sum({matern, refusing})), Status::Refused);
    EXPECT_EQ(status(sum({sexpat, refusing})), Status::Refused);
}

TEST(KernelOperatorTest, MixedExactAndGenericSumUsesEveryHessianTerm)
{
    class QuadraticKernel final : public gpr::KernelOperator {
    public:
        QuadraticKernel(Eigen::MatrixXd hessian, bool exact)
            : hessian_(std::move(hessian)), exact_(exact)
        {
        }

        [[nodiscard]] Eigen::MatrixXd covarianceBlock(
            const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
            Eigen::Index, Eigen::Index) const override
        {
            return Eigen::MatrixXd::Zero(left.rows(), right.rows());
        }

        [[nodiscard]] MeanFunction prepareMean(
            const Eigen::MatrixXd&, const Eigen::VectorXd&) const override
        {
            return [hessian = hessian_](const Eigen::MatrixXd& query) {
                Eigen::VectorXd result =
                    Eigen::VectorXd::Zero(query.rows() * (query.cols() + 1));
                for (Eigen::Index row = 0; row < query.rows(); ++row) {
                    const Eigen::VectorXd x = query.row(row).transpose();
                    const Eigen::VectorXd gradient = hessian * x;
                    result(row) = 0.5 * x.dot(gradient);
                    for (Eigen::Index column = 0; column < x.size(); ++column)
                        result((column + 1) * query.rows() + row) =
                            gradient(column);
                }
                return result;
            };
        }

        [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
            const Eigen::MatrixXd&, const Eigen::VectorXd&) const override
        {
            if (!exact_) return {};
            return [hessian = hessian_](const Eigen::VectorXd&) {
                return [hessian](const Eigen::VectorXd& direction,
                                 Eigen::VectorXd& action) {
                    action = hessian * direction;
                    return true;
                };
            };
        }

        [[nodiscard]] bool meanHessianVector(
            const gpr::Coord&, const Eigen::VectorXd&, const Eigen::VectorXd&,
            const Eigen::VectorXd& direction,
            Eigen::VectorXd& action) const override
        {
            action = hessian_ * direction;
            return true;
        }

        [[nodiscard]] MeanCurvature meanCurvature() const noexcept override
        {
            return exact_ ? MeanCurvature::Exact : MeanCurvature::Unknown;
        }

    private:
        Eigen::MatrixXd hessian_;
        bool exact_;
    };

    const Eigen::MatrixXd exact_hessian =
        (Eigen::Matrix2d() << 1.0, 0.2, 0.2, 2.0).finished();
    const Eigen::MatrixXd generic_hessian =
        (Eigen::Matrix2d() << 3.0, -0.4, -0.4, 0.5).finished();
    const auto kernel = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{
            std::make_shared<QuadraticKernel>(exact_hessian, true),
            std::make_shared<QuadraticKernel>(generic_hessian, false)});
    const Eigen::MatrixXd training = Eigen::MatrixXd::Zero(1, 2);
    const Eigen::VectorXd weights = Eigen::VectorXd::Zero(3);
    const Eigen::VectorXd point = (Eigen::Vector2d() << 0.3, -0.6).finished();
    const Eigen::VectorXd direction =
        (Eigen::Vector2d() << -0.7, 0.4).finished();

    const auto prepare = gpr::makeKernelMeanHessian(kernel, training, weights);
    const auto action = prepare(point);
    ASSERT_TRUE(action);
    Eigen::VectorXd actual;
    ASSERT_TRUE(action(direction, actual));

    const auto mean = gpr::makeKernelMean(kernel, training, weights);
    constexpr double step = 1e-6;
    const auto gradient = [&mean](const Eigen::VectorXd& x) {
        return mean(x.transpose()).tail(x.size()).eval();
    };
    const Eigen::VectorXd finite_difference =
        (gradient(point + step * direction) -
         gradient(point - step * direction)) /
        (2.0 * step);
    EXPECT_LT((actual - finite_difference).norm(),
              1e-8 * (1.0 + finite_difference.norm()));
}

TEST(KernelOperatorTest, PullbackHessianVectorUsesExactChartCurvature)
{
    class CountingChart final : public gpr::geometry::CoordinateChart {
    public:
        std::shared_ptr<const gpr::geometry::CoordinateChart> source =
            makeWaterChart();
        mutable int jacobian_count = 0;
        Eigen::Index rank() const noexcept override
        {
            return source->rank();
        }
        const Eigen::VectorXd& anchor() const noexcept override
        {
            return source->anchor();
        }
        const Eigen::MatrixXd& tangentBasis() const noexcept override
        {
            return source->tangentBasis();
        }
        const Eigen::MatrixXd& tangentProjector() const noexcept override
        {
            return source->tangentProjector();
        }
        Eigen::VectorXd coordinates(const Eigen::VectorXd& x) const override
        {
            return source->coordinates(x);
        }
        Eigen::MatrixXd jacobian(const Eigen::VectorXd& x) const override
        {
            ++jacobian_count;
            return source->jacobian(x);
        }
        bool providesDirectionalJacobian() const noexcept override
        {
            return true;
        }
        Eigen::MatrixXd directionalJacobian(
            const Eigen::VectorXd& x, const Eigen::VectorXd& v) const override
        {
            return source->directionalJacobian(x, v);
        }
    };
    const auto chart = std::make_shared<CountingChart>();
    const gpr::Pullback pullback(chart, 1.3, 0.6);
    const gpr::Coord training = queryPositions();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.6, 0.9);
    Eigen::VectorXd point = waterAnchor();
    point(1) += 0.04;
    point(5) -= 0.03;
    const Eigen::VectorXd u = Eigen::VectorXd::LinSpaced(9, -0.5, 0.4);
    Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(9, 0.3, -0.2);
    v(4) = 0.7;
    Eigen::VectorXd hu, hv;
    chart->jacobian_count = 0;
    ASSERT_TRUE(pullback.meanHessianVector(training, weights, point, v, hv));
    // One Jacobian per training row and one at the query; a difference of
    // the chart Jacobian evaluates four more.
    EXPECT_EQ(chart->jacobian_count, training.rows() + 1);
    ASSERT_TRUE(pullback.meanHessianVector(training, weights, point, u, hu));
    EXPECT_LE(std::abs(u.dot(hv) - v.dot(hu)),
              1e-13 * hv.cwiseAbs().maxCoeff() * u.cwiseAbs().maxCoeff());

    const auto gradient = [&](double t) {
        const gpr::Coord at = (point + t * v).transpose();
        return Eigen::VectorXd(
            (pullback.jointEnergyGradientCrossCovariance(at, training) *
             weights)
                .tail(9));
    };
    const auto central = [&](double h) {
        return Eigen::VectorXd((gradient(h) - gradient(-h)) / (2.0 * h));
    };
    const Eigen::VectorXd fd = (4.0 * central(5e-4) - central(1e-3)) / 3.0;
    EXPECT_LE((hv - fd).cwiseAbs().maxCoeff(), 1e-8 * hv.cwiseAbs().maxCoeff());
}

TEST(KernelOperatorTest, GeodesicHeatRejectsNullKernel)
{
    EXPECT_THROW((void)gpr::GeodesicHeat(nullptr), std::invalid_argument);
}

#include "../../../gpr/covariance_functions/SpeciesEnvironmentKernel.h"
#include "../../../gpr/linalg/MpiContext.h"

namespace {

gpr::AtomicEnvironments radialEnvironments(const Eigen::VectorXd& positions)
{
    const Eigen::Vector3d vector =
        positions.segment<3>(3) - positions.head<3>();
    const double distance = vector.norm();
    gpr::AtomicEnvironments result;
    result.atomic_numbers = {1, 8};
    result.values = Eigen::MatrixXd::Constant(2, 1, 1.0 / distance);
    result.jacobians.assign(2, Eigen::MatrixXd::Zero(6, 1));
    for (auto& jacobian: result.jacobians) {
        jacobian.col(0).head<3>() = vector / std::pow(distance, 3);
        jacobian.col(0).tail<3>() = -jacobian.col(0).head<3>();
    }
    return result;
}

gpr::AtomicEnvironments affineEnvironments(const Eigen::VectorXd& positions)
{
    gpr::AtomicEnvironments result;
    result.atomic_numbers = {1, 1, 8};
    result.values.resize(3, 7);
    for (Eigen::Index atom = 0; atom < 3; ++atom) {
        Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(9, 7);
        for (Eigen::Index feature = 0; feature < 7; ++feature) {
            for (Eigen::Index dimension = 0; dimension < 6; ++dimension) {
                jacobian(dimension, feature) =
                    std::sin(0.17 * (1 + atom + 3 * dimension + 7 * feature));
                jacobian(6 + dimension % 3, feature) -=
                    jacobian(dimension, feature);
            }
            result.values(atom, feature) =
                0.03 * (atom + feature) + jacobian.col(feature).dot(positions);
        }
        result.jacobians.push_back(std::move(jacobian));
    }
    return result;
}

}  // namespace

TEST(KernelOperatorTest, KernelsWithAnalyticHessiansReportExactCurvature)
{
    using Curvature = gpr::KernelOperator::MeanCurvature;
    const gpr::FieldMatrixd metric = gpr::FieldMatrixd::Constant(1, 1, 1.0);
    const auto heat =
        std::make_shared<const gpr::GeodesicHeatEnergyForceKernel>(
            linearReferencePath(), makeTriatomicConfiguration(), metric, 0.7);
    EXPECT_EQ(gpr::GeodesicHeat(heat).meanCurvature(), Curvature::Exact);
    const gpr::SpeciesEnvironmentKernel species(
        affineEnvironments,
        gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}}, 1.0);
    EXPECT_EQ(species.meanCurvature(), Curvature::Exact);
}

TEST(SpeciesEnvironmentKernelTest,
     TrainingCovarianceReusesTheFittedSymmetricTensor)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const auto positions = queryPositions();
    std::vector<gpr::AtomicEnvironments> environments;
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            affineEnvironments(positions.row(row).transpose()));
    const Kernel::LengthScales lengths{{1, 0.7}, {8, 1.1}};
    const Kernel kernel(affineEnvironments, lengths, 1e12);
    const auto fitted = Kernel::jointWithLogLengthDerivatives(
                            environments, lengths, 1e12, {1, 8})
                            .front();
    const auto training = kernel.jointEnergyGradientCovariance(positions);
    EXPECT_EQ((training - training.transpose()).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((training - fitted).cwiseAbs().maxCoeff(), 0.0);
}

TEST(SpeciesEnvironmentKernelTest, SelfCrossCovarianceMatchesTrainingTensor)
{
    const gpr::SpeciesEnvironmentKernel kernel(affineEnvironments,
                                               {{1, 0.7}, {8, 1.1}}, 1e12);
    const auto positions = queryPositions();
    const auto covariance = kernel.jointEnergyGradientCovariance(positions);
    const auto cross =
        kernel.jointEnergyGradientCrossCovariance(positions, positions);
    EXPECT_EQ((cross - covariance).cwiseAbs().maxCoeff(), 0.0);
}

TEST(SpeciesEnvironmentKernelTest,
     ParallelFittingAndPredictionPreserveEveryEntry)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    using Executor = gpr::linalg::LocalExecutor;
    const Kernel::LengthScales lengths{{1, 0.7}, {8, 1.1}};
    const Kernel serial(affineEnvironments, lengths, 1e12, Executor(1));
    Eigen::MatrixXd positions(7, 9);
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        for (Eigen::Index column = 0; column < positions.cols(); ++column)
            positions(row, column) =
                waterAnchor()(column) +
                0.07 * std::sin(static_cast<double>((row + 1) * (column + 1)));
    const Eigen::MatrixXd query = positions.bottomRows(3).array() + 0.11;
    std::vector<gpr::AtomicEnvironments> environments;
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            affineEnvironments(positions.row(row).transpose()));
    const auto context = gpr::linalg::MpiContext::local();
    const auto fitted = Kernel::jointWithLogLengthDerivatives(
        environments, lengths, 1e12, {1, 8}, context, Executor(1));
    const auto covariance = serial.jointEnergyGradientCovariance(positions);
    const auto cross =
        serial.jointEnergyGradientCrossCovariance(positions, query);
    const int maximum = Executor::parallelAvailable() ? 4 : 1;
    for (int threads = 1; threads <= maximum; ++threads) {
        const Executor execution(threads);
        const Kernel parallel(affineEnvironments, lengths, 1e12, execution);
        const auto actual = Kernel::jointWithLogLengthDerivatives(
            environments, lengths, 1e12, {1, 8}, context, execution);
        ASSERT_EQ(actual.size(), fitted.size());
        for (std::size_t channel = 0; channel < actual.size(); ++channel)
            EXPECT_EQ((actual[channel] - fitted[channel]).cwiseAbs().maxCoeff(),
                      0.0);
        EXPECT_EQ(
            (parallel.jointEnergyGradientCovariance(positions) - covariance)
                .cwiseAbs()
                .maxCoeff(),
            0.0);
        EXPECT_EQ(
            (parallel.jointEnergyGradientCrossCovariance(positions, query) -
             cross)
                .cwiseAbs()
                .maxCoeff(),
            0.0);
        for (const auto channel: {-1, 0, 5, 8})
            EXPECT_EQ((parallel.covarianceBlock(positions, query, channel, 2) -
                       serial.covarianceBlock(positions, query, channel, 2))
                          .cwiseAbs()
                          .maxCoeff(),
                      0.0);
    }
}

TEST(SpeciesEnvironmentKernelTest, DifferentCentralElementsDoNotShareEnergy)
{
    gpr::AtomicEnvironments left;
    left.atomic_numbers = {1};
    left.values = Eigen::MatrixXd::Constant(1, 2, 0.5);
    left.jacobians = {Eigen::MatrixXd::Zero(3, 2)};
    auto right = left;
    right.atomic_numbers = {6};
    const auto different = gpr::SpeciesEnvironmentKernel::energyGradientBlock(
        left, right, {}, 2.0);
    EXPECT_EQ(different.squaredNorm(), 0.0);
    const auto same =
        gpr::SpeciesEnvironmentKernel::energyGradientBlock(left, left, {}, 2.0);
    EXPECT_DOUBLE_EQ(same(0, 0), 2.0);
    EXPECT_EQ(same.bottomRows(3).squaredNorm(), 0.0);
}

TEST(SpeciesEnvironmentKernelTest, MeanProductAvoidsDenseCartesianBlocks)
{
    struct CountingKernel : gpr::SpeciesEnvironmentKernel {
        using SpeciesEnvironmentKernel::SpeciesEnvironmentKernel;
        mutable int dense_products = 0;
        Eigen::MatrixXd jointEnergyGradientCrossCovariance(
            const Eigen::MatrixXd& left,
            const Eigen::MatrixXd& right) const override
        {
            ++dense_products;
            return SpeciesEnvironmentKernel::jointEnergyGradientCrossCovariance(
                left, right);
        }
    };
    using Executor = gpr::linalg::LocalExecutor;
    const gpr::SpeciesEnvironmentKernel reference(
        affineEnvironments, {{1, 0.7}, {8, 1.1}}, 1.7, Executor(1));
    Eigen::MatrixXd training(7, 9);
    for (Eigen::Index row = 0; row < training.rows(); ++row)
        for (Eigen::Index d = 0; d < training.cols(); ++d)
            training(row, d) =
                waterAnchor()(d) + 0.07 * std::sin((row + 1.0) * (d + 1.0));
    const Eigen::MatrixXd query = training.bottomRows(3).array() + 0.11;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(70, -1.3, 1.7);
    const Eigen::VectorXd expected =
        reference.jointEnergyGradientCrossCovariance(query, training) * weights;
    const int maximum = Executor::parallelAvailable() ? 4 : 1;
    for (int threads = 1; threads <= maximum; ++threads) {
        const CountingKernel kernel(affineEnvironments, {{1, 0.7}, {8, 1.1}},
                                    1.7, Executor(threads));
        const auto actual =
            kernel.applyJointCrossCovariance(query, training, weights);
        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_LT((actual - expected).norm(), 1e-12 * expected.norm());
        EXPECT_EQ(kernel.dense_products, 0);
    }
}

TEST(SpeciesEnvironmentKernelTest, FittedMeanOwnsTermsAndEvaluatesEveryQuery)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    gpr::Coord training(2, 6);
    training << 0, 0, 0, 1.0, 0.2, 0, 0.1, 0, 0.1, 1.2, 0.1, 0.2;
    Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -1.5, 2.0);
    const gpr::Coord query = training.array() + 0.03;
    const Kernel reference(radialEnvironments, {{1, 0.3}, {8, 0.7}}, 1.3);
    const Eigen::VectorXd expected =
        reference.jointEnergyGradientCrossCovariance(query, training) * weights;
    const auto calls = std::make_shared<std::atomic<int>>(0);
    gpr::KernelOperator::MeanFunction fitted;
    {
        const Kernel kernel(
            [calls](const Eigen::VectorXd& position) {
                ++*calls;
                return radialEnvironments(position);
            },
            {{1, 0.3}, {8, 0.7}}, 1.3);
        fitted = kernel.prepareMean(training, weights);
        ASSERT_TRUE(fitted);
        EXPECT_EQ(calls->load(), training.rows());
    }
    training.setConstant(100.0);
    weights.setZero();
    for (int repeat = 0; repeat < 2; ++repeat) {
        const int before = calls->load();
        const Eigen::VectorXd actual = fitted(query);
        EXPECT_EQ(calls->load(), before + query.rows());
        EXPECT_LT((actual - expected).norm(), 1e-12 * expected.norm());
    }
    for (Eigen::Index d = 0; d < query.cols(); ++d) {
        gpr::Coord plus = query, minus = query;
        plus.col(d).array() += 1e-6;
        minus.col(d).array() -= 1e-6;
        const Eigen::VectorXd fd = (fitted(plus) - fitted(minus)) / 2e-6;
        EXPECT_LT((fd.head(2) - fitted(query).segment((d + 1) * 2, 2)).norm(),
                  1e-7);
    }
    EXPECT_EQ(fitted(gpr::Coord(0, 6)).size(), 0);
}

TEST(SpeciesEnvironmentKernelTest, MeanProductPreservesNonlinearFeatureForces)
{
    const gpr::SpeciesEnvironmentKernel kernel(radialEnvironments,
                                               {{1, 0.3}, {8, 0.7}}, 1.3);
    gpr::Coord training(2, 6);
    training << 0, 0, 0, 1.0, 0.2, 0, 0.1, 0, 0.1, 1.2, 0.1, 0.2;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -1.5, 2.0);
    const gpr::Coord query = training.array() + 0.03;
    const Eigen::VectorXd explicit_product =
        kernel.jointEnergyGradientCrossCovariance(query, training) * weights;
    const auto actual =
        kernel.applyJointCrossCovariance(query, training, weights);
    EXPECT_LT((actual - explicit_product).norm(),
              1e-12 * explicit_product.norm());
    for (Eigen::Index d = 0; d < query.cols(); ++d) {
        gpr::Coord plus = query, minus = query;
        plus.col(d).array() += 1e-6;
        minus.col(d).array() -= 1e-6;
        const Eigen::VectorXd fd =
            (kernel.applyJointCrossCovariance(plus, training, weights) -
             kernel.applyJointCrossCovariance(minus, training, weights)) /
            2e-6;
        EXPECT_LT((fd.head(2) - actual.segment((d + 1) * 2, 2)).norm(), 1e-7);
    }
    EXPECT_THROW((void)kernel.applyJointCrossCovariance(query, training,
                                                        weights.head(13)),
                 std::invalid_argument);
    EXPECT_EQ(
        kernel.applyJointCrossCovariance(gpr::Coord(0, 6), training, weights)
            .size(),
        0);
    EXPECT_EQ(kernel
                  .applyJointCrossCovariance(query, gpr::Coord(0, 6),
                                             Eigen::VectorXd())
                  .norm(),
              0.0);
}

TEST(SpeciesEnvironmentKernelTest, HermiteHessianDifferentiatesFeatureCurvature)
{
    const gpr::SpeciesEnvironmentKernel kernel(radialEnvironments,
                                               {{1, 0.03}, {8, 0.2}}, 1.3);
    gpr::Coord training(2, 6);
    training << 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.1, 0.0, 0.1, 1.2, 0.1, 0.2;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -1.5, 2.0);
    Eigen::VectorXd x = training.row(0).transpose(), v(6), action;
    x(3) += 0.02;
    v << 0.2, -0.4, 0.5, -0.3, 0.7, 0.9;
    Eigen::MatrixXd hessian(6, 6);
    for (Eigen::Index d = 0; d < 6; ++d) {
        ASSERT_TRUE(kernel.meanHessianVector(
            training, weights, x, Eigen::VectorXd::Unit(6, d), action));
        hessian.col(d) = action;
    }
    EXPECT_LT((hessian - hessian.transpose()).norm(), 1e-9 * hessian.norm());
    ASSERT_TRUE(kernel.meanHessianVector(training, weights, x, v, action));
    EXPECT_LT((action - hessian * v).norm(), 1e-9 * hessian.norm());
    const gpr::Coord plus = (x + 1e-6 * v).transpose();
    const gpr::Coord minus = (x - 1e-6 * v).transpose();
    const Eigen::VectorXd reference =
        ((kernel.jointEnergyGradientCrossCovariance(plus, training) -
          kernel.jointEnergyGradientCrossCovariance(minus, training)) *
         weights)
            .tail(6) /
        2e-6;
    EXPECT_LT((action - reference).norm(), 2e-7 * hessian.norm());
}

TEST(SpeciesEnvironmentKernelTest, CartesianDerivativesComeFromEnergyCovariance)
{
    Eigen::VectorXd a(6), b(6);
    a << 0.0, 0.0, 0.0, 1.0, 0.2, 0.0;
    b << 0.1, 0.0, 0.1, 1.2, 0.1, 0.2;
    const gpr::SpeciesEnvironmentKernel::LengthScales scales{{1, 0.4},
                                                             {8, 0.8}};
    const auto left = radialEnvironments(a);
    const auto center = gpr::SpeciesEnvironmentKernel::energyGradientBlock(
        left, radialEnvironments(b), scales, 1.7);
    const double step = 1e-5;
    for (Eigen::Index d = 0; d < b.size(); ++d) {
        auto plus = b, minus = b;
        plus(d) += step;
        minus(d) -= step;
        const auto kp = gpr::SpeciesEnvironmentKernel::energyGradientBlock(
            left, radialEnvironments(plus), scales, 1.7);
        const auto km = gpr::SpeciesEnvironmentKernel::energyGradientBlock(
            left, radialEnvironments(minus), scales, 1.7);
        for (Eigen::Index row = 0; row < center.rows(); ++row)
            EXPECT_NEAR(center(row, 1 + d),
                        (kp(row, 0) - km(row, 0)) / (2 * step), 2e-8);
    }
}

TEST(SpeciesEnvironmentKernelTest,
     FitScopedLengthDerivativesMatchFiniteDifferences)
{
    Eigen::MatrixXd positions(3, 6);
    positions << 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.1, 0.1, 0, 0.1, 0, 0, 1.2, 0.1,
        0.2;
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const Kernel::LengthScales scales{{1, 0.4}, {8, 0.8}};
    std::vector<gpr::AtomicEnvironments> environments;
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            radialEnvironments(positions.row(row).transpose()));
    const Kernel kernel(radialEnvironments, scales, 1.7);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6);
    direction(3) = 1.0;
    EXPECT_NEAR(kernel.directionalInverseLength(positions.row(0).transpose(),
                                                direction),
                2.5, 1e-14);
    EXPECT_LT((Kernel::jointFromEnvironments(environments, scales, 1.7) -
               kernel.jointEnergyGradientCovariance(positions))
                  .norm(),
              1e-12);
    constexpr double step = 1e-5;
    for (const int species: {1, 8}) {
        auto plus = scales, minus = scales;
        plus[species] *= std::exp(step);
        minus[species] *= std::exp(-step);
        const Eigen::MatrixXd reference =
            (Kernel::jointFromEnvironments(environments, plus, 1.7) -
             Kernel::jointFromEnvironments(environments, minus, 1.7)) /
            (2 * step);
        const Eigen::MatrixXd derivative =
            Kernel::jointFromEnvironments(environments, scales, 1.7, species);
        EXPECT_LT((derivative - reference).norm(), 1e-7);
        EXPECT_LT((derivative - derivative.transpose()).norm(), 1e-12);
    }
}

TEST(SpeciesEnvironmentKernelTest,
     FusedJointDerivativesPreserveSpeciesOrderAndCartesianChannels)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    Eigen::MatrixXd positions(3, 6);
    positions << 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.1, 0.1, 0, 0.1, 0, 0, 1.2, 0.1,
        0.2;
    const Kernel::LengthScales scales{{1, 0.4}, {8, 0.8}, {6, 0.7}};
    std::vector<gpr::AtomicEnvironments> environments;
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            radialEnvironments(positions.row(row).transpose()));
    const std::vector<int> species{8, 6, 1};
    const auto fused = Kernel::jointWithLogLengthDerivatives(
        environments, scales, 1.7, species);
    ASSERT_EQ(fused.size(), 4u);
    const Kernel kernel(radialEnvironments, scales, 1.7);
    EXPECT_LT((fused.front() - kernel.jointEnergyGradientCovariance(positions))
                  .norm(),
              1e-12);
    EXPECT_EQ(fused[2].norm(), 0.0);
    constexpr double step = 1e-5;
    for (std::size_t parameter = 0; parameter < species.size(); ++parameter) {
        auto plus = scales, minus = scales;
        plus[species[parameter]] *= std::exp(step);
        minus[species[parameter]] *= std::exp(-step);
        const Kernel upper(radialEnvironments, plus, 1.7);
        const Kernel lower(radialEnvironments, minus, 1.7);
        const Eigen::MatrixXd numerical =
            (upper.jointEnergyGradientCovariance(positions) -
             lower.jointEnergyGradientCovariance(positions)) /
            (2 * step);
        EXPECT_LT((fused[parameter + 1] - numerical).norm(), 1e-7);
        EXPECT_LT((fused[parameter + 1] -
                   Kernel::jointFromEnvironments(environments, scales, 1.7,
                                                 species[parameter]))
                      .norm(),
                  1e-12);
    }
    auto invalid = environments;
    invalid[1].jacobians[0](0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(
        Kernel::jointWithLogLengthDerivatives(invalid, scales, 1.7, species),
        std::invalid_argument);
    EXPECT_THROW(
        Kernel::jointWithLogLengthDerivatives(environments, scales, 1.7, {0}),
        std::invalid_argument);
}

TEST(SpeciesEnvironmentKernelTest,
     JointLayoutIsPositiveSemidefiniteAndTranslationInvariant)
{
    const gpr::SpeciesEnvironmentKernel kernel(radialEnvironments,
                                               {{1, 0.4}, {8, 0.8}}, 1.7);
    Eigen::MatrixXd positions(3, 6);
    positions << 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.1, 0.1, 0, 0.1, 0, 0, 1.2, 0.1,
        0.2;
    const auto covariance = kernel.jointEnergyGradientCovariance(positions);
    ASSERT_EQ(covariance.rows(), 21);
    expectSymmetricPositiveSemidefinite(covariance);
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        const Eigen::MatrixXd sum = covariance.middleRows(3 * (axis + 1), 3) +
                                    covariance.middleRows(3 * (axis + 4), 3);
        EXPECT_NEAR(sum.norm(), 0.0, 1e-12);
    }
    for (Eigen::Index left_channel = -1; left_channel < 6; ++left_channel) {
        for (Eigen::Index right_channel = -1; right_channel < 6;
             ++right_channel) {
            const auto block = kernel.covarianceBlock(
                positions, positions, left_channel, right_channel);
            EXPECT_TRUE(
                block.isApprox(covariance.block(3 * (left_channel + 1),
                                                3 * (right_channel + 1), 3, 3),
                               1e-13));
        }
    }
}

TEST(SpeciesEnvironmentKernelTest, EnvironmentOrderingDoesNotChangeCovariance)
{
    Eigen::VectorXd positions(6);
    positions << 0, 0, 0, 1.2, 0.1, 0;
    const auto original = radialEnvironments(positions);
    auto reordered = original;
    std::swap(reordered.atomic_numbers[0], reordered.atomic_numbers[1]);
    reordered.values.row(0).swap(reordered.values.row(1));
    std::swap(reordered.jacobians[0], reordered.jacobians[1]);
    const auto expected = gpr::SpeciesEnvironmentKernel::energyGradientBlock(
        original, original, {}, 1.0);
    const auto actual = gpr::SpeciesEnvironmentKernel::energyGradientBlock(
        reordered, original, {}, 1.0);
    EXPECT_TRUE(actual.isApprox(expected, 1e-14));
    EXPECT_EQ(gpr::SpeciesEnvironmentKernel::energyGradientBlock(
                  original, original, {}, 0.0)
                  .squaredNorm(),
              0.0);
}

#include "../../../gpr/covariance_functions/ConditionedKernel.h"

namespace {

/// A spread of water-like configurations, distinct enough that the
/// environment covariance between them is neither one nor zero.
Eigen::MatrixXd environmentSpread(Eigen::Index count)
{
    Eigen::MatrixXd positions(count, 9);
    for (Eigen::Index row = 0; row < count; ++row) {
        positions.row(row) = waterAnchor().transpose();
        for (Eigen::Index column = 0; column < 9; ++column)
            positions(row, column) +=
                0.05 * std::sin(0.7 * (row + 1) + 0.31 * column);
    }
    return positions;
}

std::vector<gpr::AtomicEnvironments> spreadEnvironments(
    const Eigen::MatrixXd& positions)
{
    std::vector<gpr::AtomicEnvironments> environments;
    environments.reserve(positions.rows());
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            affineEnvironments(positions.row(row).transpose()));
    return environments;
}

const gpr::SpeciesEnvironmentKernel::LengthScales& spreadLengths()
{
    static const gpr::SpeciesEnvironmentKernel::LengthScales lengths{{1, 0.7},
                                                                     {8, 1.1}};
    return lengths;
}

/// Posterior of a residual conditioned to vanish at the leading anchors,
/// evaluated on the trailing query configurations.
struct ResidualPosterior {
    Eigen::MatrixXd covariance;
    Eigen::VectorXd mean;
};

ResidualPosterior conditionResidual(const Eigen::MatrixXd& joint,
                                    Eigen::Index anchors, Eigen::Index queries,
                                    Eigen::Index dimensions,
                                    const Eigen::VectorXd& anchor_values,
                                    double noise)
{
    const Eigen::Index channels = dimensions + 1;
    const Eigen::Index na = anchors * channels, nq = queries * channels;
    const Eigen::Index rows = anchors + queries;
    Eigen::MatrixXd aa(na, na), aq(na, nq);
    for (Eigen::Index a = 0; a <= dimensions; ++a)
        for (Eigen::Index b = 0; b <= dimensions; ++b) {
            aa.block(a * anchors, b * anchors, anchors, anchors) =
                joint.block(a * rows, b * rows, anchors, anchors);
            aq.block(a * anchors, b * queries, anchors, queries) =
                joint.block(a * rows, b * rows + anchors, anchors, queries);
        }
    Eigen::MatrixXd qq(nq, nq);
    for (Eigen::Index a = 0; a <= dimensions; ++a)
        for (Eigen::Index b = 0; b <= dimensions; ++b)
            qq.block(a * queries, b * queries, queries, queries) = joint.block(
                a * rows + anchors, b * rows + anchors, queries, queries);
    aa.diagonal().array() += noise;
    const Eigen::LLT<Eigen::MatrixXd> factor(aa);
    EXPECT_EQ(factor.info(), Eigen::Success);
    const Eigen::MatrixXd weights = factor.solve(aq);
    return {qq - aq.transpose() * weights, weights.transpose() * anchor_values};
}

}  // namespace

TEST(SparseSpeciesEnvironmentKernelTest,
     EveryConfigurationInducingIsTheExactTensor)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const auto environments = spreadEnvironments(environmentSpread(5));
    std::vector<Eigen::Index> inducing{0, 1, 2, 3, 4};
    const auto exact = Kernel::jointWithLogLengthDerivatives(
        environments, spreadLengths(), 3.0, {1, 8});
    const auto sparse = Kernel::sparseJointWithLogLengthDerivatives(
        environments, inducing, spreadLengths(), 3.0, {1, 8},
        gpr::linalg::MpiContext::local(), gpr::linalg::LocalExecutor{},
        gpr::linalg::configuredEnvironmentGpu());
    ASSERT_EQ(sparse.size(), exact.size());
    for (std::size_t channel = 0; channel < exact.size(); ++channel)
        EXPECT_EQ((sparse[channel] - exact[channel]).cwiseAbs().maxCoeff(), 0.0)
            << "channel " << channel;
}

TEST(SparseSpeciesEnvironmentKernelTest,
     InducingConfigurationsThatSpanTheDataReproduceTheExactTensor)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    Eigen::MatrixXd positions = environmentSpread(5);
    // The last configuration repeats the second, so the four distinct ones
    // span every row of the exact covariance.
    positions.row(4) = positions.row(1);
    const auto environments = spreadEnvironments(positions);
    const std::vector<Eigen::Index> inducing{0, 1, 2, 3};
    const auto exact = Kernel::jointWithLogLengthDerivatives(
        environments, spreadLengths(), 3.0, {1, 8});
    const auto sparse = Kernel::sparseJointWithLogLengthDerivatives(
        environments, inducing, spreadLengths(), 3.0, {1, 8},
        gpr::linalg::MpiContext::local(), gpr::linalg::LocalExecutor{},
        gpr::linalg::configuredEnvironmentGpu());
    ASSERT_EQ(sparse.size(), exact.size());
    for (std::size_t channel = 0; channel < exact.size(); ++channel) {
        const double scale = exact[channel].cwiseAbs().maxCoeff();
        EXPECT_LT((sparse[channel] - exact[channel]).cwiseAbs().maxCoeff(),
                  1e-8 * std::max(scale, 1.0))
            << "channel " << channel;
    }
}

TEST(SparseSpeciesEnvironmentKernelTest, EachConfigurationKeepsItsOwnExactBlock)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const Eigen::Index count = 6, dimensions = 9;
    const auto environments = spreadEnvironments(environmentSpread(count));
    const std::vector<Eigen::Index> inducing{0, 2};
    const auto exact = Kernel::jointWithLogLengthDerivatives(
        environments, spreadLengths(), 3.0, {1, 8});
    const auto sparse = Kernel::sparseJointWithLogLengthDerivatives(
        environments, inducing, spreadLengths(), 3.0, {1, 8},
        gpr::linalg::MpiContext::local(), gpr::linalg::LocalExecutor{},
        gpr::linalg::configuredEnvironmentGpu());
    double own_block_error = 0.0, cross_configuration_gap = 0.0;
    for (std::size_t channel = 0; channel < exact.size(); ++channel)
        for (Eigen::Index a = 0; a <= dimensions; ++a)
            for (Eigen::Index b = 0; b <= dimensions; ++b)
                for (Eigen::Index i = 0; i < count; ++i)
                    for (Eigen::Index j = 0; j < count; ++j) {
                        const double difference = std::abs(
                            sparse[channel](a * count + i, b * count + j) -
                            exact[channel](a * count + i, b * count + j));
                        if (i == j)
                            own_block_error =
                                std::max(own_block_error, difference);
                        else
                            cross_configuration_gap =
                                std::max(cross_configuration_gap, difference);
                    }
    EXPECT_EQ(own_block_error, 0.0);
    EXPECT_GT(cross_configuration_gap, 0.0);
}

TEST(SparseSpeciesEnvironmentKernelTest,
     ProjectedPriorNeverExceedsTheExactPrior)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const Eigen::Index count = 6;
    const auto environments = spreadEnvironments(environmentSpread(count));
    const std::vector<Eigen::Index> inducing{0, 2};
    const auto exact = Kernel::jointWithLogLengthDerivatives(
                           environments, spreadLengths(), 3.0, {1, 8})
                           .front();
    // Without the restored blocks the projection is the Nystrom lower bound;
    // the restored blocks add a block-diagonal positive semidefinite term, so
    // the prior stays a covariance.
    const auto sparse =
        Kernel::sparseJointWithLogLengthDerivatives(
            environments, inducing, spreadLengths(), 3.0, {1, 8},
            gpr::linalg::MpiContext::local(), gpr::linalg::LocalExecutor{},
            gpr::linalg::configuredEnvironmentGpu())
            .front();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(sparse);
    ASSERT_EQ(solver.info(), Eigen::Success);
    EXPECT_GT(solver.eigenvalues().minCoeff(),
              -1e-8 * sparse.cwiseAbs().maxCoeff());
    EXPECT_LT((sparse - sparse.transpose()).cwiseAbs().maxCoeff(),
              1e-10 * sparse.cwiseAbs().maxCoeff());
    EXPECT_EQ((sparse.diagonal() - exact.diagonal()).cwiseAbs().maxCoeff(),
              0.0);
}

TEST(SparseSpeciesEnvironmentKernelTest,
     FewerInducingConfigurationsDoNotLowerTheResidualVariance)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const Eigen::Index count = 7, anchors = 3, dimensions = 9;
    const Eigen::Index queries = count - anchors;
    const auto environments = spreadEnvironments(environmentSpread(count));
    // Every anchor is inducing, so the conditioning solve is the exact one.
    const std::vector<Eigen::Index> inducing{0, 1, 2, 4};
    const auto exact = Kernel::jointWithLogLengthDerivatives(
                           environments, spreadLengths(), 3.0, {1, 8})
                           .front();
    const auto sparse =
        Kernel::sparseJointWithLogLengthDerivatives(
            environments, inducing, spreadLengths(), 3.0, {1, 8},
            gpr::linalg::MpiContext::local(), gpr::linalg::LocalExecutor{},
            gpr::linalg::configuredEnvironmentGpu())
            .front();
    Eigen::VectorXd anchor_values(anchors * (dimensions + 1));
    for (Eigen::Index row = 0; row < anchor_values.size(); ++row)
        anchor_values(row) = 0.01 * std::sin(0.53 * row);
    const auto exact_posterior = conditionResidual(
        exact, anchors, queries, dimensions, anchor_values, 1e-4);
    const auto sparse_posterior = conditionResidual(
        sparse, anchors, queries, dimensions, anchor_values, 1e-4);
    const double scale = exact_posterior.covariance.diagonal().maxCoeff();
    ASSERT_GT(scale, 0.0);
    // Reported variances are the sparse posterior's. They are never below the
    // exact ones: the conditioning is exact because the anchors are inducing,
    // and each configuration keeps its own exact block.
    for (Eigen::Index row = 0; row < sparse_posterior.covariance.rows(); ++row)
        EXPECT_GE(sparse_posterior.covariance(row, row),
                  exact_posterior.covariance(row, row) - 1e-10 * scale)
            << "row " << row;
    EXPECT_LT(
        (sparse_posterior.mean - exact_posterior.mean).cwiseAbs().maxCoeff(),
        1e-10 * std::max(exact_posterior.mean.cwiseAbs().maxCoeff(), 1.0));
    // The approximation is real: correlations between distinct
    // configurations are not the exact ones.
    EXPECT_GT((sparse_posterior.covariance - exact_posterior.covariance)
                  .cwiseAbs()
                  .maxCoeff(),
              0.0);
}

TEST(SparseSpeciesEnvironmentKernelTest,
     LogLengthDerivativesDifferentiateTheProjectedCovariance)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const auto environments = spreadEnvironments(environmentSpread(6));
    const std::vector<Eigen::Index> inducing{0, 3};
    const auto tensors = Kernel::sparseJointWithLogLengthDerivatives(
        environments, inducing, spreadLengths(), 3.0, {1, 8},
        gpr::linalg::MpiContext::local(), gpr::linalg::LocalExecutor{},
        gpr::linalg::configuredEnvironmentGpu());
    const double step = 1e-5;
    for (std::size_t index = 0; index < 2; ++index) {
        const int species = index == 0 ? 1 : 8;
        auto forward = spreadLengths(), backward = spreadLengths();
        forward[species] *= std::exp(step);
        backward[species] *= std::exp(-step);
        const auto high = Kernel::sparseJointFromEnvironments(
            environments, inducing, forward, 3.0);
        const auto low = Kernel::sparseJointFromEnvironments(
            environments, inducing, backward, 3.0);
        const Eigen::MatrixXd numerical = (high - low) / (2.0 * step);
        const Eigen::MatrixXd& analytical = tensors[index + 1];
        const double scale = numerical.cwiseAbs().maxCoeff();
        ASSERT_GT(scale, 0.0);
        EXPECT_LT((numerical - analytical).cwiseAbs().maxCoeff(), 1e-5 * scale)
            << "species " << species;
    }
}

TEST(ConditionedKernelTest, ExactOnlyWhenTheChildPreparesItsHessian)
{
    const gpr::Coord training = queryPositions();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.7, 1.1);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(10, 1e-4);
    gpr::SexpatCF primitive;
    primitive.setConfInfo(makeTriatomicConfiguration());
    primitive.setMagnSigma2(1.3);
    primitive.setLengthScale(0.5);
    const auto sexpat = std::make_shared<gpr::Sexpat>(primitive);
    const gpr::ConditionedKernel exact(sexpat, training.topRows(1), noise);
    EXPECT_TRUE(exact.prepareMeanHessian(training, weights));

    const auto environment = std::make_shared<gpr::SpeciesEnvironmentKernel>(
        affineEnvironments,
        gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}}, 1.7);
    EXPECT_FALSE(environment->prepareMeanHessian(training, weights));
    const gpr::ConditionedKernel inexact(environment, training.topRows(1),
                                         noise);
    EXPECT_FALSE(inexact.prepareMeanHessian(training, weights));

    const auto mixed = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{sexpat,
                                                                environment});
    EXPECT_FALSE(mixed->prepareMeanHessian(training, weights));
    const gpr::ConditionedKernel mixed_conditioned(mixed, training.topRows(1),
                                                   noise);
    EXPECT_FALSE(mixed_conditioned.prepareMeanHessian(training, weights));
}

TEST(ConditionedKernelTest, MeanProductComposesWithTheFullKernelPrior)
{
    const auto chart = makeWaterChart();
    const auto environment = std::make_shared<gpr::SpeciesEnvironmentKernel>(
        affineEnvironments,
        gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}}, 1.7);
    const auto primitive = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{
            std::make_shared<gpr::Pullback>(chart, 1.3, 0.5), environment});
    const gpr::Coord training = queryPositions();
    gpr::Coord query = training;
    query(0, 3) += 0.03;
    query(1, 7) -= 0.02;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.7, 1.1);
    const gpr::ConditionedKernel conditioned(
        primitive, training.topRows(1), Eigen::VectorXd::Constant(10, 1e-4));
    for (const gpr::KernelOperator* kernel:
         {static_cast<const gpr::KernelOperator*>(primitive.get()),
          static_cast<const gpr::KernelOperator*>(&conditioned)}) {
        for (const gpr::Coord* positions:
             {static_cast<const gpr::Coord*>(&query), &training}) {
            const Eigen::VectorXd explicit_product =
                kernel->jointEnergyGradientCrossCovariance(*positions,
                                                           training) *
                weights;
            EXPECT_LT((kernel->applyJointCrossCovariance(*positions, training,
                                                         weights) -
                       explicit_product)
                          .norm(),
                      2e-12 * std::max(1.0, explicit_product.norm()));
        }
    }
}

TEST(ConditionedKernelTest, FittedMeanOwnsTheComposedKernelAndAnchorSolve)
{
    const gpr::Coord training = queryPositions();
    const gpr::Coord query = training.array() + 0.04;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.7, 1.1);
    gpr::KernelOperator::MeanFunction fitted;
    Eigen::VectorXd expected;
    {
        auto environment = std::make_shared<gpr::SpeciesEnvironmentKernel>(
            affineEnvironments,
            gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}},
            1.7);
        auto primitive = std::make_shared<gpr::Sum>(
            std::vector<std::shared_ptr<const gpr::KernelOperator>>{
                std::make_shared<gpr::Pullback>(makeWaterChart(), 1.3, 0.5),
                environment});
        const gpr::ConditionedKernel kernel(
            primitive, training.topRows(1),
            Eigen::VectorXd::Constant(10, 1e-4));
        expected = kernel.applyJointCrossCovariance(query, training, weights);
        fitted = kernel.prepareMean(training, weights);
        ASSERT_TRUE(fitted);
    }
    EXPECT_EQ((fitted(query) - expected).norm(), 0.0);
}

TEST(ConditionedKernelTest, FittedProjectionDoesNotReassembleAnchorCovariance)
{
    const auto evaluations = std::make_shared<std::atomic<int>>(0);
    auto primitive = std::make_shared<gpr::SpeciesEnvironmentKernel>(
        [evaluations](const Eigen::VectorXd& position) {
            ++*evaluations;
            return affineEnvironments(position);
        },
        gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}}, 1.7);
    const gpr::Coord positions = queryPositions();
    const gpr::Coord anchors = positions.topRows(1);
    const gpr::Coord query = positions.bottomRows(1);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(10, 1e-4);
    gpr::ConditionalKernelProjection projection;
    Eigen::MatrixXd expected;
    ASSERT_TRUE(
        projection.prepare(primitive->jointEnergyGradientCovariance(positions),
                           1, 1, 9, noise, expected));
    evaluations->store(0);
    const auto fitted = std::move(projection).intoKernel(primitive, anchors);
    // Fixed anchor functionals are prepared once; no covariance is rebuilt.
    EXPECT_EQ(evaluations->load(), anchors.rows());
    EXPECT_LT((fitted->jointEnergyGradientCovariance(query) - expected).norm(),
              1e-12);
    EXPECT_THROW((void)std::move(projection).intoKernel(primitive, anchors),
                 std::invalid_argument);
}

TEST(ConditionedKernelTest, FittedMeanEvaluatesEachQueryOnce)
{
    const auto evaluations = std::make_shared<std::atomic<int>>(0);
    auto primitive = std::make_shared<gpr::SpeciesEnvironmentKernel>(
        [evaluations](const Eigen::VectorXd& position) {
            ++*evaluations;
            return affineEnvironments(position);
        },
        gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}}, 1.7);
    const gpr::Coord training = queryPositions();
    const gpr::Coord query = training.array() + 0.04;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.7, 1.1);
    const gpr::ConditionedKernel kernel(primitive, training.topRows(1),
                                        Eigen::VectorXd::Constant(10, 1e-4));
    const Eigen::VectorXd expected =
        kernel.jointEnergyGradientCrossCovariance(query, training) * weights;
    const auto fitted = kernel.prepareMean(training, weights);
    ASSERT_TRUE(fitted);
    evaluations->store(0);
    for (int call = 1; call <= 2; ++call) {
        const auto actual = fitted(query);
        EXPECT_EQ(evaluations->load(), call * query.rows());
        EXPECT_LT((actual - expected).norm(),
                  2e-12 * std::max(1.0, expected.norm()));
    }
}

TEST(ConditionedKernelTest, FittedCrossCovarianceOwnsItsObservationFunctionals)
{
    const auto evaluations = std::make_shared<std::atomic<int>>(0);
    gpr::Coord training = queryPositions();
    const gpr::Coord query = training.array() + 0.04;
    Eigen::MatrixXd expected;
    gpr::KernelOperator::CrossCovarianceFunction fitted;
    {
        auto primitive = std::make_shared<gpr::SpeciesEnvironmentKernel>(
            [evaluations](const Eigen::VectorXd& position) {
                ++*evaluations;
                return affineEnvironments(position);
            },
            gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}},
            1.7);
        auto sum = std::make_shared<gpr::Sum>(
            std::vector<std::shared_ptr<const gpr::KernelOperator>>{primitive});
        auto kernel = std::make_shared<gpr::ConditionedKernel>(
            sum, training.topRows(1), Eigen::VectorXd::Constant(10, 1e-4));
        expected = kernel->jointEnergyGradientCrossCovariance(query, training);
        fitted = gpr::makeKernelCrossCovariance(kernel, training);
        ASSERT_TRUE(fitted);
    }
    training.setConstant(100.0);
    evaluations->store(0);
    for (int call = 1; call <= 2; ++call) {
        const Eigen::MatrixXd actual = fitted(query);
        EXPECT_EQ(evaluations->load(), 2 * call * query.rows());
        EXPECT_LT((actual - expected).norm(),
                  2e-12 * std::max(1.0, expected.norm()));
    }
    EXPECT_EQ(fitted(query.topRows(0)).rows(), 0);
}

TEST(ConditionedKernelTest, FittedHessianEvaluatesOnlyTheQueryStencil)
{
    const auto evaluations = std::make_shared<std::atomic<int>>(0);
    gpr::Coord training = queryPositions();
    Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(20, -0.7, 1.1);
    const Eigen::VectorXd position = training.row(0).transpose().array() + 0.04;
    const Eigen::VectorXd direction =
        Eigen::VectorXd::LinSpaced(position.size(), -0.4, 0.8).normalized();
    gpr::KernelOperator::MeanHessianFunction fitted;
    Eigen::VectorXd expected;
    {
        auto primitive = std::make_shared<gpr::SpeciesEnvironmentKernel>(
            [evaluations](const Eigen::VectorXd& point) {
                ++*evaluations;
                return affineEnvironments(point);
            },
            gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.7}, {8, 1.1}},
            1.7);
        auto sum = std::make_shared<gpr::Sum>(
            std::vector<std::shared_ptr<const gpr::KernelOperator>>{primitive});
        auto kernel = std::make_shared<gpr::ConditionedKernel>(
            sum, training.topRows(1), Eigen::VectorXd::Constant(10, 1e-4));
        ASSERT_TRUE(kernel->meanHessianVector(training, weights, position,
                                              direction, expected));
        fitted = gpr::makeKernelMeanHessianVector(kernel, training, weights);
        ASSERT_TRUE(fitted);
    }
    training.setConstant(100.0);
    weights.setZero();
    evaluations->store(0);
    for (int call = 1; call <= 2; ++call) {
        Eigen::VectorXd actual;
        ASSERT_TRUE(fitted(position, direction, actual));
        EXPECT_EQ(evaluations->load(), 5 * call);
        EXPECT_LT((actual - expected).norm(),
                  2e-11 * std::max(1.0, expected.norm()));
    }
}

TEST(ConditionedKernelTest, SelfCrossCovarianceMatchesFittedResidualTensor)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const auto positions = queryPositions();
    const Kernel::LengthScales lengths{{1, 0.7}, {8, 1.1}};
    const auto primitive =
        std::make_shared<Kernel>(affineEnvironments, lengths, 1e12);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(10, 10.0);
    const gpr::ConditionedKernel kernel(primitive, positions.topRows(1), noise);
    const gpr::Coord query = positions.bottomRows(1);
    std::vector<gpr::AtomicEnvironments> environments;
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            affineEnvironments(positions.row(row).transpose()));
    const auto joint =
        Kernel::jointFromEnvironments(environments, lengths, 1e12);
    Eigen::MatrixXd fitted;
    std::vector<Eigen::MatrixXd> derivatives;
    ASSERT_TRUE(gpr::conditionKernelMatrix(joint, {}, 1, 1, 9, noise, fitted,
                                           derivatives));
    const auto covariance = kernel.jointEnergyGradientCovariance(query);
    const auto cross = kernel.jointEnergyGradientCrossCovariance(query, query);
    EXPECT_EQ((covariance - fitted).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((cross - fitted).cwiseAbs().maxCoeff(), 0.0);
}

TEST(KernelOperatorTest, MarginalsMatchComposedAndConditionedKernels)
{
    const auto chart = makeWaterChart();
    auto first = std::make_shared<gpr::Pullback>(chart, 2.0, 0.5);
    auto second = std::make_shared<gpr::Pullback>(chart, 1.25, 0.8);
    auto sum = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{first, second});
    Eigen::MatrixXd positions(5, 9);
    positions.topRows(2) = queryPositions();
    for (Eigen::Index i = 2; i < 5; ++i) {
        positions.row(i) = positions.row(i % 2);
        positions(i, 3) += 0.04 * i;
    }
    auto conditioned = std::make_shared<gpr::ConditionedKernel>(
        sum, positions.topRows(2), Eigen::VectorXd::Constant(20, 1e-5));
    for (const std::shared_ptr<const gpr::KernelOperator>& kernel:
         std::vector<std::shared_ptr<const gpr::KernelOperator>>{first, sum,
                                                                 conditioned}) {
        const auto expected =
            kernel->jointEnergyGradientCovariance(positions).diagonal().eval();
        const auto actual = kernel->jointEnergyGradientDiagonal(positions);
        ASSERT_EQ(actual.size(), 50);
        EXPECT_LT((actual - expected).cwiseAbs().maxCoeff(), 1e-11);
        EXPECT_EQ(
            kernel->jointEnergyGradientDiagonal(Eigen::MatrixXd(0, 9)).size(),
            0);
    }
    Eigen::MatrixXd invalid = positions;
    invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)sum->jointEnergyGradientDiagonal(invalid),
                 std::invalid_argument);
}

TEST(ConditionedKernelTest, RetainedEnergyAndForceVarianceRespectsAnchorNoise)
{
    Eigen::MatrixXd positions(3, 6);
    positions << 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.1, 0.1, 0, 0.1, 0, 0, 1.2, 0.1,
        0.2;
    const auto primitive = std::make_shared<gpr::SpeciesEnvironmentKernel>(
        radialEnvironments,
        gpr::SpeciesEnvironmentKernel::LengthScales{{1, 0.4}, {8, 0.8}}, 1.7);
    constexpr double noise = 1e-6;
    const gpr::ConditionedKernel kernel(primitive, positions.topRows(1),
                                        Eigen::VectorXd::Constant(7, noise));
    const auto covariance = kernel.jointEnergyGradientCovariance(positions);
    expectSymmetricPositiveSemidefinite(covariance);
    for (Eigen::Index channel = 0; channel < 7; ++channel)
        EXPECT_LE(covariance(3 * channel, 3 * channel), noise * (1.0 + 1e-8));
    for (Eigen::Index left = -1; left < 6; ++left)
        for (Eigen::Index right = -1; right < 6; ++right)
            EXPECT_LT(
                (kernel.covarianceBlock(positions, positions, left, right) -
                 covariance.block(3 * (left + 1), 3 * (right + 1), 3, 3))
                    .norm(),
                1e-12);
}

TEST(ConditionedKernelTest,
     ParameterDerivativeDifferentiatesTheSameConditioning)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    Eigen::MatrixXd positions(3, 6);
    positions << 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.1, 0.1, 0, 0.1, 0, 0, 1.2, 0.1,
        0.2;
    std::vector<gpr::AtomicEnvironments> environments;
    for (Eigen::Index row = 0; row < positions.rows(); ++row)
        environments.push_back(
            radialEnvironments(positions.row(row).transpose()));
    const Kernel::LengthScales lengths{{1, 0.4}, {8, 0.8}};
    const auto joint =
        Kernel::jointFromEnvironments(environments, lengths, 1.7);
    const auto derivative =
        Kernel::jointFromEnvironments(environments, lengths, 1.7, 1);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(7, 1e-3);
    Eigen::MatrixXd covariance;
    std::vector<Eigen::MatrixXd> derivatives;
    ASSERT_TRUE(gpr::conditionKernelMatrix(joint, {derivative}, 1, 2, 6, noise,
                                           covariance, derivatives));
    auto evaluated = [&](double shift) {
        auto shifted = lengths;
        shifted[1] *= std::exp(shift);
        const gpr::ConditionedKernel kernel(
            std::make_shared<Kernel>(radialEnvironments, shifted, 1.7),
            positions.topRows(1), noise);
        return kernel.jointEnergyGradientCovariance(positions.bottomRows(2));
    };
    EXPECT_LT((covariance - evaluated(0.0)).norm(), 1e-12);
    const Eigen::MatrixXd finite_difference =
        (evaluated(1e-5) - evaluated(-1e-5)) / 2e-5;
    ASSERT_EQ(derivatives.size(), 1);
    EXPECT_LT((derivatives[0] - finite_difference).norm(), 1e-6);
}

TEST(ConditionedKernelTest, AdjointPreservesDerivativeContractions)
{
    for (Eigen::Index anchors: {1, 2})
        for (Eigen::Index queries: {1, 3}) {
            constexpr Eigen::Index dimensions = 2;
            const Eigen::Index channels =
                (anchors + queries) * (dimensions + 1);
            const Eigen::Index nq = queries * (dimensions + 1);
            Eigen::MatrixXd basis(channels, channels);
            for (Eigen::Index i = 0; i < channels; ++i)
                for (Eigen::Index j = 0; j < channels; ++j)
                    basis(i, j) = std::sin(0.17 * i + 0.31 * j + 0.013 * i * j);
            const Eigen::MatrixXd joint =
                basis * basis.transpose() +
                Eigen::MatrixXd::Identity(channels, channels);
            const Eigen::MatrixXd direction = basis + basis.transpose();
            const Eigen::MatrixXd weight = basis.topLeftCorner(nq, nq);
            const Eigen::VectorXd noise = Eigen::VectorXd::LinSpaced(
                anchors * (dimensions + 1), 0.01, 0.08);
            gpr::ConditionalKernelProjection projection;
            Eigen::MatrixXd covariance;
            ASSERT_TRUE(projection.prepare(joint, anchors, queries, dimensions,
                                           noise, covariance));
            const Eigen::MatrixXd pulled = projection.adjoint(weight);
            const double forward =
                (weight.array() * projection.derivative(direction).array())
                    .sum();
            const double backward = (pulled.array() * direction.array()).sum();
            EXPECT_NEAR(forward, backward, 1e-11);
            EXPECT_LT((pulled - pulled.transpose()).norm(), 1e-13);
            auto objective = [&](double step) {
                gpr::ConditionalKernelProjection shifted;
                Eigen::MatrixXd value;
                if (!shifted.prepare(joint + step * direction, anchors, queries,
                                     dimensions, noise, value))
                    throw std::runtime_error(
                        "invalid finite difference covariance");
                return (weight.array() * value.array()).sum();
            };
            EXPECT_NEAR(backward, (objective(1e-5) - objective(-1e-5)) / 2e-5,
                        1e-7);
        }
}

TEST(ConditionedKernelTest, AdjointRejectsInvalidWeightsAndUnpreparedState)
{
    gpr::ConditionalKernelProjection projection;
    const Eigen::MatrixXd joint = Eigen::MatrixXd::Identity(4, 4);
    const Eigen::MatrixXd weight = Eigen::MatrixXd::Identity(2, 2);
    EXPECT_THROW(projection.adjoint(weight), std::invalid_argument);
    Eigen::MatrixXd covariance;
    ASSERT_TRUE(projection.prepare(joint, 1, 1, 1, Eigen::VectorXd::Ones(2),
                                   covariance));
    EXPECT_THROW(projection.adjoint(joint), std::invalid_argument);
    Eigen::MatrixXd invalid = weight;
    invalid(0, 0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(projection.adjoint(invalid), std::invalid_argument);
}

TEST(ConditionedKernelTest, ParallelDerivativesPreserveEveryEntry)
{
    constexpr Eigen::Index anchors = 2, queries = 5, dimensions = 6;
    constexpr Eigen::Index channels = (anchors + queries) * (dimensions + 1);
    Eigen::MatrixXd basis(channels, channels);
    for (Eigen::Index i = 0; i < channels; ++i)
        for (Eigen::Index j = 0; j < channels; ++j)
            basis(i, j) = std::sin(0.17 * i + 0.31 * j + 0.013 * i * j);
    const Eigen::MatrixXd joint = basis * basis.transpose() +
                                  Eigen::MatrixXd::Identity(channels, channels);
    std::vector<Eigen::MatrixXd> derivatives;
    for (int parameter = 0; parameter < 9; ++parameter) {
        const Eigen::MatrixXd raw =
            basis.array().sin().matrix() * (0.1 + parameter);
        derivatives.push_back((raw + raw.transpose()).eval());
    }
    const Eigen::VectorXd noise =
        Eigen::VectorXd::LinSpaced(anchors * (dimensions + 1), 0.01, 0.08);
    Eigen::MatrixXd reference;
    std::vector<Eigen::MatrixXd> reference_derivatives;
    ASSERT_TRUE(gpr::conditionKernelMatrix(
        joint, derivatives, anchors, queries, dimensions, noise, reference,
        reference_derivatives, gpr::linalg::LocalExecutor(1)));
    const int maximum = gpr::linalg::LocalExecutor::parallelAvailable() ? 4 : 1;
    for (int threads = 1; threads <= maximum; ++threads) {
        Eigen::MatrixXd result;
        std::vector<Eigen::MatrixXd> result_derivatives;
        ASSERT_TRUE(gpr::conditionKernelMatrix(
            joint, derivatives, anchors, queries, dimensions, noise, result,
            result_derivatives, gpr::linalg::LocalExecutor(threads)));
        EXPECT_TRUE((result.array() == reference.array()).all());
        ASSERT_EQ(result_derivatives.size(), reference_derivatives.size());
        for (std::size_t i = 0; i < result_derivatives.size(); ++i)
            EXPECT_TRUE((result_derivatives[i].array() ==
                         reference_derivatives[i].array())
                            .all());
    }
}

TEST(ConditionedKernelTest, HessianActionDifferentiatesConditionedMean)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    Eigen::MatrixXd training(2, 6), anchor(1, 6), query(1, 6);
    training << 0, 0, 0, 1.1, 0.1, 0, 0, 0, 0, 1.2, 0.1, 0.1;
    anchor << 0, 0, 0, 1, 0, 0;
    query << 0, 0, 0, 1.15, 0.1, 0.1;
    const gpr::ConditionedKernel kernel(
        std::make_shared<Kernel>(radialEnvironments,
                                 Kernel::LengthScales{{1, 0.4}, {8, 0.8}}, 1.7),
        anchor, Eigen::VectorXd::Constant(7, 1e-3));
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -0.5, 0.8);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(6), action;
    direction(3) = 1.0;
    ASSERT_TRUE(kernel.meanHessianVector(
        training, weights, query.row(0).transpose(), direction, action));
    auto plus = query, minus = query;
    plus(0, 3) += 1e-5;
    minus(0, 3) -= 1e-5;
    const Eigen::VectorXd difference =
        (kernel.jointEnergyGradientCrossCovariance(plus, training) -
         kernel.jointEnergyGradientCrossCovariance(minus, training)) *
        weights / 2e-5;
    EXPECT_LT((action - difference.tail(6)).norm(), 1e-6);
}

TEST(ConditionedKernelTest, ScopedSumHessianPreservesAnchorsAndParallelActions)
{
    gpr::Coord training = linearReferencePath();
    training(1, 1) = 0.06;
    Eigen::VectorXd position = training.row(2).transpose();
    position(7) += 0.03;
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(50, -0.7, 1.1);
    gpr::SexpatCF first, second;
    first.setConfInfo(makeTriatomicConfiguration());
    second.setConfInfo(makeTriatomicConfiguration());
    first.setMagnSigma2(1.3);
    second.setMagnSigma2(0.2);
    first.setLengthScale(0.5);
    second.setLengthScale(0.15);
    const auto sum = std::make_shared<gpr::Sum>(
        std::vector<std::shared_ptr<const gpr::KernelOperator>>{
            std::make_shared<gpr::Sexpat>(first),
            std::make_shared<gpr::Sexpat>(second)});
    const gpr::ConditionedKernel kernel(sum, training.topRows(2),
                                        Eigen::VectorXd::Constant(20, 1e-3));
    const auto prepare = kernel.prepareMeanHessian(training, weights);
    ASSERT_TRUE(prepare);
    const auto apply = prepare(position);
    ASSERT_TRUE(apply);
    Eigen::MatrixXd actual(9, 9), expected(9, 9);
    std::atomic<bool> valid{true};
    const bool parallel = gpr::linalg::LocalExecutor::parallelAvailable();
    if (!parallel)
        EXPECT_THROW(gpr::linalg::LocalExecutor(4), std::invalid_argument);
    gpr::linalg::LocalExecutor(parallel ? 4 : 1).forEach(9, [&](std::size_t d) {
        Eigen::VectorXd column;
        if (!apply(Eigen::VectorXd::Unit(9, d), column) || column.size() != 9) {
            valid.store(false);
            return;
        }
        actual.col(d) = column;
    });
    ASSERT_TRUE(valid.load());
    for (Eigen::Index d = 0; d < 9; ++d) {
        gpr::Coord plus = position.transpose(), minus = plus;
        plus(0, d) += 1e-5;
        minus(0, d) -= 1e-5;
        const Eigen::VectorXd difference =
            (kernel.jointEnergyGradientCrossCovariance(plus, training) -
             kernel.jointEnergyGradientCrossCovariance(minus, training)) *
            weights / 2e-5;
        expected.col(d) = difference.tail(9);
    }
    EXPECT_LT((actual - expected).norm(), 1e-7 * expected.norm());
    EXPECT_LT((actual - actual.transpose()).norm(), 1e-12 * actual.norm());
}

TEST(SpeciesEnvironmentKernelTest, Matern52DerivativesMatchFiniteDifferences)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    const Kernel::LengthScales scales{{1, 0.4}, {8, 0.8}};
    constexpr double variance = 1.7;
    Eigen::VectorXd a(6), b(6);
    a << 0.0, 0.0, 0.0, 1.0, 0.2, 0.0;
    b << 0.1, 0.0, 0.1, 1.2, 0.1, 0.2;
    const auto left = radialEnvironments(a);
    const auto right = radialEnvironments(b);
    const auto matern =
        Kernel::energyGradientBlock(left, right, scales, variance, 0, true);
    const auto squared =
        Kernel::energyGradientBlock(left, right, scales, variance, 0, false);
    ASSERT_GT((matern - squared).cwiseAbs().maxCoeff(), 1e-8);

    constexpr double step = 1e-5;
    for (Eigen::Index d = 0; d < b.size(); ++d) {
        auto plus = b, minus = b;
        plus(d) += step;
        minus(d) -= step;
        const auto upper = Kernel::energyGradientBlock(
            left, radialEnvironments(plus), scales, variance, 0, true);
        const auto lower = Kernel::energyGradientBlock(
            left, radialEnvironments(minus), scales, variance, 0, true);
        for (Eigen::Index row = 0; row < matern.rows(); ++row)
            EXPECT_NEAR(matern(row, 1 + d),
                        (upper(row, 0) - lower(row, 0)) / (2 * step), 1e-6);
    }
    for (const int species: {1, 8}) {
        auto plus = scales, minus = scales;
        plus[species] *= std::exp(step);
        minus[species] *= std::exp(-step);
        const auto upper =
            Kernel::energyGradientBlock(left, right, plus, variance, 0, true);
        const auto lower =
            Kernel::energyGradientBlock(left, right, minus, variance, 0, true);
        const auto derivative = Kernel::energyGradientBlock(
            left, right, scales, variance, species, true);
        EXPECT_LT((derivative - (upper - lower) / (2 * step)).norm(), 1e-6);
    }

    Kernel kernel(radialEnvironments, scales, variance);
    kernel.setMatern52(true);
    EXPECT_TRUE(kernel.matern52());
    EXPECT_EQ(kernel.meanCurvature(),
              gpr::KernelOperator::MeanCurvature::Refused);
    Eigen::MatrixXd left_pos(1, 6), right_pos(1, 6);
    left_pos.row(0) = a.transpose();
    right_pos.row(0) = b.transpose();
    EXPECT_NEAR(kernel.covarianceBlock(left_pos, right_pos, -1, -1)(0, 0),
                matern(0, 0), 1e-12);
    for (Eigen::Index d = 0; d < 6; ++d) {
        EXPECT_NEAR(kernel.covarianceBlock(left_pos, right_pos, -1, d)(0, 0),
                    matern(0, 1 + d), 1e-12);
        EXPECT_NEAR(kernel.covarianceBlock(left_pos, right_pos, d, -1)(0, 0),
                    matern(1 + d, 0), 1e-12);
    }

    gpr::Coord training(2, 6);
    training.row(0) = a.transpose();
    training.row(1) = b.transpose();
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -1.5, 2.0);
    const gpr::Coord query = training.array() + 0.03;
    const Eigen::VectorXd mean =
        kernel.applyJointCrossCovariance(query, training, weights);
    for (Eigen::Index d = 0; d < query.cols(); ++d) {
        gpr::Coord plus = query, minus = query;
        plus.col(d).array() += 1e-6;
        minus.col(d).array() -= 1e-6;
        const Eigen::VectorXd fd =
            (kernel.applyJointCrossCovariance(plus, training, weights) -
             kernel.applyJointCrossCovariance(minus, training, weights)) /
            2e-6;
        EXPECT_LT((fd.head(2) - mean.segment((d + 1) * 2, 2)).norm(), 1e-6);
    }

    Eigen::VectorXd position = training.row(0).transpose();
    position(3) += 0.02;
    const Eigen::VectorXd direction = Eigen::VectorXd::Unit(6, 3);
    Eigen::VectorXd action;
    EXPECT_FALSE(kernel.meanHessianVector(training, weights, position,
                                          direction, action));
    EXPECT_FALSE(
        static_cast<bool>(kernel.prepareMeanHessianVector(training, weights)));
    kernel.setMatern52(false);
    EXPECT_FALSE(kernel.matern52());
    EXPECT_TRUE(kernel.meanHessianVector(training, weights, position, direction,
                                         action));

    std::vector<gpr::AtomicEnvironments> environments{left, right};
    const auto host = Kernel::jointFromEnvironments(
        environments, scales, variance, 0, gpr::linalg::LocalExecutor(1),
        nullptr, true);
    kernel.setMatern52(true);
    EXPECT_LT((host - kernel.jointEnergyGradientCovariance(training)).norm(),
              1e-12);
}

TEST(KernelOperatorTest, ScaledKernelScalesCovarianceMeanAndHessian)
{
    gpr::Coord training(2, 6);
    training << 0.0, 0.0, 0.0, 1.0, 0.2, -0.1, 0.1, -0.2, 0.0, 1.2, 0.3, 0.1;
    const auto chart = std::make_shared<gpr::geometry::AffineCoordinateChart>(
        Eigen::VectorXd::Zero(6), Eigen::MatrixXd(0, 6));
    const auto base = std::make_shared<gpr::Matern52>(chart, 1.3, 0.9);
    const double factor = 0.37;
    const gpr::Scaled scaled(base, factor);
    EXPECT_NEAR(scaled.scale(), factor, 1e-15);
    EXPECT_EQ(scaled.meanCurvature(), base->meanCurvature());
    EXPECT_LT((scaled.jointEnergyGradientCovariance(training) -
               factor * base->jointEnergyGradientCovariance(training))
                  .norm(),
              1e-14);
    const Eigen::VectorXd weights = Eigen::VectorXd::LinSpaced(14, -1.0, 1.5);
    const gpr::Coord query = training.array() + 0.05;
    EXPECT_LT(
        (scaled.applyJointCrossCovariance(query, training, weights) -
         factor * base->applyJointCrossCovariance(query, training, weights))
            .norm(),
        1e-14);
    const Eigen::VectorXd pos = training.row(0).transpose();
    const Eigen::VectorXd dir = Eigen::VectorXd::Unit(6, 2);
    Eigen::VectorXd base_h, scaled_h;
    ASSERT_TRUE(base->meanHessianVector(training, weights, pos, dir, base_h));
    ASSERT_TRUE(
        scaled.meanHessianVector(training, weights, pos, dir, scaled_h));
    EXPECT_LT((scaled_h - factor * base_h).norm(), 1e-14);
}

TEST(KernelOperatorTest, PreparedSparseJointMatchesReferenceExactAndSparse)
{
    using Kernel = gpr::SpeciesEnvironmentKernel;
    auto radialEnv = [](const Eigen::VectorXd& x) {
        gpr::AtomicEnvironments env;
        env.atomic_numbers = {1, 8};
        env.values.resize(2, 2);
        env.jacobians.resize(2, Eigen::MatrixXd::Zero(6, 2));
        const Eigen::Vector3d d = x.tail<3>() - x.head<3>();
        const double r = d.norm();
        const Eigen::Vector3d u = d / r;
        env.values(0, 0) = r;
        env.values(0, 1) = r * r;
        env.values(1, 0) = r;
        env.values(1, 1) = 1.0 / r;
        env.jacobians[0].block<3, 1>(0, 0) = -u;
        env.jacobians[0].block<3, 1>(3, 0) = u;
        env.jacobians[0].block<3, 1>(0, 1) = -2.0 * d;
        env.jacobians[0].block<3, 1>(3, 1) = 2.0 * d;
        env.jacobians[1].block<3, 1>(0, 0) = -u;
        env.jacobians[1].block<3, 1>(3, 0) = u;
        env.jacobians[1].block<3, 1>(0, 1) = d / (r * r * r);
        env.jacobians[1].block<3, 1>(3, 1) = -d / (r * r * r);
        return env;
    };
    Eigen::VectorXd x0(6), x1(6), x2(6);
    x0 << 0.0, 0.0, 0.0, 1.1, 0.2, -0.1;
    x1 << 0.05, -0.1, 0.0, 1.35, 0.15, 0.05;
    x2 << -0.1, 0.05, 0.1, 1.6, -0.05, 0.2;
    const std::vector<gpr::AtomicEnvironments> envs{
        radialEnv(x0), radialEnv(x1), radialEnv(x2)};
    const Kernel::LengthScales scales{{1, 0.85}, {8, 1.3}};
    const std::vector<int> species{1, 8};
    const double variance = 1.4;
    const gpr::linalg::MpiContext mpi = gpr::linalg::MpiContext::local();
    const gpr::linalg::LocalExecutor exec(
        gpr::linalg::LocalExecutor::parallelAvailable() ? 2 : 1);

    for (const bool matern52: {false, true}) {
        for (const std::vector<Eigen::Index>& inducing:
             {std::vector<Eigen::Index>{0, 1, 2},
              std::vector<Eigen::Index>{0, 2}}) {
            const auto prepared =
                Kernel::prepareSparseJoint(envs, inducing, mpi, exec, nullptr);
            ASSERT_TRUE(prepared.active);
            const auto ref = Kernel::sparseJointWithLogLengthDerivatives(
                envs, inducing, scales, variance, species, mpi, exec, nullptr,
                matern52);
            const auto fast = Kernel::evaluatePreparedSparseJoint(
                prepared, envs, inducing, scales, variance, species, mpi, exec,
                nullptr, matern52);
            ASSERT_EQ(ref.size(), fast.size());
            for (std::size_t ch = 0; ch < ref.size(); ++ch) {
                EXPECT_LT((ref[ch] - fast[ch]).norm(), 1e-12)
                    << "mismatch for matern52=" << matern52
                    << " inducing=" << inducing.size() << " ch=" << ch;
            }
        }
    }
}
