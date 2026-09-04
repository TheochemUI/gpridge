// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ConstrainedChartCovariance.h"
#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"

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
