// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/covariance_functions/ManifoldEnergyForceKernel.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"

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

    Eigen::MatrixXd x = queryPositions().topRows(1);
    Eigen::MatrixXd y = queryPositions().bottomRows(1);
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

}  // namespace
