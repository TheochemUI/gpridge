// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/optimization/MeasuredCurvatureMetric.h"

namespace {

gpr::Coord bentGeometry()
{
    gpr::Coord positions(1, 9);
    positions << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 1.1, 0.3;
    return positions;
}

Eigen::MatrixXd weightedCartesianMap(const Eigen::MatrixXd& cartesian,
                                     const Eigen::VectorXd& masses)
{
    Eigen::MatrixXd weighted = cartesian;
    for (Eigen::Index row = 0; row < weighted.rows(); ++row)
        for (Eigen::Index column = 0; column < weighted.cols(); ++column)
            weighted(row, column) /=
                std::sqrt(masses(row / 3) * masses(column / 3));
    return weighted;
}

}  // namespace

TEST(MeasuredIndexZeroMetric, HeterogeneousMassesRetainMeasuredAsymmetry)
{
    const gpr::Coord positions = bentGeometry();
    gpr::AtomsConfiguration configuration;
    configuration.atomic_masses = Eigen::Vector3d(1.0, 4.0, 16.0);
    const Eigen::MatrixXd basis = gpr::optim::physicalCurvatureBasis(
        positions, configuration, true,
        gpr::optim::RigidMotionMetric::Cartesian);
    ASSERT_EQ(basis.cols(), 3);
    Eigen::Matrix3d block;
    block << 0.5, 0.04, -0.01, -0.02, 1.0, 0.03, 0.02, -0.01, 2.0;
    const Eigen::MatrixXd actions = basis * block;
    const Eigen::MatrixXd raw = actions * basis.transpose();
    const Eigen::MatrixXd physical =
        gpr::optim::massWeightedPhysicalCurvatureBasis(positions,
                                                       configuration);
    const Eigen::MatrixXd projected =
        physical.transpose() *
        weightedCartesianMap(raw, configuration.atomic_masses) * physical;
    const auto expected = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix3d::Identity(), projected);
    ASSERT_TRUE(expected.valid);
    ASSERT_GT(expected.resolution, 1e-5);
    const double resolution =
        gpr::optim::massWeightedMeasuredCurvatureResolution(
            positions, configuration, basis, actions);
    EXPECT_NEAR(resolution, expected.resolution, 1e-14);
    const auto cartesian = gpr::optim::analyzeMeasuredCurvature(basis, actions);
    ASSERT_TRUE(cartesian.valid);
    EXPECT_GT(std::abs(resolution - cartesian.resolution), 1e-4);

    const Eigen::MatrixXd hessian =
        gpr::optim::measuredIndexZeroHessian(basis, basis, actions);
    ASSERT_EQ(hessian.rows(), 9);
    const Eigen::MatrixXd walk =
        physical.transpose() *
        weightedCartesianMap(hessian, configuration.atomic_masses) * physical;
    EXPECT_LT((walk - 0.5 * (projected + projected.transpose())).norm(), 1e-13);
    const auto symmetric_only =
        gpr::optim::analyzeMeasuredCurvature(Eigen::Matrix3d::Identity(), walk);
    ASSERT_TRUE(symmetric_only.valid);
    EXPECT_GT(resolution, 1e8 * symmetric_only.resolution);
}

TEST(MeasuredIndexZeroMetric, UniformMassRescalesResolution)
{
    const gpr::Coord positions = bentGeometry();
    for (const bool anchored: {false, true}) {
        for (const double mass: {1.0, 4.0, 16.0}) {
            SCOPED_TRACE(anchored);
            SCOPED_TRACE(mass);
            gpr::AtomsConfiguration configuration;
            configuration.atomic_masses = Eigen::Vector3d::Constant(mass);
            if (anchored)
                configuration.atoms_froz_active.positions =
                    gpr::Coord::Zero(1, 3);
            const Eigen::MatrixXd basis = gpr::optim::physicalCurvatureBasis(
                positions, configuration, true,
                gpr::optim::RigidMotionMetric::Cartesian);
            Eigen::MatrixXd block =
                Eigen::VectorXd::LinSpaced(basis.cols(), 0.5, 2.0).asDiagonal();
            block(0, 1) = 0.04;
            block(1, 0) = -0.02;
            const Eigen::MatrixXd actions = basis * block;
            const auto cartesian =
                gpr::optim::analyzeMeasuredCurvature(basis, actions);
            ASSERT_TRUE(cartesian.valid);
            EXPECT_NEAR(gpr::optim::massWeightedMeasuredCurvatureResolution(
                            positions, configuration, basis, actions),
                        cartesian.resolution / mass, 1e-14);
        }
    }
}

TEST(MeasuredIndexZeroMetric, RoundoffUsesTheWalkPhysicalDimension)
{
    const gpr::Coord positions = bentGeometry();
    gpr::AtomsConfiguration configuration;
    configuration.atomic_masses = Eigen::Vector3d(1.0, 4.0, 16.0);
    const Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(9, 9);
    const Eigen::MatrixXd actions =
        Eigen::VectorXd::LinSpaced(9, 0.5, 2.0).asDiagonal();
    const Eigen::MatrixXd physical =
        gpr::optim::massWeightedPhysicalCurvatureBasis(positions,
                                                       configuration);
    ASSERT_EQ(physical.cols(), 3);
    const Eigen::MatrixXd projected =
        physical.transpose() *
        weightedCartesianMap(actions, configuration.atomic_masses) * physical;
    const double expected = std::numeric_limits<double>::epsilon() *
                            physical.cols() *
                            (0.5 * (projected + projected.transpose())).norm();
    EXPECT_NEAR(gpr::optim::massWeightedMeasuredCurvatureResolution(
                    positions, configuration, basis, actions),
                expected, 1e-12 * expected);
}
