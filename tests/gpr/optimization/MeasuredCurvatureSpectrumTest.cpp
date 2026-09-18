// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/optimization/MeasuredCurvatureSpectrum.h"

TEST(MeasuredCurvatureSpectrum, ResidualBlockPreservesThePhysicalQuadraticForm)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(9, 6);
    const Eigen::MatrixXd basis = physical.leftCols(3);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(9, 9);
    hessian.diagonal().head(6) << -2, 1, 2, 3, 4, 5;
    hessian(1, 4) = hessian(4, 1) = 2;
    hessian(0, 5) = hessian(5, 0) = 3;
    hessian(1, 8) = hessian(8, 1) = 100;
    const Eigen::MatrixXd action = hessian * basis;
    const auto spectrum = gpr::optim::analyzeMeasuredCurvature(basis, action);
    const Eigen::MatrixXd block = gpr::optim::nextMeasuredCurvatureDirections(
        basis, action, spectrum, physical, {}, 2);
    ASSERT_EQ(block.rows(), 9);
    ASSERT_EQ(block.cols(), 2);
    EXPECT_LT((block.transpose() * block - Eigen::Matrix2d::Identity()).norm(),
              1e-14);
    EXPECT_LT((basis.transpose() * block).norm(), 1e-14);
    EXPECT_LT((block - physical * (physical.transpose() * block)).norm(),
              1e-14);
    EXPECT_NEAR(std::abs(block(4, 0)), 1.0, 1e-14);
    EXPECT_NEAR(std::abs(block(5, 1)), 1.0, 1e-14);
    const Eigen::MatrixXd remainder =
        gpr::optim::nextMeasuredCurvatureDirections(basis, action, spectrum,
                                                    physical, {}, 20);
    ASSERT_EQ(remainder.cols(), 3);
    Eigen::MatrixXd complete(9, 6);
    complete << basis, remainder;
    EXPECT_LT(
        (complete.transpose() * complete - Eigen::MatrixXd::Identity(6, 6))
            .norm(),
        1e-14);
    const Eigen::VectorXd coefficients = Eigen::VectorXd::LinSpaced(6, -1, 2);
    const Eigen::VectorXd displacement = complete * coefficients;
    EXPECT_NEAR(coefficients.dot(complete.transpose() * hessian * complete *
                                 coefficients),
                displacement.dot(hessian * displacement), 1e-13);
}

TEST(MeasuredCurvatureSpectrum, ResolvesNegativePairWithAnisotropicStencilError)
{
    const Eigen::Matrix2d basis = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d action;
    action << -3.0, 1e-3, -1e-3, -2e-4;
    Eigen::Matrix2d truncation = Eigen::Matrix2d::Zero();
    truncation.diagonal() << 1e-4, -5e-5;
    const auto measured = gpr::optim::analyzeRefinedMeasuredCurvature(
        basis, action + truncation, action + 4.0 * truncation);
    ASSERT_TRUE(measured.valid);
    EXPECT_GT(measured.resolution, std::abs(measured.curvatures(1)));
    EXPECT_LT(measured.negative_pair_upper_bound, 0.0);
    for (const double first: {-1.0, 1.0})
        for (const double second: {-1.0, 1.0})
            for (const double off: {-1.0, 1.0}) {
                Eigen::Matrix2d possible;
                possible << -3.0 + first * 1e-4, off * 1e-3,
                    off * 1e-3, -2e-4 + second * 5e-5;
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> exact(
                    possible);
                ASSERT_EQ(exact.info(), Eigen::Success);
                EXPECT_LE(exact.eigenvalues()(1),
                          measured.negative_pair_upper_bound);
            }
}

TEST(MeasuredCurvatureSpectrum, CouplingErrorCanObscureNegativeDiagonalSigns)
{
    const Eigen::Matrix2d basis = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d action;
    action << -3.0, 1e-3, -1e-3, -5e-8;
    const auto measured =
        gpr::optim::analyzeRefinedMeasuredCurvature(basis, action, action);
    ASSERT_TRUE(measured.valid);
    EXPECT_LT(measured.curvatures(1), 0.0);
    EXPECT_TRUE(std::isfinite(measured.negative_pair_upper_bound));
    EXPECT_GE(measured.negative_pair_upper_bound, 0.0);
}

TEST(MeasuredCurvatureSpectrum, RefinedWeakSpaceCertifiesTheCompletePositiveComplement)
{
    Eigen::Matrix4d exact = Eigen::Matrix4d::Zero();
    exact.diagonal() << -2.0, 0.01, 0.02, 1.0;
    Eigen::Matrix4d coarse = exact;
    coarse(0, 3) = 0.05;
    coarse(3, 0) = -0.05;
    const auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix4d::Identity(), coarse);
    ASSERT_TRUE(complete.valid);
    ASSERT_GT(complete.resolution, complete.curvatures(2));
    gpr::optim::RefinedCurvatureActions refined;
    refined.basis = complete.modes.middleCols(1, 2);
    refined.action = exact * refined.basis;
    refined.error = Eigen::MatrixXd::Zero(4, 2);
    const double lower =
        gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4, refined);
    EXPECT_GT(lower, 0.0);
    EXPECT_LE(lower, 0.01);

    EXPECT_LE(gpr::optim::refinedIndexOnePositiveLowerBound(complete, 5, refined),
              0.0);
    const gpr::optim::RefinedCurvatureActions incomplete{
        refined.basis.leftCols(1), refined.action.leftCols(1),
        refined.error.leftCols(1)};
    EXPECT_LE(gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4,
                                                           incomplete),
              0.0);
}

TEST(MeasuredCurvatureSpectrum, PositiveRefinedDiagonalsCannotHideNegativeCoupling)
{
    Eigen::Matrix4d coarse = Eigen::Matrix4d::Zero();
    coarse.diagonal() << -2.0, 0.01, 0.02, 1.0;
    coarse(0, 3) = 0.05;
    coarse(3, 0) = -0.05;
    const auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix4d::Identity(), coarse);
    Eigen::Matrix4d exact = coarse.diagonal().asDiagonal();
    exact(1, 3) = exact(3, 1) = 0.2;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> reference(exact);
    ASSERT_LT(reference.eigenvalues()(1), 0.0);
    const gpr::optim::RefinedCurvatureActions refined{
        complete.modes.middleCols(1, 2),
        exact * complete.modes.middleCols(1, 2),
        Eigen::MatrixXd::Zero(4, 2)};
    EXPECT_LE(gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4, refined),
              0.0);
}

TEST(MeasuredCurvatureSpectrum, RefinedPositiveCurvatureMustExceedItsOwnError)
{
    Eigen::Matrix3d action = Eigen::Matrix3d::Zero();
    action.diagonal() << -2.0, 0.01, 1.0;
    const auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix3d::Identity(), action);
    const gpr::optim::RefinedCurvatureActions refined{
        complete.modes.middleCols(1, 1),
        action * complete.modes.middleCols(1, 1),
        0.02 * complete.modes.middleCols(1, 1)};
    EXPECT_LE(gpr::optim::refinedIndexOnePositiveLowerBound(complete, 3, refined),
              0.0);
}
