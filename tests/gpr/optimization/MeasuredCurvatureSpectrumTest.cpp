// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/optimization/MeasuredCurvatureSpectrum.h"
#include "../../../gpr/optimization/PhysicalCurvatureBasis.h"

TEST(MeasuredCurvatureSpectrum, CompletionPreservesMeasuredColumnsAndPriorComplement)
{
    Eigen::Matrix4d rotation = Eigen::Matrix4d::Identity();
    rotation.block<2, 2>(1, 1) << 0.6, -0.8, 0.8, 0.6;
    Eigen::Matrix4d reference;
    reference << -4, 2, 3, 4, 2, 1, 5, 6, 3, 5, 7, 8, 4, 6, 8, 9;
    Eigen::Matrix4d prior = reference;
    prior.topLeftCorner<2, 2>() *= -3;
    prior.topRightCorner<2, 2>().setZero();
    prior.bottomLeftCorner<2, 2>().setZero();
    const Eigen::MatrixXd basis = rotation.leftCols(2);
    const Eigen::MatrixXd action = rotation * reference.leftCols(2);
    const Eigen::MatrixXd rotated_prior = rotation * prior * rotation.transpose();
    const Eigen::MatrixXd completed =
        gpr::optim::completeMeasuredHessian(rotated_prior, basis, action);
    ASSERT_EQ(completed.rows(), 4);
    EXPECT_LT((completed - completed.transpose()).norm(), 1e-14);
    EXPECT_LT((completed * basis - action).norm(), 1e-13);
    EXPECT_LT((completed - rotation * reference * rotation.transpose()).norm(),
              1e-13);
    const Eigen::MatrixXd complement = rotation.rightCols(2);
    EXPECT_LT((complement.transpose() * (completed - rotated_prior) * complement)
                  .norm(), 1e-13);

    Eigen::Matrix2d skew;
    skew << 0, 0.1, -0.1, 0;
    const Eigen::MatrixXd inconsistent =
        gpr::optim::completeMeasuredHessian(rotated_prior, basis,
                                            action + basis * skew);
    EXPECT_LT((inconsistent - completed).norm(), 1e-13);
    EXPECT_EQ(gpr::optim::completeMeasuredHessian(rotated_prior, 2 * basis,
                                                  action).size(), 0);
}

TEST(MeasuredCurvatureSpectrum, InvalidPriorRetainsMeasuredResidualFallback)
{
    const Eigen::Matrix4d physical = Eigen::Matrix4d::Identity();
    const Eigen::MatrixXd basis = physical.leftCols(2);
    Eigen::Matrix4d hessian = Eigen::Matrix4d::Identity();
    hessian(0, 0) = -4;
    hessian(1, 2) = hessian(2, 1) = 2;
    const Eigen::MatrixXd action = hessian * basis;
    const auto measured = gpr::optim::analyzeMeasuredCurvature(basis, action);
    const Eigen::VectorXd reference =
        gpr::optim::nextMeasuredCurvatureDirection(basis, action, measured,
                                                    physical, {});
    Eigen::Matrix4d invalid = hessian;
    invalid(3, 3) = std::numeric_limits<double>::quiet_NaN();
    const Eigen::VectorXd fallback =
        gpr::optim::nextMeasuredCurvatureDirection(basis, action, measured,
                                                    physical, {}, invalid);
    ASSERT_EQ(fallback.size(), 4);
    EXPECT_EQ((fallback - reference).norm(), 0.0);
}

TEST(MeasuredCurvatureSpectrum, CompletedPriorFindsHiddenModeInOneProbe)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(6, 4);
    const Eigen::MatrixXd basis = physical.leftCols(2);
    Eigen::MatrixXd prior = Eigen::MatrixXd::Zero(6, 6);
    prior.diagonal().head(4) << -4, 1, 10, 1;
    Eigen::MatrixXd hessian = prior;
    hessian(1, 2) = hessian(2, 1) = 2;
    hessian(1, 3) = hessian(3, 1) = 1;
    // Motion outside the physical space cannot rank a probe within it.
    hessian(1, 5) = hessian(5, 1) = 100;
    const Eigen::MatrixXd action = hessian * basis;
    const auto measured = gpr::optim::analyzeMeasuredCurvature(basis, action);
    ASSERT_GT(measured.curvatures(1), 0.0);
    const Eigen::VectorXd direction =
        gpr::optim::nextMeasuredCurvatureDirection(basis, action, measured,
                                                    physical, {}, prior);
    ASSERT_EQ(direction.size(), 6);
    EXPECT_LT((basis.transpose() * direction).norm(), 1e-14);
    EXPECT_LT((direction - physical * (physical.transpose() * direction)).norm(),
              1e-14);
    EXPECT_NEAR(direction.norm(), 1.0, 1e-14);
    Eigen::MatrixXd expanded(6, 3);
    expanded << basis, direction;
    const auto resolved =
        gpr::optim::analyzeMeasuredCurvature(expanded, hessian * expanded);
    ASSERT_TRUE(resolved.valid);
    EXPECT_LT(resolved.curvatures(1), -0.1);

    // Prior curvature cannot replace an independent physical measurement.
    Eigen::MatrixXd positive = hessian;
    positive(1, 1) = 5;
    const auto contradicted =
        gpr::optim::analyzeMeasuredCurvature(expanded, positive * expanded);
    ASSERT_TRUE(contradicted.valid);
    EXPECT_GT(contradicted.curvatures(1), 0.0);
}

TEST(MeasuredCurvatureSpectrum, TransportPreservesDirectionOrder)
{
    const Eigen::MatrixXd physical = Eigen::MatrixXd::Identity(3, 2);
    Eigen::MatrixXd directions(3, 2);
    directions << 0.6, 0.0, 0.0, 1.0, 0.8, 0.0;
    const Eigen::MatrixXd transported =
        gpr::optim::transportPhysicalDirections(directions, physical);
    ASSERT_EQ(transported.cols(), 2);
    EXPECT_NEAR(std::abs(transported.col(0).dot(physical.col(0))), 1.0, 1e-14);
    EXPECT_NEAR(std::abs(transported.col(1).dot(physical.col(1))), 1.0, 1e-14);
    EXPECT_LT((transported.transpose() * transported -
               Eigen::Matrix2d::Identity()).norm(), 1e-14);
    EXPECT_LT((transported * transported.transpose() -
               physical * physical.transpose()).norm(), 1e-14);
    directions.col(1) = directions.col(0);
    EXPECT_EQ(gpr::optim::transportPhysicalDirections(directions, physical).cols(), 0);
}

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

TEST(MeasuredCurvatureSpectrum, SignedWeakCouplingsPreservePositiveCurvature)
{
    Eigen::Matrix4d coarse = Eigen::Matrix4d::Zero();
    coarse.diagonal() << -10.0, 0.01, 0.02, 0.03;
    auto complete = gpr::optim::analyzeMeasuredCurvature(
        Eigen::Matrix4d::Identity(), coarse);
    complete.resolution = 3.0;
    Eigen::Matrix4d exact = Eigen::Matrix4d::Zero();
    exact(0, 0) = -10.0;
    exact.bottomRightCorner<3, 3>().setConstant(0.9);
    exact.diagonal().tail<3>().setOnes();
    const Eigen::MatrixXd basis = complete.modes.rightCols(3);
    for (const double error: {0.0, 0.01}) {
        Eigen::MatrixXd truncation = Eigen::MatrixXd::Zero(4, 3);
        truncation.bottomRows(3).setConstant(error);
        const gpr::optim::RefinedCurvatureActions refined{
            basis, exact * basis, truncation};
        const double lower =
            gpr::optim::refinedIndexOnePositiveLowerBound(complete, 4, refined);
        EXPECT_GT(lower, 0.069);
        for (unsigned vertex = 0; vertex < 64; ++vertex) {
            Eigen::Matrix3d possible = exact.bottomRightCorner<3, 3>();
            unsigned bit = 0;
            for (Eigen::Index i = 0; i < 3; ++i)
                for (Eigen::Index j = i; j < 3; ++j) {
                    const double entry = (vertex & (1u << bit++)) ? error : -error;
                    possible(i, j) += entry;
                    if (j != i) possible(j, i) += entry;
                }
            const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spectrum(possible);
            ASSERT_EQ(spectrum.info(), Eigen::Success);
            EXPECT_LE(lower, spectrum.eigenvalues()(0));
        }
    }
}
