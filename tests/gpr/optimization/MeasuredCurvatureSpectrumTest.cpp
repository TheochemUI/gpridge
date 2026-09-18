// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/optimization/MeasuredCurvatureSpectrum.h"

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
