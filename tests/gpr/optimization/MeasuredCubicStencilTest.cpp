// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/optimization/MeasuredCubicStencil.h"

namespace {

Eigen::MatrixXd polynomialGradient(const Eigen::MatrixXd& positions)
{
    Eigen::MatrixXd gradients = positions;
    for (Eigen::Index i = 0; i < positions.rows(); ++i) {
        const double x = positions(i, 0), y = positions(i, 1);
        gradients(i, 0) = 0.005 - 3.0 * x + 0.5 * x * x + 2.0 * x * y -
                          1.5 * y * y + 11.0 * std::pow(x, 4);
        gradients(i, 1) = 0.007 - 0.01 * y + x * x - 3.0 * x * y + 2.0 * y * y +
                          13.0 * std::pow(y, 4);
    }
    return gradients;
}

}  // namespace

TEST(MeasuredCubicStencil, RefinedProbesDetermineTheCubicInTheirPlane)
{
    const Eigen::VectorXd center = Eigen::VectorXd::Zero(4);
    const Eigen::VectorXd gradient =
        polynomialGradient(center.transpose()).row(0).transpose();
    Eigen::VectorXd mode(4);
    mode << 0.6, 0.8, 0.0, 0.0;
    for (const double angle: {0.0, 0.37}) {
        for (const double sign: {-1.0, 1.0}) {
            Eigen::MatrixXd basis = Eigen::MatrixXd::Zero(4, 2);
            basis.topRows(2) << sign * std::cos(angle), -std::sin(angle),
                sign * std::sin(angle), std::cos(angle);
            std::size_t calls = 0;
            gpr::optim::RefinedCurvatureActions actions;
            const auto spectrum = gpr::optim::refineMeasuredCurvature(
                center, basis, 0.01,
                [&](const Eigen::MatrixXd& positions) {
                    calls += static_cast<std::size_t>(positions.rows());
                    return polynomialGradient(positions);
                },
                &actions);
            ASSERT_TRUE(spectrum.valid);
            EXPECT_EQ(calls, 8u);
            const auto cubic = gpr::optim::refinedDirectionalCubic(
                actions, gradient, mode, 0.01);
            const auto reversed = gpr::optim::refinedDirectionalCubic(
                actions, gradient, -mode, 0.01);
            ASSERT_TRUE(cubic.valid);
            ASSERT_TRUE(reversed.valid);
            EXPECT_NEAR(cubic.coefficient, 0.536, 1e-11);
            EXPECT_DOUBLE_EQ(reversed.coefficient, -cubic.coefficient);
            EXPECT_DOUBLE_EQ(reversed.error, cubic.error);
            EXPECT_LE(std::abs(cubic.coefficient - 0.536), cubic.error);
            EXPECT_FALSE(
                gpr::optim::refinedDirectionalCubic(
                    actions, gradient, Eigen::VectorXd::Unit(4, 2), 0.01)
                    .valid);
        }
    }
}

TEST(MeasuredCubicStencil, NegativePairCanHaveUnresolvedStationaryCurvature)
{
    const Eigen::VectorXd center = Eigen::VectorXd::Zero(4);
    const Eigen::VectorXd gradient =
        polynomialGradient(center.transpose()).row(0).transpose();
    const Eigen::MatrixXd basis = Eigen::MatrixXd::Identity(4, 2);
    gpr::optim::RefinedCurvatureActions actions;
    const auto spectrum = gpr::optim::refineMeasuredCurvature(
        center, basis, 0.01, polynomialGradient, &actions);
    ASSERT_TRUE(spectrum.valid);
    ASSERT_LT(spectrum.negative_pair_upper_bound, 0.0);
    const Eigen::VectorXd mode = spectrum.modes.col(1);
    const auto cubic =
        gpr::optim::refinedDirectionalCubic(actions, gradient, mode, 0.01);
    ASSERT_TRUE(cubic.valid);
    const double spread =
        spectrum.negative_pair_upper_bound - spectrum.curvatures(1);
    const auto stationary = gpr::optim::stationaryCurvaturePosterior(
        spectrum.curvatures(1), spread, gradient.dot(mode), 0.01 * spread,
        cubic.coefficient, cubic.error);
    ASSERT_TRUE(stationary.valid);
    EXPECT_GT(stationary.upper, 0.0);
    EXPECT_GT(stationary.undetermined, 0.84);
    EXPECT_TRUE(stationary.force_decidable);
    EXPECT_GT(stationary.force_target, 0.0);
    EXPECT_LT(stationary.force_target, std::abs(gradient.dot(mode)));
}
