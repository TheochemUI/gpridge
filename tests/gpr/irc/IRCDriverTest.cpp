// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <utility>

#include "../../../gpr/irc/IRCDriver.h"

namespace {

// One-atom saddle E = -0.5 x^2 + 0.5 y^2 + 0.5 z^2. The IRC leaves
// the origin along +/- x. The linear predictor underestimates the
// energy drop (concave-down along the reaction coordinate), so the
// trust ratio is > 1 and Extended must grow h.
std::pair<double, Eigen::VectorXd> saddleEnergyGradient(
    const Eigen::VectorXd& positions)
{
    Eigen::VectorXd g(3);
    g << -positions(0), positions(1), positions(2);
    const double energy = -0.5 * positions(0) * positions(0) +
                          0.5 * positions(1) * positions(1) +
                          0.5 * positions(2) * positions(2);
    return {energy, g};
}

gpr::irc::IRCResult runSaddleIrc(gpr::irc::IRCMethod method)
{
    gpr::irc::IRCOptions options;
    options.method = method;
    options.direction = gpr::irc::IRCDirection::Forward;
    options.step_size = 0.1;
    options.max_step = 0.3;
    options.min_step = 0.01;
    options.conv_tol = 1.0e-12;
    options.max_steps = 6;
    options.initial_displacement = 0.1;
    options.record_energy = true;

    Eigen::VectorXd masses(1);
    masses << 1.0;
    gpr::irc::IRCDriver driver(saddleEnergyGradient, masses, options);

    Eigen::VectorXd saddle = Eigen::VectorXd::Zero(3);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(3, 3);
    hessian(0, 0) = -1.0;
    hessian(1, 1) = 1.0;
    hessian(2, 2) = 1.0;
    return driver.run(saddle, hessian);
}

double lastAbsX(const gpr::irc::IRCResult& result)
{
    EXPECT_FALSE(result.forward.path.empty());
    return std::abs(result.forward.path.back().positions(0));
}

}  // namespace

TEST(IRCDriverTest, LinearModelPredictedReductionIsPositiveDownhill)
{
    const Eigen::VectorXd g = (Eigen::VectorXd(3) << -0.1, 0.0, 0.0).finished();
    const double g_norm = g.norm();
    const Eigen::VectorXd dir = -g / g_norm;
    const double h = 0.1;
    const double pred_reduction = -g.dot(dir) * h;
    EXPECT_GT(pred_reduction, 0.0);
    EXPECT_NEAR(pred_reduction, g_norm * h, 1.0e-15);

    const double e_k = -0.5 * 0.1 * 0.1;
    const double e_pred = -0.5 * 0.2 * 0.2;
    const double actual_reduction = e_k - e_pred;
    EXPECT_GT(actual_reduction, 0.0);
    EXPECT_GT(actual_reduction / pred_reduction, 0.75);
}

TEST(IRCDriverTest, MorokumaExtendedGrowsStepOnConcaveReactionCoordinate)
{
    const auto fixed = runSaddleIrc(gpr::irc::IRCMethod::Morokuma);
    const auto extended =
        runSaddleIrc(gpr::irc::IRCMethod::MorokumaExtended);

    ASSERT_GE(fixed.forward.path.size(), 3u);
    ASSERT_GE(extended.forward.path.size(), 3u);
    EXPECT_GT(lastAbsX(extended), lastAbsX(fixed))
        << "Extended must grow h on this surface; a pred_reduction < 0 "
           "guard leaves it identical to fixed-h Morokuma.";
    EXPECT_GT(extended.forward.path.back().cumulative_arc,
              fixed.forward.path.back().cumulative_arc);
}
