// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "../../../gpr/irc/IRCDriver.h"

namespace {

// One-atom saddle E = -0.5 x^2 + 0.5 y^2 + 0.5 z^2. The IRC leaves
// the origin along +/- x.
std::pair<double, Eigen::VectorXd> saddleEnergyGradient(
    const Eigen::VectorXd& positions)
{
    Eigen::VectorXd g(positions.size());
    g.setZero();
    g(0) = -positions(0);
    for (Eigen::Index i = 1; i < positions.size(); ++i)
        g(i) = positions(i);
    double energy = -0.5 * positions(0) * positions(0);
    for (Eigen::Index i = 1; i < positions.size(); ++i)
        energy += 0.5 * positions(i) * positions(i);
    return {energy, g};
}

gpr::irc::IRCResult runQuadratic(const Eigen::VectorXd& masses)
{
    gpr::irc::IRCOptions options;
    options.method = gpr::irc::IRCMethod::Morokuma;
    options.direction = gpr::irc::IRCDirection::Both;
    options.step_size = 0.1;
    options.max_step = 0.3;
    options.min_step = 0.01;
    options.conv_tol = 1.0e-12;
    options.max_steps = 6;
    options.initial_displacement = 0.1;
    options.record_energy = true;

    gpr::irc::IRCDriver driver(saddleEnergyGradient, masses, options);
    const Eigen::Index ndof = 3 * masses.size();
    Eigen::VectorXd saddle = Eigen::VectorXd::Zero(ndof);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(ndof, ndof);
    hessian(0, 0) = -1.0;
    return driver.run(saddle, hessian);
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

void expectBranch(const gpr::irc::IRCBranch& branch, double cart_step,
                  double sign)
{
    ASSERT_EQ(branch.path.size(), 7u);
    EXPECT_FALSE(branch.converged);
    for (std::size_t i = 0; i < branch.path.size(); ++i) {
        const double x = sign * cart_step * static_cast<double>(i);
        EXPECT_NEAR(branch.path[i].positions(0), x, 1.0e-8);
        EXPECT_NEAR(branch.path[i].energy, -0.5 * x * x, 1.0e-8);
        EXPECT_NEAR(branch.path[i].cumulative_arc, 0.1 * static_cast<double>(i),
                    1.0e-8);
        for (Eigen::Index c = 1; c < branch.path[i].positions.size(); ++c)
            EXPECT_NEAR(branch.path[i].positions(c), 0.0, 1.0e-8);
    }
    EXPECT_NEAR(branch.final_energy, branch.path.back().energy, 0.0);
}

struct RestoreLibrary {
    std::string value;
    bool had = false;
    ~RestoreLibrary()
    {
        if (had) setenv("RGSADDLE_LIBRARY", value.c_str(), 1);
    }
};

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

// E = -0.5 x^2 + 0.5 x^4. Minima at ±1/sqrt(2). conv_tol 0.05 is large
// enough that a step actually reaches it; 1e-12 on the quadratic does not.
std::pair<double, Eigen::VectorXd> doubleWellEnergyGradient(
    const Eigen::VectorXd& positions)
{
    Eigen::VectorXd g(positions.size());
    g.setZero();
    const double x = positions(0);
    g(0) = -x + 2.0 * x * x * x;
    for (Eigen::Index i = 1; i < positions.size(); ++i)
        g(i) = positions(i);
    double energy = -0.5 * x * x + 0.5 * x * x * x * x;
    for (Eigen::Index i = 1; i < positions.size(); ++i)
        energy += 0.5 * positions(i) * positions(i);
    return {energy, g};
}

gpr::irc::IRCResult runDoubleWell(gpr::irc::IRCMethod method)
{
    gpr::irc::IRCOptions options;
    options.method = method;
    options.direction = gpr::irc::IRCDirection::Both;
    options.step_size = 0.1;
    options.max_step = 0.2;
    options.min_step = 0.01;
    options.conv_tol = 0.05;
    options.max_steps = 40;
    options.initial_displacement = 0.1;
    options.record_energy = true;

    Eigen::VectorXd masses(1);
    masses << 1.0;
    gpr::irc::IRCDriver driver(doubleWellEnergyGradient, masses, options);
    Eigen::VectorXd saddle = Eigen::VectorXd::Zero(3);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(3, 3);
    hessian(0, 0) = -1.0;
    return driver.run(saddle, hessian);
}

void expectMinimum(const gpr::irc::IRCBranch& branch, double endpoint)
{
    ASSERT_FALSE(branch.path.empty());
    EXPECT_TRUE(branch.converged);
    EXPECT_NEAR(branch.path.back().positions(0), endpoint, 1.0e-8);
    EXPECT_LE(branch.path.back().g_norm, 0.05);
    EXPECT_NEAR(branch.final_energy, branch.path.back().energy, 0.0);
    for (const auto& step: branch.path) {
        for (Eigen::Index c = 1; c < step.positions.size(); ++c)
            EXPECT_NEAR(step.positions(c), 0.0, 1.0e-8);
    }
}

TEST(IRCDriverTest, DoubleWellReachesTheMinimumAtARealisticTolerance)
{
    const auto fixed = runDoubleWell(gpr::irc::IRCMethod::Morokuma);
    expectMinimum(fixed.forward, 0.7);
    expectMinimum(fixed.reverse, -0.7);
    EXPECT_NEAR(fixed.forward.path.back().g_norm, 0.014, 1.0e-8);
    EXPECT_NEAR(fixed.forward.path.back().energy, -0.12495, 1.0e-8);
    EXPECT_NEAR(fixed.forward.path.back().cumulative_arc, 0.7, 1.0e-8);

    const auto extended = runDoubleWell(gpr::irc::IRCMethod::MorokumaExtended);
    expectMinimum(extended.forward, 0.7192);
    expectMinimum(extended.reverse, -0.7192);
    EXPECT_NEAR(extended.forward.path.back().g_norm, 0.024810443776, 1.0e-8);
    EXPECT_NEAR(extended.forward.path.back().energy, -0.12485124220907518,
                1.0e-8);
    EXPECT_NEAR(extended.forward.path.back().cumulative_arc, 1.5032, 1.0e-8);
}

TEST(IRCDriverTest, MorokumaExtendedGrowsStepOnConcaveReactionCoordinate)
{
    const auto fixed = runSaddleIrc(gpr::irc::IRCMethod::Morokuma);
    const auto extended = runSaddleIrc(gpr::irc::IRCMethod::MorokumaExtended);

    ASSERT_GE(fixed.forward.path.size(), 3u);
    ASSERT_GE(extended.forward.path.size(), 3u);
    EXPECT_GT(lastAbsX(extended), lastAbsX(fixed))
        << "Extended must grow h on this surface; a pred_reduction < 0 "
           "guard leaves it identical to fixed-h Morokuma.";
    EXPECT_GT(extended.forward.path.back().cumulative_arc,
              fixed.forward.path.back().cumulative_arc);
}

TEST(IRCDriverTest, MissingRgsaddleThrows)
{
    const char* saved = std::getenv("RGSADDLE_LIBRARY");
    RestoreLibrary restore;
    restore.had = saved != nullptr;
    if (saved != nullptr) restore.value = saved;
    unsetenv("RGSADDLE_LIBRARY");

    Eigen::VectorXd masses(1);
    masses << 1.0;
    gpr::irc::IRCDriver driver(saddleEnergyGradient, masses);
    Eigen::VectorXd saddle = Eigen::VectorXd::Zero(3);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(3, 3);
    hessian(0, 0) = -1.0;
    try {
        const gpr::irc::IRCResult result = driver.run(saddle, hessian);
        FAIL() << "run returned a path of "
               << result.forward.path.size() + result.reverse.path.size()
               << " samples without rgsaddle";
    } catch (const std::runtime_error& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("rgsaddle"), std::string::npos) << message;
        EXPECT_NE(message.find("RGSADDLE_LIBRARY"), std::string::npos)
            << message;
        EXPECT_NE(message.find("does not fall back"), std::string::npos)
            << message;
    }
}

TEST(IRCDriverTest, UnitMassBothDirectionsFollowTheFixedMorokumaStep)
{
    Eigen::VectorXd masses(1);
    masses << 1.0;
    const gpr::irc::IRCResult result = runQuadratic(masses);
    expectBranch(result.forward, 0.1, 1.0);
    expectBranch(result.reverse, 0.1, -1.0);
    EXPECT_NEAR(result.forward.path.back().energy,
                result.reverse.path.back().energy, 1.0e-8);
    EXPECT_GT(result.forward.gradient_evals, 0);
    EXPECT_GT(result.reverse.gradient_evals, 0);
}

TEST(IRCDriverTest, HeavyMassBothDirectionsFollowTheMassWeightedStep)
{
    Eigen::VectorXd masses(2);
    masses << 4.0, 1.0;
    const gpr::irc::IRCResult result = runQuadratic(masses);
    // sqrt(4) = 2, so a mass-weighted length of 0.1 is 0.05 A on atom 0.
    expectBranch(result.forward, 0.05, 1.0);
    expectBranch(result.reverse, 0.05, -1.0);
    EXPECT_NEAR(result.forward.path[1].g_norm, 0.025, 1.0e-8);
    EXPECT_NEAR(result.forward.path.back().energy,
                result.reverse.path.back().energy, 1.0e-8);
}
