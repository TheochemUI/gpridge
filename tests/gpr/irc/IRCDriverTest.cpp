// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdlib>
#include <limits>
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

struct RestoreEnv {
    const char* name;
    std::string value;
    bool had = false;
    explicit RestoreEnv(const char* name) : name(name)
    {
        if (const char* saved = std::getenv(name)) {
            had = true;
            value = saved;
        }
        unsetenv(name);
    }
    ~RestoreEnv()
    {
        if (had) setenv(name, value.c_str(), 1);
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

TEST(IRCDriverTest, UnsetLibraryUsesTheLinkedRuntime)
{
    const RestoreEnv library("RGSADDLE_LIBRARY");
    const RestoreEnv test_library("GPR_TEST_RGSADDLE_LIBRARY");
    (void)library;
    (void)test_library;

    Eigen::VectorXd masses(1);
    masses << 1.0;
    const gpr::irc::IRCResult result = runQuadratic(masses);
    expectBranch(result.forward, 0.1, 1.0);
    expectBranch(result.reverse, 0.1, -1.0);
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

// E = -0.5 (r - 1)^2 for a pair. Translation invariant, one imaginary bond.
std::pair<double, Eigen::VectorXd> separatingPair(const Eigen::VectorXd& p)
{
    const Eigen::Vector3d delta = p.segment<3>(3) - p.segment<3>(0);
    const double dist = delta.norm();
    const double stretch = dist - 1.0;
    Eigen::VectorXd g = Eigen::VectorXd::Zero(p.size());
    if (dist > 1.0e-15) {
        const Eigen::Vector3d hat = delta / dist;
        const double slope = -stretch;
        g.segment<3>(0) = -slope * hat;
        g.segment<3>(3) = slope * hat;
    }
    return {-0.5 * stretch * stretch, g};
}

double pairDistance(const Eigen::VectorXd& positions)
{
    return (positions.segment<3>(3) - positions.segment<3>(0)).norm();
}

Eigen::Vector3d pairCentre(const Eigen::VectorXd& positions)
{
    return 0.5 * (positions.segment<3>(0) + positions.segment<3>(3));
}

gpr::irc::IRCResult runSeparatingPair(uint64_t seed)
{
    gpr::irc::IRCOptions options;
    options.method = gpr::irc::IRCMethod::Morokuma;
    options.direction = gpr::irc::IRCDirection::Forward;
    options.hessian_sketch_rank = 4;
    options.sketch_seed = seed;
    options.conv_tol = 1.0e-12;
    options.max_steps = 3;
    options.step_size = 0.1;
    options.initial_displacement = 0.1;
    options.record_energy = true;
    Eigen::VectorXd masses(2);
    masses << 1.0, 1.0;
    gpr::irc::IRCDriver driver(separatingPair, masses, options);
    Eigen::VectorXd saddle(6);
    saddle << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    return driver.run(saddle, Eigen::MatrixXd::Zero(6, 6));
}

TEST(IRCDriverTest, RecordsRepresentableMassWeightedNormAcrossScales)
{
    using namespace gpr::irc;
    IRCOptions options;
    options.direction = IRCDirection::Forward;
    options.max_steps = 0;
    for (int exponent : {-700, 700}) {
        const double scale = std::ldexp(1.0, exponent);
        auto surface = [scale](const Eigen::VectorXd&) {
            return std::pair<double, Eigen::VectorXd>{
                0.0, Eigen::Vector3d(6 * scale, 8 * scale, 0)};
        };
        IRCDriver driver(surface, Eigen::VectorXd::Constant(1, 4.0), options);
        const auto result = driver.run(Eigen::Vector3d::Zero(),
                                       -Eigen::Matrix3d::Identity());
        ASSERT_EQ(result.forward.path.size(), 1u);
        EXPECT_DOUBLE_EQ(result.forward.path.front().g_norm, 5 * scale);
    }
}

TEST(IRCDriverTest, RejectsInvalidBranchModeAndNonFiniteSaddleSamples)
{
    using namespace gpr::irc;
    IRCOptions options;
    options.max_steps = 0;
    const Eigen::VectorXd masses = Eigen::VectorXd::Ones(1);
    const Eigen::VectorXd saddle = Eigen::Vector3d::Zero();
    Eigen::MatrixXd hessian = Eigen::Matrix3d::Identity();
    hessian(0, 0) = -1.0;
    options.direction = static_cast<IRCDirection>(99);
    EXPECT_THROW(IRCDriver(saddleEnergyGradient, masses, options)
                     .run(saddle, hessian),
                 std::invalid_argument);
    options.direction = IRCDirection::Forward;
    options.mode_to_follow = 0;
    EXPECT_THROW(IRCDriver(saddleEnergyGradient, masses, options)
                     .run(saddle, hessian),
                 std::invalid_argument);
    options.mode_to_follow = 1;
    for (bool bad_energy : {false, true}) {
        auto surface = [bad_energy](const Eigen::VectorXd& point) {
            auto sample = saddleEnergyGradient(point);
            (bad_energy ? sample.first : sample.second[0]) =
                std::numeric_limits<double>::quiet_NaN();
            return sample;
        };
        EXPECT_THROW(IRCDriver(surface, masses, options).run(saddle, hessian),
                     std::runtime_error);
    }
}

TEST(IRCDriverTest, CountsEverySurfaceCallAcrossBothSketchBranches)
{
    using namespace gpr::irc;
    IRCOptions options;
    options.method = IRCMethod::Morokuma;
    options.hessian_sketch_rank = 4;
    options.conv_tol = 1.0e-12;
    options.max_steps = 3;
    Eigen::VectorXd saddle(6);
    saddle << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    for (const auto direction : {IRCDirection::Both, IRCDirection::Reverse}) {
        int calls = 0;
        auto counted = [&](const Eigen::VectorXd& point) {
            ++calls;
            return separatingPair(point);
        };
        options.direction = direction;
        IRCDriver driver(counted, Eigen::VectorXd::Ones(2), options);
        const auto result = driver.run(saddle, Eigen::MatrixXd::Zero(6, 6));
        EXPECT_GT(result.reverse.gradient_evals, 0);
        if (direction == IRCDirection::Reverse)
            EXPECT_EQ(result.forward.gradient_evals, 0);
        EXPECT_EQ(result.forward.gradient_evals + result.reverse.gradient_evals,
                  calls);
    }
}

TEST(IRCDriverTest, SketchSeedFollowsTheBondOnATranslationInvariantPair)
{
    const gpr::irc::IRCResult seeded = runSeparatingPair(1);
    const gpr::irc::IRCResult zero_seed = runSeparatingPair(0);
    ASSERT_GE(seeded.forward.path.size(), 2u);
    const Eigen::VectorXd& kicked = seeded.forward.path[1].positions;
    EXPECT_GT(std::abs(pairDistance(kicked) - 1.0), 1.0e-3)
        << "the kick followed a rigid motion; bond stays "
        << pairDistance(kicked);
    EXPECT_NEAR((pairCentre(kicked) - Eigen::Vector3d(0.5, 0.0, 0.0)).norm(),
                0.0, 1.0e-6);
    ASSERT_GE(zero_seed.forward.path.size(), 2u);
    EXPECT_NEAR((zero_seed.forward.path[1].positions - kicked).norm(), 0.0,
                1.0e-8)
        << "sketch_seed 0 must match sketch_seed 1";
}

TEST(IRCDriverTest, SketchSeedRejectsANonNegativeMode)
{
    gpr::irc::IRCOptions options;
    options.hessian_sketch_rank = 1;
    options.direction = gpr::irc::IRCDirection::Forward;
    options.max_steps = 2;
    Eigen::VectorXd masses(1);
    masses << 1.0;
    auto well = [](const Eigen::VectorXd& positions) {
        return std::pair<double, Eigen::VectorXd>{0.5 * positions.squaredNorm(),
                                                  positions};
    };
    gpr::irc::IRCDriver driver(well, masses, options);
    try {
        driver.run(Eigen::VectorXd::Zero(3), Eigen::MatrixXd::Identity(3, 3));
        FAIL() << "a non-negative Lanczos mode was launched";
    } catch (const std::runtime_error& ex) {
        const std::string message = ex.what();
        EXPECT_NE(message.find("not imaginary"), std::string::npos) << message;
        EXPECT_NE(message.find("eigenvalue >= 0"), std::string::npos)
            << message;
    }
}

// Defaults: conv_tol 0.01, initial_displacement 0.1, MorokumaExtended.
// Mass 100 makes the kick x = 0.01 and |g_mw| = 0.001, inside the tolerance.
std::pair<double, Eigen::VectorXd> invertedQuadratic(
    const Eigen::VectorXd& positions)
{
    Eigen::VectorXd g = Eigen::VectorXd::Zero(positions.size());
    g(0) = -positions(0);
    return {-0.5 * positions(0) * positions(0), g};
}

TEST(IRCDriverTest, HeavyInvertedQuadraticDoesNotStopOnTheKick)
{
    gpr::irc::IRCOptions options;
    options.direction = gpr::irc::IRCDirection::Both;
    options.max_steps = 4;
    Eigen::VectorXd masses(1);
    masses << 100.0;
    gpr::irc::IRCDriver driver(invertedQuadratic, masses, options);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(3, 3);
    hessian(0, 0) = -1.0;
    const gpr::irc::IRCResult result =
        driver.run(Eigen::VectorXd::Zero(3), hessian);

    // The kick sample is x = ±0.01, |g_mw| = 0.001. rgsaddle keeps
    // at_minimum false there. The corrector lands at ±0.02, |g_mw| = 0.002,
    // and the next step returns without moving because that force is inside
    // the default tolerance. Stopping on the kick alone would leave two points.
    auto expectPastTheKick = [](const gpr::irc::IRCBranch& branch,
                                double sign) {
        EXPECT_TRUE(branch.converged);
        ASSERT_EQ(branch.path.size(), 3u);
        EXPECT_NEAR(branch.path[1].positions(0), sign * 0.01, 1.0e-8);
        EXPECT_NEAR(branch.path[1].g_norm, 0.001, 1.0e-8);
        EXPECT_NEAR(branch.path[2].positions(0), sign * 0.02, 1.0e-8);
        EXPECT_NEAR(branch.path[2].g_norm, 0.002, 1.0e-8);
        EXPECT_GT(branch.path.back().g_norm, branch.path[1].g_norm);
        for (const auto& step: branch.path) {
            EXPECT_NEAR(step.positions(1), 0.0, 1.0e-8);
            EXPECT_NEAR(step.positions(2), 0.0, 1.0e-8);
        }
    };
    expectPastTheKick(result.forward, 1.0);
    expectPastTheKick(result.reverse, -1.0);
}
