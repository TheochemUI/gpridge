// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>
#include <cstdlib>
#include <stdexcept>

#ifdef USE_RGMIN
#include "../../../gpr/ml/RgminLbfgs.h"
#endif

namespace gpr {
namespace tests {

#ifdef USE_RGMIN
namespace {
void rejectThrowingObjective(bool nonstandard, bool throw_after_trial)
{
    const Eigen::VectorXd initial = Eigen::VectorXd::Ones(2);
    Eigen::VectorXd w = initial;
    int evaluations = 0;
    auto objective = [&](const Eigen::VectorXd& x, double& energy,
                          Eigen::VectorXd& gradient) {
        if (++evaluations > (throw_after_trial ? 1 : 0)) {
            if (nonstandard) throw 17;
            throw std::runtime_error("rejected L-BFGS trial");
        }
        energy = x.squaredNorm();
        gradient = 2.0 * x;
    };
    funcmin::RgminLbfgs optimizer;
    optimizer.minimize(w, objective);
    std::exit(optimizer.failedOptim && w == initial ? 0 : 1);
}
}  // namespace

TEST(RgminLbfgsTest, ContainsObjectiveExceptions)
{
    EXPECT_EXIT(rejectThrowingObjective(false, false),
                 ::testing::ExitedWithCode(0), "rejected L-BFGS trial");
}

TEST(RgminLbfgsTest, ContainsNonstandardExceptions)
{
    EXPECT_EXIT(rejectThrowingObjective(true, false),
                 ::testing::ExitedWithCode(0), "non-standard exception");
}

TEST(RgminLbfgsTest, DoesNotPublishTrialAfterCallbackFailure)
{
    EXPECT_EXIT(rejectThrowingObjective(false, true),
                 ::testing::ExitedWithCode(0), "rejected L-BFGS trial");
}

TEST(RgminLbfgsTest, QuadraticBowlReachesOrigin)
{
    Eigen::VectorXd w(2);
    w << 3.0, -4.0;
    auto bowl = [](const Eigen::VectorXd& x, double& e, Eigen::VectorXd& g) {
        e = x.squaredNorm();
        g = 2.0 * x;
    };
    funcmin::RgminLbfgs opt;
    opt.maxiter = 50;
    opt.gtol = 1e-10;
    opt.memory = 10;
    opt.minimize(w, bowl);
    EXPECT_FALSE(opt.failedOptim);
    EXPECT_NEAR(w(0), 0.0, 1e-6);
    EXPECT_NEAR(w(1), 0.0, 1e-6);
}

TEST(RgminLbfgsTest, EmptyIterateFailsClosed)
{
    Eigen::VectorXd w(0);
    auto bowl = [](const Eigen::VectorXd&, double& e, Eigen::VectorXd&) {
        e = 0.0;
    };
    funcmin::RgminLbfgs opt;
    opt.minimize(w, bowl);
    EXPECT_TRUE(opt.failedOptim);
}

TEST(RgminLbfgsTest, RosenbrockReachesClassicMinimum)
{
    Eigen::VectorXd w(2);
    w << -1.2, 1.0;
    int evals = 0;
    auto rosen = [&](const Eigen::VectorXd& x, double& e, Eigen::VectorXd& g) {
        ++evals;
        const double a = 1.0 - x(0);
        const double b = x(1) - x(0) * x(0);
        e = a * a + 100.0 * b * b;
        g(0) = -2.0 * a - 400.0 * x(0) * b;
        g(1) = 200.0 * b;
    };
    funcmin::RgminLbfgs opt;
    opt.maxiter = 80;
    opt.gtol = 1e-8;
    opt.memory = 10;
    opt.minimize(w, rosen);
    EXPECT_FALSE(opt.failedOptim);
    EXPECT_NEAR(w(0), 1.0, 1e-5);
    EXPECT_NEAR(w(1), 1.0, 1e-5);
    EXPECT_LT(opt.lastValue, 1e-10);
    EXPECT_LT(opt.lastSteps, 80u);
    EXPECT_LE(evals, 80u * 10u);
}

TEST(RgminLbfgsTest, BowlSolvesInFewOuterSteps)
{
    Eigen::VectorXd w(2);
    w << 3.0, -4.0;
    int evals = 0;
    auto bowl = [&](const Eigen::VectorXd& x, double& e, Eigen::VectorXd& g) {
        ++evals;
        e = x.squaredNorm();
        g = 2.0 * x;
    };
    funcmin::RgminLbfgs opt;
    opt.maxiter = 20;
    opt.gtol = 1e-10;
    opt.memory = 10;
    opt.minimize(w, bowl);
    EXPECT_FALSE(opt.failedOptim);
    EXPECT_NEAR(w(0), 0.0, 1e-8);
    EXPECT_NEAR(w(1), 0.0, 1e-8);
    EXPECT_LE(opt.lastSteps, 5u);
    EXPECT_LE(evals, 16);
}
#else
TEST(RgminLbfgsTest, RequiresDestAbi)
{
    SUCCEED();
}
#endif

}  // namespace tests
}  // namespace gpr
