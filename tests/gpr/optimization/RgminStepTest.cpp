// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#ifdef USE_RGMIN
#include "../../../gpr/optimization/RgminStep.h"
#endif

#ifdef USE_RGMIN
TEST(RgminStepTest, OneEvalOutersReachTheQuadraticBowl)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(2);
    x << 1.0, 1.0;
    for (int i = 0; i < 40; ++i) {
        const Eigen::VectorXd g = 2.0 * x;
        if (g.norm() < 1e-8) break;
        ASSERT_TRUE(stepper.step(x, g, 0.2, 1.0)) << "outer " << i;
    }
    EXPECT_LT(x.norm(), 1e-4) << x.transpose();
}

TEST(RgminStepTest, ForgetRestartsEmptyScale)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x(2);
    x << 1.0, 0.0;
    const Eigen::VectorXd g = 2.0 * x;
    ASSERT_TRUE(stepper.step(x, g, 10.0, 0.01));
    EXPECT_NEAR((x - Eigen::VectorXd::Zero(2)).norm(), 0.98, 1e-8)
        << "empty dest direction is -g; 0.01 scale from (1,0) with g=(2,0) "
           "moves 0.02";
}

TEST(RgminStepTest, RejectedCurvatureRetainsTheEmptyMemoryScale)
{
    for (const bool negative_curvature: {false, true}) {
        gpr::optim::RgminStep stepper;
        Eigen::VectorXd x = Eigen::VectorXd::Ones(2);
        for (int iteration = 0; iteration < 3; ++iteration) {
            const Eigen::VectorXd gradient =
                negative_curvature ? Eigen::VectorXd(-2.0 * x)
                                   : Eigen::VectorXd::Constant(2, 2.0);
            const Eigen::VectorXd expected = x - 0.01 * gradient;
            ASSERT_TRUE(stepper.step(x, gradient, 10.0, 0.01));
            EXPECT_NEAR((x - expected).norm(), 0.0, 1e-12)
                << "negative curvature=" << negative_curvature
                << " iteration=" << iteration;
        }
    }
}

TEST(RgminStepTest, DimChangeDropsThePreviousPair)
{
    gpr::optim::RgminStep stepper;
    Eigen::VectorXd x2(2);
    x2 << 1.0, 0.0;
    ASSERT_TRUE(stepper.step(x2, 2.0 * x2, 10.0, 0.01));
    Eigen::VectorXd x3(3);
    x3 << 1.0, 0.0, 0.0;
    ASSERT_TRUE(stepper.step(x3, 2.0 * x3, 10.0, 0.01));
    EXPECT_NEAR(x3.norm(), 0.98, 1e-8);
}
#endif
