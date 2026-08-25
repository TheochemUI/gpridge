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
#endif
