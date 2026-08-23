// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#ifdef USE_RGMIN
#include "../../../gpr/ml/RgminLbfgs.h"
#endif

namespace gpr {
namespace tests {

#ifdef USE_RGMIN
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
#else
TEST(RgminLbfgsTest, RequiresDestAbi)
{
    SUCCEED();
}
#endif

}  // namespace tests
}  // namespace gpr
