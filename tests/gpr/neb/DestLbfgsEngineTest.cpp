// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#ifdef USE_RGMIN
#include "../../../gpr/neb/DestLbfgsEngine.h"
#endif

namespace {

#ifdef USE_RGMIN
class BowlBand : public gpr::neb::detail::GlobalLBFGSObjective {
public:
    explicit BowlBand(Eigen::VectorXd x) : x_(std::move(x)) {}

    [[nodiscard]] Eigen::VectorXd positions() const override { return x_; }
    [[nodiscard]] Eigen::VectorXd force() const override { return -2.0 * x_; }
    void setPositions(const Eigen::VectorXd& positions) override
    {
        x_ = positions;
    }
    bool refresh(bool) override { return true; }
    [[nodiscard]] Eigen::Index imageDof() const override { return x_.size(); }

private:
    Eigen::VectorXd x_;
};
#endif

}  // namespace

#ifdef USE_RGMIN
TEST(DestLbfgsEngineTest, OneStepDecreasesBowlNorm)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand bowl(x);
    const double n0 = bowl.positions().norm();
    gpr::neb::detail::DestLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_EQ(engine.iteration(), 1);
    EXPECT_LT(bowl.positions().norm(), n0);
}

TEST(DestLbfgsEngineTest, ResetForgetsSession)
{
    Eigen::VectorXd x(2);
    x << 1.0, 1.0;
    BowlBand bowl(x);
    gpr::neb::detail::DestLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    engine.reset();
    EXPECT_EQ(engine.iteration(), 0);
    EXPECT_EQ(engine.historySize(), 0);
}

TEST(DestLbfgsEngineTest, EmptyIterateFailsClosed)
{
    BowlBand bowl(Eigen::VectorXd(0));
    gpr::neb::detail::DestLbfgsEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
}
#else
TEST(DestLbfgsEngineTest, RequiresDestAbi)
{
    SUCCEED();
}
#endif
