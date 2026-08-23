// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#ifdef USE_RGMIN
#include "../../../gpr/neb/DestLbfgsEngine.h"
#endif
#include "../../../gpr/neb/GPNEB.h"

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
    int refreshes = 0;
    bool refresh(bool) override
    {
        ++refreshes;
        return true;
    }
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

TEST(DestLbfgsEngineTest, ReachesOriginWithinBudget)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand bowl(x);
    gpr::neb::detail::DestLbfgsEngine dest;
    double prev = bowl.positions().norm();
    for (int i = 0; i < 20; ++i) {
        ASSERT_TRUE(dest.step(bowl, 1.0));
        const double n = bowl.positions().norm();
        EXPECT_LE(n, prev + 1e-12) << "dest increased ||x|| at step " << i;
        prev = n;
        if (n < 1e-4) break;
    }
    EXPECT_LT(bowl.positions().norm(), 1e-4);
    EXPECT_LE(dest.iteration(), 20);
}

TEST(DestLbfgsEngineTest, MatchesOrBeatsInternalResidualAndCalls)
{
    Eigen::VectorXd start(2);
    start << 3.0, -4.0;
    BowlBand tree(start);
    BowlBand dest_band(start);
    gpr::neb::detail::InternalLbfgsEngine tree_eng;
    gpr::neb::detail::DestLbfgsEngine dest_eng;
    constexpr int kBudget = 20;
    constexpr double kMove = 1.0;
    for (int i = 0; i < kBudget; ++i) {
        ASSERT_TRUE(tree_eng.step(tree, kMove));
        ASSERT_TRUE(dest_eng.step(dest_band, kMove));
    }
    const double tree_n = tree.positions().norm();
    const double dest_n = dest_band.positions().norm();
    EXPECT_LT(dest_n, 1e-3) << "dest residual " << dest_n;
    EXPECT_LE(dest_n, tree_n + 1e-8)
        << "dest residual " << dest_n << " worse than in-tree " << tree_n;
    EXPECT_LE(dest_band.refreshes, 3 * tree.refreshes + 5)
        << "dest refreshes " << dest_band.refreshes << " vs in-tree "
        << tree.refreshes;
}
#else
TEST(DestLbfgsEngineTest, RequiresDestAbi)
{
    SUCCEED();
}
#endif
