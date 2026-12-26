// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

#define GPR_RG_LBFGS_ENGINE_TEST
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/RgLbfgsEngine.h"
#include "../../../gpr/optimization/LBFGS.h"
#include "BandObjectiveHelpers.h"

namespace {

gpr::neb::detail::GlobalLBFGSOptions twoLoopOnlyOptions()
{
    gpr::neb::detail::GlobalLBFGSOptions options;
    options.angle_reset = false;
    options.distance_reset = false;
    options.auto_scale = false;
    options.finite_difference = 0.0;
    return options;
}

gpr::neb::detail::GlobalLBFGSOptions autoScaleOptions()
{
    gpr::neb::detail::GlobalLBFGSOptions options = twoLoopOnlyOptions();
    options.auto_scale = true;
    options.finite_difference = 1e-6;
    return options;
}

class BowlBand : public gpr::neb::detail::GlobalLBFGSObjective {
public:
    explicit BowlBand(Eigen::VectorXd x) : x_(std::move(x)) { }

    [[nodiscard]] Eigen::VectorXd positions() const override
    {
        return x_;
    }
    [[nodiscard]] Eigen::VectorXd force() const override
    {
        return -2.0 * x_;
    }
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
    [[nodiscard]] Eigen::Index imageDof() const override
    {
        return x_.size();
    }

private:
    Eigen::VectorXd x_;
};

// Hessian diag(2, 0.5): dest empty d = -g is not a scalar multiple of
// dest two-loop with the first (s, y), so clipAtomMaxmove cannot map
// rg-kept-pair and rg-forgotten-pair onto the same step.
Eigen::VectorXd anisoForce(const Eigen::VectorXd& x)
{
    Eigen::VectorXd f = Eigen::VectorXd::Zero(x.size());
    if (x.size() > 0) f[0] = -2.0 * x[0];
    if (x.size() > 1) f[1] = -0.5 * x[1];
    return f;
}

class AnisoBowl : public gpr::neb::detail::GlobalLBFGSObjective {
public:
    explicit AnisoBowl(Eigen::VectorXd x) : x_(std::move(x)) { }

    [[nodiscard]] Eigen::VectorXd positions() const override
    {
        return x_;
    }
    [[nodiscard]] Eigen::VectorXd force() const override
    {
        return anisoForce(x_);
    }
    void setPositions(const Eigen::VectorXd& positions) override
    {
        x_ = positions;
    }
    bool refresh(bool) override
    {
        return true;
    }
    [[nodiscard]] Eigen::Index imageDof() const override
    {
        return x_.size();
    }

private:
    Eigen::VectorXd x_;
};

// dest empty search_direction is d = -g = force. dest with the host
// pair from x0 -> x1 uses the same two-loop PairLives checks.
Eigen::VectorXd rgKeptPairDir(const Eigen::VectorXd& x0,
                              const Eigen::VectorXd& x1)
{
    const Eigen::VectorXd s = x1 - x0;
    const Eigen::VectorXd y = anisoForce(x0) - anisoForce(x1);
    const Eigen::VectorXd force1 = anisoForce(x1);
    const double sy = s.dot(y);
    const double yy = y.squaredNorm();
    if (!(sy > 0.0) || !(yy > 0.0)) return Eigen::VectorXd();
    return -gpr::optim::twoLoopRecursion(
        std::deque<Eigen::VectorXd>{s}, std::deque<Eigen::VectorXd>{y},
        std::deque<double>{1.0 / sy}, force1, sy / yy);
}

constexpr double kUnclippedMove = 100.0;

}  // namespace

TEST(RgLbfgsEngineTest, OneStepDecreasesBowlNorm)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand bowl(x);
    const double n0 = bowl.positions().norm();
    gpr::neb::detail::RgLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_EQ(engine.iteration(), 1);
    EXPECT_LT(bowl.positions().norm(), n0);
}

TEST(RgLbfgsEngineTest, ResetForgetsSession)
{
    Eigen::VectorXd x(2);
    x << 1.0, 1.0;
    BowlBand warm(x);
    gpr::neb::detail::RgLbfgsEngine engine;
    ASSERT_TRUE(engine.step(warm, 1.0));
    ASSERT_TRUE(engine.step(warm, 1.0));
    engine.reset();
    EXPECT_EQ(engine.iteration(), 0);
    const Eigen::VectorXd at = warm.positions();
    BowlBand after_forget(at);
    BowlBand fresh(at);
    gpr::neb::detail::RgLbfgsEngine cold;
    ASSERT_TRUE(engine.step(after_forget, 1.0));
    ASSERT_TRUE(cold.step(fresh, 1.0));
    EXPECT_TRUE(after_forget.positions().isApprox(fresh.positions(), 1e-12))
        << "forget left dest pairs live";
}

// The band objective's refresh re-enters the engine's reset() when the
// climbing marker moves. The step must then leave the engine at a
// genuine iteration 0 so the next call re-seeds curvature.
class ResettingBowl : public BowlBand {
public:
    ResettingBowl(Eigen::VectorXd x, gpr::neb::detail::RgLbfgsEngine& e)
        : BowlBand(std::move(x)), engine_(e)
    {
    }
    // Like the band objective, only a refresh that follows a move can
    // move the climbing marker and reset the engine.
    void setPositions(const Eigen::VectorXd& positions) override
    {
        BowlBand::setPositions(positions);
        moved_ = true;
    }
    bool refresh(bool full) override
    {
        if (arm_reset && moved_) {
            arm_reset = false;
            engine_.reset();
        }
        moved_ = false;
        return BowlBand::refresh(full);
    }
    bool arm_reset = false;

private:
    gpr::neb::detail::RgLbfgsEngine& engine_;
    bool moved_ = false;
};

TEST(RgLbfgsEngineTest, HostResetInsideStepLeavesIterationZero)
{
    Eigen::VectorXd x(2);
    x << 1.0, 1.0;
    gpr::neb::detail::RgLbfgsEngine engine;
    ResettingBowl band(x, engine);
    ASSERT_TRUE(engine.step(band, 1.0));
    ASSERT_EQ(engine.iteration(), 1);
    band.arm_reset = true;
    ASSERT_TRUE(engine.step(band, 1.0));
    EXPECT_EQ(engine.iteration(), 0)
        << "reset re-entered from refresh must not be followed by ++iteration";
    const Eigen::VectorXd at = band.positions();
    BowlBand fresh(at);
    gpr::neb::detail::RgLbfgsEngine cold;
    ASSERT_TRUE(engine.step(band, 1.0));
    ASSERT_TRUE(cold.step(fresh, 1.0));
    EXPECT_TRUE(band.positions().isApprox(fresh.positions(), 1e-12))
        << "post-reset step differs from a cold engine";
    EXPECT_EQ(engine.iteration(), 1);
}

TEST(RgLbfgsEngineTest, EmptyIterateFailsClosed)
{
    BowlBand bowl(Eigen::VectorXd(0));
    gpr::neb::detail::RgLbfgsEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
}

TEST(RgLbfgsEngineTest, ReachesOriginWithinBudget)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand bowl(x);
    gpr::neb::detail::RgLbfgsEngine dest(twoLoopOnlyOptions());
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

TEST(RgLbfgsEngineTest, MatchesOrBeatsInternalResidualAndCalls)
{
    Eigen::VectorXd start(2);
    start << 3.0, -4.0;
    BowlBand tree(start);
    BowlBand rg_band(start);
    gpr::neb::detail::InternalLbfgsEngine tree_eng;
    gpr::neb::detail::RgLbfgsEngine rg_eng(twoLoopOnlyOptions());
    constexpr int kBudget = 20;
    constexpr double kMove = 1.0;
    for (int i = 0; i < kBudget; ++i) {
        ASSERT_TRUE(tree_eng.step(tree, kMove));
        ASSERT_TRUE(rg_eng.step(rg_band, kMove));
    }
    const double tree_n = tree.positions().norm();
    const double rg_n = rg_band.positions().norm();
    EXPECT_LT(rg_n, 1e-3) << "dest residual " << rg_n;
    EXPECT_LE(rg_n, tree_n + 1e-8)
        << "dest residual " << rg_n << " worse than in-tree " << tree_n;
    EXPECT_LE(rg_band.refreshes, 3 * tree.refreshes + 5)
        << "dest refreshes " << rg_band.refreshes << " vs in-tree "
        << tree.refreshes;
}

TEST(RgLbfgsEngineTest, FirstStepMatchesGpminTwoLoopEmptyHistory)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand rg_band(x);
    gpr::neb::detail::RgLbfgsEngine dest(twoLoopOnlyOptions());
    ASSERT_TRUE(dest.step(rg_band, 100.0));
    const Eigen::VectorXd force = -2.0 * x;
    const Eigen::VectorXd z =
        gpr::optim::twoLoopRecursion({}, {}, {}, force, /*H0=*/1.0);
    const Eigen::VectorXd expect = x - z;
    EXPECT_TRUE(rg_band.positions().isApprox(expect, 1e-10))
        << "dest " << rg_band.positions().transpose() << " gpmin two-loop "
        << expect.transpose();
}

TEST(RgLbfgsEngineTest, FirstStepUsesHostMeasuredInverseCurvature)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    constexpr double kH0 = 0.25;
    BowlBand rg_band(x);
    BowlBand internal_band(x);
    gpr::neb::detail::RgLbfgsEngine dest(twoLoopOnlyOptions());
    gpr::neb::detail::InternalLbfgsEngine internal(twoLoopOnlyOptions());
    ASSERT_TRUE(dest.step(rg_band, kUnclippedMove, kH0));
    ASSERT_TRUE(internal.step(internal_band, kUnclippedMove, kH0));
    const Eigen::VectorXd force = -2.0 * x;
    const Eigen::VectorXd z =
        gpr::optim::twoLoopRecursion({}, {}, {}, force, kH0);
    const Eigen::VectorXd expect = x - z;
    EXPECT_TRUE(rg_band.positions().isApprox(expect, 1e-12))
        << "dest first step must apply host measured H0; dest "
        << rg_band.positions().transpose() << " expect " << expect.transpose();
    EXPECT_TRUE(rg_band.positions().isApprox(internal_band.positions(), 1e-12))
        << "dest first step must match InternalLbfgsEngine measured H0; dest "
        << rg_band.positions().transpose() << " internal "
        << internal_band.positions().transpose();
    EXPECT_FALSE(rg_band.positions().isApprox(x - force, 1e-8))
        << "dest first step still used dest istep=1.0";
}

TEST(RgLbfgsEngineTest, FirstStepIgnoresNonPositiveMeasuredInverseCurvature)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    const Eigen::VectorXd force = -2.0 * x;
    const Eigen::VectorXd rg_first = x + force;
    BowlBand none(x);
    BowlBand zero(x);
    BowlBand neg(x);
    BowlBand nan_h0(x);
    BowlBand inf_h0(x);
    gpr::neb::detail::RgLbfgsEngine rg_none(twoLoopOnlyOptions());
    gpr::neb::detail::RgLbfgsEngine rg_zero(twoLoopOnlyOptions());
    gpr::neb::detail::RgLbfgsEngine rg_neg(twoLoopOnlyOptions());
    gpr::neb::detail::RgLbfgsEngine rg_nan(twoLoopOnlyOptions());
    gpr::neb::detail::RgLbfgsEngine rg_inf(twoLoopOnlyOptions());
    ASSERT_TRUE(rg_none.step(none, kUnclippedMove));
    ASSERT_TRUE(rg_zero.step(zero, kUnclippedMove, 0.0));
    ASSERT_TRUE(rg_neg.step(neg, kUnclippedMove, -0.25));
    ASSERT_TRUE(rg_nan.step(nan_h0, kUnclippedMove,
                            std::numeric_limits<double>::quiet_NaN()));
    ASSERT_TRUE(rg_inf.step(inf_h0, kUnclippedMove,
                            std::numeric_limits<double>::infinity()));
    EXPECT_TRUE(none.positions().isApprox(rg_first, 1e-12));
    EXPECT_TRUE(zero.positions().isApprox(rg_first, 1e-12))
        << "non-positive measured H0 must keep dest istep=1.0";
    EXPECT_TRUE(neg.positions().isApprox(rg_first, 1e-12))
        << "negative measured H0 must keep dest istep=1.0";
    EXPECT_TRUE(nan_h0.positions().isApprox(rg_first, 1e-12))
        << "non-finite measured H0 must keep dest istep=1.0";
    EXPECT_TRUE(inf_h0.positions().isApprox(rg_first, 1e-12))
        << "non-finite measured H0 must keep dest istep=1.0";
}

TEST(RgLbfgsEngineTest, FirstStepAutoScaleUsesFiniteDifferenceCurvature)
{
    Eigen::VectorXd r(1), k(1);
    r << 1.0;
    k << 2.0;
    QuadraticBandObjective rg_band(r, k, 1);
    QuadraticBandObjective internal_band(r, k, 1);
    gpr::neb::detail::RgLbfgsEngine dest(autoScaleOptions());
    gpr::neb::detail::InternalLbfgsEngine internal(autoScaleOptions());
    ASSERT_TRUE(dest.step(rg_band, 10.0));
    ASSERT_TRUE(internal.step(internal_band, 10.0));
    EXPECT_NEAR(rg_band.positions()(0), 0.0, 1e-9)
        << "dest auto-scale FD first step must use 1/C H0";
    EXPECT_TRUE(rg_band.positions().isApprox(internal_band.positions(), 1e-12))
        << "dest FD first step must match InternalLbfgsEngine; dest "
        << rg_band.positions().transpose() << " internal "
        << internal_band.positions().transpose();
    EXPECT_EQ(rg_band.fd_refresh_count, 1);
    EXPECT_EQ(internal_band.fd_refresh_count, 1);
}

TEST(RgLbfgsEngineTest, FirstStepMeasuredSeedReplacesFiniteDifferenceScale)
{
    Eigen::VectorXd r(1), k(1);
    r << 1.0;
    k << 2.0;
    QuadraticBandObjective rg_band(r, k, 1);
    QuadraticBandObjective internal_band(r, k, 1);
    gpr::neb::detail::RgLbfgsEngine dest(autoScaleOptions());
    gpr::neb::detail::InternalLbfgsEngine internal(autoScaleOptions());
    ASSERT_TRUE(dest.step(rg_band, 10.0, /*initial_inverse_curvature=*/0.25));
    ASSERT_TRUE(
        internal.step(internal_band, 10.0, /*initial_inverse_curvature=*/0.25));
    EXPECT_NEAR(rg_band.positions()(0), 0.5, 1e-12);
    EXPECT_TRUE(rg_band.positions().isApprox(internal_band.positions(), 1e-12));
    EXPECT_EQ(rg_band.fd_refresh_count, 0)
        << "measured H0 must skip dest FD probe";
    EXPECT_EQ(internal_band.fd_refresh_count, 0);
}

TEST(RgLbfgsEngineTest, FirstStepAutoScaleNegativeCurvatureTakesForceStep)
{
    Eigen::VectorXd r(1), k(1);
    r << 1.0;
    k << -1.0;
    QuadraticBandObjective rg_band(r, k, 1);
    QuadraticBandObjective internal_band(r, k, 1);
    gpr::neb::detail::RgLbfgsEngine dest(autoScaleOptions());
    gpr::neb::detail::InternalLbfgsEngine internal(autoScaleOptions());
    ASSERT_TRUE(dest.step(rg_band, 0.2));
    ASSERT_TRUE(internal.step(internal_band, 0.2));
    EXPECT_NEAR((rg_band.positions() - r).norm(), 0.2, 1e-12);
    EXPECT_TRUE(rg_band.positions().isApprox(internal_band.positions(), 1e-12))
        << "dest FD non-positive C must take host 1000*force";
    EXPECT_EQ(rg_band.fd_refresh_count, 1);
}

TEST(RgLbfgsEngineTest, LaterStepIgnoresHostMeasuredInverseCurvature)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand measured(x);
    BowlBand rg_first(x);
    gpr::neb::detail::RgLbfgsEngine rg_m(twoLoopOnlyOptions());
    gpr::neb::detail::RgLbfgsEngine rg_c(twoLoopOnlyOptions());
    ASSERT_TRUE(rg_m.step(measured, kUnclippedMove));
    ASSERT_TRUE(rg_c.step(rg_first, kUnclippedMove));
    ASSERT_TRUE(measured.positions().isApprox(rg_first.positions(), 1e-12));
    ASSERT_TRUE(rg_m.step(measured, kUnclippedMove, 0.25));
    ASSERT_TRUE(rg_c.step(rg_first, kUnclippedMove));
    EXPECT_TRUE(measured.positions().isApprox(rg_first.positions(), 1e-12))
        << "measured H0 applies only on dest iteration 0";
}

TEST(RgLbfgsEngineTest, DistanceResetUsesHostMeasuredInverseCurvature)
{
    Eigen::VectorXd x(2);
    x << 3.0, 0.0;
    constexpr double kH0 = 0.25;
    constexpr double kMove = 0.2;
    BowlBand rg_band(x);
    BowlBand internal_band(x);
    gpr::neb::detail::GlobalLBFGSOptions options = twoLoopOnlyOptions();
    options.distance_reset = true;
    options.inverse_curvature = 0.01;
    gpr::neb::detail::RgLbfgsEngine dest(options);
    gpr::neb::detail::InternalLbfgsEngine internal(options);
    ASSERT_TRUE(dest.step(rg_band, kMove, kH0));
    ASSERT_TRUE(internal.step(internal_band, kMove, kH0));
    const Eigen::VectorXd force = -2.0 * x;
    ASSERT_GE((kH0 * force).norm(), kMove);
    const Eigen::VectorXd reset_step = rg_band.limitMotion(kH0 * force, kMove);
    EXPECT_TRUE(rg_band.positions().isApprox(x + reset_step, 1e-12))
        << "distance reset must take measured H0 * force; dest "
        << rg_band.positions().transpose();
    EXPECT_TRUE(rg_band.positions().isApprox(internal_band.positions(), 1e-12))
        << "dest distance-reset first step must match InternalLbfgsEngine";
    const Eigen::VectorXd options_step = 0.01 * force;
    EXPECT_GT((rg_band.positions() - (x + options_step)).norm(), 1e-6)
        << "distance reset still used options inverse_curvature, not measured "
           "H0";
}

TEST(RgLbfgsEngineTest, BeatsEonLikeFirstScaleOnBowl)
{
    Eigen::VectorXd start(2);
    start << 3.0, -4.0;
    BowlBand rg_band(start);
    BowlBand eon_band(start);
    gpr::neb::detail::RgLbfgsEngine dest(twoLoopOnlyOptions());
    std::deque<Eigen::VectorXd> s_hist, y_hist;
    std::deque<double> rho_hist;
    Eigen::VectorXd r_prev = start;
    Eigen::VectorXd f_prev = eon_band.force();
    constexpr double kMove = 1.0;
    constexpr double kEonH0 = 0.01;
    for (int i = 0; i < 20; ++i) {
        ASSERT_TRUE(dest.step(rg_band, kMove));
        const Eigen::VectorXd r = eon_band.positions();
        const Eigen::VectorXd f = eon_band.force();
        double H0 = kEonH0;
        if (i > 0) {
            const Eigen::VectorXd s = r - r_prev;
            const Eigen::VectorXd y = f_prev - f;
            const double sy = s.dot(y);
            if (sy > 0.0) {
                H0 = gpr::optim::barzilaiBorweinInverseScale(s, y, kEonH0);
                s_hist.push_back(s);
                y_hist.push_back(y);
                rho_hist.push_back(1.0 / sy);
            }
        }
        Eigen::VectorXd z =
            gpr::optim::twoLoopRecursion(s_hist, y_hist, rho_hist, f, H0);
        const double zn = z.norm();
        if (zn > kMove && zn > 0.0) z *= kMove / zn;
        r_prev = r;
        f_prev = f;
        eon_band.setPositions(r - z);
        eon_band.refresh(false);
    }
    const double rg_n = rg_band.positions().norm();
    const double eon_n = eon_band.positions().norm();
    EXPECT_LT(rg_n, 1e-3) << "dest residual " << rg_n;
    EXPECT_LE(rg_n, eon_n + 1e-8)
        << "dest residual " << rg_n << " worse than eOn-like " << eon_n;
}

TEST(RgLbfgsEngineTest, RefreshFalseFailsClosed)
{
    class FailRefresh : public BowlBand {
    public:
        using BowlBand::BowlBand;
        bool refresh(bool) override
        {
            return false;
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    FailRefresh bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
        << "failed refresh adopted the trial";
}

TEST(RgLbfgsEngineTest, RefreshFailAfterPairForgetsDest)
{
    class FailSecondPlant : public AnisoBowl {
    public:
        using AnisoBowl::AnisoBowl;
        mutable int step_calls = 0;
        mutable Eigen::VectorXd last_step;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            last_step = step;
            return positions + step;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            AnisoBowl::setPositions(positions);
            fail_refresh_ = (step_calls == 2);
        }
        bool refresh(bool) override
        {
            if (fail_refresh_) {
                fail_refresh_ = false;
                return false;
            }
            return true;
        }

    private:
        bool fail_refresh_ = false;
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    FailSecondPlant bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    const Eigen::VectorXd after_first = bowl.positions();
    const Eigen::VectorXd kept_dir = rgKeptPairDir(x, after_first);
    ASSERT_EQ(kept_dir.size(), x.size());
    EXPECT_GT((kept_dir - anisoForce(after_first)).norm(), 1e-6)
        << "aniso fixture must separate rg-kept-pair from rg-empty";
    EXPECT_FALSE(engine.step(bowl, kUnclippedMove));
    EXPECT_TRUE(bowl.positions().isApprox(after_first, 1e-15))
        << "failed refresh adopted the rgmin trial";
    AnisoBowl cold_band(after_first);
    gpr::neb::detail::RgLbfgsEngine cold(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    ASSERT_TRUE(cold.step(cold_band, kUnclippedMove));
    EXPECT_TRUE(bowl.positions().isApprox(cold_band.positions(), 1e-12))
        << "dest kept the rejected pair; dest " << bowl.positions().transpose()
        << " cold " << cold_band.positions().transpose();
    EXPECT_TRUE(bowl.last_step.isApprox(anisoForce(after_first), 1e-12))
        << "forgotten dest dir should be empty-history -g; dest "
        << bowl.last_step.transpose();
    EXPECT_FALSE(bowl.last_step.isApprox(kept_dir, 1e-8))
        << "next dest dir reused the rejected pair "
        << bowl.last_step.transpose();
}

TEST(RgLbfgsEngineTest, NonFiniteStepPositionsAfterPairForgetsDest)
{
    class NanSecondStep : public AnisoBowl {
    public:
        using AnisoBowl::AnisoBowl;
        mutable int step_calls = 0;
        mutable Eigen::VectorXd last_step;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            last_step = step;
            if (step_calls == 2) {
                return Eigen::VectorXd::Constant(
                    positions.size(), std::numeric_limits<double>::quiet_NaN());
            }
            return positions + step;
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    NanSecondStep bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    const Eigen::VectorXd after_first = bowl.positions();
    const Eigen::VectorXd kept_dir = rgKeptPairDir(x, after_first);
    ASSERT_EQ(kept_dir.size(), x.size());
    EXPECT_GT((kept_dir - anisoForce(after_first)).norm(), 1e-6)
        << "aniso fixture must separate rg-kept-pair from rg-empty";
    EXPECT_FALSE(engine.step(bowl, kUnclippedMove));
    EXPECT_TRUE(bowl.positions().isApprox(after_first, 1e-15))
        << "non-finite stepPositions moved the band";
    AnisoBowl cold_band(after_first);
    gpr::neb::detail::RgLbfgsEngine cold(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    ASSERT_TRUE(cold.step(cold_band, kUnclippedMove));
    EXPECT_TRUE(bowl.positions().isApprox(cold_band.positions(), 1e-12))
        << "dest kept the rejected pair; dest " << bowl.positions().transpose()
        << " cold " << cold_band.positions().transpose();
    EXPECT_TRUE(bowl.last_step.isApprox(anisoForce(after_first), 1e-12))
        << "forgotten dest dir should be empty-history -g; dest "
        << bowl.last_step.transpose();
    EXPECT_FALSE(bowl.last_step.isApprox(kept_dir, 1e-8))
        << "next dest dir reused the rejected pair "
        << bowl.last_step.transpose();
}

TEST(RgLbfgsEngineTest, SearchDirectionFailAfterPairForgetsDest)
{
    // dest search_direction is fail-closed on a non-finite gradient.
    {
        rgmin_control_t ctrl{};
        ctrl.maxiter = 1;
        ctrl.gtol = 0.0;
        ctrl.istep = 1.0;
        ctrl.memory = 20;
        ctrl.maxmove = 0.0;
        rgmin_solver_t* probe = rgmin_solver_create(RGMIN_LBFGS, &ctrl, 2);
        ASSERT_NE(probe, nullptr);
        const double s[2] = {1.0, 0.0};
        const double y[2] = {1.0, 0.0};
        ASSERT_EQ(rgmin_solver_push_pair(probe, s, y, 2), 0);
        const double g[2] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
        double dir[2] = {0.0, 0.0};
        const rgmin_status_t st =
            rgmin_solver_search_direction(probe, g, dir, 2);
        rgmin_solver_free(probe);
        ASSERT_NE(st, RGMIN_SUCCESS)
            << "dest search_direction must fail-closed on a non-finite g";
    }
    class CountedAniso : public AnisoBowl {
    public:
        using AnisoBowl::AnisoBowl;
        mutable int step_calls = 0;
        mutable Eigen::VectorXd last_step;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            last_step = step;
            return positions + step;
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    CountedAniso bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    const Eigen::VectorXd after_first = bowl.positions();
    const Eigen::VectorXd kept_dir = rgKeptPairDir(x, after_first);
    ASSERT_EQ(kept_dir.size(), x.size());
    EXPECT_GT((kept_dir - anisoForce(after_first)).norm(), 1e-6)
        << "aniso fixture must separate rg-kept-pair from rg-empty";
    const int steps_before_fail = bowl.step_calls;
    gpr::neb::detail::RgLbfgsEngineTestAccess::poisonNextSearchGrad();
    EXPECT_FALSE(engine.step(bowl, kUnclippedMove));
    EXPECT_EQ(bowl.step_calls, steps_before_fail)
        << "failed dest search_direction reached stepPositions";
    EXPECT_TRUE(bowl.positions().isApprox(after_first, 1e-15))
        << "failed dest search_direction moved the band";
    AnisoBowl cold_band(after_first);
    gpr::neb::detail::RgLbfgsEngine cold(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    ASSERT_TRUE(cold.step(cold_band, kUnclippedMove));
    EXPECT_TRUE(bowl.positions().isApprox(cold_band.positions(), 1e-12))
        << "dest kept the rejected pair; dest " << bowl.positions().transpose()
        << " cold " << cold_band.positions().transpose();
    EXPECT_TRUE(bowl.last_step.isApprox(anisoForce(after_first), 1e-12))
        << "forgotten dest dir should be empty-history -g; dest "
        << bowl.last_step.transpose();
    EXPECT_FALSE(bowl.last_step.isApprox(kept_dir, 1e-8))
        << "next dest dir reused the rejected pair "
        << bowl.last_step.transpose();
}

TEST(RgLbfgsEngineTest, NanClipAfterPairForgetsDest)
{
    class NanLimitOnSecond : public AnisoBowl {
    public:
        using AnisoBowl::AnisoBowl;
        mutable int step_calls = 0;
        mutable Eigen::VectorXd last_step;
        bool poison_limit = false;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            last_step = step;
            return positions + step;
        }
        Eigen::VectorXd limitMotion(const Eigen::VectorXd& step,
                                    double max_move) const override
        {
            if (poison_limit) {
                return Eigen::VectorXd::Constant(
                    step.size(), std::numeric_limits<double>::quiet_NaN());
            }
            return gpr::neb::detail::limitBandMotion(step, imageDof(),
                                                     max_move);
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    NanLimitOnSecond bowl(x);
    gpr::neb::detail::GlobalLBFGSOptions options = twoLoopOnlyOptions();
    options.distance_reset = true;
    options.inverse_curvature = 0.01;
    gpr::neb::detail::RgLbfgsEngine engine(options);
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    const Eigen::VectorXd after_first = bowl.positions();
    const Eigen::VectorXd kept_dir = rgKeptPairDir(x, after_first);
    ASSERT_EQ(kept_dir.size(), x.size());
    EXPECT_GT((kept_dir - anisoForce(after_first)).norm(), 1e-6)
        << "aniso fixture must separate rg-kept-pair from rg-empty";
    EXPECT_GE(gpr::neb::detail::maxBandMotion(kept_dir, bowl.imageDof()), 0.2)
        << "second dest dir must trip distance reset so clip is limitMotion";
    bowl.poison_limit = true;
    EXPECT_FALSE(engine.step(bowl, 0.2));
    EXPECT_TRUE(bowl.positions().isApprox(after_first, 1e-15))
        << "non-finite clip moved the band";
    bowl.poison_limit = false;
    AnisoBowl cold_band(after_first);
    gpr::neb::detail::RgLbfgsEngine cold(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, kUnclippedMove));
    ASSERT_TRUE(cold.step(cold_band, kUnclippedMove));
    EXPECT_TRUE(bowl.positions().isApprox(cold_band.positions(), 1e-12))
        << "dest re-pushed the pair after clip fail; dest "
        << bowl.positions().transpose() << " cold "
        << cold_band.positions().transpose();
    EXPECT_TRUE(bowl.last_step.isApprox(anisoForce(after_first), 1e-12))
        << "forgotten dest dir should be empty-history -g; dest "
        << bowl.last_step.transpose();
    EXPECT_FALSE(bowl.last_step.isApprox(kept_dir, 1e-8))
        << "next dest dir reused the pair after clip fail "
        << bowl.last_step.transpose();
}

TEST(RgLbfgsEngineTest, WarnsOnceWhenMaxMoveExceedsTrustRegion)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine;
    testing::internal::CaptureStderr();
    ASSERT_TRUE(engine.step(bowl, 1.0));
    const std::string first = testing::internal::GetCapturedStderr();
    EXPECT_NE(first.find("[gpneb] WARNING: max_move=1 exceeds 0.2 A"),
              std::string::npos)
        << "dest production must warn on first step when max_move > 0.2";

    testing::internal::CaptureStderr();
    ASSERT_TRUE(engine.step(bowl, 1.0));
    const std::string second = testing::internal::GetCapturedStderr();
    EXPECT_EQ(second.find("[gpneb] WARNING: max_move="), std::string::npos)
        << "dest max_move warning is one-shot";

    Eigen::VectorXd y(2);
    y << 3.0, -4.0;
    BowlBand at_cap(y);
    gpr::neb::detail::RgLbfgsEngine cold;
    testing::internal::CaptureStderr();
    ASSERT_TRUE(cold.step(at_cap, 0.2));
    const std::string none = testing::internal::GetCapturedStderr();
    EXPECT_EQ(none.find("[gpneb] WARNING: max_move="), std::string::npos)
        << "max_move == 0.2 is inside the trust region";
}

TEST(RgLbfgsEngineTest, AtomMaxmoveClipsPerAtom)
{
    Eigen::VectorXd x(6);
    x << 10.0, 0.0, 0.0, 10.0, 0.0, 0.0;
    BowlBand bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, 0.2));
    const Eigen::VectorXd d = x - bowl.positions();
    EXPECT_LE(d.head(3).norm(), 0.2 + 1e-9);
    EXPECT_LE(d.tail(3).norm(), 0.2 + 1e-9);
    EXPECT_GT(d.norm(), 0.2 + 1e-6) << "Euclidean clip would keep ||d|| <= "
                                       "0.2; dest per-atom clip does not";
}

TEST(RgLbfgsEngineTest, ProductionDefaultIsRgLbfgs)
{
    const gpr::neb::GPNEBConfig cfg;
    EXPECT_EQ(cfg.band_engine, gpr::neb::GPNEBConfig::BandEngineKind::RgLbfgs);
    gpr::neb::GPNEBConfig::BandEngineKind kind =
        gpr::neb::GPNEBConfig::BandEngineKind::InternalLbfgs;
    ASSERT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind("", kind));
    EXPECT_EQ(kind, gpr::neb::GPNEBConfig::BandEngineKind::RgLbfgs);
    std::ifstream in("gpr/neb/GPNEB.cpp");
    ASSERT_TRUE(in.good()) << "cannot read gpr/neb/GPNEB.cpp from meson "
                              "project_source_root workdir";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("RgLbfgsEngine rg_lbfgs_engine(band_options)"),
              std::string::npos)
        << "production dest must receive GlobalLBFGSOptions";
    std::ifstream rg_in("gpr/neb/RgLbfgsEngine.h");
    ASSERT_TRUE(rg_in.good()) << "cannot read gpr/neb/RgLbfgsEngine.h";
    const std::string rg_src((std::istreambuf_iterator<char>(rg_in)),
                             std::istreambuf_iterator<char>());
    EXPECT_NE(rg_src.find("options_.auto_scale"), std::string::npos)
        << "dest must apply GlobalLBFGSOptions::auto_scale";
    EXPECT_NE(rg_src.find("options_.finite_difference"), std::string::npos)
        << "dest must apply GlobalLBFGSOptions::finite_difference";
    EXPECT_NE(rg_src.find("restoreThroughStepPositions"), std::string::npos)
        << "dest reject restore must retract through host stepPositions";
    EXPECT_EQ(rg_src.find("objective.setPositions(pos);"), std::string::npos)
        << "dest reject restore must not slam setPositions of the snapshot";
    EXPECT_NE(rg_src.find("rgRhoDefined"), std::string::npos)
        << "dest must skip push_pair when host s.y makes dest rho undefined";
    EXPECT_NE(rg_src.find("std::abs(sy) >= 1e-30"), std::string::npos)
        << "dest rho backstop must match GlobalLBFGSOptimizer::update 1e-30";
    EXPECT_NE(rg_src.find("applyCurvatureExclusion"), std::string::npos)
        << "dest setCurvatureExclusion must drop CI dof from dest (s, y)";
    EXPECT_EQ(
        rg_src.find("void setCurvatureExclusion(Eigen::Index, Eigen::Index) "
                    "noexcept override {}"),
        std::string::npos)
        << "dest setCurvatureExclusion must not stay an empty override";
    EXPECT_NE(rg_src.find("options_.sketch_history"), std::string::npos)
        << "dest must apply GlobalLBFGSOptions::sketch_history";
    EXPECT_NE(rg_src.find("options_.sketch_seed"), std::string::npos)
        << "dest must apply GlobalLBFGSOptions::sketch_seed";
    EXPECT_NE(rg_src.find("fillSketchIndices"), std::string::npos)
        << "dest two-loop must sub-sample dest/host pairs";
}

TEST(RgLbfgsEngineTest, AppliesThroughStepPositions)
{
    class CountedStep : public BowlBand {
    public:
        using BowlBand::BowlBand;
        mutable int step_calls = 0;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            return positions + step;
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    CountedStep bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_GE(bowl.step_calls, 1)
        << "dest search_direction applies through host stepPositions";
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(RgLbfgsEngineTest, StepPositionsRejectsSizeMismatched)
{
    class ResizeStep : public BowlBand {
    public:
        using BowlBand::BowlBand;
        bool planted_resized = false;
        Eigen::VectorXd stepPositions(const Eigen::VectorXd& positions,
                                      const Eigen::VectorXd&) const override
        {
            return Eigen::VectorXd::Zero(positions.size() + 1);
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            if (positions.size() != BowlBand::positions().size()) {
                planted_resized = true;
            }
            BowlBand::setPositions(positions);
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    {
        ResizeStep bowl(x);
        gpr::neb::detail::RgLbfgsEngine engine;
        EXPECT_FALSE(engine.step(bowl, 1.0));
        EXPECT_FALSE(bowl.planted_resized)
            << "rgmin L-BFGS planted size-mismatched stepPositions";
        EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
            << "size-mismatched stepPositions moved the band";
    }
    {
        ResizeStep bowl(x);
        gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
        EXPECT_FALSE(engine.step(bowl, 1.0));
        EXPECT_FALSE(bowl.planted_resized)
            << "rgmin L-BFGS planted size-mismatched stepPositions "
               "on apply-path two-loop-only";
        EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
            << "size-mismatched stepPositions moved the band";
    }
}

TEST(RgLbfgsEngineTest, HostRetractsRgTrial)
{
    class Retract : public BowlBand {
    public:
        explicit Retract(Eigen::VectorXd x) : BowlBand(x), start_(std::move(x))
        {
        }
        mutable int step_calls = 0;
        mutable std::vector<Eigen::VectorXd> retracted;
        bool wrote_raw_dest_trial = false;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            Eigen::VectorXd out = positions + 0.5 * step;
            retracted.push_back(out);
            return out;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            bool from_step = false;
            for (const auto& r: retracted) {
                if (positions.isApprox(r, 1e-14)) {
                    from_step = true;
                    break;
                }
            }
            if (!from_step && !positions.isApprox(start_, 1e-14)) {
                wrote_raw_dest_trial = true;
            }
            BowlBand::setPositions(positions);
        }

    private:
        Eigen::VectorXd start_;
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    Retract bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_FALSE(bowl.wrote_raw_dest_trial)
        << "dest planted unretracted rgmin trial x";
    EXPECT_GE(bowl.step_calls, 1);
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(RgLbfgsEngineTest, PairLivesAtHostRetractedGeometry)
{
    class Retract : public BowlBand {
    public:
        using BowlBand::BowlBand;
        mutable std::vector<Eigen::VectorXd> steps;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            steps.push_back(step);
            return positions + 0.25 * step;
        }
    };
    Eigen::VectorXd x0(2);
    x0 << 3.0, -4.0;
    Retract bowl(x0);
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(bowl, 100.0));
    const Eigen::VectorXd x1 = bowl.positions();
    ASSERT_TRUE(engine.step(bowl, 100.0));
    ASSERT_EQ(bowl.steps.size(), 2u);
    const Eigen::VectorXd g0 = 2.0 * x0;
    const Eigen::VectorXd g1 = 2.0 * x1;
    const Eigen::VectorXd s_host = x1 - x0;
    const Eigen::VectorXd y = g1 - g0;
    const Eigen::VectorXd s_trial = bowl.steps[0];
    const double sy_host = s_host.dot(y);
    const double sy_trial = s_trial.dot(y);
    const double yy = y.squaredNorm();
    ASSERT_GT(sy_host, 0.0);
    ASSERT_GT(sy_trial, 0.0);
    ASSERT_GT(yy, 0.0);
    const Eigen::VectorXd force1 = -2.0 * x1;
    const std::deque<Eigen::VectorXd> s_host_h{s_host};
    const std::deque<Eigen::VectorXd> y_h{y};
    const std::deque<double> rho_host{1.0 / sy_host};
    const std::deque<Eigen::VectorXd> s_trial_h{s_trial};
    const std::deque<double> rho_trial{1.0 / sy_trial};
    const Eigen::VectorXd host_dir = -gpr::optim::twoLoopRecursion(
        s_host_h, y_h, rho_host, force1, sy_host / yy);
    const Eigen::VectorXd trial_dir = -gpr::optim::twoLoopRecursion(
        s_trial_h, y_h, rho_trial, force1, sy_trial / yy);
    EXPECT_TRUE(bowl.steps[1].isApprox(host_dir, 1e-12))
        << "dest second dir " << bowl.steps[1].transpose() << " host-pair dir "
        << host_dir.transpose();
    EXPECT_FALSE(bowl.steps[1].isApprox(trial_dir, 1e-8))
        << "dest second dir still matches rg-trial s against retracted y";
}

TEST(RgLbfgsEngineTest, StepsNebBandObjectiveThroughHostRefresh)
{
    // Two atoms stay ~1 A apart so NEBBandObjective::stepPositions
    // (GPNEB.cpp:5181) min-distance-caps dest's 0.2 A clip. A raw
    // setPositions of the rgmin trial would plant the unretracted
    // Cartesian; this fixture is inert unless dest apply goes through
    // that host retract.
    class CountedNebBand : public gpr::neb::detail::GlobalLBFGSObjective {
    public:
        CountedNebBand(gpr::neb::NEBPath& path, std::function<bool()> refresh)
            : inner_(path, std::move(refresh), geodesicTwoAtomCap()),
              start_(inner_.positions())
        {
        }
        Eigen::VectorXd positions() const override
        {
            return inner_.positions();
        }
        Eigen::VectorXd force() const override
        {
            return inner_.force();
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            bool from_step = false;
            for (const auto& r: retracted) {
                if (positions.isApprox(r, 1e-14)) {
                    from_step = true;
                    break;
                }
            }
            if (!from_step && !positions.isApprox(start_, 1e-14)) {
                wrote_raw_dest_trial = true;
            }
            inner_.setPositions(positions);
        }
        bool refresh(bool finite_difference_step) override
        {
            return inner_.refresh(finite_difference_step);
        }
        Eigen::Index imageDof() const override
        {
            return inner_.imageDof();
        }
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            last_step = step;
            Eigen::VectorXd out = inner_.stepPositions(positions, step);
            retracted.push_back(out);
            return out;
        }

        mutable int step_calls = 0;
        mutable Eigen::VectorXd last_step;
        mutable std::vector<Eigen::VectorXd> retracted;
        bool wrote_raw_dest_trial = false;

    private:
        static gpr::neb::detail::NEBBandObjectiveGeodesicOptions
        geodesicTwoAtomCap()
        {
            gpr::neb::detail::NEBBandObjectiveGeodesicOptions opts;
            opts.n_atoms = 2;
            opts.min_distance_ratio_limit = 0.9;
            return opts;
        }

        gpr::neb::detail::NEBBandObjective inner_;
        Eigen::VectorXd start_;
    };

    Eigen::VectorXd init(6), fin(6);
    init << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    fin << 0.0, 0.4, 0.0, 1.0, 0.4, 0.0;
    gpr::neb::NEBPath path(init, fin, 3, 0.1);
    auto refresh = [&path]() {
        for (int i = 0; i < path.numImages(); ++i) {
            path.image(i).energy = 0.5 * path.image(i).positions.squaredNorm();
            path.image(i).gradient = path.image(i).positions;
            path.image(i).evaluated = true;
        }
        path.computeNEBForces();
        return true;
    };
    ASSERT_TRUE(refresh());
    CountedNebBand obj(path, refresh);
    const Eigen::VectorXd p0 = obj.positions();
    ASSERT_GT(obj.force().norm(), 1e-8) << "band is already a MEP";
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(obj, 0.2));
    ASSERT_TRUE(obj.refresh(false));
    ASSERT_GE(obj.step_calls, 1)
        << "dest search_direction applied without NEBBandObjective::"
           "stepPositions";
    ASSERT_FALSE(obj.retracted.empty());
    ASSERT_EQ(obj.last_step.size(), p0.size());
    const Eigen::VectorXd raw_trial = p0 + obj.last_step;
    EXPECT_GT((obj.retracted.back() - raw_trial).norm(), 1e-8)
        << "fixture must separate NEBBandObjective::stepPositions from "
           "the rgmin trial";
    EXPECT_FALSE(obj.wrote_raw_dest_trial)
        << "dest planted unretracted rgmin trial on NEBBandObjective";
    EXPECT_TRUE(obj.positions().isApprox(obj.retracted.back(), 1e-12));
    EXPECT_FALSE(obj.positions().isApprox(raw_trial, 1e-8))
        << "dest setPositions wrote rgmin trial without host retract";
    EXPECT_GT((obj.positions() - p0).norm(), 1e-12);
}

TEST(RgLbfgsEngineTest, RefreshFailRestoresThroughStepPositions)
{
    // Half-scale retract separates a raw setPositions(start) slam
    // from restoreThroughStepPositions(current, start - current).
    class HalfRetractFailAfterPlant : public BowlBand {
    public:
        explicit HalfRetractFailAfterPlant(Eigen::VectorXd x)
            : BowlBand(x), start_(std::move(x))
        {
        }
        mutable int step_calls = 0;
        mutable std::vector<Eigen::VectorXd> retracted;
        bool wrote_raw_snapshot = false;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            Eigen::VectorXd out = positions + 0.5 * step;
            retracted.push_back(out);
            return out;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            bool from_step = false;
            for (const auto& r: retracted) {
                if (positions.isApprox(r, 1e-14)) {
                    from_step = true;
                    break;
                }
            }
            if (!from_step) wrote_raw_snapshot = true;
            BowlBand::setPositions(positions);
        }
        bool refresh(bool) override
        {
            return positions().isApprox(start_, 1e-14);
        }

    private:
        Eigen::VectorXd start_;
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    HalfRetractFailAfterPlant bowl(x);
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    EXPECT_FALSE(engine.step(bowl, 1.0));
    EXPECT_GE(bowl.step_calls, 2)
        << "refresh-fail restore skipped host stepPositions";
    EXPECT_FALSE(bowl.wrote_raw_snapshot)
        << "refresh-fail planted raw Euclidean snapshot";
    ASSERT_FALSE(bowl.retracted.empty());
    EXPECT_TRUE(bowl.positions().isApprox(bowl.retracted.back(), 1e-12));
    EXPECT_FALSE(bowl.positions().isApprox(x, 1e-8))
        << "refresh-fail slam setPositions of the pre-step snapshot";
}

TEST(RgLbfgsEngineTest, NebBandRefreshFalseFailsClosed)
{
    // Prefatory always-false refresh never reaches dest
    // search_direction or the post-apply restore. Plant a rgmin trial
    // first, then fail the planted refresh so a deleted restore fails
    // this test.
    class FailAfterPlant : public gpr::neb::detail::GlobalLBFGSObjective {
    public:
        FailAfterPlant(gpr::neb::NEBPath& path, std::function<bool()> refresh)
            : inner_(path, std::move(refresh)), start_(inner_.positions())
        {
        }
        Eigen::VectorXd positions() const override
        {
            return inner_.positions();
        }
        Eigen::VectorXd force() const override
        {
            return inner_.force();
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            if (positions.size() == start_.size() && positions.allFinite() &&
                !positions.isApprox(start_, 1e-14)) {
                ++plants;
            }
            inner_.setPositions(positions);
        }
        bool refresh(bool) override
        {
            if (plants > 0 && positions().isApprox(start_, 1e-14)) {
                ++restore_refresh;
            }
            return positions().isApprox(start_, 1e-14);
        }
        Eigen::Index imageDof() const override
        {
            return inner_.imageDof();
        }
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            return inner_.stepPositions(positions, step);
        }

        mutable int step_calls = 0;
        int plants = 0;
        int restore_refresh = 0;

    private:
        gpr::neb::detail::NEBBandObjective inner_;
        Eigen::VectorXd start_;
    };

    gpr::neb::NEBPath path = makeHarmonicBand(3, 3);
    for (int i = 1; i < path.numImages() - 1; ++i) {
        path.image(i).positions(1) += 0.4;
    }
    auto refresh = [&path]() {
        for (int i = 0; i < path.numImages(); ++i) {
            path.image(i).energy = 0.5 * path.image(i).positions.squaredNorm();
            path.image(i).gradient = path.image(i).positions;
            path.image(i).evaluated = true;
        }
        path.computeNEBForces();
        return true;
    };
    ASSERT_TRUE(refresh());
    const Eigen::VectorXd p0 = path.image(1).positions;
    FailAfterPlant obj(path, refresh);
    ASSERT_GT(obj.force().norm(), 1e-8) << "band is already a MEP";
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    EXPECT_FALSE(engine.step(obj, 0.2));
    EXPECT_GE(obj.step_calls, 1)
        << "dest never reached search_direction / stepPositions";
    EXPECT_GT(obj.plants, 0) << "dest never planted a rgmin trial";
    EXPECT_GT(obj.restore_refresh, 0)
        << "failed refresh left rgmin L-BFGS on the planted trial";
    EXPECT_TRUE(path.image(1).positions.isApprox(p0, 1e-15))
        << "failed dest refresh adopted the rgmin trial";
}

TEST(RgLbfgsEngineTest, DistanceResetTakesHostH0ForceStep)
{
    Eigen::VectorXd x(2);
    x << 3.0, 0.0;
    BowlBand on_band(x);
    BowlBand off_band(x);
    gpr::neb::detail::GlobalLBFGSOptions on = twoLoopOnlyOptions();
    on.distance_reset = true;
    on.inverse_curvature = 0.01;
    gpr::neb::detail::GlobalLBFGSOptions off = twoLoopOnlyOptions();
    gpr::neb::detail::RgLbfgsEngine rg_on(on);
    gpr::neb::detail::RgLbfgsEngine rg_off(off);
    ASSERT_TRUE(rg_on.step(on_band, 0.2));
    ASSERT_TRUE(rg_off.step(off_band, 0.2));
    const Eigen::VectorXd force = -2.0 * x;
    const Eigen::VectorXd reset_step = 0.01 * force;
    EXPECT_TRUE(on_band.positions().isApprox(x + reset_step, 1e-12))
        << "distance reset must take host H0 * force, dest "
        << on_band.positions().transpose();
    const Eigen::VectorXd clip = force * (0.2 / force.norm());
    EXPECT_TRUE(off_band.positions().isApprox(x + clip, 1e-12))
        << "distance_reset=false keeps dest clip, dest "
        << off_band.positions().transpose();
    EXPECT_GT((on_band.positions() - off_band.positions()).norm(), 1e-6)
        << "reset and clip steps must differ on this bowl";
}

TEST(RgLbfgsEngineTest, PairScaleAutoScaleUpdatesHostH0)
{
    Eigen::VectorXd x(2);
    x << 3.0, 0.0;
    BowlBand on_band(x);
    BowlBand off_band(x);
    gpr::neb::detail::GlobalLBFGSOptions on = twoLoopOnlyOptions();
    on.auto_scale = true;
    on.finite_difference = 0.0;
    on.distance_reset = true;
    on.inverse_curvature = 0.01;
    gpr::neb::detail::GlobalLBFGSOptions off = on;
    off.auto_scale = false;
    gpr::neb::detail::RgLbfgsEngine rg_on(on);
    gpr::neb::detail::RgLbfgsEngine rg_off(off);
    ASSERT_TRUE(rg_on.step(on_band, kUnclippedMove));
    ASSERT_TRUE(rg_off.step(off_band, kUnclippedMove));
    ASSERT_TRUE(on_band.positions().isApprox(off_band.positions(), 1e-12));
    const Eigen::VectorXd x1 = on_band.positions();
    const Eigen::VectorXd s = x1 - x;
    // dest y = g1 - g0 = force0 - force1, same as Internal df.
    const Eigen::VectorXd y = (-2.0 * x) - (-2.0 * x1);
    const double bb = gpr::optim::barzilaiBorweinInverseScale(s, y, 0.01);
    ASSERT_NEAR(bb, 0.5, 1e-12);
    const Eigen::VectorXd force1 = -2.0 * x1;
    ASSERT_TRUE(rg_on.step(on_band, 0.2));
    ASSERT_TRUE(rg_off.step(off_band, 0.2));
    const Eigen::VectorXd on_expect = on_band.limitMotion(bb * force1, 0.2);
    const Eigen::VectorXd off_expect = off_band.limitMotion(0.01 * force1, 0.2);
    EXPECT_TRUE(on_band.positions().isApprox(x1 + on_expect, 1e-12))
        << "dest pair-scale auto_scale must reset with BB H0; dest "
        << on_band.positions().transpose();
    EXPECT_TRUE(off_band.positions().isApprox(x1 + off_expect, 1e-12))
        << "dest pair-scale auto_scale=false must reset with options H0; dest "
        << off_band.positions().transpose();
    EXPECT_GT((on_band.positions() - off_band.positions()).norm(), 1e-6)
        << "BB H0 reset and options H0 reset must differ";
}

TEST(RgLbfgsEngineTest, AngleResetDoesNotOverrideNonPositiveSyForceStep)
{
    // dest refresh()s at the start of the step and again after
    // setPositions, so a refresh-indexed script would skip entries.
    // Advance the force only when the band actually moves.
    class MoveScripted : public gpr::neb::detail::GlobalLBFGSObjective {
    public:
        MoveScripted(Eigen::VectorXd positions,
                     std::vector<Eigen::VectorXd> forces)
            : positions_(std::move(positions)), forces_(std::move(forces))
        {
            force_ = forces_.front();
        }
        Eigen::VectorXd positions() const override
        {
            return positions_;
        }
        Eigen::VectorXd force() const override
        {
            return force_;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            if (!positions.isApprox(positions_, 1e-15) &&
                idx_ + 1 < forces_.size()) {
                ++idx_;
            }
            positions_ = positions;
            force_ = forces_[idx_];
        }
        bool refresh(bool) override
        {
            return true;
        }
        Eigen::Index imageDof() const override
        {
            return positions_.size();
        }

    private:
        Eigen::VectorXd positions_;
        Eigen::VectorXd force_;
        std::vector<Eigen::VectorXd> forces_;
        std::size_t idx_ = 0;
    };
    Eigen::VectorXd r0 = Eigen::VectorXd::Zero(2);
    std::vector<Eigen::VectorXd> forces(3, Eigen::VectorXd::Zero(2));
    forces[0] << 1.0, 0.0;
    forces[1] << 0.5, 0.5;
    forces[2] << 1.0, 1.0;
    MoveScripted on_obj(r0, forces);
    MoveScripted off_obj(r0, forces);
    gpr::neb::detail::GlobalLBFGSOptions on;
    on.auto_scale = false;
    on.angle_reset = true;
    on.distance_reset = false;
    on.inverse_curvature = 0.01;
    gpr::neb::detail::GlobalLBFGSOptions off = on;
    off.angle_reset = false;
    gpr::neb::detail::RgLbfgsEngine rg_on(on);
    gpr::neb::detail::RgLbfgsEngine rg_off(off);
    ASSERT_TRUE(rg_on.step(on_obj, 10.0));
    ASSERT_TRUE(rg_off.step(off_obj, 10.0));
    ASSERT_TRUE(rg_on.step(on_obj, 10.0));
    ASSERT_TRUE(rg_off.step(off_obj, 10.0));
    const Eigen::VectorXd before = on_obj.positions();
    ASSERT_TRUE(before.isApprox(off_obj.positions(), 1e-12));
    const Eigen::VectorXd x1 = forces[0];
    const Eigen::VectorXd s12 = before - x1;
    const Eigen::VectorXd y12 = forces[1] - forces[2];
    // This script's third pair is a non-positive force secant
    // (f2 = 2 f1). Host Internal L-BFGS drops that pair and takes
    // 1000*force; dest matches that fallback instead of a dest
    // leftover two-loop / angle-reset H0 step.
    ASSERT_LE(s12.dot(y12), 0.0);
    const Eigen::VectorXd expected =
        on_obj.limitMotion(1000.0 * forces[2], 10.0);
    ASSERT_TRUE(rg_on.step(on_obj, 10.0));
    ASSERT_TRUE(rg_off.step(off_obj, 10.0));
    EXPECT_TRUE(on_obj.positions().isApprox(before + expected, 1e-12))
        << "non-positive s.y must take host 1000*force, dest "
        << on_obj.positions().transpose();
    EXPECT_TRUE(off_obj.positions().isApprox(on_obj.positions(), 1e-12))
        << "curvature reject is independent of angle_reset";
}

TEST(RgLbfgsEngineTest, NonPositiveSyTakesHostForceStep)
{
    class MoveScripted : public gpr::neb::detail::GlobalLBFGSObjective {
    public:
        MoveScripted(Eigen::VectorXd positions,
                     std::vector<Eigen::VectorXd> forces)
            : positions_(std::move(positions)), forces_(std::move(forces))
        {
            force_ = forces_.front();
        }
        Eigen::VectorXd positions() const override
        {
            return positions_;
        }
        Eigen::VectorXd force() const override
        {
            return force_;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            if (!positions.isApprox(positions_, 1e-15) &&
                idx_ + 1 < forces_.size()) {
                ++idx_;
            }
            positions_ = positions;
            force_ = forces_[idx_];
        }
        bool refresh(bool) override
        {
            return true;
        }
        Eigen::Index imageDof() const override
        {
            return positions_.size();
        }
        mutable Eigen::VectorXd last_step;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            last_step = step;
            return positions + step;
        }

    private:
        Eigen::VectorXd positions_;
        Eigen::VectorXd force_;
        std::vector<Eigen::VectorXd> forces_;
        std::size_t idx_ = 0;
    };
    Eigen::VectorXd r0 = Eigen::VectorXd::Zero(2);
    std::vector<Eigen::VectorXd> forces(2, Eigen::VectorXd::Zero(2));
    forces[0] << 1.0, 0.0;
    forces[1] << 2.0, 0.0;
    MoveScripted rg_obj(r0, forces);
    gpr::neb::detail::RgLbfgsEngine dest(twoLoopOnlyOptions());
    ASSERT_TRUE(dest.step(rg_obj, kUnclippedMove));
    const Eigen::VectorXd before = rg_obj.positions();
    const Eigen::VectorXd s = before - r0;
    const Eigen::VectorXd y = forces[0] - forces[1];
    ASSERT_LE(s.dot(y), 0.0);
    const Eigen::VectorXd expected =
        rg_obj.limitMotion(1000.0 * forces[1], kUnclippedMove);
    ASSERT_GT(expected.norm(), 1.0)
        << "max_move must leave the 1000*force fallback unclipped vs dest -g";
    ASSERT_TRUE(dest.step(rg_obj, kUnclippedMove));
    EXPECT_TRUE(rg_obj.last_step.isApprox(expected, 1e-12))
        << "non-positive s.y must take host limitMotion(1000*force); dest "
        << rg_obj.last_step.transpose() << " expect " << expected.transpose();
    EXPECT_TRUE(rg_obj.positions().isApprox(before + expected, 1e-12));
}

TEST(RgLbfgsEngineTest, NonPositiveSyTakesHostForceStepAndForgetsDest)
{
    class AnisoThenFlip : public AnisoBowl {
    public:
        explicit AnisoThenFlip(Eigen::VectorXd x) : AnisoBowl(std::move(x)) { }
        Eigen::VectorXd force() const override
        {
            return override_ ? force_override_ : AnisoBowl::force();
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            const Eigen::VectorXd prev = AnisoBowl::positions();
            if (!positions.isApprox(prev, 1e-15)) {
                ++moves_;
                const Eigen::VectorXd s = positions - prev;
                if (moves_ == 2) {
                    // Next host secant y = f1 - f2 = -s. dest already
                    // holds the anisotropic first pair.
                    force_override_ = force() + s;
                    override_ = true;
                } else if (moves_ == 3) {
                    // After the force-step: positive secant with a
                    // transverse piece so rg-forgotten (new pair)
                    // and rg-stale (old + new) two-loops differ.
                    Eigen::VectorXd t(2);
                    t << -s[1], s[0];
                    if (!(t.squaredNorm() > 0.0)) t << 0.0, 1.0;
                    force_override_ = force() - s + 0.5 * t.normalized();
                    override_ = true;
                }
            }
            AnisoBowl::setPositions(positions);
        }
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            last_step = step;
            return positions + step;
        }
        mutable Eigen::VectorXd last_step;

    private:
        Eigen::VectorXd force_override_;
        bool override_ = false;
        int moves_ = 0;
    };

    auto rgDir = [](const std::deque<Eigen::VectorXd>& s_hist,
                    const std::deque<Eigen::VectorXd>& y_hist,
                    const Eigen::VectorXd& force) -> Eigen::VectorXd {
        std::deque<double> rho;
        for (std::size_t i = 0; i < s_hist.size(); ++i) {
            rho.push_back(1.0 / s_hist[i].dot(y_hist[i]));
        }
        const Eigen::VectorXd& s_last = s_hist.back();
        const Eigen::VectorXd& y_last = y_hist.back();
        const double H0 = s_last.dot(y_last) / y_last.squaredNorm();
        return -gpr::optim::twoLoopRecursion(s_hist, y_hist, rho, force, H0);
    };

    Eigen::VectorXd x0(2);
    x0 << 3.0, -4.0;
    AnisoThenFlip obj(x0);
    const Eigen::VectorXd f0 = obj.force();
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(obj, kUnclippedMove));
    const Eigen::VectorXd x1 = obj.positions();
    const Eigen::VectorXd f1 = obj.force();
    const Eigen::VectorXd s0 = x1 - x0;
    const Eigen::VectorXd y0 = f0 - f1;
    ASSERT_GT(s0.dot(y0), 0.0) << "first dest pair must be rg-admissible";
    ASSERT_TRUE(engine.step(obj, kUnclippedMove));
    const Eigen::VectorXd x2 = obj.positions();
    const Eigen::VectorXd f2 = obj.force();
    const Eigen::VectorXd s1 = x2 - x1;
    const Eigen::VectorXd y1 = f1 - f2;
    ASSERT_LE(s1.dot(y1), 0.0) << "reject pair must be a non-positive secant";
    const Eigen::VectorXd expect_force =
        obj.limitMotion(1000.0 * f2, kUnclippedMove);
    ASSERT_TRUE(engine.step(obj, kUnclippedMove));
    EXPECT_TRUE(obj.last_step.isApprox(expect_force, 1e-12))
        << "non-positive s.y must take host 1000*force, dest "
        << obj.last_step.transpose() << " host " << expect_force.transpose();
    EXPECT_TRUE(obj.positions().isApprox(x2 + expect_force, 1e-12));

    const Eigen::VectorXd x3 = obj.positions();
    const Eigen::VectorXd f3 = obj.force();
    const Eigen::VectorXd s2 = x3 - x2;
    const Eigen::VectorXd y2 = f2 - f3;
    ASSERT_GT(s2.dot(y2), 0.0) << "post-forget pair must be rg-admissible";
    const Eigen::VectorXd forgotten = rgDir({s2}, {y2}, f3);
    const Eigen::VectorXd stale = rgDir({s0, s2}, {y0, y2}, f3);
    ASSERT_GT((forgotten - stale).norm(), 1e-6)
        << "fixture must separate rg-forgotten from rg-stale two-loop";
    ASSERT_TRUE(engine.step(obj, kUnclippedMove));
    EXPECT_TRUE(obj.last_step.isApprox(forgotten, 1e-12))
        << "dest kept stale pairs after the force-step; dest "
        << obj.last_step.transpose() << " forgotten " << forgotten.transpose();
    EXPECT_FALSE(obj.last_step.isApprox(stale, 1e-8))
        << "dest two-loop reused dest history dest refused";
}

TEST(RgLbfgsEngineTest, DegenerateSySkipsRgPushPair)
{
    // Host |s.y| < 1e-30 is not a representable force secant on an
    // O(1) band. Script the first rg-admissible pair, then a second
    // pair whose s comes from difference() so dest would still accept
    // it (sy > 1e-8 ||s|| ||y||) while host rho is undefined.
    class ScriptedDegenerateSy : public gpr::neb::detail::GlobalLBFGSObjective {
    public:
        ScriptedDegenerateSy() : positions_(Eigen::VectorXd::Zero(2))
        {
            force_ = Eigen::VectorXd::Zero(2);
            force_ << 1.0, 0.0;
        }
        Eigen::VectorXd positions() const override
        {
            return positions_;
        }
        Eigen::VectorXd force() const override
        {
            return force_;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            if (!positions.isApprox(positions_, 1e-15)) {
                ++moves_;
                if (moves_ == 1) {
                    // Non-zero so rgmin step 2 plants. y0 = (1,-0.5)
                    // stays rg-admissible on s0 ≈ (1,0).
                    force_ << 0.0, 0.5;
                } else if (moves_ >= 2) {
                    force_ << -5e-8, -1.0;
                    use_tiny_s_ = true;
                }
            }
            positions_ = positions;
        }
        Eigen::VectorXd difference(const Eigen::VectorXd& a,
                                   const Eigen::VectorXd& b) const override
        {
            if (use_tiny_s_) {
                Eigen::VectorXd s(2);
                s << 1e-23, 0.0;
                return s;
            }
            return a - b;
        }
        bool refresh(bool) override
        {
            return true;
        }
        Eigen::Index imageDof() const override
        {
            return positions_.size();
        }
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            last_step = step;
            return positions + step;
        }
        mutable Eigen::VectorXd last_step;

    private:
        Eigen::VectorXd positions_;
        Eigen::VectorXd force_;
        bool use_tiny_s_ = false;
        int moves_ = 0;
    };

    auto rgDir = [](const std::deque<Eigen::VectorXd>& s_hist,
                    const std::deque<Eigen::VectorXd>& y_hist,
                    const Eigen::VectorXd& force) -> Eigen::VectorXd {
        std::deque<double> rho;
        for (std::size_t i = 0; i < s_hist.size(); ++i) {
            rho.push_back(1.0 / s_hist[i].dot(y_hist[i]));
        }
        const Eigen::VectorXd& s_last = s_hist.back();
        const Eigen::VectorXd& y_last = y_hist.back();
        const double H0 = s_last.dot(y_last) / y_last.squaredNorm();
        return -gpr::optim::twoLoopRecursion(s_hist, y_hist, rho, force, H0);
    };

    ScriptedDegenerateSy obj;
    const Eigen::VectorXd x0 = obj.positions();
    const Eigen::VectorXd f0 = obj.force();
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    ASSERT_TRUE(engine.step(obj, kUnclippedMove));
    const Eigen::VectorXd x1 = obj.positions();
    const Eigen::VectorXd f1 = obj.force();
    const Eigen::VectorXd s0 = obj.difference(x1, x0);
    const Eigen::VectorXd y0 = f0 - f1;
    ASSERT_GT(s0.dot(y0), 1e-30) << "first dest pair must define dest rho";
    ASSERT_TRUE(engine.step(obj, kUnclippedMove));
    const Eigen::VectorXd x2 = obj.positions();
    const Eigen::VectorXd f2 = obj.force();
    const Eigen::VectorXd s1 = obj.difference(x2, x1);
    const Eigen::VectorXd y1 = f1 - f2;
    const double sy1 = s1.dot(y1);
    ASSERT_TRUE(std::isfinite(sy1));
    ASSERT_GT(sy1, 0.0);
    ASSERT_LT(std::abs(sy1), 1e-30)
        << "fixture must be the host degenerate-rho skip, sy=" << sy1;
    const double rg_curv = 1e-8 * s1.norm() * y1.norm();
    ASSERT_GT(sy1, rg_curv)
        << "dest must accept the pair so ingest vs skip is observable";
    const Eigen::VectorXd leftover = rgDir({s0}, {y0}, f2);
    const Eigen::VectorXd poisoned = rgDir({s0, s1}, {y0, y1}, f2);
    const Eigen::VectorXd force_step =
        obj.limitMotion(1000.0 * f2, kUnclippedMove);
    ASSERT_GT((leftover - poisoned).norm(), 1e-6)
        << "fixture must separate rg-skip from rg-ingested rho";
    ASSERT_GT((leftover - force_step).norm(), 1e-6)
        << "fixture must not collapse onto the non-positive force-step";
    {
        rgmin_control_t ctrl{};
        ctrl.maxiter = 1;
        ctrl.gtol = 0.0;
        ctrl.istep = 1.0;
        ctrl.memory = 20;
        ctrl.maxmove = 0.0;
        rgmin_solver_t* probe = rgmin_solver_create(RGMIN_LBFGS, &ctrl, 2);
        ASSERT_NE(probe, nullptr);
        const int accepted =
            rgmin_solver_push_pair(probe, s1.data(), y1.data(), 2);
        rgmin_solver_free(probe);
        ASSERT_EQ(accepted, 0)
            << "dest must accept the tiny pair so ingest vs skip is observable";
    }
    ASSERT_TRUE(engine.step(obj, kUnclippedMove));
    EXPECT_TRUE(obj.last_step.isApprox(leftover, 1e-12))
        << "dest ingested degenerate s.y; dest " << obj.last_step.transpose()
        << " leftover " << leftover.transpose();
    EXPECT_FALSE(obj.last_step.isApprox(poisoned, 1e-8))
        << "dest two-loop used dest rho from |s.y| < 1e-30";
    EXPECT_FALSE(obj.last_step.isApprox(force_step, 1e-8))
        << "tiny positive s.y must skip dest push, not the force-step reject";
}

TEST(RgLbfgsEngineTest, SetCurvatureExclusionDropsCiDofFromRgPair)
{
    // Interior band: dof 0-1 conservative bowl, dof 2-3 climbing
    // (inverted tangent force). After the first dest empty step the
    // unmasked s.y is negative; host setCurvatureExclusion zeros the
    // CI segment so dest still records the conservative pair.
    class ClimbingBowl : public gpr::neb::detail::GlobalLBFGSObjective {
    public:
        explicit ClimbingBowl(Eigen::VectorXd x) : x_(std::move(x)) { }
        Eigen::VectorXd positions() const override
        {
            return x_;
        }
        Eigen::VectorXd force() const override
        {
            Eigen::VectorXd f = Eigen::VectorXd::Zero(x_.size());
            if (x_.size() > 0) f[0] = -2.0 * x_[0];
            if (x_.size() > 1) f[1] = -2.0 * x_[1];
            if (x_.size() > 2) f[2] = +2.0 * x_[2];
            if (x_.size() > 3) f[3] = +2.0 * x_[3];
            return f;
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            x_ = positions;
        }
        bool refresh(bool) override
        {
            return true;
        }
        Eigen::Index imageDof() const override
        {
            return 2;
        }
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            last_step = step;
            return positions + step;
        }
        mutable Eigen::VectorXd last_step;

    private:
        Eigen::VectorXd x_;
    };

    auto rgDir = [](const Eigen::VectorXd& s, const Eigen::VectorXd& y,
                    const Eigen::VectorXd& force) -> Eigen::VectorXd {
        const double sy = s.dot(y);
        const double yy = y.squaredNorm();
        return -gpr::optim::twoLoopRecursion(
            std::deque<Eigen::VectorXd>{s}, std::deque<Eigen::VectorXd>{y},
            std::deque<double>{1.0 / sy}, force, sy / yy);
    };

    Eigen::VectorXd x0(4);
    x0 << 1.0, 1.0, 4.0, 0.0;
    const Eigen::VectorXd f0 = [&] {
        ClimbingBowl at0(x0);
        return at0.force();
    }();
    ClimbingBowl excluded(x0);
    ClimbingBowl included(x0);
    gpr::neb::detail::RgLbfgsEngine rg_ex(twoLoopOnlyOptions());
    gpr::neb::detail::RgLbfgsEngine rg_in(twoLoopOnlyOptions());
    rg_ex.setCurvatureExclusion(2, 2);
    rg_in.setCurvatureExclusion(-1, 0);

    gpr::neb::detail::RgLbfgsEngineTestAccess::clearPushedPair();
    ASSERT_TRUE(rg_ex.step(excluded, kUnclippedMove));
    ASSERT_TRUE(rg_in.step(included, kUnclippedMove));
    EXPECT_FALSE(gpr::neb::detail::RgLbfgsEngineTestAccess::havePushedPair())
        << "first rgmin step must not push a pair";
    const Eigen::VectorXd x1 = excluded.positions();
    ASSERT_TRUE(x1.isApprox(included.positions(), 1e-15));
    const Eigen::VectorXd f1 = excluded.force();
    const Eigen::VectorXd s = x1 - x0;
    const Eigen::VectorXd y = (-f1) - (-f0);
    ASSERT_LT(s.dot(y), 0.0)
        << "fixture unmasked s.y must be CI-poisoned, sy=" << s.dot(y);
    Eigen::VectorXd s_masked = s;
    Eigen::VectorXd y_masked = y;
    s_masked.tail(2).setZero();
    y_masked.tail(2).setZero();
    ASSERT_GT(s_masked.dot(y_masked), 1e-30)
        << "masked conservative pair must define dest rho";

    const Eigen::VectorXd force_step =
        included.limitMotion(1000.0 * f1, kUnclippedMove);
    const Eigen::VectorXd masked_dir = rgDir(s_masked, y_masked, f1);
    ASSERT_GT((masked_dir - force_step).norm(), 1e-6)
        << "fixture must separate rg-masked two-loop from force-step";

    ASSERT_TRUE(rg_in.step(included, kUnclippedMove));
    EXPECT_TRUE(included.last_step.isApprox(force_step, 1e-12))
        << "unmasked dest must empty history on CI-poisoned s.y; dest "
        << included.last_step.transpose() << " force "
        << force_step.transpose();

    gpr::neb::detail::RgLbfgsEngineTestAccess::clearPushedPair();
    ASSERT_TRUE(rg_ex.step(excluded, kUnclippedMove));
    ASSERT_TRUE(gpr::neb::detail::RgLbfgsEngineTestAccess::havePushedPair())
        << "dest setCurvatureExclusion must still admit the conservative pair";
    const Eigen::VectorXd& pushed_s =
        gpr::neb::detail::RgLbfgsEngineTestAccess::lastPushedS();
    const Eigen::VectorXd& pushed_y =
        gpr::neb::detail::RgLbfgsEngineTestAccess::lastPushedY();
    ASSERT_EQ(pushed_s.size(), 4);
    ASSERT_EQ(pushed_y.size(), 4);
    EXPECT_TRUE(pushed_s.tail(2).isZero(0.0))
        << "dest pair kept CI s " << pushed_s.transpose();
    EXPECT_TRUE(pushed_y.tail(2).isZero(0.0))
        << "dest pair kept CI y " << pushed_y.transpose();
    EXPECT_TRUE(pushed_s.head(2).isApprox(s_masked.head(2), 1e-15));
    EXPECT_TRUE(pushed_y.head(2).isApprox(y_masked.head(2), 1e-15));
    EXPECT_TRUE(excluded.last_step.isApprox(masked_dir, 1e-12))
        << "dest two-loop must use the CI-masked pair; dest "
        << excluded.last_step.transpose() << " masked "
        << masked_dir.transpose();
    EXPECT_FALSE(excluded.last_step.isApprox(force_step, 1e-8))
        << "CI exclusion must not empty dest history";
}

TEST(RgLbfgsEngineTest, ClimbingImageRetainsPositiveReflectedSecant)
{
    for (bool use_dest: {false, true}) {
        SCOPED_TRACE(use_dest ? "dest" : "internal");
        Eigen::Vector3d initial(-1.0, 0.0, 0.0), final(1.0, 0.0, 0.0);
        gpr::neb::NEBPath path(initial, final, 1);
        path.image(1).positions << 0.125, 0.25, -0.125;
        const auto refresh = [&]() {
            for (int i = 0; i < path.numImages(); ++i) {
                auto& image = path.image(i);
                const auto& x = image.positions;
                image.energy = -x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                image.gradient = 2.0 * x;
                image.gradient[0] *= -1.0;
            }
            path.enableClimbingImage();
            path.computeNEBForces();
            return true;
        };
        ASSERT_TRUE(refresh());
        gpr::neb::detail::NEBBandObjective objective(path, refresh);
        ASSERT_TRUE(
            objective.force().isApprox(-2.0 * objective.positions(), 1e-14));
        std::unique_ptr<gpr::neb::detail::BandRelaxationEngine> engine;
        auto options = twoLoopOnlyOptions();
        options.inverse_curvature = 1.0;
        if (use_dest)
            engine = std::make_unique<gpr::neb::detail::RgLbfgsEngine>(options);
        else
            engine = std::make_unique<gpr::neb::detail::InternalLbfgsEngine>(
                options);
        engine->setCurvatureExclusion(0, 3);
        const Eigen::VectorXd x0 = objective.positions();
        const Eigen::VectorXd f0 = objective.force();
        ASSERT_TRUE(engine->step(objective, kUnclippedMove, 1.0));
        ASSERT_TRUE(objective.refresh(false));
        const Eigen::VectorXd s = objective.positions() - x0;
        const Eigen::VectorXd y = f0 - objective.force();
        ASSERT_GT(s.dot(y), 0.0);
        ASSERT_TRUE(y.isApprox(2.0 * s, 1e-14));
        ASSERT_TRUE(engine->step(objective, kUnclippedMove));
        ASSERT_TRUE(objective.refresh(false));
        EXPECT_LT(objective.force().norm(), 1e-12);
        EXPECT_EQ(engine->historySize(), 1);
        EXPECT_NEAR(engine->lastCurvatureDot(), s.dot(y), 1e-14);
        EXPECT_NEAR(engine->lastCurvatureScale(), 2.0, 1e-14);
    }
}

TEST(RgLbfgsEngineTest, ReportsAcceptedCurvatureAndClearsItOnReset)
{
    BowlBand objective(Eigen::Vector3d(0.125, 0.25, -0.125));
    gpr::neb::detail::RgLbfgsEngine engine(twoLoopOnlyOptions());
    const Eigen::VectorXd x0 = objective.positions();
    const Eigen::VectorXd f0 = objective.force();
    ASSERT_TRUE(engine.step(objective, kUnclippedMove));
    const Eigen::VectorXd s = objective.positions() - x0;
    const Eigen::VectorXd y = f0 - objective.force();
    ASSERT_TRUE(engine.step(objective, kUnclippedMove));
    EXPECT_EQ(engine.historySize(), 1);
    EXPECT_DOUBLE_EQ(engine.lastCurvatureDot(), s.dot(y));
    EXPECT_DOUBLE_EQ(engine.lastCurvatureScale(), 2.0);
    engine.reset();
    EXPECT_EQ(engine.historySize(), 0);
    EXPECT_DOUBLE_EQ(engine.lastCurvatureDot(), 0.0);
    EXPECT_DOUBLE_EQ(engine.lastCurvatureScale(), 0.0);
}

TEST(RgLbfgsEngineTest, BothEnginesUseTheAdmittedCurvatureForStepScaling)
{
    for (bool use_dest: {false, true}) {
        SCOPED_TRACE(use_dest ? "dest" : "internal");
        Eigen::Vector4d x(1.0, 1.0, 4.0, 0.0), stiffness(2.0, 2.0, -2.0, -2.0);
        QuadraticBandObjective objective(x, stiffness, 2);
        auto options = twoLoopOnlyOptions();
        options.auto_scale = true;
        std::unique_ptr<gpr::neb::detail::BandRelaxationEngine> engine;
        if (use_dest)
            engine = std::make_unique<gpr::neb::detail::RgLbfgsEngine>(options);
        else
            engine = std::make_unique<gpr::neb::detail::InternalLbfgsEngine>(
                options);
        engine->setCurvatureExclusion(2, 2);
        ASSERT_TRUE(engine->step(objective, kUnclippedMove, 1.0));
        ASSERT_TRUE(objective.refresh(false));
        const Eigen::VectorXd x1 = objective.positions();
        const Eigen::VectorXd f1 = objective.force();
        ASSERT_TRUE(engine->step(objective, kUnclippedMove));
        EXPECT_TRUE((objective.positions() - x1).isApprox(0.5 * f1, 1e-14));
    }
}

std::vector<std::size_t> sampleSketchHistoryIndices(std::size_t m, int k,
                                                    uint64_t seed)
{
    uint64_t state = seed != 0 ? seed : 1ULL;
    std::vector<std::size_t> idx(m);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    for (std::size_t i = 0; i < static_cast<std::size_t>(k); ++i) {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z64 = state;
        z64 = (z64 ^ (z64 >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z64 = (z64 ^ (z64 >> 27)) * 0x94D049BB133111EBULL;
        z64 = z64 ^ (z64 >> 31);
        const std::size_t pick = i + (z64 % (m - i));
        std::swap(idx[i], idx[pick]);
    }
    std::sort(idx.begin(), idx.begin() + k);
    idx.resize(static_cast<std::size_t>(k));
    return idx;
}

class RecordedAniso : public AnisoBowl {
public:
    using AnisoBowl::AnisoBowl;
    mutable Eigen::VectorXd last_step;
    Eigen::VectorXd stepPositions(const Eigen::VectorXd& positions,
                                  const Eigen::VectorXd& step) const override
    {
        last_step = step;
        return AnisoBowl::stepPositions(positions, step);
    }
};

TEST(RgLbfgsEngineTest, SketchHistoryNoopWhenAtLeastPairCount)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    AnisoBowl full(x);
    AnisoBowl capped(x);
    gpr::neb::detail::GlobalLBFGSOptions off = twoLoopOnlyOptions();
    gpr::neb::detail::GlobalLBFGSOptions on = off;
    on.sketch_history = 20;
    on.sketch_seed = 1;
    gpr::neb::detail::RgLbfgsEngine rg_off(off);
    gpr::neb::detail::RgLbfgsEngine rg_on(on);
    for (int i = 0; i < 6; ++i) {
        ASSERT_TRUE(rg_off.step(full, kUnclippedMove));
        ASSERT_TRUE(rg_on.step(capped, kUnclippedMove));
        EXPECT_TRUE(capped.positions().isApprox(full.positions(), 1e-12))
            << "sketch_history >= dest memory must keep every dest pair; step "
            << i << " dest " << capped.positions().transpose() << " full "
            << full.positions().transpose();
    }
}

TEST(RgLbfgsEngineTest, SketchHistoryChangesRgSearch)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    AnisoBowl full(x);
    AnisoBowl sketched(x);
    gpr::neb::detail::GlobalLBFGSOptions off = twoLoopOnlyOptions();
    gpr::neb::detail::GlobalLBFGSOptions on = off;
    on.sketch_history = 1;
    on.sketch_seed = 1;
    gpr::neb::detail::RgLbfgsEngine rg_off(off);
    gpr::neb::detail::RgLbfgsEngine rg_on(on);
    for (int i = 0; i < 2; ++i) {
        ASSERT_TRUE(rg_off.step(full, kUnclippedMove));
        ASSERT_TRUE(rg_on.step(sketched, kUnclippedMove));
        ASSERT_TRUE(sketched.positions().isApprox(full.positions(), 1e-12))
            << "sketch is a no-op until dest pair count exceeds k; step " << i;
    }
    ASSERT_TRUE(rg_off.step(full, kUnclippedMove));
    ASSERT_TRUE(rg_on.step(sketched, kUnclippedMove));
    EXPECT_GT((sketched.positions() - full.positions()).norm(), 1e-8)
        << "dest production search must change when sketch_history < dest "
           "pair count; dest "
        << sketched.positions().transpose() << " full "
        << full.positions().transpose();
}

TEST(RgLbfgsEngineTest, SketchHistorySameSeedIsDeterministic)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    AnisoBowl a(x);
    AnisoBowl b(x);
    gpr::neb::detail::GlobalLBFGSOptions options = twoLoopOnlyOptions();
    options.sketch_history = 1;
    options.sketch_seed = 7;
    gpr::neb::detail::RgLbfgsEngine rg_a(options);
    gpr::neb::detail::RgLbfgsEngine rg_b(options);
    for (int i = 0; i < 8; ++i) {
        ASSERT_TRUE(rg_a.step(a, kUnclippedMove));
        ASSERT_TRUE(rg_b.step(b, kUnclippedMove));
        EXPECT_TRUE(a.positions().isApprox(b.positions(), 1e-12))
            << "dest sketch_seed must be deterministic; step " << i;
    }
}

TEST(RgLbfgsEngineTest, SketchHistoryMatchesHostTwoLoopOnSketchedPairs)
{
    Eigen::VectorXd x0(2);
    x0 << 3.0, -4.0;
    RecordedAniso band(x0);
    gpr::neb::detail::GlobalLBFGSOptions options = twoLoopOnlyOptions();
    options.sketch_history = 1;
    options.sketch_seed = 1;
    gpr::neb::detail::RgLbfgsEngine dest(options);
    ASSERT_TRUE(dest.step(band, kUnclippedMove));
    const Eigen::VectorXd x1 = band.positions();
    ASSERT_TRUE(dest.step(band, kUnclippedMove));
    const Eigen::VectorXd x2 = band.positions();
    ASSERT_TRUE(dest.step(band, kUnclippedMove));
    const Eigen::VectorXd s0 = x1 - x0;
    const Eigen::VectorXd y0 = anisoForce(x0) - anisoForce(x1);
    const Eigen::VectorXd s1 = x2 - x1;
    const Eigen::VectorXd y1 = anisoForce(x1) - anisoForce(x2);
    const std::deque<Eigen::VectorXd> s_hist{s0, s1};
    const std::deque<Eigen::VectorXd> y_hist{y0, y1};
    const std::deque<double> rho_hist{1.0 / s0.dot(y0), 1.0 / s1.dot(y1)};
    const std::vector<std::size_t> idx =
        sampleSketchHistoryIndices(2, 1, /*seed=*/1);
    ASSERT_EQ(idx.size(), 1u);
    const std::size_t pick = idx[0];
    const Eigen::VectorXd& s = s_hist[pick];
    const Eigen::VectorXd& y = y_hist[pick];
    const double sy = s.dot(y);
    const double yy = y.squaredNorm();
    ASSERT_GT(sy, 0.0);
    ASSERT_GT(yy, 0.0);
    const Eigen::VectorXd force = anisoForce(x2);
    const Eigen::VectorXd expect = -gpr::optim::twoLoopRecursion(
        std::deque<Eigen::VectorXd>{s}, std::deque<Eigen::VectorXd>{y},
        std::deque<double>{rho_hist[pick]}, force, sy / yy);
    EXPECT_TRUE(band.last_step.isApprox(expect, 1e-12))
        << "dest search_direction must two-loop the sketched dest pair; dest "
        << band.last_step.transpose() << " sketched " << expect.transpose();
    const Eigen::VectorXd full = -gpr::optim::twoLoopRecursion(
        s_hist, y_hist, rho_hist, force, s1.dot(y1) / y1.squaredNorm());
    EXPECT_FALSE(band.last_step.isApprox(full, 1e-8))
        << "sketched dest two-loop still used every dest pair";
}

TEST(TwoLoopRecursion, SelectedPairsPreserveOrderAndConsumeOnlySampledDraws)
{
    std::uint64_t state = 0;
    for (const int keep: {-1, 0, 3, 4}) {
        EXPECT_TRUE(gpr::optim::fillSketchIndices(3, keep, 0, state).empty());
        EXPECT_EQ(state, 0u);
    }
    const auto sampled = gpr::optim::fillSketchIndices(3, 2, 0, state);
    EXPECT_EQ(sampled, sampleSketchHistoryIndices(3, 2, 1));
    EXPECT_EQ(state, 1ULL + 2 * 0x9E3779B97F4A7C15ULL);
    const auto previous = state;
    EXPECT_EQ(gpr::optim::fillSketchIndices(3, 2, 0, state),
              sampleSketchHistoryIndices(3, 2, previous));

    const std::deque<Eigen::VectorXd> s{Eigen::Vector2d(1.0, 2.0),
                                        Eigen::Vector2d(4.0, 1.0),
                                        Eigen::Vector2d(2.0, -1.0)};
    const std::deque<Eigen::VectorXd> y{Eigen::Vector2d(1.0, 1.0),
                                        Eigen::Vector2d(3.0, 1.0),
                                        Eigen::Vector2d(5.0, -3.0)};
    const std::deque<double> rho{1.0 / 3, 1.0 / 13, 1.0 / 13};
    const Eigen::Vector2d force(3.0, -7.0);
    const std::vector<std::size_t> indices{0, 2};
    const auto reference = gpr::optim::twoLoopRecursion(
        {s[0], s[2]}, {y[0], y[2]}, {rho[0], rho[2]}, force, 0.5);
    EXPECT_EQ(gpr::optim::twoLoopRecursion(s, y, rho, force, 0.5, indices),
              reference);
    const std::vector<std::vector<std::size_t>> invalid{{0, 0}, {1, 0}, {1, 3}};
    for (const auto& bad: invalid) {
        EXPECT_THROW((void)gpr::optim::twoLoopRecursion(s, y, rho, force, 0.5,
                                                        bad),
                     std::invalid_argument);
    }
}

TEST(TwoLoopRecursion, InvalidCurvatureCannotMasqueradeAsAnExcludedImage)
{
    Eigen::VectorXd s(4), y(4);
    s << 2.0, 1.0, 1.0, 3.0;
    y << 1.0, std::numeric_limits<double>::infinity(), -2.0, 4.0;
    const Eigen::VectorXd s0 = s, y0 = y;
    gpr::optim::excludeNonPositiveCurvatureBlock(s, y, 1, 2);
    EXPECT_EQ(s, s0);
    EXPECT_EQ(y, y0);

    y[1] = 1.0;
    gpr::optim::excludeNonPositiveCurvatureBlock(s, y, 1, 2);
    EXPECT_EQ(s, Eigen::Vector4d(2.0, 0.0, 0.0, 3.0));
    EXPECT_EQ(y, Eigen::Vector4d(1.0, 0.0, 0.0, 4.0));
}

TEST(TwoLoopRecursion, MismatchedSecantsCannotSeedTheInverseScale)
{
    const Eigen::VectorXd s = Eigen::VectorXd::Ones(2);
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(3);
    EXPECT_EQ(gpr::optim::barzilaiBorweinInverseScale(s, y, 0.125), 0.125);
}

TEST(TwoLoopRecursion, LengthMismatchSurfacesRgminLastError)
{
    Eigen::VectorXd force(2);
    force << 1.0, -0.5;
    std::deque<Eigen::VectorXd> s_hist{Eigen::VectorXd::Ones(3)};
    std::deque<Eigen::VectorXd> y_hist{Eigen::VectorXd::Ones(3)};
    std::deque<double> rho_hist{1.0};
    try {
        gpr::optim::twoLoopRecursion(
            s_hist, y_hist, rho_hist, force,
            [](const Eigen::VectorXd& v) { return v; });
        FAIL() << "a rejected pair must not run an in-tree two-loop";
    } catch (const std::runtime_error& err) {
        const char* detail = rgmin_last_error();
        ASSERT_NE(detail, nullptr);
        EXPECT_NE(detail[0], '\0');
        EXPECT_EQ(std::string(err.what()), detail);
    }
}

TEST(RgLbfgsEngineTest, PetscTaoLmvmNotTheAseOracle)
{
    GTEST_SKIP()
        << "PETSc TAOLMVM is not linked into test_rg_lbfgs_engine; "
           "oracles are gpmin twoLoopRecursion and InternalLbfgsEngine";
}
