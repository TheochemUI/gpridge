// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <deque>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <string>
#include <vector>

#ifdef USE_RGMIN
#include "../../../gpr/neb/DestLbfgsEngine.h"
#endif
#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/optimization/LBFGS.h"
#include "BandObjectiveHelpers.h"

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
    BowlBand warm(x);
    gpr::neb::detail::DestLbfgsEngine engine;
    ASSERT_TRUE(engine.step(warm, 1.0));
    ASSERT_TRUE(engine.step(warm, 1.0));
    engine.reset();
    EXPECT_EQ(engine.iteration(), 0);
    const Eigen::VectorXd at = warm.positions();
    BowlBand after_forget(at);
    BowlBand fresh(at);
    gpr::neb::detail::DestLbfgsEngine cold;
    ASSERT_TRUE(engine.step(after_forget, 1.0));
    ASSERT_TRUE(cold.step(fresh, 1.0));
    EXPECT_TRUE(after_forget.positions().isApprox(fresh.positions(), 1e-12))
        << "forget left dest pairs live";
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

TEST(DestLbfgsEngineTest, FirstStepMatchesGpminTwoLoopEmptyHistory)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand dest_band(x);
    gpr::neb::detail::DestLbfgsEngine dest;
    ASSERT_TRUE(dest.step(dest_band, 100.0));
    const Eigen::VectorXd force = -2.0 * x;
    const Eigen::VectorXd z = gpr::optim::twoLoopRecursion(
        {}, {}, {}, force, /*H0=*/1.0);
    const Eigen::VectorXd expect = x - z;
    EXPECT_TRUE(dest_band.positions().isApprox(expect, 1e-10))
        << "dest " << dest_band.positions().transpose() << " gpmin two-loop "
        << expect.transpose();
}

TEST(DestLbfgsEngineTest, BeatsEonLikeFirstScaleOnBowl)
{
    Eigen::VectorXd start(2);
    start << 3.0, -4.0;
    BowlBand dest_band(start);
    BowlBand eon_band(start);
    gpr::neb::detail::DestLbfgsEngine dest;
    std::deque<Eigen::VectorXd> s_hist, y_hist;
    std::deque<double> rho_hist;
    Eigen::VectorXd r_prev = start;
    Eigen::VectorXd f_prev = eon_band.force();
    constexpr double kMove = 1.0;
    constexpr double kEonH0 = 0.01;
    for (int i = 0; i < 20; ++i) {
        ASSERT_TRUE(dest.step(dest_band, kMove));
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
    const double dest_n = dest_band.positions().norm();
    const double eon_n = eon_band.positions().norm();
    EXPECT_LT(dest_n, 1e-3) << "dest residual " << dest_n;
    EXPECT_LE(dest_n, eon_n + 1e-8)
        << "dest residual " << dest_n << " worse than eOn-like " << eon_n;
}

TEST(DestLbfgsEngineTest, RefreshFalseFailsClosed)
{
    class FailRefresh : public BowlBand {
    public:
        using BowlBand::BowlBand;
        bool refresh(bool) override { return false; }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    FailRefresh bowl(x);
    gpr::neb::detail::DestLbfgsEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
        << "failed refresh adopted the trial";
}

TEST(DestLbfgsEngineTest, AtomMaxmoveClipsPerAtom)
{
    Eigen::VectorXd x(6);
    x << 10.0, 0.0, 0.0, 10.0, 0.0, 0.0;
    BowlBand bowl(x);
    gpr::neb::detail::DestLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 0.2));
    const Eigen::VectorXd d = x - bowl.positions();
    EXPECT_LE(d.head(3).norm(), 0.2 + 1e-9);
    EXPECT_LE(d.tail(3).norm(), 0.2 + 1e-9);
    EXPECT_GT(d.norm(), 0.2 + 1e-6)
        << "Euclidean clip would keep ||d|| <= 0.2; dest per-atom clip does not";
}

TEST(DestLbfgsEngineTest, ProductionDefaultIsDestLbfgs)
{
    const gpr::neb::GPNEBConfig cfg;
    EXPECT_EQ(cfg.band_engine,
              gpr::neb::GPNEBConfig::BandEngineKind::DestLbfgs);
    gpr::neb::GPNEBConfig::BandEngineKind kind =
        gpr::neb::GPNEBConfig::BandEngineKind::InternalLbfgs;
    ASSERT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind("", kind));
    EXPECT_EQ(kind, gpr::neb::GPNEBConfig::BandEngineKind::DestLbfgs);
}

TEST(DestLbfgsEngineTest, ProductionConstructsDestLbfgsWithBandOptions)
{
    std::ifstream in("gpr/neb/GPNEB.cpp");
    if (!in.good()) GTEST_SKIP() << "GPNEB.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("DestLbfgsEngine dest_lbfgs_engine(band_options)"),
              std::string::npos)
        << "production dest L-BFGS must receive GlobalLBFGSOptions";
    EXPECT_EQ(src.find("DestLbfgsEngine dest_lbfgs_engine(static_cast"),
              std::string::npos)
        << "production dest L-BFGS still constructed with memory alone";
}

TEST(DestLbfgsEngineTest, DistanceResetFallsBackToHostForceStep)
{
    Eigen::VectorXd r(2), k(2);
    r << 1.0, -2.0;
    k << 1.0, 0.5;
    QuadraticBandObjective objective(r, k, 2);
    gpr::neb::detail::GlobalLBFGSOptions options;
    options.auto_scale = false;
    options.angle_reset = false;
    options.distance_reset = true;
    options.inverse_curvature = 0.01;
    gpr::neb::detail::DestLbfgsEngine engine(options);
    ASSERT_TRUE(engine.step(objective, 10.0));
    const Eigen::VectorXd r1 = objective.positions();
    const Eigen::VectorXd f1 = objective.force();
    ASSERT_TRUE(engine.step(objective, 0.05));
    const Eigen::VectorXd expect = r1 + options.inverse_curvature * f1;
    EXPECT_TRUE(objective.positions().isApprox(expect, 1e-12))
        << "dest " << objective.positions().transpose() << " host force step "
        << expect.transpose();
}

TEST(DestLbfgsEngineTest, DisabledDistanceResetKeepsClippedDestStep)
{
    Eigen::VectorXd r(2), k(2);
    r << 1.0, -2.0;
    k << 1.0, 0.5;
    QuadraticBandObjective objective(r, k, 2);
    gpr::neb::detail::GlobalLBFGSOptions options;
    options.auto_scale = false;
    options.angle_reset = false;
    options.distance_reset = false;
    options.inverse_curvature = 0.01;
    gpr::neb::detail::DestLbfgsEngine engine(options);
    ASSERT_TRUE(engine.step(objective, 10.0));
    const Eigen::VectorXd r1 = objective.positions();
    const Eigen::VectorXd f1 = objective.force();
    ASSERT_TRUE(engine.step(objective, 0.05));
    const Eigen::VectorXd force_step = options.inverse_curvature * f1;
    EXPECT_FALSE(objective.positions().isApprox(r1 + force_step, 1e-8))
        << "disabled distance_reset still took the host force fallback";
    EXPECT_NEAR(objective.maxMotion(objective.positions() - r1), 0.05, 1e-12);
}

TEST(DestLbfgsEngineTest, AngleResetFallsBackToHostForceStep)
{
    Eigen::VectorXd r0 = Eigen::VectorXd::Zero(2);
    std::vector<Eigen::VectorXd> forces(6, Eigen::VectorXd::Zero(2));
    // dest refresh()s at the start and after apply, so each host
    // force is repeated to keep dest search_direction on the same
    // script InternalLbfgsEngine sees once per step.
    forces[0] << 1.0, 0.0;
    forces[1] << 1.0, 0.0;
    forces[2] << 0.5, 0.5;
    forces[3] << 0.5, 0.5;
    forces[4] << 1.0, 1.0;
    forces[5] << 1.0, 1.0;
    ScriptedBandObjective with_reset(r0, forces, 2);
    ScriptedBandObjective no_reset(r0, forces, 2);
    gpr::neb::detail::GlobalLBFGSOptions on;
    on.auto_scale = false;
    on.distance_reset = false;
    on.angle_reset = true;
    on.inverse_curvature = 0.01;
    gpr::neb::detail::GlobalLBFGSOptions off = on;
    off.angle_reset = false;
    gpr::neb::detail::DestLbfgsEngine reset_eng(on);
    gpr::neb::detail::DestLbfgsEngine keep_eng(off);
    ASSERT_TRUE(reset_eng.step(with_reset, 10.0));
    ASSERT_TRUE(keep_eng.step(no_reset, 10.0));
    ASSERT_TRUE(reset_eng.step(with_reset, 10.0));
    ASSERT_TRUE(keep_eng.step(no_reset, 10.0));
    const Eigen::VectorXd r2 = with_reset.positions();
    ASSERT_TRUE(r2.isApprox(no_reset.positions(), 1e-12));
    ASSERT_TRUE(reset_eng.step(with_reset, 10.0));
    ASSERT_TRUE(keep_eng.step(no_reset, 10.0));
    const Eigen::VectorXd keep_dir = no_reset.positions() - r2;
    const Eigen::VectorXd f2 = with_reset.force();
    const double kn = keep_dir.norm();
    const double fn = f2.norm();
    ASSERT_GT(kn, 0.0);
    ASSERT_GT(fn, 0.0);
    const double cos_angle = keep_dir.dot(f2) / (kn * fn);
    if (cos_angle < 0.0) {
        const Eigen::VectorXd expect = r2 + on.inverse_curvature * f2;
        EXPECT_TRUE(with_reset.positions().isApprox(expect, 1e-12))
            << "dest angle-reset " << with_reset.positions().transpose()
            << " host force step " << expect.transpose();
        EXPECT_FALSE(with_reset.positions().isApprox(no_reset.positions(), 1e-8))
            << "angle reset left dest on the ascent two-loop step";
    } else {
        EXPECT_TRUE(with_reset.positions().isApprox(no_reset.positions(), 1e-12))
            << "angle reset fired on a dest proposal still aligned with force";
    }
}

TEST(DestLbfgsEngineTest, AppliesThroughStepPositions)
{
    class CountedStep : public BowlBand {
    public:
        using BowlBand::BowlBand;
        mutable int step_calls = 0;
        Eigen::VectorXd stepPositions(const Eigen::VectorXd& positions,
                                      const Eigen::VectorXd& step) const override
        {
            ++step_calls;
            return positions + step;
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    CountedStep bowl(x);
    gpr::neb::detail::DestLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_GE(bowl.step_calls, 1)
        << "dest search_direction applies through host stepPositions";
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(DestLbfgsEngineTest, HostRetractsDestTrial)
{
    class Retract : public BowlBand {
    public:
        explicit Retract(Eigen::VectorXd x)
            : BowlBand(x), start_(std::move(x))
        {
        }
        mutable int step_calls = 0;
        mutable std::vector<Eigen::VectorXd> retracted;
        bool wrote_raw_dest_trial = false;
        Eigen::VectorXd stepPositions(const Eigen::VectorXd& positions,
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
            for (const auto& r : retracted) {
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
    gpr::neb::detail::DestLbfgsEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_FALSE(bowl.wrote_raw_dest_trial)
        << "dest planted unretracted dest trial x";
    EXPECT_GE(bowl.step_calls, 1);
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(DestLbfgsEngineTest, PairLivesAtHostRetractedGeometry)
{
    class Retract : public BowlBand {
    public:
        using BowlBand::BowlBand;
        mutable std::vector<Eigen::VectorXd> steps;
        Eigen::VectorXd stepPositions(const Eigen::VectorXd& positions,
                                      const Eigen::VectorXd& step) const override
        {
            steps.push_back(step);
            return positions + 0.25 * step;
        }
    };
    Eigen::VectorXd x0(2);
    x0 << 3.0, -4.0;
    Retract bowl(x0);
    gpr::neb::detail::DestLbfgsEngine engine;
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
        << "dest second dir " << bowl.steps[1].transpose()
        << " host-pair dir " << host_dir.transpose();
    EXPECT_FALSE(bowl.steps[1].isApprox(trial_dir, 1e-8))
        << "dest second dir still matches dest-trial s against retracted y";
}

TEST(DestLbfgsEngineTest, StepsNebBandObjectiveThroughHostRefresh)
{
    gpr::neb::NEBPath path = makeHarmonicBand(3, 3);
    for (int i = 1; i < path.numImages() - 1; ++i) {
        path.image(i).positions(1) += 0.4;
    }
    auto refresh = [&path]() {
        for (int i = 0; i < path.numImages(); ++i) {
            path.image(i).energy =
                0.5 * path.image(i).positions.squaredNorm();
            path.image(i).gradient = path.image(i).positions;
            path.image(i).evaluated = true;
        }
        path.computeNEBForces();
        return true;
    };
    ASSERT_TRUE(refresh());
    gpr::neb::detail::NEBBandObjective obj(path, refresh);
    const Eigen::VectorXd p0 = obj.positions();
    ASSERT_GT(obj.force().norm(), 1e-8) << "band is already a MEP";
    gpr::neb::detail::DestLbfgsEngine engine;
    ASSERT_TRUE(engine.step(obj, 0.2));
    ASSERT_TRUE(obj.refresh(false));
    EXPECT_GT((obj.positions() - p0).norm(), 1e-12);
}

TEST(DestLbfgsEngineTest, NebBandRefreshFalseFailsClosed)
{
    gpr::neb::NEBPath path = makeHarmonicBand(3, 3);
    const Eigen::VectorXd p0 = path.image(1).positions;
    auto refresh = []() { return false; };
    gpr::neb::detail::NEBBandObjective obj(path, refresh);
    gpr::neb::detail::DestLbfgsEngine engine;
    EXPECT_FALSE(engine.step(obj, 0.2));
    EXPECT_TRUE(path.image(1).positions.isApprox(p0, 1e-15))
        << "failed dest refresh adopted the dest trial";
}

TEST(DestLbfgsEngineTest, PetscTaoLmvmNotTheAseOracle)
{
    GTEST_SKIP() << "PETSc TAOLMVM is not linked into test_dest_lbfgs_engine; "
                    "oracles are gpmin twoLoopRecursion and InternalLbfgsEngine";
}
#else
TEST(DestLbfgsEngineTest, RequiresDestAbi)
{
    SUCCEED();
}
#endif
