// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#ifdef USE_RGMIN
#include "../../../gpr/neb/DestFireEngine.h"
#endif
#include "../../../gpr/neb/GPNEB.h"
#include "BandObjectiveHelpers.h"

namespace {

#ifdef USE_RGMIN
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
#endif

}  // namespace

#ifdef USE_RGMIN
TEST(DestFireEngineTest, OneStepDecreasesBowlNorm)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand bowl(x);
    const double n0 = bowl.positions().norm();
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_EQ(engine.iteration(), 1);
    EXPECT_LT(bowl.positions().norm(), n0);
}

TEST(DestFireEngineTest, ResetForgetsVelocity)
{
    Eigen::VectorXd x(2);
    x << 1.0, 1.0;
    BowlBand warm(x);
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(warm, 1.0));
    engine.reset();
    EXPECT_EQ(engine.iteration(), 0);
}

// A reset is a new objective, so the opening step returns with it: from the
// same geometry, the first step after any number of reset-and-step cycles is
// the first step a fresh engine takes.
TEST(DestFireEngineTest, ResetRestoresTheOpeningStep)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand first(x);
    gpr::neb::detail::DestFireEngine fresh;
    ASSERT_TRUE(fresh.step(first, 1.0));
    const Eigen::VectorXd opening = first.positions() - x;
    ASSERT_GT(opening.norm(), 0.0);

    gpr::neb::detail::DestFireEngine engine;
    for (int cycle = 0; cycle < 12; ++cycle) {
        BowlBand band(x);
        engine.reset();
        ASSERT_TRUE(engine.step(band, 1.0));
        EXPECT_TRUE((band.positions() - x).isApprox(opening, 1e-15))
            << "cycle " << cycle << " step " << (band.positions() - x).norm()
            << " against the opening " << opening.norm();
    }
}

TEST(DestFireEngineTest, EmptyIterateFailsClosed)
{
    BowlBand bowl(Eigen::VectorXd(0));
    gpr::neb::detail::DestFireEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
}

TEST(DestFireEngineTest, IsBandRelaxationEngine)
{
    gpr::neb::detail::DestFireEngine engine;
    gpr::neb::detail::BandRelaxationEngine* base = &engine;
    EXPECT_EQ(base->historySize(), 0);
    EXPECT_EQ(base->iteration(), 0);
}

TEST(DestFireEngineTest, HostRetractsDestTrial)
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
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_FALSE(bowl.wrote_raw_dest_trial)
        << "dest planted unretracted dest trial x";
    EXPECT_GE(bowl.step_calls, 1);
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(DestFireEngineTest, AppliesThroughStepPositions)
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
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_GE(bowl.step_calls, 1)
        << "dest FIRE search applies through host stepPositions";
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(DestFireEngineTest, NonPositiveMaxMoveAppliesHostZeroStep)
{
    class CountedStep : public BowlBand {
    public:
        using BowlBand::BowlBand;
        mutable Eigen::VectorXd last_step;
        Eigen::VectorXd stepPositions(
            const Eigen::VectorXd& positions,
            const Eigen::VectorXd& step) const override
        {
            last_step = step;
            return positions + step;
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    const double caps[] = {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()};
    for (const double cap: caps) {
        CountedStep bowl(x);
        gpr::neb::detail::DestFireEngine engine;
        ASSERT_TRUE(engine.step(bowl, cap)) << "cap=" << cap;
        ASSERT_EQ(bowl.last_step.size(), 2) << "cap=" << cap;
        EXPECT_TRUE(bowl.last_step.isZero(0.0))
            << "non-positive/non-finite max_move took unclipped dest FIRE; "
               "cap="
            << cap << " step=" << bowl.last_step.transpose();
        EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
            << "non-positive/non-finite max_move moved the band, cap=" << cap;
        EXPECT_EQ(engine.iteration(), 1);
    }
}

TEST(DestFireEngineTest, NonPositiveMaxMoveThenPositiveStillSteps)
{
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    BowlBand bowl(x);
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(bowl, 0.0));
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15));
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(DestFireEngineTest, StepPositionsRejectsNonFinite)
{
    class NanStep : public BowlBand {
    public:
        using BowlBand::BowlBand;
        bool planted_nonfinite = false;
        Eigen::VectorXd stepPositions(const Eigen::VectorXd& positions,
                                      const Eigen::VectorXd&) const override
        {
            return Eigen::VectorXd::Constant(
                positions.size(), std::numeric_limits<double>::quiet_NaN());
        }
        void setPositions(const Eigen::VectorXd& positions) override
        {
            if (positions.size() > 0 && !positions.allFinite()) {
                planted_nonfinite = true;
            }
            BowlBand::setPositions(positions);
        }
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    NanStep bowl(x);
    gpr::neb::detail::DestFireEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
    EXPECT_FALSE(bowl.planted_nonfinite)
        << "dest FIRE planted non-finite stepPositions";
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
        << "non-finite stepPositions moved the band";
}

TEST(DestFireEngineTest, StepPositionsRejectsSizeMismatched)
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
    ResizeStep bowl(x);
    gpr::neb::detail::DestFireEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
    EXPECT_FALSE(bowl.planted_resized)
        << "dest FIRE planted size-mismatched stepPositions";
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
        << "size-mismatched stepPositions moved the band";
}

TEST(DestFireEngineTest, RefreshFalseRestoresSnapshot)
{
    class FailAfterPlant : public BowlBand {
    public:
        explicit FailAfterPlant(Eigen::VectorXd x)
            : BowlBand(x), start_(std::move(x))
        {
        }
        int plants = 0;
        int restore_refresh = 0;
        void setPositions(const Eigen::VectorXd& positions) override
        {
            if (positions.size() == start_.size() && positions.allFinite() &&
                !positions.isApprox(start_, 1e-14)) {
                ++plants;
            }
            BowlBand::setPositions(positions);
        }
        bool refresh(bool) override
        {
            if (plants > 0 && positions().isApprox(start_, 1e-14)) {
                ++restore_refresh;
            }
            return positions().isApprox(start_, 1e-14);
        }

    private:
        Eigen::VectorXd start_;
    };
    Eigen::VectorXd x(2);
    x << 3.0, -4.0;
    FailAfterPlant bowl(x);
    gpr::neb::detail::DestFireEngine engine;
    EXPECT_FALSE(engine.step(bowl, 1.0));
    EXPECT_GT(bowl.plants, 0) << "dest-fire never planted a dest trial";
    EXPECT_GT(bowl.restore_refresh, 0)
        << "failed refresh left dest FIRE on the planted trial";
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
        << "failed refresh adopted the dest trial";
}

TEST(DestFireEngineTest, VelocityLivesAtHostRetractedGeometry)
{
    // dest FIRE 2.0 (dest src/fire.rs FireKind::V2, dest istep=1.0).
    struct DestFire2 {
        Eigen::VectorXd vel;
        double dt = 1.0;
        double dt_max = 2.5;
        double alpha = 0.1;
        double alpha_start = 0.1;
        int n_pos = 0;
        Eigen::VectorXd displacement(const Eigen::VectorXd& force)
        {
            const double power = force.dot(vel);
            if (power > 0.0) {
                const double fnorm = force.norm();
                const double vnorm = vel.norm();
                if (fnorm > 0.0) {
                    const double scale = alpha * vnorm / fnorm;
                    vel = (1.0 - alpha) * vel + scale * force;
                }
            }
            if (power > 0.0) {
                ++n_pos;
                if (n_pos > 5) {
                    dt = std::min(dt * 1.1, dt_max);
                    alpha *= 0.99;
                }
            } else {
                dt *= 0.5;
                if (dt < 1e-12) dt = 1e-12;
                vel.setZero();
                alpha = alpha_start;
                n_pos = 0;
            }
            vel += force * dt;
            return vel * dt;
        }
    };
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
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(bowl, 100.0));
    const Eigen::VectorXd x1 = bowl.positions();
    ASSERT_TRUE(engine.step(bowl, 100.0));
    ASSERT_EQ(bowl.steps.size(), 2u);
    DestFire2 host;
    host.vel = Eigen::VectorXd::Zero(2);
    const Eigen::VectorXd dest_dx0 = host.displacement(-2.0 * x0);
    const Eigen::VectorXd host_dx0 = 0.25 * dest_dx0;
    host.vel = host_dx0 / host.dt;
    const Eigen::VectorXd host_dir = host.displacement(-2.0 * x1);
    DestFire2 trial;
    trial.vel = Eigen::VectorXd::Zero(2);
    const Eigen::VectorXd trial_dx0 = trial.displacement(-2.0 * x0);
    const Eigen::VectorXd trial_dir = trial.displacement(-2.0 * x1);
    EXPECT_TRUE(bowl.steps[0].isApprox(dest_dx0, 1e-12));
    EXPECT_TRUE(bowl.steps[0].isApprox(trial_dx0, 1e-12));
    EXPECT_TRUE(bowl.steps[1].isApprox(host_dir, 1e-12))
        << "dest FIRE second dir " << bowl.steps[1].transpose()
        << " host-vel dir " << host_dir.transpose();
    EXPECT_FALSE(bowl.steps[1].isApprox(trial_dir, 1e-8))
        << "dest FIRE second dir still matches dest-trial velocity";
    EXPECT_TRUE(x1.isApprox(x0 + host_dx0, 1e-12));
}

TEST(DestFireEngineTest, StepsNebBandObjectiveThroughHostRefresh)
{
    // Two atoms stay ~1 A apart so NEBBandObjective::stepPositions
    // (GPNEB.cpp:5181) min-distance-caps dest-fire's 0.2 A clip. A raw
    // setPositions of the dest trial would plant the unretracted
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
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(obj, 0.2));
    ASSERT_TRUE(obj.refresh(false));
    ASSERT_GE(obj.step_calls, 1)
        << "dest FIRE search applied without NEBBandObjective::"
           "stepPositions";
    ASSERT_FALSE(obj.retracted.empty());
    ASSERT_EQ(obj.last_step.size(), p0.size());
    const Eigen::VectorXd raw_trial = p0 + obj.last_step;
    EXPECT_GT((obj.retracted.back() - raw_trial).norm(), 1e-8)
        << "fixture must separate NEBBandObjective::stepPositions from "
           "the dest trial";
    EXPECT_FALSE(obj.wrote_raw_dest_trial)
        << "dest planted unretracted dest trial on NEBBandObjective";
    EXPECT_TRUE(obj.positions().isApprox(obj.retracted.back(), 1e-12));
    EXPECT_FALSE(obj.positions().isApprox(raw_trial, 1e-8))
        << "dest setPositions wrote dest trial without host retract";
    EXPECT_GT((obj.positions() - p0).norm(), 1e-12);
}

TEST(DestFireEngineTest, NebBandRefreshFalseFailsClosed)
{
    gpr::neb::NEBPath path = makeHarmonicBand(3, 3);
    const Eigen::VectorXd p0 = path.image(1).positions;
    auto refresh = []() { return false; };
    gpr::neb::detail::NEBBandObjective obj(path, refresh);
    gpr::neb::detail::DestFireEngine engine;
    EXPECT_FALSE(engine.step(obj, 0.2));
    EXPECT_TRUE(path.image(1).positions.isApprox(p0, 1e-15))
        << "failed dest refresh adopted the dest trial";
}
#endif

TEST(DestFireEngineTest, ProductionGpnebConstructsDestLbfgsAndParityInternal)
{
    // Dest FIRE stays opt-in. InternalLbfgs remains the parity
    // construction; dest L-BFGS is the production default when
    // USE_RGMIN.
    std::ifstream in("gpr/neb/GPNEB.cpp");
    if (!in.good()) GTEST_SKIP() << "GPNEB.cpp not at project_source_root";
    const std::string src((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    EXPECT_NE(src.find("InternalLbfgsEngine band_optimizer"),
              std::string::npos);
    EXPECT_NE(src.find("DestLbfgsEngine dest_lbfgs_engine"), std::string::npos);
    EXPECT_NE(src.find("DestFireEngine dest_fire_engine"), std::string::npos);
    EXPECT_NE(src.find("BandEngineKind::DestFire"), std::string::npos);
    EXPECT_EQ(src.find("DestEonNebEngine"), std::string::npos);
}

TEST(DestFireEngineTest, ParseBandEngineKind)
{
    using Kind = gpr::neb::GPNEBConfig::BandEngineKind;
    Kind kind = Kind::DestFire;
    EXPECT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind("", kind));
#ifdef USE_RGMIN
    EXPECT_EQ(kind, Kind::DestLbfgs);
#else
    EXPECT_EQ(kind, Kind::InternalLbfgs);
#endif
    EXPECT_TRUE(
        gpr::neb::GPNEBConfig::parseBandEngineKind("internal-lbfgs", kind));
    EXPECT_EQ(kind, Kind::InternalLbfgs);
    EXPECT_TRUE(
        gpr::neb::GPNEBConfig::parseBandEngineKind("dest-rgsaddle-rtr", kind));
    EXPECT_EQ(kind, gpr::neb::GPNEBConfig::BandEngineKind::DestRgsaddleRtr);
    EXPECT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind(
        "dest-rgsaddle-ode12r", kind));
    EXPECT_EQ(kind, Kind::DestRgsaddleOde12r);
    EXPECT_TRUE(gpr::neb::GPNEBConfig::isDestRgsaddleEngine(kind));
    EXPECT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind(
        "dest-rgsaddle-ode12r-exp", kind));
    EXPECT_EQ(kind, Kind::DestRgsaddleOde12rExp);
    EXPECT_TRUE(gpr::neb::GPNEBConfig::isDestRgsaddleEngine(kind));
    EXPECT_FALSE(gpr::neb::GPNEBConfig::isDestRgsaddleEngine(Kind::DestFire));
    EXPECT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind("dest-lbfgs", kind));
    EXPECT_EQ(kind, Kind::DestLbfgs);
    EXPECT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind("dest-fire", kind));
    EXPECT_EQ(kind, Kind::DestFire);
    EXPECT_TRUE(
        gpr::neb::GPNEBConfig::parseBandEngineKind("dest-rgsaddle", kind));
    EXPECT_EQ(kind, Kind::DestRgsaddle);
    // An unknown name is rejected and leaves the output untouched.
    EXPECT_FALSE(gpr::neb::GPNEBConfig::parseBandEngineKind("petsc", kind));
    EXPECT_EQ(kind, Kind::DestRgsaddle);
}

TEST(DestFireEngineTest, DefaultConfigIsProductionDestWhenRgmin)
{
    const gpr::neb::GPNEBConfig cfg;
#ifdef USE_RGMIN
    EXPECT_EQ(cfg.band_engine,
              gpr::neb::GPNEBConfig::BandEngineKind::DestLbfgs);
#else
    EXPECT_EQ(cfg.band_engine,
              gpr::neb::GPNEBConfig::BandEngineKind::InternalLbfgs);
#endif
}
