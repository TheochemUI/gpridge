// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <fstream>
#include <gtest/gtest.h>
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

TEST(DestFireEngineTest, ApplyXRetractsDestTrial)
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
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_FALSE(bowl.wrote_raw_dest_trial)
        << "dest applyX planted unretracted dest trial x";
    EXPECT_GE(bowl.step_calls, 2);
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(DestFireEngineTest, AppliesThroughStepPositions)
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
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(bowl, 1.0));
    EXPECT_GE(bowl.step_calls, 2)
        << "dest-fire applyX planted raw dest Cartesian";
    EXPECT_LT(bowl.positions().norm(), x.norm());
}

TEST(DestFireEngineTest, ApplyXRejectsNonFiniteStepPositions)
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
        << "applyX planted non-finite stepPositions";
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
        << "non-finite stepPositions moved the band";
}

TEST(DestFireEngineTest, ApplyXRejectsSizeMismatchedStepPositions)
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
        << "applyX planted size-mismatched stepPositions";
    EXPECT_TRUE(bowl.positions().isApprox(x, 1e-15))
        << "size-mismatched stepPositions moved the band";
}

TEST(DestFireEngineTest, ApplyXRefreshFalseRestoresSnapshot)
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
            if (positions.size() == start_.size() &&
                positions.allFinite() &&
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

TEST(DestFireEngineTest, StepsNebBandObjectiveThroughHostRefresh)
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
    gpr::neb::detail::DestFireEngine engine;
    ASSERT_TRUE(engine.step(obj, 0.2));
    ASSERT_TRUE(obj.refresh(false));
    EXPECT_GT((obj.positions() - p0).norm(), 1e-12)
        << "dest-fire applyX/step left NEBBandObjective positions unchanged";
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
    EXPECT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind("dest-lbfgs", kind));
    EXPECT_EQ(kind, Kind::DestLbfgs);
    EXPECT_TRUE(gpr::neb::GPNEBConfig::parseBandEngineKind("dest-fire", kind));
    EXPECT_EQ(kind, Kind::DestFire);
    EXPECT_FALSE(gpr::neb::GPNEBConfig::parseBandEngineKind("petsc", kind));
    EXPECT_EQ(kind, Kind::DestFire);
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
