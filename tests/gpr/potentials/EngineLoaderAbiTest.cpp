// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The host loader against engine ABI 1.11. A header that only changes
// RGPOT_ENGINE_ABI_MINOR does not declare jet_order, the lock status, the
// unload policy or the jet report, and this file does not compile. A loader
// that compares only the major accepts a newer minor and reads a jet_order
// the plugin did not write; these cases refuse that.

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>

#include "gpr/potentials/EnginePotential.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "gpr/potentials/rgpot_engine_c_abi.h"
#include "tests/support/ScopedEnv.h"

static_assert(RGPOT_ENGINE_ABI_VERSION == 1);
static_assert(RGPOT_ENGINE_ABI_MINOR >= 11);
static_assert(RGPOT_ENGINE_ABI_LAYOUT_REVISION == 1);
static_assert(RGPOT_ENGINE_ERR_LOCK == -2);
static_assert(RGPOT_ENGINE_UNLOAD_RESIDENT == 0);
static_assert(RGPOT_ENGINE_UNLOAD_SAFE == 1);
static_assert(offsetof(RgpotEngineCaps, jet_order) ==
              offsetof(RgpotEngineCaps, analytic_hvp) + sizeof(int));
static_assert(offsetof(RgpotEngineDerivativeReport, tracked) == 0);
static_assert(offsetof(RgpotEngineDerivativeReport, operations) >= sizeof(int));
static_assert(offsetof(RgpotEngineDerivativeReport, scale) >
              offsetof(RgpotEngineDerivativeReport, operations));

namespace {

using gpr_test::ScopedEnv;

std::string probePath()
{
    const char* path = std::getenv("GPR_ENGINE_PROBE_LIBRARY");
    return path != nullptr ? path : "";
}

std::string legacyPath()
{
    const char* path = std::getenv("GPR_ENGINE_LEGACY_LIBRARY");
    return path != nullptr ? path : "";
}

std::unique_ptr<pot::EnginePotential> openAt(const std::string& path,
                                             std::string& err)
{
    return pot::EnginePotential::open(path, {}, err);
}

}  // namespace

TEST(EngineLoaderAbi, LayoutCoversTheJetFieldAddedAtMinor11)
{
    EXPECT_GT(sizeof(RgpotEngineCaps), offsetof(RgpotEngineCaps, analytic_hvp));
    EXPECT_EQ(offsetof(RgpotEngineCaps, jet_order),
              offsetof(RgpotEngineCaps, analytic_hvp) + sizeof(int));
}

TEST(EngineLoaderAbi, NewerMinorCannotServeThisHost)
{
    ASSERT_FALSE(probePath().empty());
    const std::string minor = std::to_string(RGPOT_ENGINE_ABI_MINOR + 1);
    ScopedEnv stamp("GPR_ENGINE_PROBE_MINOR", minor.c_str());
    std::string err;
    auto engine = openAt(probePath(), err);
    EXPECT_EQ(engine, nullptr);
    EXPECT_NE(err.find("engine ABI stamp 1." + minor + " (layout 1)"),
              std::string::npos)
        << err;
    EXPECT_NE(err.find("cannot serve host stamp 1." +
                       std::to_string(RGPOT_ENGINE_ABI_MINOR) + " (layout 1)"),
              std::string::npos)
        << err;
}

TEST(EngineLoaderAbi, DifferentLayoutIsRefused)
{
    ASSERT_FALSE(probePath().empty());
    ScopedEnv layout(
        "GPR_ENGINE_PROBE_LAYOUT",
        std::to_string(RGPOT_ENGINE_ABI_LAYOUT_REVISION + 1).c_str());
    std::string err;
    EXPECT_EQ(openAt(probePath(), err), nullptr);
    EXPECT_NE(err.find("cannot serve host stamp"), std::string::npos) << err;
}

TEST(EngineLoaderAbi, MajorMismatchIsRefusedBeforeTheStamp)
{
    ASSERT_FALSE(probePath().empty());
    ScopedEnv version("GPR_ENGINE_PROBE_ABI_VERSION", "2");
    std::string err;
    EXPECT_EQ(openAt(probePath(), err), nullptr);
    EXPECT_NE(err.find("does not match the host's"), std::string::npos) << err;
}

TEST(EngineLoaderAbi, UnavailableExportIsRefused)
{
    ASSERT_FALSE(probePath().empty());
    ScopedEnv available("GPR_ENGINE_PROBE_AVAILABLE", "0");
    std::string err;
    EXPECT_EQ(openAt(probePath(), err), nullptr);
    EXPECT_NE(err.find("rgpot_engine_available reported"), std::string::npos)
        << err;
}

TEST(EngineLoaderAbi, ShortCapsLeaveJetOrderUnread)
{
    ASSERT_FALSE(probePath().empty());
    ScopedEnv minor("GPR_ENGINE_PROBE_MINOR", "5");
    ScopedEnv short_caps("GPR_ENGINE_PROBE_SHORT_CAPS", "1");
    ScopedEnv hvp("GPR_ENGINE_PROBE_HVP", "1");
    std::string err;
    auto engine = openAt(probePath(), err);
    ASSERT_NE(engine, nullptr) << err;
    EXPECT_EQ(engine->abiStamp().major, 1);
    EXPECT_EQ(engine->abiStamp().minor, 5);
    EXPECT_EQ(engine->abiStamp().layout, 1);
    pot::EngineCaps caps;
    ASSERT_EQ(engine->caps(caps, err), 0) << err;
    EXPECT_EQ(caps.analytic_hvp, 1);
    EXPECT_EQ(caps.jet_order, 0) << "the plugin wrote 99 past the size it "
                                    "claimed; the host must not read it";
    EXPECT_FALSE(engine->unloadSafe());
    double out[3] = {-1, -1, -1};
    const double x[3] = {0, 0, 0};
    const double direction[3] = {1, 0, 0};
    EXPECT_EQ(engine->hvp(1, x, nullptr, direction, out, nullptr, err), 0)
        << err;
    EXPECT_DOUBLE_EQ(out[0], 7.0);
}

TEST(EngineLoaderAbi, HvpWithoutTheCapsBitIsNotCalled)
{
    ASSERT_FALSE(probePath().empty());
    ScopedEnv hvp("GPR_ENGINE_PROBE_HVP", "0");
    std::string err;
    auto engine = openAt(probePath(), err);
    ASSERT_NE(engine, nullptr) << err;
    double out[3] = {-1, -1, -1};
    const double x[3] = {0, 0, 0};
    const double direction[3] = {1, 0, 0};
    EXPECT_EQ(engine->hvp(1, x, nullptr, direction, out, nullptr, err),
              RGPOT_ENGINE_ERR_UNSUPPORTED)
        << err;
    for (const double value: out)
        EXPECT_DOUBLE_EQ(value, -1);
    EXPECT_NE(err.find("analytic_hvp"), std::string::npos) << err;
}

TEST(EngineLoaderAbi, TaylorJetHonorsJetOrderAndReportScale)
{
    ASSERT_FALSE(probePath().empty());
    std::string err;
    auto engine = openAt(probePath(), err);
    ASSERT_NE(engine, nullptr) << err;
    pot::EngineCaps caps;
    ASSERT_EQ(engine->caps(caps, err), 0) << err;
    EXPECT_EQ(caps.jet_order, 2);

    double jet[3] = {-1, -1, -1};
    pot::EngineDerivativeReport report{-1, -1, -1};
    const double x[3] = {0, 0, 0};
    const double direction[3] = {1, 0, 0};
    const double box[9] = {};
    EXPECT_EQ(engine->taylorJet(1, 1, x, nullptr, direction, 3, jet, &report,
                                box, err),
              RGPOT_ENGINE_ERR_UNSUPPORTED)
        << err;
    EXPECT_DOUBLE_EQ(jet[0], -1);
    EXPECT_EQ(report.tracked, -1);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double bad_box[9] = {nan, 0, 0, 0, 0, 0, 0, 0, 0};
    EXPECT_EQ(engine->taylorJet(1, 1, x, nullptr, direction, 1, jet, &report,
                                bad_box, err),
              RGPOT_ENGINE_ERR_INVALID)
        << err;
    EXPECT_DOUBLE_EQ(jet[0], -1);
    EXPECT_NE(err.find("not finite"), std::string::npos) << err;

    ASSERT_EQ(engine->taylorJet(1, 1, x, nullptr, direction, 1, jet, &report,
                                box, err),
              0)
        << err;
    EXPECT_DOUBLE_EQ(jet[0], 4.0);
    EXPECT_EQ(report.tracked, 1);
    EXPECT_EQ(report.operations, 9);
    EXPECT_DOUBLE_EQ(report.scale, 1.5);
}

TEST(EngineLoaderAbi, NegativeJetScaleIsRejected)
{
    ASSERT_FALSE(probePath().empty());
    ScopedEnv scale("GPR_ENGINE_PROBE_SCALE", "-1");
    std::string err;
    auto engine = openAt(probePath(), err);
    ASSERT_NE(engine, nullptr) << err;
    double jet[3] = {-1, -1, -1};
    pot::EngineDerivativeReport report{-1, -1, -1};
    const double x[3] = {0, 0, 0};
    const double direction[3] = {1, 0, 0};
    EXPECT_EQ(engine->taylorJet(1, 1, x, nullptr, direction, 1, jet, &report,
                                nullptr, err),
              RGPOT_ENGINE_ERR_INVALID)
        << err;
    EXPECT_NE(err.find("negative"), std::string::npos) << err;
    EXPECT_EQ(report.tracked, -1);
}

TEST(EngineLoaderAbi, CacheCountsFollowAttachment)
{
    ASSERT_FALSE(probePath().empty());
    std::string err;
    auto engine = openAt(probePath(), err);
    ASSERT_NE(engine, nullptr) << err;
    std::uint64_t computed = 0;
    std::uint64_t served = 0;
    EXPECT_EQ(engine->cacheCounts(computed, served, err),
              RGPOT_ENGINE_ERR_UNSUPPORTED)
        << err;
    ASSERT_EQ(engine->setCache("cache-dir", err), 0) << err;
    ASSERT_EQ(engine->cacheCounts(computed, served, err), 0) << err;
    EXPECT_EQ(computed, 3u);
    EXPECT_EQ(served, 1u);
    ASSERT_EQ(engine->setCache(nullptr, err), 0) << err;
    EXPECT_EQ(engine->cacheCounts(computed, served, err),
              RGPOT_ENGINE_ERR_UNSUPPORTED)
        << err;
}

TEST(EngineLoaderAbi, ResidentPolicyIsNotUnloaded)
{
    ASSERT_FALSE(probePath().empty());
    const auto source = std::filesystem::path(probePath());
    const auto copy =
        source.parent_path() /
        ("engine_abi_probe_resident_" + std::to_string(::getpid()) + ".so");
    const std::string mark = copy.string() + ".unloaded";
    std::error_code copy_error;
    std::filesystem::remove(mark, copy_error);
    std::filesystem::copy_file(
        source, copy, std::filesystem::copy_options::overwrite_existing,
        copy_error);
    ASSERT_FALSE(copy_error) << copy_error.message();
    ScopedEnv policy("GPR_ENGINE_PROBE_UNLOAD", "0");
    ScopedEnv marker("GPR_ENGINE_PROBE_UNLOAD_MARK", mark.c_str());
    {
        std::string err;
        auto engine = openAt(copy.string(), err);
        ASSERT_NE(engine, nullptr) << err;
        EXPECT_FALSE(engine->unloadSafe());
    }
    EXPECT_FALSE(std::filesystem::exists(mark));
    std::filesystem::remove(copy, copy_error);
    std::filesystem::remove(mark, copy_error);
}

TEST(EngineLoaderAbi, TaylorJetRejectsOverlap)
{
    ASSERT_FALSE(probePath().empty());
    std::string err;
    auto engine = openAt(probePath(), err);
    ASSERT_NE(engine, nullptr) << err;
    double shared[3] = {1, 0, 0};
    pot::EngineDerivativeReport report{-1, -1, -1};
    const double positions[3] = {0, 0, 0};
    EXPECT_EQ(engine->taylorJet(1, 1, positions, nullptr, shared, 1, shared,
                                &report, nullptr, err),
              RGPOT_ENGINE_ERR_INVALID)
        << err;
    EXPECT_NE(err.find("inputs and output overlap"), std::string::npos) << err;
    EXPECT_DOUBLE_EQ(shared[0], 1);
    EXPECT_EQ(report.tracked, -1);
}

TEST(EngineLoaderAbi, TaylorJetRejectsLaterBlockOverlap)
{
    ASSERT_FALSE(probePath().empty());
    std::string err;
    auto engine = openAt(probePath(), err);
    ASSERT_NE(engine, nullptr) << err;
    // n_coord is 3. Order 2 lays the second block at offset n_coord.
    constexpr int n_coord = 3;
    double jet[2 * n_coord] = {0, 0, 0, 1, 0, 0};
    const double* directions = jet + n_coord;
    pot::EngineDerivativeReport report{-1, -1, -1};
    const double positions[n_coord] = {0, 0, 0};
    EXPECT_EQ(engine->taylorJet(1, 1, positions, nullptr, directions, 2, jet,
                                &report, nullptr, err),
              RGPOT_ENGINE_ERR_INVALID)
        << err;
    EXPECT_NE(err.find("inputs and output overlap"), std::string::npos) << err;
    EXPECT_DOUBLE_EQ(jet[0], 0);
    EXPECT_DOUBLE_EQ(directions[0], 1);
    EXPECT_EQ(report.tracked, -1);
}

TEST(EngineLoaderAbi, UnloadPolicyNeedsMinor7)
{
    ASSERT_FALSE(probePath().empty());
    {
        ScopedEnv minor("GPR_ENGINE_PROBE_MINOR", "5");
        ScopedEnv policy("GPR_ENGINE_PROBE_UNLOAD", "1");
        std::string err;
        auto engine = openAt(probePath(), err);
        ASSERT_NE(engine, nullptr) << err;
        EXPECT_FALSE(engine->unloadSafe());
    }
    {
        ScopedEnv minor("GPR_ENGINE_PROBE_MINOR",
                        std::to_string(RGPOT_ENGINE_ABI_MINOR).c_str());
        ScopedEnv policy("GPR_ENGINE_PROBE_UNLOAD", "1");
        std::string err;
        auto engine = openAt(probePath(), err);
        ASSERT_NE(engine, nullptr) << err;
        EXPECT_TRUE(engine->unloadSafe());
    }
    {
        ScopedEnv policy("GPR_ENGINE_PROBE_UNLOAD", "0");
        std::string err;
        auto engine = openAt(probePath(), err);
        ASSERT_NE(engine, nullptr) << err;
        EXPECT_FALSE(engine->unloadSafe());
    }
}

TEST(EngineLoaderAbi, MissingStampAndAvailableStillLoad)
{
    ASSERT_FALSE(legacyPath().empty());
    std::string err;
    auto engine = openAt(legacyPath(), err);
    ASSERT_NE(engine, nullptr) << err;
    EXPECT_EQ(engine->abiStamp().major, 1);
    EXPECT_EQ(engine->abiStamp().minor, 0);
    EXPECT_EQ(engine->abiStamp().layout, 1);
    EXPECT_FALSE(engine->unloadSafe());
    pot::EngineCaps caps;
    EXPECT_EQ(engine->caps(caps, err), RGPOT_ENGINE_ERR_UNSUPPORTED);
    double out[3] = {-1, -1, -1};
    const double x[3] = {0, 0, 0};
    const double direction[3] = {1, 0, 0};
    EXPECT_EQ(engine->hvp(1, x, nullptr, direction, out, nullptr, err),
              RGPOT_ENGINE_ERR_UNSUPPORTED);
    for (const double value: out)
        EXPECT_DOUBLE_EQ(value, -1);
    double jet[3] = {-1, -1, -1};
    EXPECT_EQ(engine->taylorJet(1, 1, x, nullptr, direction, 1, jet, nullptr,
                                nullptr, err),
              RGPOT_ENGINE_ERR_UNSUPPORTED);
    EXPECT_DOUBLE_EQ(jet[0], -1);
    EXPECT_EQ(engine->setCache("cache", err), RGPOT_ENGINE_ERR_UNSUPPORTED);
}

TEST(EngineLoaderAbi, WrapAttachesAnalyticHvpOnlyWhenAdvertised)
{
    ASSERT_FALSE(probePath().empty());
    const double x[3] = {0.0, 0.0, 0.0};
    const double direction[3] = {1.0, 0.0, 0.0};
    const int atomic_nrs[1] = {6};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};

    {
        ScopedEnv hvp("GPR_ENGINE_PROBE_HVP", "1");
        std::string err;
        auto engine = openAt(probePath(), err);
        ASSERT_NE(engine, nullptr) << err;
        pot::PotentialWrapper wrapped =
            pot::EnginePotential::wrap(std::move(engine));
        ASSERT_TRUE(wrapped.hasHvp());
        double out[3] = {-1.0, -1.0, -1.0};
        wrapped.hvp(1, x, atomic_nrs, direction, out, box);
        EXPECT_DOUBLE_EQ(out[0], 7.0);
    }

    {
        ScopedEnv hvp("GPR_ENGINE_PROBE_HVP", "0");
        std::string err;
        auto engine = openAt(probePath(), err);
        ASSERT_NE(engine, nullptr) << err;
        pot::PotentialWrapper wrapped =
            pot::EnginePotential::wrap(std::move(engine));
        EXPECT_FALSE(wrapped.hasHvp());
        double out[3] = {-1.0, -1.0, -1.0};
        EXPECT_THROW(wrapped.hvp(1, x, atomic_nrs, direction, out, box),
                     std::logic_error);
        EXPECT_DOUBLE_EQ(out[0], -1.0);
    }
}
