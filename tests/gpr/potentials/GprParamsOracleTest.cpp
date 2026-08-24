// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/// An oracle named by the config instead of registered by the host.
///
/// eOn's GenericEngineLoader resolves create, destroy and force and never
/// calls rgpot_engine_set_callbacks, so an engine that waits for its
/// oracle through a callback is loadable there and unusable. These pin
/// the path that closes that: a GprParams message carrying its ground
/// truth as a nested PotentialSpec.
///
/// The oracle arms name real backends whose plugins are not built here,
/// so what is asserted is that the message is READ and acted on -- the
/// gate settings taken, the arm resolved to a library, the failure
/// reported against that library rather than against the message. A test
/// that needed libuma_engine.so present would skip on every machine that
/// matters.

#include <gtest/gtest.h>

#ifdef USE_CAPNP
#include <capnp/message.h>
#include <capnp/serialize.h>

#include <string>
#include <vector>

#include "gpr/potentials/NestedEngineOracle.h"
#include "gpr/potentials/rgpot_engine_c_abi.h"
#include "rgpot/rpc/Potentials.capnp.h"

extern "C" RgpotEnginePot* rgpot_engine_create(const void*, std::size_t, char*,
                                               std::size_t);
extern "C" void rgpot_engine_destroy(RgpotEnginePot*);

namespace {

std::vector<unsigned char> buildGprParams(
    const std::function<void(::GprParams::Builder&)>& fill)
{
    capnp::MallocMessageBuilder msg;
    auto params = msg.initRoot<::GprParams>();
    fill(params);
    const kj::Array<capnp::word> words = capnp::messageToFlatArray(msg);
    const kj::ArrayPtr<const kj::byte> bytes = words.asBytes();
    return std::vector<unsigned char>(bytes.begin(), bytes.end());
}

TEST(GprParamsOracle, ArmWithoutAPluginIsNamedInTheError)
{
    // A builtin arm naming an analytic potential has no engine library,
    // and the engine should say so rather than guess a filename.
    const auto cfg = buildGprParams([](::GprParams::Builder& p) {
        auto b = p.initOracle().initBuiltin();
        b.setName("lj");
    });
    char err[1024]{};
    RgpotEnginePot* pot =
        rgpot_engine_create(cfg.data(), cfg.size(), err, sizeof err);
    EXPECT_EQ(pot, nullptr);
    const std::string msg(err);
    EXPECT_NE(msg.find("lj"), std::string::npos) << err;
    EXPECT_NE(msg.find("engine plugin"), std::string::npos) << err;
    if (pot != nullptr) rgpot_engine_destroy(pot);
}

TEST(GprParamsOracle, MissingPluginIsReportedAgainstTheLibrary)
{
    const auto cfg = buildGprParams([](::GprParams::Builder& p) {
        p.setCertifyBelowForce(0.05);
        auto u = p.initOracle().initUma();
        u.setModelPath("/nonexistent/model.pt2");
    });
    char err[1024]{};
    RgpotEnginePot* pot =
        rgpot_engine_create(cfg.data(), cfg.size(), err, sizeof err);
    // The uma plugin is not built into this test binary, so create must
    // fail -- but against the LIBRARY, which is what tells a user the
    // message was understood and the arm resolved.
    EXPECT_EQ(pot, nullptr);
    const std::string msg(err);
    EXPECT_NE(msg.find("libuma_engine.so"), std::string::npos) << err;
    if (pot != nullptr) rgpot_engine_destroy(pot);
}

TEST(GprParamsOracle, RejectsAGateThatIsNotOrdered)
{
    const auto cfg = buildGprParams([](::GprParams::Builder& p) {
        p.setSigmaLoFactor(10.0);
        p.setSigmaHiFactor(1.0);
        auto u = p.initOracle().initUma();
        u.setModelPath("/nonexistent/model.pt2");
    });
    char err[1024]{};
    RgpotEnginePot* pot =
        rgpot_engine_create(cfg.data(), cfg.size(), err, sizeof err);
    EXPECT_EQ(pot, nullptr);
    EXPECT_NE(std::string(err).find("sigma"), std::string::npos) << err;
    if (pot != nullptr) rgpot_engine_destroy(pot);
}

TEST(GprParamsOracle, MapsArmsToPlugins)
{
    EXPECT_EQ(pot::engineLibraryForSpecArm("uma"), "libuma_engine.so");
    EXPECT_EQ(pot::engineLibraryForSpecArm("metatomic"),
              "libmetatomic_engine.so");
    // An arm with no plugin returns empty rather than a guessed name.
    EXPECT_TRUE(pot::engineLibraryForSpecArm("lj").empty());
}

}  // namespace
#else
TEST(GprParamsOracle, RequiresCapnp)
{
    GTEST_SKIP() << "built without -Duse_capnp=true";
}
#endif
