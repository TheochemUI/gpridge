// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
#include <dlfcn.h>

#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "gpr/potentials/NestedEngineOracle.h"
#include "gpr/potentials/rgpot_engine_c_abi.h"
#include "rgpot/rpc/Potentials.capnp.h"

namespace {

using create_fn = RgpotEnginePot* (*)(const void*, std::size_t, char*,
                                      std::size_t);
using destroy_fn = void (*)(RgpotEnginePot*);

/// The engine is reached the way a host reaches it, by dlopen, rather
/// than linked: that is the surface under test and linking it would test
/// a different one.
struct Engine {
    void* handle = nullptr;
    create_fn create = nullptr;
    destroy_fn destroy = nullptr;

    bool open()
    {
        const char* path = std::getenv("GPR_ENGINE_LIBRARY");
        if (path == nullptr) return false;
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) return false;
        create =
            reinterpret_cast<create_fn>(dlsym(handle, "rgpot_engine_create"));
        destroy =
            reinterpret_cast<destroy_fn>(dlsym(handle, "rgpot_engine_destroy"));
        return create != nullptr && destroy != nullptr;
    }
    ~Engine()
    {
        if (handle != nullptr) dlclose(handle);
    }
};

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
    Engine eng;
    if (!eng.open()) GTEST_SKIP() << "set GPR_ENGINE_LIBRARY";
    char err[1024]{};
    RgpotEnginePot* pot = eng.create(cfg.data(), cfg.size(), err, sizeof err);
    EXPECT_EQ(pot, nullptr);
    const std::string msg(err);
    EXPECT_NE(msg.find("lj"), std::string::npos) << err;
    EXPECT_NE(msg.find("engine plugin"), std::string::npos) << err;
    if (pot != nullptr) eng.destroy(pot);
}

TEST(GprParamsOracle, MissingPluginIsReportedAgainstTheLibrary)
{
    const auto cfg = buildGprParams([](::GprParams::Builder& p) {
        p.setCertifyBelowForce(0.05);
        auto m = p.initOracle().initMetatomic();
        m.setModelPath("/nonexistent/model.pt");
    });
    Engine eng;
    if (!eng.open()) GTEST_SKIP() << "set GPR_ENGINE_LIBRARY";
    char err[1024]{};
    RgpotEnginePot* pot = eng.create(cfg.data(), cfg.size(), err, sizeof err);
    // The metatomic plugin is not built by gpridge (and even when present,
    // the model path does not exist), so create must fail against the
    // LIBRARY -- which tells the user the message was understood and the
    // arm resolved.
    EXPECT_EQ(pot, nullptr);
    const std::string msg(err);
    EXPECT_NE(msg.find("libmetatomic_engine.so"), std::string::npos) << err;
    if (pot != nullptr) eng.destroy(pot);
}

TEST(GprParamsOracle, RejectsAGateThatIsNotOrdered)
{
    const auto cfg = buildGprParams([](::GprParams::Builder& p) {
        p.setSigmaLoFactor(10.0);
        p.setSigmaHiFactor(1.0);
        auto u = p.initOracle().initUma();
        u.setModelPath("/nonexistent/model.pt2");
    });
    Engine eng;
    if (!eng.open()) GTEST_SKIP() << "set GPR_ENGINE_LIBRARY";
    char err[1024]{};
    RgpotEnginePot* pot = eng.create(cfg.data(), cfg.size(), err, sizeof err);
    EXPECT_EQ(pot, nullptr);
    EXPECT_NE(std::string(err).find("sigma"), std::string::npos) << err;
    if (pot != nullptr) eng.destroy(pot);
}

TEST(GprParamsOracle, MapsArmsToPlugins)
{
    EXPECT_EQ(pot::engineLibraryForSpecArm("uma"), "libuma_engine.so");
    EXPECT_EQ(pot::engineLibraryForSpecArm("metatomic"),
              "libmetatomic_engine.so");
    EXPECT_EQ(pot::engineLibraryForSpecArm("lammps"), "liblammps_engine.so");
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
