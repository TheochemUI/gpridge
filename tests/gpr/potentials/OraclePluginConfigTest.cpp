// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// An engine plugin chosen by configuration alone. [oracle.plugin] names the
// library and the file of its parameters message; the potential name has no
// engine table entry and no factory code, and the bytes reach
// rgpot_engine_create as they are on disk.

#include <gtest/gtest.h>

#include <capnp/message.h>
#include <capnp/serialize.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/potentials/EngineRegistry.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "gpr/potentials/RgpotFactory.h"
#include "managers/io/UnifiedConfigMessage.h"
#include "rgpot/rpc/Potentials.capnp.h"

namespace fs = std::filesystem;

namespace {

std::string environment(const char* name)
{
    const char* value = std::getenv(name);
    return value != nullptr ? value : "";
}

struct Scratch {
    fs::path root;
    explicit Scratch(const std::string& name)
        : root(fs::path(::testing::TempDir()) / name)
    {
        fs::remove_all(root);
        fs::create_directories(root);
    }
    ~Scratch()
    {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::string write(const std::string& name, const void* data,
                      std::size_t size) const
    {
        const auto path = root / name;
        std::ofstream out(path, std::ios::binary);
        out.write(static_cast<const char*>(data),
                  static_cast<std::streamsize>(size));
        return path.string();
    }
    std::string write(const std::string& name, const std::string& text) const
    {
        return write(name, text.data(), text.size());
    }
};

std::vector<unsigned char> builtinParams(const char* name)
{
    capnp::MallocMessageBuilder message;
    message.initRoot<::BuiltinParams>().setName(name);
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    return {bytes.begin(), bytes.end()};
}

std::string pluginToml(const std::string& potential, const std::string& name,
                       const std::string& library, const std::string& params)
{
    return "[oracle]\npotential = \"" + potential +
           "\"\n\n[oracle.plugin]\nplugin_name = \"" + name +
           "\"\nlibrary_path = \"" + library + "\"\nparams_path = \"" +
           params + "\"\n";
}

/// What gprn and gprd hand the engine registry for a configuration.
pot::EngineRequest requestFrom(const std::string& toml_path)
{
    gpr::io::UnifiedConfigMessage message(toml_path);
    auto oracle = gpr::io::readOracleSelection(message.reader());
    pot::EngineRequest request;
    request.potential = oracle.potential;
    request.potential_config = oracle.potential_config;
    request.library = oracle.library_path;
    request.params_path = oracle.params_path;
    request.params_payload = oracle.opaque_payload;
    request.plugin_name = oracle.plugin_name;
    return request;
}

}  // namespace

TEST(OraclePlugin, TomlSelectsALibraryAndHandsItsParametersOverUnread)
{
    const std::string library = environment("GPR_FAKE_ENGINE_LIBRARY");
    ASSERT_FALSE(library.empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    Scratch scratch("oracle_plugin_harmonic");
    // The harmonic test engine reads a message of exactly one double as its
    // spring constant, so the energy shows whether the bytes arrived.
    const double spring = 3.0;
    const auto params = scratch.write("spring.bin", &spring, sizeof spring);
    const auto toml = scratch.write(
        "run.toml", pluginToml("harmonic", "harmonic-test", library, params));

    const auto request = requestFrom(toml);
    EXPECT_EQ(request.potential, "harmonic");
    EXPECT_FALSE(pot::engineRegistryKnows("harmonic"));
    EXPECT_FALSE(pot::rgpotBackendAvailable("harmonic"));
    ASSERT_TRUE(pot::engineRequestIsPlugin(request));
    EXPECT_TRUE(pot::selectOraclePath("", request.potential, true).engine);
    EXPECT_TRUE(pot::selectOraclePath("auto", request.potential, true).engine);

    std::string err;
    pot::EngineBinding binding;
    auto engine = pot::openEngine(request, err, &binding);
    ASSERT_NE(engine, nullptr) << err;
    EXPECT_EQ(binding.library, library);
    EXPECT_EQ(binding.params_arm, "plugin:harmonic-test");
    ASSERT_EQ(binding.config.size(), sizeof spring);
    const double x[3] = {2, 0, 0};
    const int z[1] = {1};
    const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double f[3], e = 0;
    ASSERT_EQ(engine->force(1, x, z, box, f, &e, nullptr), 0);
    EXPECT_DOUBLE_EQ(e, 0.5 * spring * 4.0);
    EXPECT_DOUBLE_EQ(f[0], -spring * 2.0);
    const auto line = pot::formatEngineReport(pot::reportEngine(*engine, binding));
    EXPECT_NE(line.find("arm=plugin:harmonic-test"), std::string::npos)
        << line;
}

TEST(OraclePlugin, RgpotClassicalEngineMatchesTheCompiledLennardJones)
{
    const std::string library = environment("GPR_CLASSICAL_ENGINE_LIBRARY");
    if (library.empty())
        GTEST_SKIP() << "this rgpot build has no classical engine library";
    Scratch scratch("oracle_plugin_classical");
    const auto message = builtinParams("lj");
    const auto params =
        scratch.write("lj.params", message.data(), message.size());
    const auto toml = scratch.write(
        "run.toml", pluginToml("lj-plugin", "classical", library, params));

    std::string err;
    pot::EngineBinding binding;
    auto engine = pot::openEngine(requestFrom(toml), err, &binding);
    ASSERT_NE(engine, nullptr) << err;

    pot::RgpotRequest direct;
    direct.potential = "lj";
    auto reference =
        pot::PotentialWrapper::from_rgpot(std::shared_ptr<rgpot::PotentialBase>(
            pot::makeRgpotPotential(direct)));
    const double box[9] = {30, 0, 0, 0, 30, 0, 0, 0, 30};
    const int z[3] = {18, 18, 18};
    for (double r: {1.05, 1.2, 1.6}) {
        const double x[9] = {10, 10, 10, 10 + r, 10, 10, 10, 10 + 1.1 * r, 10};
        double f_engine[9], f_direct[9], e_engine = 0, e_direct = 0,
                                          noise = 0;
        ASSERT_EQ(engine->force(3, x, z, box, f_engine, &e_engine, nullptr), 0);
        reference.force(3, x, z, f_direct, &e_direct, &noise, box);
        EXPECT_NEAR(e_engine, e_direct, 1e-12) << "r = " << r;
        for (int i = 0; i < 9; ++i)
            EXPECT_NEAR(f_engine[i], f_direct[i], 1e-12)
                << "r = " << r << " component " << i;
    }
}

TEST(OraclePlugin, APluginNeedsALibraryAndReadableParameters)
{
    pot::EngineRequest request;
    request.potential = "unlisted";
    request.params_path = "/nonexistent/params.bin";
    std::string err;
    pot::EngineBinding binding;
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("library_path"), std::string::npos) << err;
    request.library = "/engines/libunlisted_engine.so";
    err.clear();
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("cannot read engine parameters"), std::string::npos)
        << err;
    request.params_payload = {1, 2, 3, 4, 5, 6, 7, 8};
    err.clear();
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.config, request.params_payload);
    EXPECT_EQ(binding.library, "/engines/libunlisted_engine.so");
    EXPECT_FALSE(pot::selectOraclePath("direct", "unlisted", true).engine);
}

TEST(OraclePlugin, ATableNameWithParametersKeepsItsLibraryAndSendsTheBytes)
{
    pot::EngineRequest request;
    request.potential = "uma";
    request.engine_dir = "/opt/engines";
    request.params_payload = {8, 7, 6, 5, 4, 3, 2, 1};
    std::string err;
    pot::EngineBinding binding;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "/opt/engines/libuma_engine.so");
    EXPECT_EQ(binding.config, request.params_payload);
    EXPECT_EQ(binding.params_arm, "plugin:uma");
}

TEST(OraclePlugin, TheTomlTableIsChecked)
{
    Scratch scratch("oracle_plugin_toml");
    const auto missing = scratch.write(
        "missing.toml", "[oracle.plugin]\nparams_path = \"p.bin\"\n");
    EXPECT_THROW(gpr::io::UnifiedConfigMessage{missing}, std::exception);
    const auto unknown = scratch.write(
        "unknown.toml",
        "[oracle.plugin]\nlibrary_path = \"lib.so\"\nschema = \"x\"\n");
    EXPECT_THROW(gpr::io::UnifiedConfigMessage{unknown}, std::exception);
    const auto plain =
        scratch.write("plain.toml", "[oracle]\npotential = \"morse\"\n");
    gpr::io::UnifiedConfigMessage message(plain);
    const auto oracle = gpr::io::readOracleSelection(message.reader());
    EXPECT_EQ(oracle.potential, "morse");
    EXPECT_TRUE(oracle.library_path.empty());
    EXPECT_TRUE(oracle.params_path.empty());
    EXPECT_TRUE(oracle.opaque_payload.empty());
}
