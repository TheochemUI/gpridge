// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The name-to-engine table: which library a --potential selects, where it is
// looked for, and the params message each engine reads. The engines are not
// loaded here except the in-tree harmonic one, which stands in for every
// name through --potential-library.

#include <gtest/gtest.h>

#ifdef USE_CAPNP
#include <capnp/message.h>
#include <capnp/serialize.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gpr/potentials/EngineRegistry.h"
#include "rgpot/rpc/Potentials.capnp.h"

namespace {

std::string fakeLibrary()
{
    const char* path = std::getenv("GPR_FAKE_ENGINE_LIBRARY");
    return path != nullptr ? path : "";
}

template <typename Params>
typename Params::Reader read(const std::vector<unsigned char>& bytes,
                             std::vector<capnp::word>& storage)
{
    storage.resize(bytes.size() / sizeof(capnp::word));
    std::memcpy(storage.data(), bytes.data(), bytes.size());
    static thread_local std::unique_ptr<capnp::FlatArrayMessageReader> reader;
    reader = std::make_unique<capnp::FlatArrayMessageReader>(
        kj::ArrayPtr<const capnp::word>(storage.data(), storage.size()));
    return reader->getRoot<Params>();
}

pot::EngineRequest uma()
{
    pot::EngineRequest request;
    request.potential = "uma";
    request.model_path = "/models/16_oxirane.pt2";
    request.device = "cpu";
    request.task_name = "omol";
    request.charge = -1;
    request.spin = 2;
    return request;
}

}  // namespace

TEST(EngineRegistry, UmaAndOmolShareTheUmaEngineAndParams)
{
    for (const char* name: {"uma", "omol"}) {
        auto request = uma();
        request.potential = name;
        pot::EngineBinding binding;
        std::string err;
        ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
        EXPECT_EQ(binding.library, "libuma_engine.so");
        EXPECT_EQ(binding.params_arm, "UmaParams");
        std::vector<capnp::word> storage;
        auto params = read<::UmaParams>(binding.config, storage);
        EXPECT_EQ(std::string(params.getModelPath().cStr()),
                  "/models/16_oxirane.pt2");
        EXPECT_EQ(std::string(params.getTaskName().cStr()), "omol");
        EXPECT_EQ(std::string(params.getDevice().cStr()), "cpu");
        EXPECT_EQ(params.getCharge(), -1);
        EXPECT_EQ(params.getSpin(), 2);
    }
}

TEST(EngineRegistry, EngineDirAndOverrideSelectTheLibraryPath)
{
    auto request = uma();
    pot::EngineBinding binding;
    std::string err;
    request.engine_dir = "/opt/engines/";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "/opt/engines/libuma_engine.so");
    request.engine_dir = "/opt/engines";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "/opt/engines/libuma_engine.so");
    request.library = "/elsewhere/libcustom.so";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "/elsewhere/libcustom.so");
}

TEST(EngineRegistry, MetatomicAndBuiltinArmsCarryTheirParams)
{
    pot::EngineRequest request;
    request.potential = "metatomic";
    request.model_path = "/models/pet-mad.pt";
    request.device = "cuda:0";
    pot::EngineBinding binding;
    std::string err;
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "libmetatomic_engine.so");
    std::vector<capnp::word> storage;
    auto mta = read<::MetatomicParams>(binding.config, storage);
    EXPECT_EQ(std::string(mta.getModelPath().cStr()), "/models/pet-mad.pt");
    EXPECT_EQ(std::string(mta.getDevice().cStr()), "cuda:0");

    request = {};
    request.potential = "gfnff";
    ASSERT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_EQ(binding.library, "libxtb_engine.so");
    std::vector<capnp::word> storage2;
    auto builtin = read<::BuiltinParams>(binding.config, storage2);
    EXPECT_EQ(std::string(builtin.getName().cStr()), "gfnff");
}

TEST(EngineRegistry, NamesWithoutAShippedEngineNeedAnExplicitLibrary)
{
    pot::EngineRequest request;
    request.potential = "lj";
    pot::EngineBinding binding;
    std::string err;
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("--potential-library"), std::string::npos) << err;
    request.library = "/engines/liblj.so";
    EXPECT_TRUE(pot::resolveEngine(request, binding, err)) << err;
    EXPECT_FALSE(pot::engineRegistryKnows("nonesuch"));
    request.potential = "nonesuch";
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("nonesuch"), std::string::npos) << err;
}

TEST(EngineRegistry, ModelsAreRequiredWhereTheEngineLoadsOne)
{
    pot::EngineRequest request;
    request.potential = "uma";
    pot::EngineBinding binding;
    std::string err;
    EXPECT_FALSE(pot::resolveEngine(request, binding, err));
    EXPECT_NE(err.find("--model"), std::string::npos) << err;
}

TEST(EngineRegistry, EveryNameOpensThroughAnExplicitLibrary)
{
    ASSERT_FALSE(fakeLibrary().empty()) << "set GPR_FAKE_ENGINE_LIBRARY";
    for (const char* name: {"uma", "omol", "metatomic", "xtb", "gfn2", "gfnff",
                            "lj", "cuh2", "mopac"}) {
        auto request = uma();
        request.potential = name;
        request.library = fakeLibrary();
        std::string err;
        pot::EngineBinding binding;
        auto engine = pot::openEngine(request, err, &binding);
        ASSERT_NE(engine, nullptr) << name << ": " << err;
        EXPECT_EQ(binding.library, fakeLibrary());
        const double x[3] = {2, 0, 0};
        const int z[1] = {1};
        const double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
        double f[3], e;
        ASSERT_EQ(engine->force(1, x, z, box, f, &e, nullptr), 0);
        EXPECT_DOUBLE_EQ(e, 2.0);
    }
}
#endif  // USE_CAPNP
