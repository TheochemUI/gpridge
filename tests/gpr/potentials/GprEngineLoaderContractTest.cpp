// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/// libgpr_engine.so against the contracts its hosts' loaders actually apply.
///
/// eOn selects a backend by which library it dlopens
/// (client/potentials/Rgpot/GenericEngineLoader.cpp), and it resolves a
/// fixed four-symbol set, compares rgpot_engine_abi_version() against
/// its own RGPOT_ENGINE_ABI_VERSION, then calls create. Anything less
/// and it throws "engine C ABI missing/mismatch" before a single force
/// is asked for. rgpot's own loader (EnginePotential::load in rgpot-core)
/// also reads a fifth symbol, rgpot_engine_abi_stamp, and accepts the
/// same major and layout revision when the plugin minor is at most its
/// own RGPOT_ENGINE_ABI_MINOR. A library without the symbol is served as
/// {1, 0, 1} without the later optional symbols. A newer minor (for
/// example "engine ABI stamp 1.6 (layout 1) cannot serve host stamp 1.5
/// (layout 1)") or a different major or layout is refused. This test
/// still requires the loaded stamp to equal the header macros.
///
/// Those contracts live in other repositories, so nothing here fails when
/// they break. These pin them from this side: a change that drops a symbol,
/// renames one, or moves the ABI version or stamp breaks this test rather
/// than breaking a host silently at load time.

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <string>

#include "gpr/potentials/rgpot_engine_c_abi.h"

namespace {

/// Where the built engine is. The test skips rather than passes when it
/// is absent, since a vacuous pass here would be worse than no test.
std::string enginePath()
{
    const char* env = std::getenv("GPR_ENGINE_LIBRARY");
    return env != nullptr ? std::string(env) : std::string();
}

class GprEngineLoaderContract : public ::testing::Test {
protected:
    static void SetUpTestSuite()
    {
        const std::string path = enginePath();
        if (path.empty()) {
            return;
        }
        // RTLD_NOW | RTLD_GLOBAL is what GenericEngineLoader passes, and
        // RTLD_NOW is the part that matters: an unresolved symbol shows
        // up here rather than at the first call.
        suite_handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        ASSERT_NE(suite_handle_, nullptr) << dlerror();
    }

    static void TearDownTestSuite()
    {
        // Keep the engine handle until process exit. The production
        // integration keeps the backend loaded for the process lifetime,
        // and unloading sanitizer-instrumented dependencies here leaves
        // loader-side bookkeeping that LeakSanitizer reports.
        suite_handle_ = nullptr;
    }

    void SetUp() override
    {
        if (enginePath().empty()) {
            GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built "
                            "libgpr_engine.so";
        }
        ASSERT_NE(suite_handle_, nullptr) << "engine handle was not opened";
    }

    static void* suite_handle_;
};

void* GprEngineLoaderContract::suite_handle_ = nullptr;

// A process that does not already map libreadcon_core.so loads it as a
// dependency of libgpr_engine.so. initial-exec TLS survives one dlopen
// from the surplus and fails the next with "cannot allocate memory in
// static TLS block". eOn opens the engine that way, and that is how UMA
// is loaded.
TEST(GprEngineLoaderDlopen, SucceedsTwiceWithReadcon)
{
    const std::string path = enginePath();
    if (path.empty()) {
        GTEST_SKIP() << "set GPR_ENGINE_LIBRARY to the built libgpr_engine.so";
    }
    const pid_t child = fork();
    ASSERT_NE(child, -1) << "fork failed";
    if (child == 0) {
        dlerror();
        void* first = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (first == nullptr) _exit(11);
        dlclose(first);
        dlerror();
        void* second = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (second == nullptr) _exit(12);
        dlclose(second);
        _exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status)) << "child did not exit normally";
    EXPECT_EQ(WEXITSTATUS(status), 0) << "second dlopen failed";
}

TEST_F(GprEngineLoaderContract, ExportsTheSymbolsEonResolves)
{
    // Exactly the four GenericEngineLoader looks up, in its order.
    for (const char* name: {"rgpot_engine_abi_version", "rgpot_engine_create",
                            "rgpot_engine_destroy", "rgpot_engine_force"}) {
        dlerror();
        void* sym = dlsym(suite_handle_, name);
        EXPECT_NE(sym, nullptr) << name
                                << " is missing; eOn throws \"engine C ABI "
                                   "missing/mismatch\" on this: "
                                << dlerror();
    }
}

TEST_F(GprEngineLoaderContract, ReportsTheAbiVersionEonCompilesAgainst)
{
    auto abi = reinterpret_cast<int (*)()>(
        dlsym(suite_handle_, "rgpot_engine_abi_version"));
    ASSERT_NE(abi, nullptr);
    EXPECT_EQ(abi(), RGPOT_ENGINE_ABI_VERSION)
        << "eOn compares this against its own copy of the header and "
           "refuses the library on a mismatch";
}

TEST_F(GprEngineLoaderContract, ReportsTheAbiStampTheRgpotLoaderRequires)
{
    using stamp_fn = RgpotEngineAbiStamp (*)();
    auto stamp_of = reinterpret_cast<stamp_fn>(
        dlsym(suite_handle_, "rgpot_engine_abi_stamp"));
    ASSERT_NE(stamp_of, nullptr)
        << "rgpot's loader serves a library without rgpot_engine_abi_stamp "
           "as {1, 0, 1} without the later optional symbols; a newer minor "
           "(for example \"engine ABI stamp 1.6 (layout 1) cannot serve "
           "host stamp 1.5 (layout 1)\") or a different major or layout "
           "is refused";
    const RgpotEngineAbiStamp stamp = stamp_of();
    EXPECT_EQ(stamp.abi_major, RGPOT_ENGINE_ABI_VERSION);
    EXPECT_EQ(stamp.abi_minor, RGPOT_ENGINE_ABI_MINOR);
    EXPECT_EQ(stamp.layout_revision, RGPOT_ENGINE_ABI_LAYOUT_REVISION);
}

TEST_F(GprEngineLoaderContract, CreatesWithTheEmptyConfigEonPassesByDefault)
{
    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    using destroy_fn = void (*)(RgpotEnginePot*);
    auto create = reinterpret_cast<create_fn>(
        dlsym(suite_handle_, "rgpot_engine_create"));
    auto destroy = reinterpret_cast<destroy_fn>(
        dlsym(suite_handle_, "rgpot_engine_destroy"));
    ASSERT_NE(create, nullptr);
    ASSERT_NE(destroy, nullptr);

    // A host with no configured backend arm passes an empty blob, which
    // must succeed: eOn treats a null return as a hard failure and never
    // reaches set_callbacks, so a learning engine that refused an empty
    // config could not be loaded by eOn at all.
    char err[1024]{};
    RgpotEnginePot* pot = create(nullptr, 0, err, sizeof err);
    EXPECT_NE(pot, nullptr) << "create rejected an empty config: " << err;
    if (pot != nullptr) destroy(pot);
}

TEST_F(GprEngineLoaderContract, AcceptsTheInterimGateConfig)
{
    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    using destroy_fn = void (*)(RgpotEnginePot*);
    auto create = reinterpret_cast<create_fn>(
        dlsym(suite_handle_, "rgpot_engine_create"));
    auto destroy = reinterpret_cast<destroy_fn>(
        dlsym(suite_handle_, "rgpot_engine_destroy"));
    ASSERT_NE(create, nullptr);

    RgpotEngineGprGate gate{};
    gate.magic = RGPOT_ENGINE_GPR_GATE_MAGIC;
    gate.version = RGPOT_ENGINE_GPR_GATE_VERSION;
    gate.sigmaLoFactor = 1.0;
    gate.sigmaHiFactor = 20.0;
    gate.certifyBelowForce = 0.05;
    gate.refitTrainingRevisions = 5;

    char err[1024]{};
    RgpotEnginePot* pot = create(&gate, sizeof gate, err, sizeof err);
    EXPECT_NE(pot, nullptr) << "gate config rejected: " << err;
    if (pot != nullptr) destroy(pot);
}

TEST_F(GprEngineLoaderContract, RejectsAConfigItCannotRead)
{
    using create_fn =
        RgpotEnginePot* (*)(const void*, std::size_t, char*, std::size_t);
    auto create = reinterpret_cast<create_fn>(
        dlsym(suite_handle_, "rgpot_engine_create"));
    ASSERT_NE(create, nullptr);

    // Silently ignoring an unreadable config is the failure mode that
    // hurts: the caller believes the gate is set, the engine runs with
    // the certificate off, and the driver's convergence goes unbacked.
    const char junk[16] = {0};
    char err[1024]{};
    EXPECT_EQ(create(junk, sizeof junk, err, sizeof err), nullptr)
        << "an unreadable config was accepted rather than reported";
    EXPECT_NE(std::string(err).find("gpr engine"), std::string::npos)
        << "failure did not name the engine: " << err;
}

}  // namespace
