// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The UMA engine path against the direct backend.
//
// EngineEqualsDirectInOneProcess evaluates both paths on the same geometries
// in the same process with the same torch threading (the engine_parity tool,
// built when the direct backend is compiled in) and requires identical
// energies and forces. This is the claim the engine path rests on.
//
// EngineMatchesTheStoredReferences compares the engine with the references
// committed under tests/data/engine_parity. The references guard against a
// changed model or a wrong build, not against bit drift: the oracle is a
// float32 exported model, and two nodes of one cluster gave forces that differ
// by up to 1.4e-6 eV/A (energies by 1e-7 eV) on the same path, while one
// process reproduces itself exactly. The tolerances, 1e-6 eV and 1e-5 eV/A,
// sit above that measured spread (the engine test in rgpot uses 1e-5).
//
// Environment:
//   GPR_PARITY_DIR        directory of *.ref files (default
//                         tests/data/engine_parity)
//   GPR_PARITY_MODEL_DIR  directory holding <model> from each file's header
//   GPR_PARITY_ENGINE     engine library (else
//   $RGPOT_ENGINE_PATH/libuma_engine.so) GPR_PARITY_TOOL       the
//   engine_parity executable (else ../engine_parity
//                         beside the test executable, built with the direct
//                         backend)
// Without GPR_PARITY_MODEL_DIR the suite reports "skipped: no model
// directory". With it set, a missing directory, engine library or reference
// file is a failure.

#include <gtest/gtest.h>

#ifdef USE_CAPNP
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "EngineParityRefs.h"
#include "gpr/potentials/EngineRegistry.h"

namespace {

std::string env(const char* name, const char* fallback = "")
{
    const char* v = std::getenv(name);
    return v != nullptr ? v : fallback;
}

// Measured cross-node spread of the float32 model: 1.4e-6 eV/A in forces and
// 1e-7 eV in energy; the tolerances leave a margin of about 7x on forces and
// 10x on energy.
constexpr double kEnergyTolerance = 1e-6;  // eV
constexpr double kForceTolerance = 1e-5;   // eV/A

std::filesystem::path executableDirectory()
{
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::filesystem::path(".") : exe.parent_path();
}

std::vector<std::string> referenceFiles(const std::filesystem::path& dir)
{
    std::vector<std::string> files;
    for (const auto& entry: std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".ref")
            files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    return files;
}

// What the test is asked to run against. `configured` is false when no model
// directory is named; every other missing input is then a failure.
struct Inputs {
    bool configured = false;
    std::string model_dir;
    std::string engine;
    std::filesystem::path refs;
};

Inputs readInputs()
{
    Inputs in;
    in.model_dir = env("GPR_PARITY_MODEL_DIR");
    in.configured = !in.model_dir.empty();
    in.engine = env("GPR_PARITY_ENGINE");
    in.refs = env("GPR_PARITY_DIR", "tests/data/engine_parity");
    return in;
}

// Failures when the inputs of a configured run are not there.
void expectInputs(const Inputs& in)
{
    EXPECT_TRUE(std::filesystem::is_directory(in.model_dir))
        << "GPR_PARITY_MODEL_DIR is not a directory: " << in.model_dir;
    EXPECT_TRUE(!in.engine.empty() || !env("RGPOT_ENGINE_PATH").empty())
        << "set GPR_PARITY_ENGINE or RGPOT_ENGINE_PATH";
    if (!in.engine.empty())
        EXPECT_TRUE(std::filesystem::exists(in.engine))
            << "GPR_PARITY_ENGINE does not exist: " << in.engine;
    EXPECT_TRUE(std::filesystem::is_directory(in.refs))
        << "no reference directory: " << in.refs;
}

std::string run(const std::string& command, int& status)
{
    std::string output;
    FILE* pipe = popen((command + " 2>&1").c_str(), "r");
    if (pipe == nullptr) {
        status = -1;
        return output;
    }
    char buffer[512];
    while (std::fgets(buffer, sizeof buffer, pipe) != nullptr)
        output += buffer;
    status = pclose(pipe);
    return output;
}

}  // namespace

TEST(EngineParity, EngineEqualsDirectInOneProcess)
{
    const Inputs in = readInputs();
    if (!in.configured) GTEST_SKIP() << "skipped: no model directory";
    expectInputs(in);
    if (::testing::Test::HasFailure()) return;
    std::filesystem::path tool = env("GPR_PARITY_TOOL");
    if (tool.empty()) tool = executableDirectory() / ".." / "engine_parity";
    if (!std::filesystem::exists(tool)) {
        // The tool exists only in a build with the direct backend; without
        // it there is no second path to compare against in this process.
        std::printf(
            "engine_parity not built (%s): the direct backend is not "
            "compiled in; the stored references still apply\n",
            tool.string().c_str());
        return;
    }
    std::string command =
        "'" + tool.string() + "' --compare --models '" + in.model_dir + "'";
    if (!in.engine.empty()) command += " --engine '" + in.engine + "'";
    for (const std::string& file: referenceFiles(in.refs))
        command += " '" + file + "'";
    int status = 0;
    const std::string output = run(command, status);
    EXPECT_EQ(status, 0) << "direct and engine differ in one process:\n"
                         << output;
}

TEST(EngineParity, EngineMatchesTheStoredReferences)
{
    const Inputs in = readInputs();
    if (!in.configured) GTEST_SKIP() << "skipped: no model directory";
    expectInputs(in);
    if (::testing::Test::HasFailure()) return;
    const std::vector<std::string> files = referenceFiles(in.refs);
    ASSERT_FALSE(files.empty()) << "no .ref files in " << in.refs;

    for (const std::string& file: files) {
        parity::Reference ref;
        std::string err;
        ASSERT_TRUE(parity::read(file, ref, err)) << err;
        pot::EngineRequest request;
        request.potential = "uma";
        request.model_path = in.model_dir + "/" + ref.model;
        request.library = in.engine;
        request.charge = ref.charge;
        request.spin = ref.spin;
        auto oracle = pot::openEngine(request, err);
        ASSERT_NE(oracle, nullptr) << file << ": " << err;
        for (const parity::Frame& frame: ref.frames) {
            SCOPED_TRACE(ref.label + "/" + frame.name);
            ASSERT_FALSE(frame.forces.empty()) << "reference not written";
            std::vector<double> forces(frame.pos.size());
            double energy = 0.0;
            ASSERT_EQ(oracle->force(static_cast<long>(frame.z.size()),
                                    frame.pos.data(), frame.z.data(),
                                    frame.box.data(), forces.data(), &energy,
                                    nullptr),
                      0);
            EXPECT_NEAR(energy, frame.energy, kEnergyTolerance);
            double worst = 0.0;
            for (std::size_t i = 0; i < forces.size(); ++i)
                worst = std::max(worst, std::abs(forces[i] - frame.forces[i]));
            EXPECT_LE(worst, kForceTolerance);
        }
    }
}
#endif  // USE_CAPNP
