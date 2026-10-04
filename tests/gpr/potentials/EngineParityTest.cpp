// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The engine path against stored references: for every frame of every
// reference file, the UMA engine's energy and forces must equal what the
// direct backend gave when the file was written, within 1e-10 eV and
// 1e-10 eV/A. The references are committed, so the check outlives the
// direct path.
//
// Environment:
//   GPR_PARITY_DIR        directory of *.ref files (default
//   tests/data/engine_parity) GPR_PARITY_MODEL_DIR  directory holding <model>
//   from each file's header GPR_PARITY_ENGINE     engine library (else
//   $RGPOT_ENGINE_PATH/libuma_engine.so)
// The test skips when no model directory or engine library is given.

#include <gtest/gtest.h>

#ifdef USE_CAPNP
#include <algorithm>
#include <cmath>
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

constexpr double kEnergyTolerance = 1e-10;  // eV
constexpr double kForceTolerance = 1e-10;   // eV/A

}  // namespace

TEST(EngineParity, EngineMatchesTheStoredDirectReferences)
{
    const std::string model_dir = env("GPR_PARITY_MODEL_DIR");
    const std::string engine = env("GPR_PARITY_ENGINE");
    if (model_dir.empty() ||
        (engine.empty() && env("RGPOT_ENGINE_PATH").empty()))
        GTEST_SKIP() << "set GPR_PARITY_MODEL_DIR and GPR_PARITY_ENGINE";
    const std::filesystem::path dir =
        env("GPR_PARITY_DIR", "tests/data/engine_parity");
    std::vector<std::string> files;
    for (const auto& entry: std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".ref")
            files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    ASSERT_FALSE(files.empty()) << "no .ref files in " << dir;

    for (const std::string& file: files) {
        parity::Reference ref;
        std::string err;
        ASSERT_TRUE(parity::read(file, ref, err)) << err;
        pot::EngineRequest request;
        request.potential = "uma";
        request.model_path = model_dir + "/" + ref.model;
        request.library = engine;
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
            for (std::size_t i = 0; i < forces.size(); ++i) {
                worst = std::max(worst, std::abs(forces[i] - frame.forces[i]));
            }
            EXPECT_LE(worst, kForceTolerance);
        }
    }
}
#endif  // USE_CAPNP
