// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The cp2k name through the engine registry, libcp2k_engine.so, CP2KPot and
// the libcp2k shim, on an 8-atom diamond silicon cell. Registered only with
// -Duse_cp2k=enabled; the shim comes from CP2KC_LIBRARY or
// RGPOT_CP2K_ENGINE and the basis files from CP2K_DATA_DIR.

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "gpr/potentials/EngineRegistry.h"
#include "rgpot/rpc/Potentials.capnp.h"

namespace {

constexpr double kA = 5.431;  // Angstrom, diamond silicon
constexpr int kAtoms = 8;

// rgpot's CP2KPot smoke cell: diamond Si8 with atom 0 displaced so that it
// carries a force.
std::vector<double> diamondSi8()
{
    constexpr double frac[kAtoms][3] = {{0.00, 0.00, 0.00}, {0.00, 0.50, 0.50},
                                        {0.50, 0.00, 0.50}, {0.50, 0.50, 0.00},
                                        {0.25, 0.25, 0.25}, {0.25, 0.75, 0.75},
                                        {0.75, 0.25, 0.75}, {0.75, 0.75, 0.25}};
    std::vector<double> pos(3 * kAtoms);
    for (int i = 0; i < kAtoms; ++i)
        for (int k = 0; k < 3; ++k)
            pos[3 * i + k] = frac[i][k] * kA;
    pos[0] += 0.05;
    pos[1] += 0.03;
    pos[2] -= 0.02;
    return pos;
}

pot::EngineRequest cp2kRequest()
{
    pot::EngineRequest request;
    request.potential = "cp2k";
    if (const char* path = std::getenv("GPR_CP2K_ENGINE"))
        request.library = path;
    return request;
}

struct Point {
    int rc = -1;
    double energy = 0.0;
    std::vector<double> forces;
};

Point evaluate(const pot::EngineRequest& request)
{
    std::string err;
    pot::EngineBinding binding;
    auto engine = pot::openEngine(request, err, &binding);
    EXPECT_NE(engine, nullptr) << err;
    Point point;
    if (!engine) return point;
    EXPECT_EQ(binding.params_arm, "CP2KParams");
    const auto pos = diamondSi8();
    const std::vector<int> z(kAtoms, 14);
    const double box[9] = {kA, 0, 0, 0, kA, 0, 0, 0, kA};
    point.forces.assign(3 * kAtoms, 0.0);
    point.rc = engine->force(kAtoms, pos.data(), z.data(), box,
                             point.forces.data(), &point.energy, nullptr);
    return point;
}

void expectZeroNetForce(const Point& point)
{
    for (int k = 0; k < 3; ++k) {
        double total = 0.0;
        for (int i = 0; i < kAtoms; ++i)
            total += point.forces[3 * i + k];
        EXPECT_LT(std::abs(total), 1e-4) << "axis " << k;
    }
}

TEST(Cp2kEngine, ShimAndDataAreNamed)
{
    const bool shim = std::getenv("CP2KC_LIBRARY") != nullptr ||
                      std::getenv("RGPOT_CP2K_ENGINE") != nullptr;
    EXPECT_TRUE(shim) << "set CP2KC_LIBRARY to libcp2kc_rgpot.so";
    EXPECT_NE(std::getenv("CP2K_DATA_DIR"), nullptr)
        << "set CP2K_DATA_DIR to CP2K's data directory";
}

// rgpot's CP2KPot smoke settings, sent as a PotentialConfig: 300/40 Ry,
// restricted Kohn-Sham, EPS_SCF 1e-9 in 30-step OT cycles inside 10 outer
// cycles, EPS_DEFAULT 1e-14. CP2KPot called directly gives
// E = -846.6939956268 eV and F0 = (-0.514542, -0.291387, 0.171152) eV/A.
TEST(Cp2kEngine, SmokeDeckMatchesTheDirectFrontend)
{
    capnp::MallocMessageBuilder message;
    auto p = message.initRoot<::PotentialConfig>().initCp2k();
    p.setCutoffRy(300.0);
    p.setRelCutoffRy(40.0);
    p.setEpsScf(1.0e-9);
    p.setMaxScf(30);
    p.setOuterMaxScf(10);
    p.initExtraDftSections(1).set(
        0, "    &QS\n      EPS_DEFAULT 1.0E-14\n    &END QS");
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    auto request = cp2kRequest();
    request.potential_config.assign(bytes.begin(), bytes.end());
    const Point point = evaluate(request);
    ASSERT_EQ(point.rc, 0);
    std::printf("smoke deck: E = %.10f eV, F0 = (%.6f, %.6f, %.6f) eV/A\n",
                point.energy, point.forces[0], point.forces[1],
                point.forces[2]);
    EXPECT_NEAR(point.energy, -846.6939956268, 1e-6);
    EXPECT_NEAR(point.forces[0], -0.514542, 1e-5);
    EXPECT_NEAR(point.forces[1], -0.291387, 1e-5);
    EXPECT_NEAR(point.forces[2], 0.171152, 1e-5);
    expectZeroNetForce(point);
}

// The registry's own deck: 650/70 Ry, unrestricted Kohn-Sham, EPS_SCF 1e-9.
TEST(Cp2kEngine, DefaultDeckConverges)
{
    const Point point = evaluate(cp2kRequest());
    ASSERT_EQ(point.rc, 0);
    std::printf("default deck: E = %.10f eV, F0 = (%.6f, %.6f, %.6f) eV/A\n",
                point.energy, point.forces[0], point.forces[1],
                point.forces[2]);
    EXPECT_TRUE(std::isfinite(point.energy));
    EXPECT_GT(std::abs(point.forces[0]), 1e-2);
    expectZeroNetForce(point);
}

}  // namespace
