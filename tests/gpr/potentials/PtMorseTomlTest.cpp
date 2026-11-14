// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// The OptBench Pt(111) runs hand gprn a potential.toml whose morse table is
// the published platinum Morse. Loading that file is the path that aborts
// in capnp's field lookup when PotentialConfig has no morse arm, before any
// force call. This test walks that load and then one force evaluation.

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "gpr/potentials/PotentialWrapper.h"
#include "gpr/potentials/RgpotFactory.h"
#include "managers/io/TomlConfigLoader.h"
#include "schema/params.capnp.h"

namespace {

// OptBench gpridge_band.write_inputs, byte for byte.
constexpr char kPlatinumToml[] =
    "[oracle]\npotential = \"morse\"\n"
    "[oracle.parameters.morse]\nde = 0.7102\na = 1.6047\nre = 2.897\n"
    "cutoff = 9.5\n";

std::string writeToml(const std::string& text)
{
    char tmpl[] = "/tmp/pt_morse_toml_XXXXXX";
    const int fd = mkstemp(tmpl);
    EXPECT_GE(fd, 0);
    if (fd >= 0) close(fd);
    std::ofstream out(tmpl);
    out << text;
    EXPECT_TRUE(out);
    return tmpl;
}

}  // namespace

TEST(PtMorseToml, LoadsThePublishedSectionAndEvaluatesOneForce)
{
    const std::string path = writeToml(kPlatinumToml);
    capnp::MallocMessageBuilder message;
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());

    const auto params =
        message.getRoot<gpr::schema::InputParameters>().asReader();
    ASSERT_EQ(std::string(params.getPotential().cStr()), "morse");
    ASSERT_TRUE(params.hasPotentialConfig());

    capnp::MallocMessageBuilder oracle;
    oracle.setRoot(params.getPotentialConfig());
    const auto words = capnp::messageToFlatArray(oracle);
    const auto bytes = words.asBytes();

    pot::RgpotRequest request;
    request.potential = params.getPotential().cStr();
    request.config.assign(bytes.begin(), bytes.end());
    auto potential = pot::PotentialWrapper::from_rgpot(
        pot::makeRgpotPotential(request));

    constexpr double de = 0.7102;
    constexpr double a = 1.6047;
    constexpr double re = 2.897;
    constexpr double cutoff = 9.5;
    constexpr double r = 3.1;
    const double positions[] = {0, 0, 0, r, 0, 0};
    const int species[] = {78, 78};
    const double cell[] = {20, 0, 0, 0, 20, 0, 0, 0, 20};
    double force[6]{};
    double energy = 0;
    double noise = -1;
    potential.force(2, positions, species, force, &energy, &noise, cell);

    const double t = std::exp(-a * (r - re));
    const double tc = std::exp(-a * (cutoff - re));
    const double expected_energy =
        de * ((1 - t) * (1 - t) - (1 - tc) * (1 - tc));
    const double expected_force = 2.0 * de * a * t * (1 - t);
    EXPECT_NEAR(energy, expected_energy, 2e-13);
    EXPECT_NEAR(force[0], expected_force, 2e-13);
    EXPECT_NEAR(force[3], -expected_force, 2e-13);
    EXPECT_DOUBLE_EQ(force[1], 0);
    EXPECT_DOUBLE_EQ(force[2], 0);
    EXPECT_DOUBLE_EQ(force[4], 0);
    EXPECT_DOUBLE_EQ(force[5], 0);
    EXPECT_DOUBLE_EQ(noise, 0);
}
