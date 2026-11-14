// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The TOML loader is gpridge's public path onto rgpot's PotentialConfig.
// Each arm is named, and rgpot reports the arm it receives by that name.
// A raw discriminant, or a schema that stores morse in the xtb slot, makes
// rgpot name a different arm. The xtb, tblite, uma and lj enumerants are
// absent from a schema that only has morse in that slot, so this file
// does not compile there.

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <iterator>

#include "gpr/potentials/RgpotFactory.h"
#include "managers/io/TomlConfigLoader.h"
#include "rgpot/Morse/MorsePot.hpp"
#include "rgpot/rpc/MorseConfigure.hpp"
#include "rgpot/rpc/PotentialConfigArm.hpp"
#include "rgpot/rpc/Potentials.capnp.h"
#include "schema/params.capnp.h"

namespace {

std::string writeToml(std::string_view text)
{
    char tmpl[] = "/tmp/potential_config_ordinal_XXXXXX";
    const int fd = mkstemp(tmpl);
    EXPECT_GE(fd, 0);
    if (fd >= 0) close(fd);
    std::ofstream out(tmpl);
    out << text;
    EXPECT_TRUE(out);
    return tmpl;
}

struct Arm {
    const char* name;
    const char* toml;
    ::PotentialConfig::Which which;
};

// The morse table is the deposited platinum potential.toml. The other
// tables name one field of that arm so the loader selects it.
constexpr Arm kArms[] = {
    {"morse",
     "[oracle]\npotential = \"morse\"\n"
     "[oracle.parameters.morse]\nde = 0.7102\na = 1.6047\nre = 2.897\n"
     "cutoff = 9.5\n",
     ::PotentialConfig::MORSE},
    {"xtb",
     "[oracle]\npotential = \"xtb\"\n"
     "[oracle.parameters.xtb]\nmethod = \"gfn2\"\n",
     ::PotentialConfig::XTB},
    {"tblite",
     "[oracle]\npotential = \"tblite\"\n"
     "[oracle.parameters.tblite]\nmethod = \"gfn2\"\n",
     ::PotentialConfig::TBLITE},
    {"uma",
     "[oracle]\npotential = \"uma\"\n"
     "[oracle.parameters.uma]\ntask_name = \"omol\"\n",
     ::PotentialConfig::UMA},
    {"lj",
     "[oracle]\npotential = \"lj\"\n"
     "[oracle.parameters.lj]\nu0 = 1.0\n",
     ::PotentialConfig::LJ},
};

::PotentialConfig::Reader loadArm(const Arm& arm,
                                  capnp::MallocMessageBuilder& message)
{
    const std::string path = writeToml(arm.toml);
    gpr::io::loadInputParametersFromToml(path, message);
    std::remove(path.c_str());
    auto params = message.getRoot<gpr::schema::InputParameters>();
    EXPECT_EQ(std::string(params.getPotential().cStr()), arm.name);
    EXPECT_TRUE(params.hasPotentialConfig());
    return params.getPotentialConfig();
}

}  // namespace

TEST(PotentialConfigOrdinal, PublicPathReachesTheNamedRgpotArm)
{
    std::vector<::PotentialConfig::Which> received;
    received.reserve(std::size(kArms));
    for (const Arm& arm: kArms) {
        capnp::MallocMessageBuilder message;
        const auto config = loadArm(arm, message);
        EXPECT_EQ(rgpot::rpc::potentialConfigArm(config), arm.name) << arm.name;
        EXPECT_EQ(config.which(), arm.which) << arm.name;
        received.push_back(config.which());
    }
    for (std::size_t i = 0; i < received.size(); ++i) {
        for (std::size_t j = i + 1; j < received.size(); ++j) {
            EXPECT_NE(received[i], received[j]);
        }
    }
}

const Arm& armNamed(const char* name)
{
    for (const Arm& arm: kArms) {
        if (std::string_view(arm.name) == name) return arm;
    }
    ADD_FAILURE() << name;
    return kArms[0];
}

TEST(PotentialConfigOrdinal, MorseConfigIsReceivedByTheMorseBackend)
{
    capnp::MallocMessageBuilder message;
    const auto config = loadArm(armNamed("morse"), message);
    ASSERT_EQ(config.which(), ::PotentialConfig::MORSE);
    ASSERT_EQ(rgpot::rpc::potentialConfigArm(config), "morse");

    const rgpot::MorsePot current;
    const auto applied = rgpot::rpc::configureMorse(config, current);
    ASSERT_TRUE(applied.ok) << applied.message;
    ASSERT_NE(applied.replacement, nullptr);
    EXPECT_EQ(applied.replacement->get_type(), rgpot::PotType::Morse);

    capnp::MallocMessageBuilder oracle;
    oracle.setRoot(config);
    const auto words = capnp::messageToFlatArray(oracle);
    const auto bytes = words.asBytes();
    pot::RgpotRequest request;
    request.potential = "morse";
    request.config.assign(bytes.begin(), bytes.end());
    const auto potential = pot::makeRgpotPotential(request);
    ASSERT_NE(potential, nullptr);
    EXPECT_EQ(potential->get_type(), rgpot::PotType::Morse);
}

TEST(PotentialConfigOrdinal, LennardJonesConfigIsReceivedByTheLjBackend)
{
    capnp::MallocMessageBuilder message;
    const auto config = loadArm(armNamed("lj"), message);
    ASSERT_EQ(config.which(), ::PotentialConfig::LJ);
    ASSERT_EQ(rgpot::rpc::potentialConfigArm(config), "lj");

    capnp::MallocMessageBuilder oracle;
    oracle.setRoot(config);
    const auto words = capnp::messageToFlatArray(oracle);
    const auto bytes = words.asBytes();
    pot::RgpotRequest request;
    request.potential = "lj";
    request.config.assign(bytes.begin(), bytes.end());
    const auto potential = pot::makeRgpotPotential(request);
    ASSERT_NE(potential, nullptr);
    EXPECT_EQ(potential->get_type(), rgpot::PotType::LJ);
}
