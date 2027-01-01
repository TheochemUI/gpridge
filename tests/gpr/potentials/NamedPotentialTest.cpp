// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A potential selected by a name and key=value text: how the text is read,
// which route the selection takes, and what each refusal says.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include "gpr/potentials/EngineRegistry.h"
#include "gpr/potentials/NamedPotential.h"
#include "gpr/potentials/ParameterText.h"
#include "gpr/potentials/RgpotFactory.h"

namespace {

using Parameters = std::map<std::string, std::string>;

/// The message of the std::invalid_argument that @p act throws.
template <typename Act>
std::string refusal(Act act)
{
    try {
        act();
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    ADD_FAILURE() << "nothing was refused";
    return {};
}

void expectNames(const std::string& message, const std::string& part)
{
    EXPECT_NE(message.find(part), std::string::npos)
        << "'" << part << "' is missing in: " << message;
}

/// A file with the configuration message of the harmonic test engine: one
/// native double, the spring constant.
class SpringFile {
public:
    explicit SpringFile(double k)
    {
        const auto* info =
            ::testing::UnitTest::GetInstance()->current_test_info();
        path_ = std::filesystem::path(::testing::TempDir()) /
                (std::string("gpridge-spring-") + info->name() + ".bin");
        std::ofstream out(path_, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&k), sizeof k);
    }
    ~SpringFile()
    {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
    SpringFile(const SpringFile&) = delete;
    SpringFile& operator=(const SpringFile&) = delete;
    std::string path() const
    {
        return path_.string();
    }

private:
    std::filesystem::path path_;
};

std::string harmonicLibrary()
{
    const char* path = std::getenv("GPR_FAKE_ENGINE_LIBRARY");
    return path != nullptr ? path : "";
}

struct Evaluation {
    double energy = 0;
    double force[6]{};
};

Evaluation evaluatePair(pot::PotentialWrapper& potential, double r)
{
    const double positions[] = {0, 0, 0, r, 0, 0};
    const int species[] = {18, 18};
    const double cell[] = {40, 0, 0, 0, 40, 0, 0, 0, 40};
    Evaluation result;
    potential.force(2, positions, species, result.force, &result.energy,
                    nullptr, cell);
    return result;
}

TEST(ParameterText, NumbersAreReadWhole)
{
    EXPECT_EQ(pot::parameterFromText<double>("x", "0.1"), 0.1);
    EXPECT_EQ(pot::parameterFromText<double>("x", "-2.5e-3"), -2.5e-3);
    EXPECT_EQ(pot::parameterFromText<int>("n", "-7"), -7);
    EXPECT_EQ(pot::parameterFromText<int>("n", "2147483647"), 2147483647);
    for (const char* text: {"", "1.5", "0x10", "2147483648", "99999999999",
                            " 3", "3 ", "3a", "three"}) {
        SCOPED_TRACE(text);
        expectNames(refusal([&] { pot::parameterFromText<int>("n", text); }),
                    "'n'");
    }
    for (const char* text:
         {"", " 2", "2 ", "2a", "1,5", "nan", "inf", "1e999", "e5"}) {
        SCOPED_TRACE(text);
        expectNames(refusal([&] { pot::parameterFromText<double>("x", text); }),
                    "'x'");
    }
}

TEST(ParameterText, SwitchesTakeTheUsualWords)
{
    for (const char* text: {"true", "yes", "on", "1"})
        EXPECT_TRUE(pot::parameterFromText<bool>("b", text)) << text;
    for (const char* text: {"false", "no", "off", "0"})
        EXPECT_FALSE(pot::parameterFromText<bool>("b", text)) << text;
    for (const char* text: {"", "2", "True", "true "})
        expectNames(refusal([&] { pot::parameterFromText<bool>("b", text); }),
                    "'b'");
}

TEST(PotentialParameters, PairsAreSeparatedBySpaceCommaOrSemicolon)
{
    const Parameters expected{{"u0", "0.5"}, {"psi", "2.4"}, {"cutoff", "9"}};
    for (const char* text:
         {"u0=0.5 psi=2.4 cutoff=9", "u0=0.5,psi=2.4,cutoff=9",
          "u0=0.5;psi=2.4;cutoff=9", "  u0=0.5\t,psi=2.4 ;\n cutoff=9, "})
        EXPECT_EQ(pot::parsePotentialParameters(text), expected) << text;
    EXPECT_TRUE(pot::parsePotentialParameters("").empty());
    EXPECT_TRUE(pot::parsePotentialParameters(" ,; \n").empty());
    // Only the first equals sign separates.
    EXPECT_EQ(pot::parsePotentialParameters("keywords=a=b"),
              (Parameters{{"keywords", "a=b"}}));
}

TEST(PotentialParameters, AQuotedValueMayHoldSeparators)
{
    EXPECT_EQ(pot::parsePotentialParameters(
                  "model_path=\"/data/my model, v2.pt\" device=\"cpu\""),
              (Parameters{{"model_path", "/data/my model, v2.pt"},
                          {"device", "cpu"}}));
}

TEST(PotentialParameters, AMalformedPairIsQuotedInTheRefusal)
{
    const Parameters refused{
        {"u0", "'u0'"},
        {"=1", "'=1'"},
        {"u0=", "'u0='"},
        {"u0= 1", "'u0='"},
        {"u0 =1", "'u0'"},
        {"u0=1 u0=2", "'u0=2'"},
        {"model_path=\"/data", "'model_path=\"/data'"},
        {"model_path=\"\"", "'model_path=\"\"'"},
        {"model_path=\"/data\"x", "'model_path=\"/data\"x'"},
    };
    for (const auto& [text, quoted]: refused) {
        SCOPED_TRACE(text);
        expectNames(refusal([&] { pot::parsePotentialParameters(text); }),
                    quoted);
    }
}

TEST(NamedPotential, ACompiledBackendTakesItsParameters)
{
    // Morse pair at its minimum r = re: the force vanishes and the energy is
    // -De (1 - exp(-a (cutoff - re)))^2 with the shift at the cutoff.
    auto potential = pot::makeNamedPotential(
        {"morse",
         {{"De", "2"}, {"a", "1.5"}, {"re", "1.25"}, {"cutoff", "8"}}});
    const auto bottom = evaluatePair(potential, 1.25);
    const double wall = 1 - std::exp(-1.5 * (8 - 1.25));
    constexpr double eps = std::numeric_limits<double>::epsilon();
    EXPECT_NEAR(bottom.energy, -2 * wall * wall, 64 * eps * 2);
    EXPECT_NEAR(bottom.force[3], 0, 64 * eps * 2 * 2 * 1.5);

    auto direct =
        pot::makeNamedPotential({"lj", {{"oracle", "direct"}, {"u0", "3"}}});
    // At r = 2^(1/6) psi the bare pair energy is -u0; the compiled cutoff of
    // 15 psi shifts it by 4 u0 c (1 - c) with c = 15^-6.
    const double c = std::pow(15.0, -6);
    EXPECT_NEAR(evaluatePair(direct, std::pow(2.0, 1.0 / 6)).energy,
                -3 + 12 * c * (1 - c), 64 * eps * 3 * 3);
}

TEST(NamedPotential, AnEngineLibraryReadsItsParameterFile)
{
    ASSERT_FALSE(harmonicLibrary().empty());
    const SpringFile spring(2.5);
    auto potential = pot::makeNamedPotential(
        {"harmonic",
         {{"library", harmonicLibrary()}, {"params_path", spring.path()}}});
    const auto result = evaluatePair(potential, 1.5);
    EXPECT_DOUBLE_EQ(result.energy, 0.5 * 2.5 * 1.5 * 1.5);
    EXPECT_DOUBLE_EQ(result.force[3], -2.5 * 1.5);
}

TEST(NamedPotential, AnEngineThatDoesNotOpenIsUnavailable)
{
    const SpringFile spring(1.0);
    const std::string missing = "/nonexistent/libharmonic_engine.so";
    for (const Parameters& parameters:
         {Parameters{{"library", missing}, {"params_path", spring.path()}},
          Parameters{{"library", harmonicLibrary()},
                     {"params_path", "/nonexistent/spring.bin"}}}) {
        try {
            pot::makeNamedPotential({"harmonic", parameters});
            ADD_FAILURE() << "an engine opened";
        } catch (const pot::PotentialUnavailable& error) {
            expectNames(error.what(), "harmonic");
            expectNames(error.what(), "/nonexistent/");
        }
    }
}

TEST(NamedPotential, ARefusedSelectionSaysWhatItNeeds)
{
    const auto refused = [](const std::string& name, Parameters parameters) {
        return refusal([&] {
            pot::makeNamedPotential({name, std::move(parameters)});
        });
    };
    expectNames(refused("no-such-potential", {}), "'no-such-potential'");
    expectNames(refused("", {}), "''");
    expectNames(refused("lj", {{"epsilon", "1"}}), "cutoff, psi, u0");
    expectNames(refused("lj", {{"oracle", "remote"}}), "'remote'");
    // The engine route owns none of the constructor values of the backend.
    expectNames(refused("lj", {{"library", "/engines/liblj.so"}, {"u0", "1"}}),
                "'u0'");
    // The direct route opens no engine library.
    expectNames(refused("lj", {{"oracle", "direct"}, {"library", "/x.so"}}),
                "'library'");
    expectNames(refused("harmonic", {{"library", "/x.so"}}), "params_path");
    expectNames(refused("harmonic", {{"params_path", "/x.bin"}}), "library");
}

TEST(EngineSettings, ReachTheRequestOfTheirEngine)
{
    const auto uma = pot::engineRequestFromSettings(
        "uma", {{"model_path", "/models/uma.pt2"},
                {"task_name", "oc20"},
                {"device", "cuda:1"},
                {"charge", "-1"},
                {"spin", "2"},
                {"engine_dir", "/engines"}});
    EXPECT_EQ(uma.potential, "uma");
    EXPECT_EQ(uma.model_path, "/models/uma.pt2");
    EXPECT_EQ(uma.task_name, "oc20");
    EXPECT_EQ(uma.device, "cuda:1");
    EXPECT_EQ(uma.charge, -1);
    EXPECT_EQ(uma.spin, 2);
    EXPECT_EQ(uma.engine_dir, "/engines");

    const auto cp2k =
        pot::engineRequestFromSettings("cp2k", {{"cp2k_eps_scf", "2e-7"},
                                                {"cp2k_max_scf", "31"},
                                                {"cp2k_outer_max_scf", "0"}});
    EXPECT_EQ(cp2k.cp2k_eps_scf, 2e-7);
    EXPECT_EQ(cp2k.cp2k_max_scf, 31);
    EXPECT_EQ(cp2k.cp2k_outer_max_scf, 0);

    const auto cpmd = pot::engineRequestFromSettings(
        "cpmd",
        {{"cpmd_scf_max_iter", "77"}, {"cpmd_scf_convergence", "3e-6"}});
    EXPECT_EQ(cpmd.cpmd_scf_max_iter, 77);
    EXPECT_EQ(cpmd.cpmd_scf_convergence, 3e-6);

    const auto lammps = pot::engineRequestFromSettings(
        "lammps", {{"lammps_params", "/decks/cu.params"}});
    EXPECT_EQ(lammps.lammps_params_path, "/decks/cu.params");
}

TEST(EngineSettings, AParameterFileReplacesTheSettingsOfTheEngine)
{
    const auto request = pot::engineRequestFromSettings(
        "uma", {{"params_path", "/decks/uma.bin"}, {"device", "cuda"}});
    EXPECT_EQ(request.params_path, "/decks/uma.bin");
    EXPECT_EQ(request.device, "cuda");
    expectNames(refusal([] {
                    pot::engineRequestFromSettings(
                        "uma", {{"params_path", "/decks/uma.bin"},
                                {"model_path", "/models/uma.pt2"}});
                }),
                "'model_path'");
}

TEST(EngineSettings, RefusalsNameTheKey)
{
    const auto refused = [](const std::string& name, const Parameters& given) {
        return refusal([&] { pot::engineRequestFromSettings(name, given); });
    };
    expectNames(refused("uma", {{"model", "/models/uma.pt2"}}), "'model'");
    expectNames(refused("uma", {}), "model_path");
    expectNames(refused("metatomic", {}), "model_path");
    expectNames(refused("lammps", {}), "lammps_params");
    expectNames(refused("uma", {{"model_path", "m"}, {"spin", "0"}}), "spin");
    expectNames(refused("uma", {{"model_path", "m"}, {"charge", "one"}}),
                "'charge'");
    expectNames(refused("cp2k", {{"cp2k_max_scf", "0"}}), "cp2k_max_scf");
    expectNames(refused("cp2k", {{"cp2k_outer_max_scf", "-1"}}),
                "cp2k_outer_max_scf");
    expectNames(refused("cpmd", {{"cpmd_scf_convergence", "0"}}),
                "cpmd_scf_convergence");
    // The table lists lj without an engine library of its own.
    expectNames(refused("lj", {}), "library");
}

}  // namespace
