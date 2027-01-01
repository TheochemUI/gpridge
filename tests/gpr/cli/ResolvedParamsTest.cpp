// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>
#include <sys/wait.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../../gpr/cli/ResolvedParams.h"
#include "../../support/TemporaryDirectory.h"

namespace {

std::string readFile(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

std::filesystem::path sourceRoot()
{
    const char* root = std::getenv("GPR_TEST_SOURCE_ROOT");
    EXPECT_NE(root, nullptr);
    return root == nullptr ? std::filesystem::path()
                           : std::filesystem::path(root);
}

}  // namespace

TEST(ResolvedParams, RoundTripMatchesTheSchema)
{
    const gpr_test::TemporaryDirectory scratch("gpridge-resolved-params");
    const auto& directory = scratch.path();
    const auto path = directory / "record.toml";
    gpr::cli::ResolvedRun run;
    run.command = "gprn";
    run.argv = {"gprn", "--seed", "7"};
    run.fields.push_back({"seed", "7", "cli"});
    run.fields.push_back({"n_images", "8", "default"});
    run.versions.emplace("gpridge", "0");
    run.digests.emplace("reactant.con", "abc");
    run.seed = "7";
    run.seed_origin = "cli";
    run.oracle_calls = "0";
    gpr::cli::writeResolvedParams(path.string(), run);

    const gpr::cli::ResolvedRun loaded =
        gpr::cli::readResolvedParams(path.string());
    EXPECT_EQ(loaded.command, run.command);
    EXPECT_EQ(loaded.argv, run.argv);
    ASSERT_EQ(loaded.fields.size(), run.fields.size());
    EXPECT_EQ(loaded.fields[0].key, "n_images");
    EXPECT_EQ(loaded.fields[0].origin, "default");
    EXPECT_EQ(loaded.seed, "7");
    EXPECT_EQ(loaded.oracle_calls, "0");
    EXPECT_EQ(loaded.versions.at("gpridge"), "0");
    EXPECT_EQ(loaded.digests.at("reactant.con"), "abc");

    std::string error;
    const auto schema = sourceRoot() / "schema" / "resolved_params.schema.json";
    EXPECT_TRUE(
        gpr::cli::validateResolvedParams(path.string(), schema.string(), error))
        << error;

    run.fields.push_back({"mode", "row\twith \"quotes\"\\path", "profile"});
    gpr::cli::writeResolvedParams(path.string(), run);
    const auto escaped = gpr::cli::readResolvedParams(path.string());
    EXPECT_EQ(escaped.fields.front().value, run.fields.back().value);
    run.fields.push_back({"extra", "1", "guess"});
    const auto rejected = directory / "rejected.toml";
    gpr::cli::writeResolvedParams(rejected.string(), run);
    EXPECT_FALSE(gpr::cli::validateResolvedParams(rejected.string(),
                                                  schema.string(), error));
    EXPECT_NE(error.find("origin"), std::string::npos) << error;
    EXPECT_THROW(gpr::cli::readResolvedParams(rejected.string()),
                 std::invalid_argument);
    run.fields.pop_back();
    run.argv.clear();
    gpr::cli::writeResolvedParams(rejected.string(), run);
    EXPECT_THROW(gpr::cli::readResolvedParams(rejected.string()),
                 std::invalid_argument);
}

TEST(ResolvedParams, ParamsReplayRepeatsTheSetupBand)
{
    const char* binary = std::getenv("GPRN_BIN");
    ASSERT_NE(binary, nullptr);
    const auto root = sourceRoot();
    const gpr_test::TemporaryDirectory scratch("gpridge-resolved-replay");
    const auto& directory = scratch.path();
    const auto band = directory / "band.con";
    const auto saved = directory / "band.saved.con";
    const auto output = directory / "gpr_neb_out.h5";
    const auto record = directory / "gpr_neb_out.resolved.toml";
    std::ostringstream command;
    command << '"' << binary << '"' << " --reactant \""
            << (root / "examples/lj-pentamer/reactant.con") << "\" --product \""
            << (root / "examples/lj-pentamer/product.con")
            << "\" --potential lj --nimages 5 --max-iterations 0 --seed 7"
            << " --nebmode standard --idpp true --gp-observation-archive off"
            << " --write-con \"" << band << "\" --output \"" << output << '"';
    const int first = std::system(command.str().c_str());
    ASSERT_TRUE(WIFEXITED(first));
    ASSERT_EQ(WEXITSTATUS(first), 0) << command.str();
    ASSERT_TRUE(std::filesystem::exists(band));
    ASSERT_TRUE(std::filesystem::exists(record));
    std::filesystem::copy_file(
        band, saved, std::filesystem::copy_options::overwrite_existing);

    std::string error;
    const auto schema = root / "schema" / "resolved_params.schema.json";
    EXPECT_TRUE(gpr::cli::validateResolvedParams(record.string(),
                                                 schema.string(), error))
        << error;
    const gpr::cli::ResolvedRun loaded =
        gpr::cli::readResolvedParams(record.string());
    EXPECT_EQ(loaded.command, "gprn");
    EXPECT_EQ(loaded.seed, "7");
    EXPECT_EQ(loaded.seed_origin, "cli");
    bool saw_prior = false;
    bool saw_archive = false;
    for (const auto& field: loaded.fields) {
        if (field.key == "gp_prior_mean_potential") {
            saw_prior = true;
            EXPECT_EQ(field.value, "");
            EXPECT_EQ(field.origin, "default");
        }
        if (field.key == "gp_observation_archive") {
            saw_archive = true;
            EXPECT_EQ(field.value, "off");
            EXPECT_EQ(field.origin, "cli");
        }
        if (field.key == "n_images") {
            EXPECT_EQ(field.value, "5");
            EXPECT_EQ(field.origin, "cli");
        }
    }
    EXPECT_TRUE(saw_prior);
    EXPECT_TRUE(saw_archive);

    std::ostringstream replay;
    replay << '"' << binary << '"' << " --params \"" << record << '"';
    const int second = std::system(replay.str().c_str());
    ASSERT_TRUE(WIFEXITED(second));
    ASSERT_EQ(WEXITSTATUS(second), 0) << replay.str();
    EXPECT_EQ(readFile(band), readFile(saved));
    ASSERT_TRUE(loaded.versions.contains("rgpot"));
    EXPECT_FALSE(loaded.versions.at("rgpot").empty());
    EXPECT_NE(loaded.versions.at("rgpot"), "undefined");
    ASSERT_FALSE(loaded.digests.empty());
    auto changed = loaded;
    changed.digests.begin()->second = std::string(64, '0');
    gpr::cli::writeResolvedParams(record.string(), changed);
    const int wrong_input = std::system(replay.str().c_str());
    ASSERT_TRUE(WIFEXITED(wrong_input));
    EXPECT_NE(WEXITSTATUS(wrong_input), 0);
    EXPECT_EQ(readFile(band), readFile(saved));
    changed = loaded;
    changed.fields.front().value += "-edited";
    gpr::cli::writeResolvedParams(record.string(), changed);
    const int wrong_setting = std::system(replay.str().c_str());
    ASSERT_TRUE(WIFEXITED(wrong_setting));
    EXPECT_NE(WEXITSTATUS(wrong_setting), 0);
    EXPECT_EQ(readFile(band), readFile(saved));
}
