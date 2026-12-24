// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <Eigen/Core>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "drivers/gprd/Gprd.h"
#include "drivers/gprd/ResolvedRun.h"
#include "gpr/auxiliary/Sha256.h"
#include "gpr/cli/ResolvedParams.h"
#include "gpr/cli/RgpotVersion.h"
#include "gpridge_version.h"

namespace gprd::driver {
namespace {

bool argvHas(int argc, char** argv, const char* flag)
{
    for (int i = 1; i < argc; ++i)
        if (argv[i] != nullptr && std::string(argv[i]) == flag) return true;
    return false;
}

std::map<std::string, std::string> splitLines(
    const std::vector<std::string>& lines)
{
    std::map<std::string, std::string> fields;
    for (const std::string& line: lines) {
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        fields.emplace(line.substr(0, eq), line.substr(eq + 1));
    }
    return fields;
}

std::string resolvedPath(const CliArgs& cli)
{
    const std::filesystem::path pos = cli.pos_file.empty()
                                          ? std::filesystem::path("gprd.con")
                                          : std::filesystem::path(cli.pos_file);
    const std::filesystem::path name = pos.stem().string() + ".resolved.toml";
    const auto directory = pos.parent_path();
    if (directory.empty()) return name.string();
    return (directory / name).string();
}

void addDigest(gpr::cli::ResolvedRun& run, const std::string& path)
{
    if (path.empty()) return;
    const std::string digest = gpr::sha256File(path);
    if (!digest.empty()) run.digests.emplace(path, digest);
}

}  // namespace

bool adoptResolvedParams(int& argc, char**& argv,
                         std::vector<std::string>& storage,
                         std::vector<char*>& pointers)
{
    bool requested = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) != "--params") continue;
        requested = true;
        break;
    }
    if (!requested) return false;
    if (argc != 3) {
        std::cerr << "Error: --params FILE is the whole command\n";
        std::exit(1);
    }
    const gpr::cli::ResolvedRun record = gpr::cli::readResolvedParams(argv[2]);
    if (record.command != "gprd") {
        std::cerr << "Error: --params file is not a gprd record\n";
        std::exit(1);
    }
    for (const std::string& arg: record.argv) {
        if (arg == "--params") {
            std::cerr << "Error: a resolved command cannot contain --params\n";
            std::exit(1);
        }
    }
    storage = record.argv;
    pointers.clear();
    pointers.reserve(storage.size());
    for (std::string& arg: storage)
        pointers.push_back(arg.data());
    argc = static_cast<int>(pointers.size());
    argv = pointers.data();
    return true;
}

void writeResolvedRun(const CliArgs& cli, int argc, char** argv,
                      bool from_params, const std::string& oracle_calls)
{
    const CliArgs defaults;
    const auto values = splitLines(cliArgLines(cli));
    const auto baseline = splitLines(cliArgLines(defaults));
    gpr::cli::ResolvedRun run;
    run.command = "gprd";
    for (int i = 0; i < argc; ++i)
        run.argv.emplace_back(argv[i]);
    const bool config = argvHas(argc, argv, "--config");
    const bool profile = argvHas(argc, argv, "--gp-model-profile");
    for (const auto& entry: values) {
        gpr::cli::ResolvedField field;
        field.key = entry.first;
        field.value = entry.second;
        const auto base = baseline.find(entry.first);
        const bool differs =
            base != baseline.end() && base->second != entry.second;
        if (from_params)
            field.origin = "params";
        else if (entry.first == "model_profile" && profile)
            field.origin = "profile";
        else if (!differs)
            field.origin = "default";
        else if (config)
            field.origin = "config";
        else
            field.origin = "cli";
        run.fields.push_back(std::move(field));
    }
    // gprd has no random-number seed. The field stays empty.
    run.seed.clear();
    run.seed_origin = "default";
    run.oracle_calls = oracle_calls;
    run.versions.emplace("gpridge", GPRIDGE_VERSION);
    run.versions.emplace("eigen", std::to_string(EIGEN_WORLD_VERSION) + "." +
                                      std::to_string(EIGEN_MAJOR_VERSION) +
                                      "." +
                                      std::to_string(EIGEN_MINOR_VERSION));
    run.versions.emplace("rgpot", kRgpotWrapVersion);
    addDigest(run, cli.pos_file);
    addDigest(run, cli.config_file);
    addDigest(run, cli.orient_file);
    gpr::cli::writeResolvedParams(resolvedPath(cli), run);
}

}  // namespace gprd::driver
