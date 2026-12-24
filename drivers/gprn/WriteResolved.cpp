// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <Eigen/Core>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "drivers/gprn/Gprn.h"
#include "gpr/auxiliary/Sha256.h"
#include "gpr/cli/ResolvedParams.h"
#include "gpr/cli/RgpotVersion.h"
#include "gpridge_version.h"

namespace gprn::driver {
namespace {

std::string resolvedPath(const char* output)
{
    const std::filesystem::path file =
        (output != nullptr && output[0] != '\0') ? output : "gpr_neb_out.h5";
    const std::filesystem::path name = file.stem().string() + ".resolved.toml";
    const auto directory = file.parent_path();
    if (directory.empty()) return name.string();
    return (directory / name).string();
}

void addDigest(gpr::cli::ResolvedRun& run, const char* path)
{
    if (path == nullptr || path[0] == '\0') return;
    const std::string digest = gpr::sha256File(path);
    if (!digest.empty()) run.digests.emplace(path, digest);
}

std::string fieldOrigin(const std::vector<gpr::cli::ResolvedField>& fields,
                        const std::string& key)
{
    for (const auto& field: fields)
        if (field.key == key) return field.origin;
    return "default";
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
    if (record.command != "gprn") {
        std::cerr << "Error: --params file is not a gprn record\n";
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
    gpr::cli::ResolvedRun run;
    run.command = "gprn";
    run.argv.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i)
        run.argv.emplace_back(argv[i]);
    run.fields = resolvedCliFields(cli, from_params);
    run.seed = std::to_string(cli.seed);
    run.seed_origin = fieldOrigin(run.fields, "seed");
    run.oracle_calls = oracle_calls;
    run.versions.emplace("gpridge", std::string(GPRIDGE_VERSION).empty()
                                        ? std::string()
                                        : GPRIDGE_VERSION);
    run.versions.emplace("eigen", std::to_string(EIGEN_WORLD_VERSION) + "." +
                                      std::to_string(EIGEN_MAJOR_VERSION) +
                                      "." +
                                      std::to_string(EIGEN_MINOR_VERSION));
    run.versions.emplace("rgpot", kRgpotWrapVersion);
    addDigest(run, cli.reactant_file);
    addDigest(run, cli.product_file);
    addDigest(run, cli.config_file);
    gpr::cli::writeResolvedParams(resolvedPath(cli.output), run);
}

}  // namespace gprn::driver
