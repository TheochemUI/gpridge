// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ResolvedParams.h"

#include <Eigen/Core>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <toml++/toml.hpp>
#include <utility>

#include "../auxiliary/Sha256.h"
#include "../linalg/MpiContext.h"
#include "../potentials/RgpotFactory.h"
#include "gpr_resolved_schema.h"
#include "gpridge_version.h"

namespace gpr::cli {
namespace {

using Json = nlohmann::json;
constexpr auto format = "gpridge-resolved-params-1";

std::string requireText(const toml::node* node, const std::string& key)
{
    if (!node || !node->is_string())
        throw std::invalid_argument("missing or non-string field " + key);
    const auto& text = node->as_string()->get();
    if (text.find('\0') != std::string::npos)
        throw std::invalid_argument("embedded NUL in " + key);
    return text;
}

auto readMap(const toml::table& root, const std::string& name)
{
    const auto* table = root[name].as_table();
    if (!table) throw std::invalid_argument("missing table " + name);
    std::map<std::string, std::string> values;
    for (const auto& [key, value]: *table)
        values.emplace(key.str(), requireText(&value, name));
    return values;
}

toml::table stringTable(const std::map<std::string, std::string>& values)
{
    toml::table table;
    for (const auto& [key, value]: values)
        table.insert(key, value);
    return table;
}

// The schema covers strings, arrays of strings and tables of strings.
void validate(const toml::node& node, const Json& rule, const std::string& key)
{
    if (rule.contains("enum")) {
        const auto& allowed = rule.at("enum");
        const auto value = requireText(&node, key);
        if (!allowed.is_array() ||
            std::find(allowed.begin(), allowed.end(), value) == allowed.end())
            throw std::invalid_argument("invalid " + key);
        return;
    }
    const auto& type = rule.at("type");
    if (type == "string" && node.is_string()) return;
    if (type == "array" && node.is_array()) {
        for (const auto& arg: *node.as_array())
            validate(arg, rule.at("items"), key);
        return;
    }
    if (type != "object" || !node.is_table())
        throw std::invalid_argument("unexpected type for " + key);
    const auto& table = *node.as_table();
    if (rule.contains("required")) {
        for (const auto& item: rule.at("required")) {
            const auto name = item.get<std::string>();
            if (!table.contains(name))
                throw std::invalid_argument("missing " + name);
        }
    }
    const auto& extra = rule.at("additionalProperties");
    for (const auto& [field, value]: table) {
        const std::string name(field.str());
        if (rule.contains("properties") && rule.at("properties").contains(name))
            validate(value, rule.at("properties").at(name), name);
        else if (extra.is_object())
            validate(value, extra, key + "." + name);
        else if (extra != true)
            throw std::invalid_argument("unrecognised field " + name);
    }
}

ResolvedRun decode(const toml::table& root)
{
    if (requireText(root.get("format"), "format") != format)
        throw std::invalid_argument("unsupported resolved-parameter format");
    ResolvedRun run;
    run.command = requireText(root.get("command"), "command");
    run.seed = requireText(root.get("seed"), "seed");
    run.seed_origin = requireText(root.get("seed_origin"), "seed_origin");
    run.oracle_calls = requireText(root.get("oracle_calls"), "oracle_calls");
    const auto* args = root["argv"].as_array();
    if (!args || args->empty() ||
        args->size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("invalid argument list");
    for (const auto& arg: *args)
        run.argv.push_back(requireText(&arg, "argv"));
    if (run.argv.front().empty())
        throw std::invalid_argument("empty executable name");
    const auto parameters = readMap(root, "parameters");
    const auto origins = readMap(root, "origins");
    if (parameters.size() != origins.size())
        throw std::invalid_argument("inconsistent parameter origins");
    for (const auto& [key, value]: parameters) {
        const auto origin = origins.find(key);
        if (origin == origins.end())
            throw std::invalid_argument("invalid origin for " + key);
        run.fields.push_back({key, value, origin->second});
    }
    run.versions = readMap(root, "versions");
    run.digests = readMap(root, "digests");
    return run;
}

void replaceFile(const std::string& path, const std::string& body)
{
    // Exclusive creation keeps independent runs in one directory from
    // truncating each other's records. Publish only a fully closed file.
    std::string temp;
    std::FILE* file = nullptr;
    for (int i = 0; !file && i < 128; ++i) {
        temp = path + ".tmp." + std::to_string(i);
        file = std::fopen(temp.c_str(), "wbx");
        if (!file && errno != EEXIST) break;
    }
    if (!file) throw std::runtime_error("cannot create record beside " + path);
    const auto bytes = std::fwrite(body.data(), 1, body.size(), file);
    const int closed = std::fclose(file);
    if (bytes != body.size() || closed ||
        std::rename(temp.c_str(), path.c_str()) != 0) {
        std::remove(temp.c_str());
        throw std::runtime_error("cannot publish " + path);
    }
}

}  // namespace

void writeResolvedParams(const std::string& path, const ResolvedRun& run)
{
    toml::array args;
    for (const auto& arg: run.argv)
        args.push_back(arg);
    toml::table parameters, origins;
    for (const auto& field: run.fields) {
        if (!parameters.insert(field.key, field.value).second)
            throw std::invalid_argument("duplicate parameter " + field.key);
        origins.insert(field.key, field.origin);
    }
    toml::table record{{"format", format},
                       {"command", run.command},
                       {"argv", std::move(args)},
                       {"seed", run.seed},
                       {"seed_origin", run.seed_origin},
                       {"oracle_calls", run.oracle_calls},
                       {"parameters", std::move(parameters)},
                       {"origins", std::move(origins)},
                       {"versions", stringTable(run.versions)},
                       {"digests", stringTable(run.digests)}};
    std::ostringstream text;
    text << record << '\n';
    replaceFile(path, text.str());
}

ResolvedRun readResolvedParams(const std::string& path)
{
    const auto record = toml::parse_file(path);
    static const Json schema = Json::parse(GPRIDGE_RESOLVED_SCHEMA);
    validate(record, schema, "record");
    return decode(record);
}

bool validateResolvedParams(const std::string& record_path,
                            const std::string& schema_path, std::string& error)
{
    try {
        std::ifstream schema(schema_path);
        if (!schema) throw std::invalid_argument("cannot read " + schema_path);
        const auto record = toml::parse_file(record_path);
        validate(record, Json::parse(schema), "record");
        (void)decode(record);
        error.clear();
        return true;
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}

std::set<std::string> explicitFields(int argc, char** argv)
{
    static constexpr std::pair<const char*, const char*> flags[] = {
#include "FlagKeyMap.inc"
        {"--pos", "pos_file"},
        {"--orient", "orient_file"},
        {"--max-outer-iterations", "max_outer_iterations"},
    };
    std::set<std::string> supplied;
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--") break;
        if (!arg.starts_with("--")) continue;
        arg = arg.substr(0, arg.find('='));
        for (const auto& [flag, name]: flags)
            if (arg == flag) supplied.insert(name);
        arg.erase(0, 2);
        std::replace(arg.begin(), arg.end(), '-', '_');
        supplied.insert(arg);
    }
    return supplied;
}

std::vector<ResolvedField> resolveFields(
    const std::vector<std::string>& lines,
    const std::vector<std::string>& defaults,
    const std::set<std::string>& supplied, bool replay, bool preset)
{
    const std::set<std::string> baseline(defaults.begin(), defaults.end());
    std::vector<ResolvedField> fields;
    fields.reserve(lines.size());
    for (const auto& line: lines) {
        const auto eq = line.find('=');
        if (eq == std::string::npos)
            throw std::invalid_argument("expected a key=value parameter");
        const auto name = line.substr(0, eq);
        std::string origin = "default";
        if (replay)
            origin = "params";
        else if (supplied.contains(name))
            origin = name == "model_profile" ? "profile" : "cli";
        else if (!baseline.contains(line)) {
            if (preset)
                origin = "profile";
            else
                origin = supplied.contains("config_file") ? "config" : "cli";
        }
        fields.push_back({name, line.substr(eq + 1), std::move(origin)});
    }
    return fields;
}

void checkResidualMean(const std::string& spec, const std::string& oracle,
                       const std::function<bool()>& agrees)
{
    if (spec.empty()) return;
    const auto name = spec.substr(0, spec.find(':'));
    if (pot::canonicalRgpotName(name) != pot::canonicalRgpotName(oracle))
        return;
    // The probe costs one real evaluation. All ranks leave this check with
    // the same decision, even if the root could not initialise the engine.
    const auto world = linalg::MpiContext::activeWorld();
    int status = 0;
    std::exception_ptr failure;
    if (world.rank == 0) {
        try {
            status = agrees() ? 1 : 0;
        } catch (...) {
            failure = std::current_exception();
            status = -1;
        }
    }
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (world.is_distributed() &&
        MPI_Bcast(&status, 1, MPI_INT, 0, world.comm) != MPI_SUCCESS)
        throw std::runtime_error("cannot broadcast prior comparison");
#endif
    if (failure) std::rethrow_exception(failure);
    if (status < 0) throw std::runtime_error("prior comparison failed");
    if (status > 0)
        throw std::invalid_argument(
            "--gp-prior-mean-potential agrees with the oracle on the reactant");
}

DriverRecord::DriverRecord(const std::string& driver, int& argc, char**& argv)
{
    run_.command = driver;
    auto params = [](const std::string& arg) {
        return arg == "--params" || arg.starts_with("--params=");
    };
    if (argc > 1 && std::any_of(argv + 1, argv + argc, params)) {
        if (argc != 3 || std::string(argv[1]) != "--params")
            throw std::invalid_argument("--params FILE is the whole command");
        saved_ = readResolvedParams(argv[2]);
        if (saved_.command != driver)
            throw std::invalid_argument("expected a " + driver + " record");
        if (std::any_of(saved_.argv.begin() + 1, saved_.argv.end(), params))
            throw std::invalid_argument("nested --params in saved command");
        for (auto& arg: saved_.argv)
            pointers_.push_back(arg.data());
        argc = static_cast<int>(pointers_.size());
        pointers_.push_back(nullptr);
        argv = pointers_.data();
    }
    run_.argv.assign(argv, argv + argc);
}

void DriverRecord::prepare(const std::string& output,
                           std::vector<ResolvedField> fields,
                           const std::vector<std::string>& inputs, bool writer)
{
    if (!writer && !replaying()) return;
    std::sort(fields.begin(), fields.end(),
              [](const auto& a, const auto& b) { return a.key < b.key; });
    run_.fields = std::move(fields);
    run_.seed_origin = "default";
    for (const auto& field: run_.fields) {
        if (field.key == "seed") {
            run_.seed = field.value;
            run_.seed_origin = field.origin;
        }
    }
    for (const auto& path: inputs) {
        std::error_code ec;
        if (path.empty() || !std::filesystem::is_regular_file(path, ec))
            continue;
        const auto digest = sha256File(path);
        if (digest.empty()) {
            // Defer a writer error to the driver's normal I/O status path.
            error_ = "cannot hash " + path;
            continue;
        }
        run_.digests.emplace(path, digest);
    }
    if (replaying()) {
        if (saved_.digests != run_.digests)
            throw std::invalid_argument("input digest changed since recording");
        if (saved_.seed != run_.seed ||
            saved_.fields.size() != run_.fields.size())
            throw std::invalid_argument(
                "resolved seed or parameter set changed");
        for (std::size_t i = 0; i < run_.fields.size(); ++i) {
            const auto& field = run_.fields[i];
            if (field.key != saved_.fields[i].key ||
                field.value != saved_.fields[i].value)
                throw std::invalid_argument("resolved value changed for " +
                                            field.key);
        }
    }
    if (!writer) return;
    run_.versions = {{"gpridge", GPRIDGE_VERSION},
                     {"commit", GPRIDGE_GIT_COMMIT},
                     {"rgpot", GPRIDGE_RGPOT_VERSION},
                     {"eigen", std::to_string(EIGEN_WORLD_VERSION) + "." +
                                   std::to_string(EIGEN_MAJOR_VERSION) + "." +
                                   std::to_string(EIGEN_MINOR_VERSION)}};
    auto file = std::filesystem::path(output);
    destination_ = file.replace_extension(".resolved.toml").string();
}

bool DriverRecord::write(long oracle_calls) const
{
    if (destination_.empty()) return true;
    try {
        if (!error_.empty()) throw std::runtime_error(error_);
        auto completed = run_;
        completed.oracle_calls = std::to_string(oracle_calls);
        writeResolvedParams(destination_, completed);
        return true;
    } catch (const std::exception& error) {
        std::cerr << "resolved parameters: " << error.what() << '\n';
        return false;
    }
}

}  // namespace gpr::cli
