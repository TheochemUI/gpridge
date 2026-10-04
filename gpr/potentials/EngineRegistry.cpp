// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "EngineRegistry.h"

#include <cstdlib>

#include "gpr/auxiliary/MlflowFileStore.h"
#include "gpr/auxiliary/Sha256.h"
#include "gpr/StartupReport.h"

// The params messages come from rgpot's RPC schema, which a build without
// the RPC arm does not generate.
#if defined(USE_CAPNP) && __has_include("rgpot/rpc/Potentials.capnp.h")
#define GPR_ENGINE_REGISTRY_SCHEMA 1
#include <capnp/message.h>
#include <capnp/serialize.h>

#include "rgpot/rpc/Potentials.capnp.h"
#endif

namespace pot {

namespace {

enum class Arm { Uma, Metatomic, Builtin, None };

struct Entry {
    const char* name;
    Arm arm;
    const char* library;  ///< default library name; empty when none ships
    const char* builtin;  ///< BuiltinParams name for the Builtin arm
};

// One table: a --potential name, the params arm its engine reads, and the
// library that serves it. Analytic and compiled-in backends without a
// shipped engine library keep an empty name and need --potential-library.
constexpr Entry kTable[] = {
    {"uma", Arm::Uma, "libuma_engine.so", ""},
    {"omol", Arm::Uma, "libuma_engine.so", ""},
    {"metatomic", Arm::Metatomic, "libmetatomic_engine.so", ""},
    {"xtb", Arm::Builtin, "libxtb_engine.so", "xtb"},
    {"gfn2", Arm::Builtin, "libxtb_engine.so", "xtb"},
    {"gfnff", Arm::Builtin, "libxtb_engine.so", "gfnff"},
    {"lj", Arm::Builtin, "", "lj"},
    {"cuh2", Arm::Builtin, "", "cuh2"},
    {"mopac", Arm::Builtin, "", "mopac"},
};

const Entry* find(const std::string& name)
{
    for (const auto& entry: kTable) {
        if (name == entry.name) return &entry;
    }
    return nullptr;
}

std::string joinPath(const std::string& dir, const std::string& name)
{
    if (dir.empty()) return name;
    return dir.back() == '/' ? dir + name : dir + "/" + name;
}

#ifdef GPR_ENGINE_REGISTRY_SCHEMA
std::vector<unsigned char> serialize(capnp::MessageBuilder& message)
{
    const kj::Array<capnp::word> words = capnp::messageToFlatArray(message);
    const kj::ArrayPtr<const kj::byte> bytes = words.asBytes();
    return std::vector<unsigned char>(bytes.begin(), bytes.end());
}
#endif

}  // namespace

bool engineRegistryKnows(const std::string& potential)
{
    return find(potential) != nullptr;
}

bool resolveEngine(const EngineRequest& request, EngineBinding& binding,
                   std::string& err)
{
    const Entry* entry = find(request.potential);
    if (entry == nullptr) {
        err =
            "no engine is registered for potential '" + request.potential + "'";
        return false;
    }
    binding = {};
    binding.model_path = request.model_path;
    if (!request.library.empty()) {
        binding.library = request.library;
    } else if (entry->library[0] != '\0') {
        std::string dir = request.engine_dir;
        if (dir.empty()) {
            const char* env = std::getenv("RGPOT_ENGINE_PATH");
            if (env != nullptr) dir = env;
        }
        binding.library = joinPath(dir, entry->library);
    } else {
        err = "potential '" + request.potential +
              "' has no shipped engine library; pass --potential-library";
        return false;
    }
#ifdef GPR_ENGINE_REGISTRY_SCHEMA
    capnp::MallocMessageBuilder message;
    switch (entry->arm) {
        case Arm::Uma: {
            if (request.model_path.empty()) {
                err = "--model is required for '" + request.potential + "'";
                return false;
            }
            auto params = message.initRoot<::UmaParams>();
            params.setModelPath(request.model_path);
            params.setTaskName(request.task_name);
            params.setDevice(request.device);
            params.setCharge(request.charge);
            params.setSpin(request.spin);
            binding.params_arm = "UmaParams";
            break;
        }
        case Arm::Metatomic: {
            if (request.model_path.empty()) {
                err = "--model is required for '" + request.potential + "'";
                return false;
            }
            auto params = message.initRoot<::MetatomicParams>();
            params.setModelPath(request.model_path);
            params.setDevice(request.device);
            binding.params_arm = "MetatomicParams";
            break;
        }
        case Arm::Builtin: {
            auto params = message.initRoot<::BuiltinParams>();
            params.setName(entry->builtin);
            if (!request.library.empty()) params.setLibrary(request.library);
            binding.params_arm = "BuiltinParams";
            break;
        }
        case Arm::None:
            err = "potential '" + request.potential + "' has no params arm";
            return false;
    }
    binding.config = serialize(message);
    return true;
#else
    err =
        "the engine registry needs Cap'n Proto and the rgpot RPC arm "
        "(-Duse_capnp=true with an rgpot potential that enables it)";
    return false;
#endif
}

std::unique_ptr<EnginePotential> openEngine(const EngineRequest& request,
                                            std::string& err,
                                            EngineBinding* binding)
{
    EngineBinding local;
    EngineBinding& target = binding != nullptr ? *binding : local;
    if (!resolveEngine(request, target, err)) return nullptr;
    return EnginePotential::open(target.library, target.config, err);
}

EngineReport reportEngine(const EnginePotential& engine,
                          const EngineBinding& binding)
{
    EngineReport report;
    report.library = engine.library();
    report.resolved_path = engine.resolvedPath();
    report.params_arm = binding.params_arm;
    report.abi_version = engine.abiVersion();
    report.model_path = binding.model_path;
    if (!binding.model_path.empty()) {
        report.model_sha256 = gpr::sha256File(binding.model_path);
    }
    return report;
}

std::string formatEngineReport(const EngineReport& report)
{
    std::vector<gpr::startup::Field> fields = {
        {"library", report.resolved_path},
        {"abi", std::to_string(report.abi_version)},
        {"arm", report.params_arm}};
    if (!report.model_path.empty()) {
        fields.emplace_back("model", report.model_path);
        fields.emplace_back("sha256", report.model_sha256.empty()
                                          ? "unreadable"
                                          : report.model_sha256);
    }
    return gpr::startup::line("engine", fields);
}

bool recordEngineProvenance(const EngineReport& report)
{
    gpr::track::MlflowRun* run = gpr::track::activeRun();
    if (run == nullptr) return false;
    run->logParam("engine.library", report.resolved_path);
    run->logParam("engine.abi_version", static_cast<long>(report.abi_version));
    run->logParam("engine.params", report.params_arm);
    if (!report.model_path.empty()) {
        run->logParam("engine.model_path", report.model_path);
        run->logParam("engine.model_sha256", report.model_sha256);
    }
    run->flush();
    return true;
}

}  // namespace pot
