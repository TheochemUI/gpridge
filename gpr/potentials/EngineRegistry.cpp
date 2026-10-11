// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "EngineRegistry.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

#include "AotiPackageIsa.h"

#include "gpr/StartupReport.h"
#include "gpr/auxiliary/MlflowFileStore.h"
#include "gpr/auxiliary/Sha256.h"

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

enum class Arm { Uma, Metatomic, Cpmd, Builtin, None };

struct Entry {
    const char* name;
    Arm arm;
    const char* library;  ///< default library name; empty when none ships
    const char* builtin;  ///< BuiltinParams name for the Builtin arm
    bool generic;         ///< the engine loads through the generic table
    const char* subdir;   ///< the engine's directory in the rgpot build tree
};

// One table: a --potential name, the params arm its engine reads, and the
// library that serves it. Analytic and compiled-in backends without a
// shipped engine library keep an empty name and need --potential-library.
constexpr Entry kTable[] = {
    {"uma", Arm::Uma, "libuma_engine.so", "", true, "UmaPot"},
    {"omol", Arm::Uma, "libuma_engine.so", "", true, "UmaPot"},
    // The deck is BLYP at 70 Ry. Silicon's channel is LMAX=D and LOC=D,
    // nitrogen's is LMAX=P and LOC=P, both Kleinman-Bylander.
    {"cpmd", Arm::Cpmd, "libcpmd_engine.so", "", true, "CPMDPot"},
    {"metatomic", Arm::Metatomic, "libmetatomic_engine.so", "", false,
     "MetatomicPot"},
    {"xtb", Arm::Builtin, "libxtb_engine.so", "xtb", false, "XTBPot"},
    {"gfn2", Arm::Builtin, "libxtb_engine.so", "xtb", false, "XTBPot"},
    {"gfnff", Arm::Builtin, "libxtb_engine.so", "gfnff", false, "XTBPot"},
    {"lj", Arm::Builtin, "", "lj", false, ""},
    {"cuh2", Arm::Builtin, "", "cuh2", false, ""},
    {"mopac", Arm::Builtin, "", "mopac", false, ""},
};

const Entry* find(const std::string& name)
{
    for (const auto& entry: kTable) {
        if (name == entry.name) return &entry;
    }
    return nullptr;
}

std::string executableDirectory()
{
    std::error_code ec;
    const auto path = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::string() : path.parent_path().string();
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

bool engineIsGeneric(const std::string& potential)
{
    const Entry* entry = find(potential);
    return entry != nullptr && entry->generic;
}

OraclePathChoice selectOraclePath(const std::string& requested,
                                  const std::string& potential)
{
    if (requested == "direct") return {false, "--oracle-path direct"};
    if (requested == "engine") return {true, "--oracle-path engine"};
#ifdef USE_CAPNP
    if (engineIsGeneric(potential)) {
        return {true, "default: " + potential + " has a generic engine"};
    }
    return {false, "default: " + potential + " has no generic engine"};
#else
    (void)potential;
    return {false, "default: this binary has no Cap'n Proto"};
#endif
}

std::string formatOraclePath(const OraclePathChoice& choice,
                             const std::string& potential)
{
    return gpr::startup::line("oracle",
                              {{"path", choice.engine ? "engine" : "direct"},
                               {"potential", potential},
                               {"reason", "\"" + choice.reason + "\""}});
}

bool recordOraclePath(const OraclePathChoice& choice)
{
    gpr::track::MlflowRun* run = gpr::track::activeRun();
    if (run == nullptr) return false;
    run->logParam("oracle.path", choice.engine ? "engine" : "direct");
    run->flush();
    return true;
}

std::vector<std::string> engineSearchDirectories(const EngineRequest& request,
                                                 const std::string& potential)
{
    std::vector<std::string> dirs;
    auto add = [&dirs](const std::string& dir) {
        if (dir.empty()) return;
        if (std::find(dirs.begin(), dirs.end(), dir) == dirs.end())
            dirs.push_back(dir);
    };
    add(request.engine_dir);
    if (const char* env = std::getenv("RGPOT_ENGINE_PATH")) {
        std::string list = env;
        std::size_t start = 0;
        while (start <= list.size()) {
            const std::size_t colon = list.find(':', start);
            add(list.substr(start, colon == std::string::npos
                                       ? std::string::npos
                                       : colon - start));
            if (colon == std::string::npos) break;
            start = colon + 1;
        }
    }
    std::string exe = request.executable_dir;
    if (exe.empty()) exe = executableDirectory();
    if (!exe.empty()) {
        const std::filesystem::path base(exe);
        add((base / ".." / "lib").lexically_normal().string());
        add((base / ".." / "lib64").lexically_normal().string());
        add(base.lexically_normal().string());
        const Entry* entry = find(potential);
        if (entry != nullptr && entry->subdir[0] != '\0') {
            add((base / "subprojects" / "rgpot" / "CppCore" / "rgpot" /
                 entry->subdir)
                    .lexically_normal()
                    .string());
        }
    }
    return dirs;
}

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
        if (!request.engine_dir.empty()) {
            // An explicit directory is authoritative: no search past it.
            binding.library = joinPath(request.engine_dir, entry->library);
        } else {
            binding.searched =
                engineSearchDirectories(request, request.potential);
            // First directory holding the file; else the bare name, left to
            // the loader's own search (rpath, LD_LIBRARY_PATH).
            binding.library = entry->library;
            for (const std::string& dir: binding.searched) {
                const std::string candidate = joinPath(dir, entry->library);
                std::error_code ec;
                if (std::filesystem::exists(candidate, ec)) {
                    binding.library = candidate;
                    break;
                }
            }
        }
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
            try {
                requireAotiPackageRunsOnHost(request.model_path);
            } catch (const std::exception& error) {
                err = error.what();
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
        case Arm::Cpmd: {
            auto params = message.initRoot<::CPMDParams>();
            params.setFunctional("BLYP");
            params.setCutOffRy(70.0);
            auto sections = params.initInputSections(3);
            auto system = sections[0].initSystem();
            system.setSymmetry(1);
            system.setAngstrom(true);
            system.setCutOffRy(70.0);
            system.setCellAbsolute(true);
            system.setCellDegree(true);
            // 14 Angstrom cube. CELL ABSOLUTE DEGREE takes a,b,c and the
            // angles.
            auto cell = system.initCell(6);
            cell.set(0, 14.0);
            cell.set(1, 14.0);
            cell.set(2, 14.0);
            cell.set(3, 90.0);
            cell.set(4, 90.0);
            cell.set(5, 90.0);
            auto atoms = sections[1].initAtoms();
            auto pp = atoms.initPseudopotentials(2);
            pp[0].setElement("Si");
            pp[0].setPath("Si_MT_BLYP.psp");
            pp[0].setLmax(2);
            pp[0].setLoc(2);
            pp[0].setKleinmanBylander(true);
            pp[1].setElement("N");
            pp[1].setPath("N_MT_BLYP.psp");
            pp[1].setLmax(1);
            pp[1].setLoc(1);
            pp[1].setKleinmanBylander(true);
            // OpenCPMD runs 10000 SCF steps when the deck omits MAXITER and
            // cpmdc converges orbitals to 1e-6 when the deck omits the
            // criterion. A geometry whose SCF cannot converge then spends
            // hours in one force call; the request's cap and criterion make
            // such a call a reported failure the search rejects.
            auto cpmd = sections[2].initCpmd();
            cpmd.setOptimizeWavefunction(true);
            cpmd.setMaxIter(request.cpmd_scf_max_iter);
            cpmd.setConvergenceOrbitals(request.cpmd_scf_convergence);
            // CPMDPot dlopens this calculator. libcpmd_engine.so is the rgpot
            // plugin; libcpmdc.so is the plane-wave engine.
            params.setEnginePath("libcpmdc.so");
            binding.params_arm = "CPMDParams";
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
    const Entry* entry = find(request.potential);
    const bool uses_torch = entry != nullptr && (entry->arm == Arm::Uma ||
                                                 entry->arm == Arm::Metatomic);
    const bool torch_cuda = uses_torch && request.device.rfind("cuda", 0) == 0;
    auto engine =
        EnginePotential::open(target.library, target.config, err, torch_cuda);
    if (!engine && !target.searched.empty() &&
        target.library.find('/') == std::string::npos) {
        // The name was found nowhere: say where it was looked for.
        err += "; searched";
        for (const std::string& dir: target.searched)
            err += " " + dir + ",";
        err += " then the loader's search path (rpath, LD_LIBRARY_PATH)";
    }
    return engine;
}

EngineReport reportEngine(const EnginePotential& engine,
                          const EngineBinding& binding)
{
    return reportEngine(engine, binding,
                        binding.model_path.empty()
                            ? std::string()
                            : gpr::sha256File(binding.model_path));
}

EngineReport reportEngine(const EnginePotential& engine,
                          const EngineBinding& binding,
                          const std::string& model_sha256)
{
    EngineReport report;
    report.library = engine.library();
    report.resolved_path = engine.resolvedPath();
    report.params_arm = binding.params_arm;
    report.abi_version = engine.abiVersion();
    report.model_path = binding.model_path;
    if (!binding.model_path.empty()) report.model_sha256 = model_sha256;
    return report;
}

std::shared_future<std::string> startModelDigest(const std::string& model_path)
{
    if (model_path.empty()) {
        std::promise<std::string> empty;
        empty.set_value(std::string());
        return empty.get_future().share();
    }
    return std::async(std::launch::async, gpr::sha256File, model_path).share();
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
