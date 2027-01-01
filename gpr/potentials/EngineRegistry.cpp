// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "EngineRegistry.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "AotiPackageIsa.h"
#include "ParameterText.h"
#include "RgpotFactory.h"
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

enum class Arm { Uma, Metatomic, Cpmd, Cp2k, Lammps, Builtin, None };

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
    // PBE with DZVP-MOLOPT-SR-GTH and GTH-PBE at 650/70 Ry, unrestricted
    // Kohn-Sham. libcp2k_engine.so dlopens the libcp2k shim
    // libcp2kc_rgpot.so; it does not link CP2K.
    {"cp2k", Arm::Cp2k, "libcp2k_engine.so", "", true, "CP2KPot"},
    // Pair style, coefficients and the type map come from --lammps-params.
    // liblammps_engine.so dlopens liblammpc.so; it does not link LAMMPS.
    {"lammps", Arm::Lammps, "liblammps_engine.so", "", true, ""},
    {"metatomic", Arm::Metatomic, "libmetatomic_engine.so", "", false,
     "MetatomicPot"},
    {"xtb", Arm::Builtin, "libxtb_engine.so", "xtb", false, "XTBPot"},
    {"gfn2", Arm::Builtin, "libxtb_engine.so", "xtb", false, "XTBPot"},
    {"gfnff", Arm::Builtin, "libxtb_engine.so", "gfnff", false, "XTBPot"},
    {"lj", Arm::Builtin, "", "lj", false, ""},
    {"morse", Arm::Builtin, "", "morse", false, ""},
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

/// Bind @p name: --engine-dir is authoritative, and otherwise the first
/// default directory holding the file wins, else the bare name is left to
/// the loader's own search.
void locateLibrary(const EngineRequest& request, const std::string& name,
                   EngineBinding& binding)
{
    if (!request.engine_dir.empty()) {
        // An explicit directory is authoritative: no search past it.
        binding.library = joinPath(request.engine_dir, name);
        return;
    }
    binding.searched = engineSearchDirectories(request, request.potential);
    // First directory holding the file; else the bare name, left to the
    // loader's own search (rpath, LD_LIBRARY_PATH).
    binding.library = name;
    for (const std::string& dir: binding.searched) {
        const std::string candidate = joinPath(dir, name);
        std::error_code ec;
        if (std::filesystem::exists(candidate, ec)) {
            binding.library = candidate;
            break;
        }
    }
}

bool readParamsFile(const std::string& path, std::vector<unsigned char>& out,
                    std::string& err)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot read engine parameters " + path;
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(in), {});
    if (in.bad()) {
        err = "cannot read engine parameters " + path;
        return false;
    }
    return true;
}

bool resolvePlugin(const EngineRequest& request, const char* table_library,
                   EngineBinding& binding, std::string& err)
{
    binding = {};
    binding.model_path = request.model_path;
    const std::string label =
        request.plugin_name.empty() ? request.potential : request.plugin_name;
    if (!request.library.empty()) {
        if (request.library.find('/') != std::string::npos)
            binding.library = request.library;
        else
            locateLibrary(request, request.library, binding);
    } else if (table_library != nullptr && table_library[0] != '\0') {
        locateLibrary(request, table_library, binding);
    } else {
        err = "engine parameters for '" + label +
              "' need a library: pass --potential-library or set "
              "[oracle.plugin] library_path";
        return false;
    }
    if (!request.params_payload.empty()) {
        binding.config = request.params_payload;
    } else if (!readParamsFile(request.params_path, binding.config, err)) {
        return false;
    }
    binding.params_arm = "plugin:" + label;
    return true;
}

#ifdef GPR_ENGINE_REGISTRY_SCHEMA
std::vector<unsigned char> serialize(capnp::MessageBuilder& message)
{
    const kj::Array<capnp::word> words = capnp::messageToFlatArray(message);
    const kj::ArrayPtr<const kj::byte> bytes = words.asBytes();
    return std::vector<unsigned char>(bytes.begin(), bytes.end());
}

std::string trim(const std::string& text)
{
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    const auto last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

bool parseBool(const std::string& text, bool& out)
{
    if (text == "on" || text == "true" || text == "yes" || text == "1") {
        out = true;
        return true;
    }
    if (text == "off" || text == "false" || text == "no" || text == "0") {
        out = false;
        return true;
    }
    return false;
}

/// One directive per line. pair_coeff, type and mass may repeat. The value
/// is the rest of the line, which is what LAMMPS member functions receive
/// (pair_coeff without the command word).
bool readLammpsParamsFile(::LammpsParams::Builder params,
                          const std::string& path, std::string& err)
{
    std::ifstream in(path);
    if (!in) {
        err = "cannot read --lammps-params " + path;
        return false;
    }
    std::string units = "metal";
    std::string atom_style = "atomic";
    std::string pair_style;
    std::string boundary = "f f f";
    bool newton = true;
    std::vector<std::string> coeffs;
    std::vector<int> types;
    std::vector<double> masses;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const std::string text = trim(line);
        if (text.empty() || text[0] == '#') continue;
        const auto gap = text.find_first_of(" \t");
        const std::string key =
            gap == std::string::npos ? text : text.substr(0, gap);
        const std::string value =
            gap == std::string::npos ? std::string() : trim(text.substr(gap));
        auto fail = [&](const std::string& why) {
            err = path + ":" + std::to_string(lineno) + ": " + why;
            return false;
        };
        if (key == "units") {
            if (value.empty()) return fail("units needs a style");
            units = value;
        } else if (key == "atom_style") {
            if (value.empty()) return fail("atom_style needs a style");
            atom_style = value;
        } else if (key == "pair_style") {
            if (value.empty()) return fail("pair_style needs arguments");
            pair_style = value;
        } else if (key == "pair_coeff") {
            if (value.empty()) return fail("pair_coeff needs arguments");
            coeffs.push_back(value);
        } else if (key == "type") {
            try {
                std::size_t used = 0;
                const int z = std::stoi(value, &used);
                if (used != value.size() || z <= 0)
                    return fail("type takes one positive atomic number");
                types.push_back(z);
            } catch (const std::exception&) {
                return fail("type takes one positive atomic number");
            }
        } else if (key == "mass") {
            try {
                std::size_t used = 0;
                const double mass = std::stod(value, &used);
                if (used != value.size() || !(mass > 0.0))
                    return fail("mass takes one positive mass in amu");
                masses.push_back(mass);
            } catch (const std::exception&) {
                return fail("mass takes one positive mass in amu");
            }
        } else if (key == "boundary") {
            if (value.empty()) return fail("boundary needs three tokens");
            boundary = value;
        } else if (key == "newton_pair") {
            if (!parseBool(value, newton))
                return fail("newton_pair takes on or off");
        } else if (key == "extra" || key == "suffix") {
            return fail(key + " is not applied by lammpc");
        } else {
            return fail("unknown key '" + key + "'");
        }
    }
    if (pair_style.empty()) {
        err = path + ": pair_style is required";
        return false;
    }
    if (types.empty()) {
        err = path + ": at least one type line is required";
        return false;
    }
    if (coeffs.empty()) {
        err = path + ": at least one pair_coeff line is required";
        return false;
    }
    if (!masses.empty() && masses.size() != types.size()) {
        err = path + ": mass lines must match type lines, or be omitted";
        return false;
    }
    params.setUnitsStyle(units);
    params.setAtomStyle(atom_style);
    params.setPairStyle(pair_style);
    auto coeff_list = params.initPairCoeffs(coeffs.size());
    for (std::size_t i = 0; i < coeffs.size(); ++i)
        coeff_list.set(i, coeffs[i]);
    auto type_list = params.initTypeToAtomicNumber(types.size());
    for (std::size_t i = 0; i < types.size(); ++i)
        type_list.set(i, types[i]);
    if (!masses.empty()) {
        auto mass_list = params.initMasses(masses.size());
        for (std::size_t i = 0; i < masses.size(); ++i)
            mass_list.set(i, masses[i]);
    }
    params.setNewtonPair(newton);
    params.setBoundary(boundary);
    return true;
}
#endif

}  // namespace

bool engineIsGeneric(const std::string& potential)
{
    const Entry* entry = find(potential);
    return entry != nullptr && entry->generic;
}

EngineRequest engineRequestFromSettings(
    const std::string& potential,
    const std::map<std::string, std::string>& settings)
{
    EngineRequest request;
    request.potential = potential;
    const Entry* entry = find(potential);
    const Arm arm = entry != nullptr ? entry->arm : Arm::None;
    const bool plugin = settings.contains("params_path");
    if (entry == nullptr && !(plugin && settings.contains("library")))
        throw std::invalid_argument(
            "no engine is registered for potential '" + potential +
            "'; an engine without an entry needs the parameters library and "
            "params_path");

    std::set<std::string> known;
    std::map<std::string, std::function<void(const std::string&)>> fields;
    const auto accept = [&](const char* key, auto& field) {
        known.insert(key);
        fields.emplace(key, [key, &field](const std::string& text) {
            field = parameterFromText<std::remove_reference_t<decltype(field)>>(
                key, text);
        });
    };
    accept("library", request.library);
    accept("engine_dir", request.engine_dir);
    accept("params_path", request.params_path);
    if (arm == Arm::Uma || arm == Arm::Metatomic)
        accept("device", request.device);
    if (!plugin) {
        if (arm == Arm::Uma || arm == Arm::Metatomic)
            accept("model_path", request.model_path);
        if (arm == Arm::Uma) {
            accept("task_name", request.task_name);
            accept("charge", request.charge);
            accept("spin", request.spin);
        } else if (arm == Arm::Cpmd) {
            accept("cpmd_scf_max_iter", request.cpmd_scf_max_iter);
            accept("cpmd_scf_convergence", request.cpmd_scf_convergence);
        } else if (arm == Arm::Cp2k) {
            accept("cp2k_eps_scf", request.cp2k_eps_scf);
            accept("cp2k_max_scf", request.cp2k_max_scf);
            accept("cp2k_outer_max_scf", request.cp2k_outer_max_scf);
        } else if (arm == Arm::Lammps) {
            accept("lammps_params", request.lammps_params_path);
        }
    }
    for (const auto& [key, text]: settings) {
        const auto field = fields.find(key);
        if (field == fields.end())
            throw unknownParameter("the engine of '" + potential + "'" +
                                       (plugin ? " with params_path" : ""),
                                   key, known);
        field->second(text);
    }

    const auto need = [&](const std::string& value, const char* key) {
        if (value.empty())
            throw std::invalid_argument("the engine of '" + potential +
                                        "' needs the parameter " + key);
    };
    if (entry == nullptr || entry->library[0] == '\0')
        need(request.library, "library");
    if (plugin) {
        need(request.params_path, "params_path");
    } else {
        if (arm == Arm::Uma || arm == Arm::Metatomic)
            need(request.model_path, "model_path");
        if (arm == Arm::Lammps)
            need(request.lammps_params_path, "lammps_params");
    }
    requirePositiveParameter("spin", request.spin);
    requirePositiveParameter("cpmd_scf_max_iter", request.cpmd_scf_max_iter);
    requirePositiveParameter("cpmd_scf_convergence",
                             request.cpmd_scf_convergence);
    requirePositiveParameter("cp2k_eps_scf", request.cp2k_eps_scf);
    requirePositiveParameter("cp2k_max_scf", request.cp2k_max_scf);
    if (request.cp2k_outer_max_scf < 0)
        throw std::invalid_argument(
            "potential parameter must be nonnegative: cp2k_outer_max_scf");
    return request;
}

bool engineRequestIsPlugin(const EngineRequest& request)
{
    return !request.params_payload.empty() || !request.params_path.empty();
}

OraclePathChoice selectOraclePath(const std::string& requested,
                                  const std::string& potential, bool plugin)
{
    if (plugin && requested != "direct")
        return {true, requested == "engine"
                          ? "--oracle-path engine"
                          : "default: the engine parameters name a plugin"};
    return selectOraclePath(requested, potential);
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
    if (engineRequestIsPlugin(request))
        return resolvePlugin(request, entry ? entry->library : nullptr, binding,
                             err);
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
        locateLibrary(request, entry->library, binding);
    } else {
        err = "potential '" + request.potential +
              "' has no shipped engine library; pass --potential-library";
        return false;
    }
#ifdef GPR_ENGINE_REGISTRY_SCHEMA
    if (!request.potential_config.empty()) {
        try {
            binding.config =
                potentialConfigArm(request.potential_config, request.potential);
            if (!binding.config.empty()) {
                switch (entry->arm) {
                    case Arm::Uma:
                        binding.params_arm = "UmaParams";
                        break;
                    case Arm::Metatomic:
                        binding.params_arm = "MetatomicParams";
                        break;
                    case Arm::Cpmd:
                        binding.params_arm = "CPMDParams";
                        break;
                    case Arm::Cp2k:
                        binding.params_arm = "CP2KParams";
                        break;
                    case Arm::Lammps:
                        binding.params_arm = "LammpsParams";
                        break;
                    default:
                        err =
                            "The selected engine does not accept native "
                            "constructor settings; use --oracle-path direct";
                        return false;
                }
                if (entry->arm == Arm::Uma)
                    requireAotiPackageRunsOnHost(request.model_path);
                return true;
            }
        } catch (const std::exception& error) {
            err = error.what();
            return false;
        }
    }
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
        case Arm::Cp2k: {
#ifdef GPR_SCHEMA_HAS_CP2K_CONFIG
            // The amorphous SiO2 and Si3N4 reference deck: PBE, the
            // short-range DZVP MOLOPT basis with GTH-PBE pseudopotentials,
            // a 650 Ry grid at REL_CUTOFF 70, unrestricted Kohn-Sham, and OT
            // with an outer SCF loop. The request's criterion and inner cap
            // bound one force call; a call that does not converge is a
            // reported failure the search rejects.
            auto params = message.initRoot<::CP2KParams>();
            params.setFunctional("PBE");
            params.setBasisSet("DZVP-MOLOPT-SR-GTH");
            params.setPseudopotential("GTH-PBE");
            params.setBasisSetFile("BASIS_MOLOPT");
            params.setPotentialFile("GTH_POTENTIALS");
            params.setCutoffRy(650.0);
            params.setRelCutoffRy(70.0);
            params.setUks(true);
            params.setPeriodic("XYZ");
            params.setEpsScf(request.cp2k_eps_scf);
            params.setMaxScf(request.cp2k_max_scf);
            params.setOuterMaxScf(request.cp2k_outer_max_scf);
            params.setOt(true);
            // CP2KPot dlopens this shim. libcp2k_engine.so is the rgpot
            // plugin; libcp2kc_rgpot.so links libcp2k.
            params.setEnginePath("libcp2kc_rgpot.so");
            binding.params_arm = "CP2KParams";
            break;
#else
            err = "this rgpot schema has no CP2KParams arm";
            return false;
#endif
        }
        case Arm::Lammps: {
            if (request.lammps_params_path.empty()) {
                err = "--lammps-params is required for '" + request.potential +
                      "'";
                return false;
            }
            auto params = message.initRoot<::LammpsParams>();
            if (!readLammpsParamsFile(params, request.lammps_params_path, err))
                return false;
            binding.params_arm = "LammpsParams";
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
                                            EngineBinding* binding,
                                            int oracle_threads)
{
    EngineBinding local;
    EngineBinding& target = binding != nullptr ? *binding : local;
    if (!resolveEngine(request, target, err)) return nullptr;
    const Entry* entry = find(request.potential);
    const bool uses_torch = entry != nullptr && (entry->arm == Arm::Uma ||
                                                 entry->arm == Arm::Metatomic);
    const bool torch_cuda = uses_torch && request.device.rfind("cuda", 0) == 0;
    auto engine = EnginePotential::open(target.library, target.config, err,
                                        torch_cuda, oracle_threads);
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
