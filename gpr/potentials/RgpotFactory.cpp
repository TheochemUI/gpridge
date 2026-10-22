// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#include "RgpotFactory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "AotiPackageIsa.h"
#include "RgpotAbi.h"
#include "rgpot/CuH2/CuH2Pot.hpp"
#include "rgpot/LennardJones/LJClusterPot.hpp"
#include "rgpot/LennardJones/LJPot.hpp"
#include "rgpot/Morse/MorsePot.hpp"
#include "rgpot/ZBL/ZBLPot.hpp"
#include "thirdparty/toml.hpp"
#ifdef RGPOT_HAS_FORTRAN_POTS
#include "rgpot/fortran/FortranPots.hpp"
#endif
#ifdef RGPOT_HAS_XTB
#include "rgpot/XTBPot/XTBPot.hpp"
#endif
#ifdef RGPOT_HAS_TBLITE
#include "rgpot/TBLitePot/TBLitePot.hpp"
#endif
#ifdef RGPOT_HAS_DFTD3
#include "rgpot/D3Pot/D3Pot.hpp"
#endif
#ifdef RGPOT_HAS_DFTD4
#include "rgpot/D4Pot/D4Pot.hpp"
#endif
#ifdef RGPOT_HAS_EXPR
#include "rgpot/ExprPot/ExprPot.hpp"
#endif
#ifdef RGPOT_HAS_METATOMIC
#include "rgpot/MetatomicPot/MetatomicPot.hpp"
#endif
#ifdef RGPOT_HAS_UMA
#include "rgpot/UmaPot/UmaPot.hpp"
#endif
#ifdef RGPOT_HAS_SKALA
#include "rgpot/SkalaPot/SkalaPot.hpp"
#endif
#if defined(RGPOT_HAS_MOPAC_FRONTEND) || defined(GPRN_HAS_MOPAC)
#define GPR_FACTORY_MOPAC 1
#include "rgpot/MOPACPot/MOPACPot.hpp"
#endif
#if defined(USE_CAPNP) && __has_include("rgpot/rpc/Potentials.capnp.h")
#include <capnp/serialize.h>
#ifdef RGPOT_HAS_NWCHEM_FRONTEND
#define GPR_FACTORY_NWCHEM 1
#include "rgpot/NWChemPot/NWChemPot.hpp"
#endif
#ifdef RGPOT_HAS_CPMD_FRONTEND
#define GPR_FACTORY_CPMD 1
#include "rgpot/CPMDPot/CPMDPot.hpp"
#endif
#endif

namespace pot {
namespace {
using Instance = std::unique_ptr<rgpot::PotentialBase>;

class Parameters {
public:
    explicit Parameters(toml::table table) : table_(std::move(table)) { }

    template <typename T>
    T get(const char* key, T fallback)
    {
        used_.insert(key);
        const auto node = table_[key];
        if (!node) return fallback;
        const auto value = node.template value<T>();
        if (!value)
            throw std::invalid_argument(
                std::string("invalid potential parameter: ") + key);
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(*value))
                throw std::invalid_argument(
                    std::string("nonfinite potential parameter: ") + key);
        }
        return *value;
    }

    const toml::table* table(const char* key)
    {
        used_.insert(key);
        const auto node = table_[key];
        if (!node) return nullptr;
        const auto* result = node.as_table();
        if (!result)
            throw std::invalid_argument(
                std::string("expected potential table: ") + key);
        return result;
    }

    void check() const
    {
        for (const auto& [key, value]: table_) {
            if (!used_.contains(std::string(key.str())))
                throw std::invalid_argument("unused potential parameter: " +
                                            std::string(key.str()));
        }
    }

private:
    toml::table table_;
    std::set<std::string> used_;
};

void positive(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value))
        throw std::invalid_argument(
            std::string("potential parameter must be positive: ") + name);
}

using Maker = std::function<Instance(const RgpotRequest&, Parameters&)>;
struct Entry {
    const char* name;
    std::vector<std::string> aliases;
    Maker make;
    const char* requirement;
};

Instance construct(const RgpotRequest& request, Parameters& parameters);

#ifdef RGPOT_HAS_EXPR
Instance expression(const RgpotRequest& request, Parameters& parameters)
{
    const auto expr = parameters.get("expression", std::string{});
    const auto* terms = parameters.table("terms");
    if (expr.empty() || !terms || terms->empty())
        throw std::invalid_argument(
            "expr requires expression and named [terms.NAME] tables");
    std::vector<rgpot::ExprPot::Term> children;
    for (const auto& [key, node]: *terms) {
        const auto* table = node.as_table();
        if (!table)
            throw std::invalid_argument("each expression term must be a table");
        Parameters child(*table);
        RgpotRequest selected = request;
        selected.potential = child.get("potential", std::string{});
        selected.parameters.clear();
        selected.native_parameters.clear();
        if (selected.potential == "expr")
            throw std::invalid_argument(
                "expression terms must name elementary potentials");
        children.emplace_back(std::string(key.str()),
                              construct(selected, child));
    }
    return std::make_unique<rgpot::ExprPot>(expr, std::move(children));
}
#endif

#if defined(GPR_FACTORY_NWCHEM) || defined(GPR_FACTORY_CPMD)
template <class Message, class Backend>
Instance nativeParams(const RgpotRequest& request)
{
    if (request.native_parameters.empty()) {
        capnp::MallocMessageBuilder message;
        return std::make_unique<Backend>(
            message.initRoot<Message>().asReader());
    }
    if (request.native_parameters.size() % sizeof(capnp::word) != 0)
        throw std::invalid_argument(
            "native potential parameters are not a Cap'n Proto word array");
    std::vector<capnp::word> words(request.native_parameters.size() /
                                   sizeof(capnp::word));
    std::memcpy(words.data(), request.native_parameters.data(),
                request.native_parameters.size());
    capnp::FlatArrayMessageReader reader(
        kj::arrayPtr(words.data(), words.size()));
    return std::make_unique<Backend>(reader.getRoot<Message>());
}
#endif

const std::vector<Entry>& entries()
{
    static const std::vector<Entry> table = {
        {"lj",
         {},
         [](const RgpotRequest&, Parameters& p) {
             rgpot::LJConfig c;
             c.u0 = p.get("u0", c.u0);
             c.psi = p.get("psi", c.psi);
             c.cutoff = p.get("cutoff", c.cutoff);
             positive(c.u0, "u0");
             positive(c.psi, "psi");
             positive(c.cutoff, "cutoff");
             return std::make_unique<rgpot::LJPot>(c);
         },
         ""},
        {"lj_cluster",
         {"ljcluster"},
         [](const RgpotRequest&, Parameters& p) {
             rgpot::LJClusterConfig c;
             c.u0 = p.get("u0", c.u0);
             c.psi = p.get("psi", c.psi);
             c.cutoff = p.get("cutoff", c.cutoff);
             positive(c.u0, "u0");
             positive(c.psi, "psi");
             positive(c.cutoff, "cutoff");
             return std::make_unique<rgpot::LJClusterPot>(c);
         },
         ""},
        {"morse",
         {"morse_pt"},
         [](const RgpotRequest&, Parameters& p) {
             rgpot::MorseConfig c;
             c.De = p.get("De", c.De);
             c.a = p.get("a", c.a);
             c.re = p.get("re", c.re);
             c.cutoff = p.get("cutoff", c.cutoff);
             positive(c.De, "De");
             positive(c.a, "a");
             positive(c.re, "re");
             positive(c.cutoff, "cutoff");
             return std::make_unique<rgpot::MorsePot>(c);
         },
         ""},
        {"zbl",
         {},
         [](const RgpotRequest&, Parameters& p) {
             rgpot::ZBLConfig c;
             c.cut_inner = p.get("cut_inner", c.cut_inner);
             c.cut_global = p.get("cut_global", c.cut_global);
             return std::make_unique<rgpot::ZBLPot>(c);
         },
         ""},
        {"cuh2",
         {},
         [](const RgpotRequest&, Parameters&) {
             return std::make_unique<rgpot::CuH2Pot>();
         },
         ""},
#ifdef RGPOT_HAS_FORTRAN_POTS
#define FORTRAN_ENTRY(name, aliases, type)                    \
    {name, aliases,                                           \
     [](const RgpotRequest&, Parameters&) {                   \
         return std::make_unique<rgpot::fortranpots::type>(); \
     },                                                       \
     ""}
#else
#define FORTRAN_ENTRY(name, aliases, type) \
    {name, aliases, {}, "rgpot Fortran potentials"}
#endif
        FORTRAN_ENTRY("sw_si", {"sw"}, SWPot),
        FORTRAN_ENTRY("edip", {}, EDIPPot),
        FORTRAN_ENTRY("lenosky_si", {"lenosky"}, LenoskyPot),
        FORTRAN_ENTRY("tersoff", {"tersoff_si"}, TersoffPot),
        FORTRAN_ENTRY("eam_al", {}, EAMAlPot),
        FORTRAN_ENTRY("fehe", {}, FeHePot),
        FORTRAN_ENTRY("water_h", {"tip4p_h"}, WaterHPot),
#undef FORTRAN_ENTRY
#ifdef RGPOT_HAS_XTB
        {"xtb",
         {"gfn2", "gfn1", "gfn0", "gfnff"},
         [](const RgpotRequest& r, Parameters& p) {
             rgpot::XTBConfig c;
             const auto method =
                 p.get("method", r.potential == "xtb" ? std::string("gfn2")
                                                      : r.potential);
             if (method == "gfn2")
                 c.method = rgpot::GFNMethod::GFN2xTB;
             else if (method == "gfn1")
                 c.method = rgpot::GFNMethod::GFN1xTB;
             else if (method == "gfn0")
                 c.method = rgpot::GFNMethod::GFN0xTB;
             else if (method == "gfnff")
                 c.method = rgpot::GFNMethod::GFNFF;
             else
                 throw std::invalid_argument(
                     "xtb method must be gfn0, gfn1, gfn2 or gfnff");
             c.accuracy = p.get("accuracy", c.accuracy);
             c.electronic_temperature =
                 p.get("electronic_temperature", c.electronic_temperature);
             c.max_iterations = p.get("max_iterations", c.max_iterations);
             c.charge = p.get("charge", c.charge);
             c.uhf = p.get("uhf", c.uhf);
             positive(c.accuracy, "accuracy");
             positive(c.electronic_temperature, "electronic_temperature");
             positive(c.max_iterations, "max_iterations");
             if (c.uhf < 0)
                 throw std::invalid_argument("uhf must be nonnegative");
             return std::make_unique<rgpot::XTBPot>(c);
         },
         "libxtb"},
#else
        {"xtb", {"gfn2", "gfn1", "gfn0", "gfnff"}, {}, "rgpot xTB support"},
#endif
#ifdef RGPOT_HAS_TBLITE
        {"tblite",
         {},
         [](const RgpotRequest&, Parameters& p) {
             rgpot::TBLiteConfig c;
             const auto method = p.get("method", std::string("gfn2"));
             if (method == "gfn2")
                 c.method = rgpot::TBLiteMethod::GFN2;
             else if (method == "gfn1")
                 c.method = rgpot::TBLiteMethod::GFN1;
             else if (method == "ipea1")
                 c.method = rgpot::TBLiteMethod::IPEA1;
             else
                 throw std::invalid_argument(
                     "tblite method must be gfn1, gfn2 or ipea1");
             c.accuracy = p.get("accuracy", c.accuracy);
             c.electronic_temperature =
                 p.get("electronic_temperature", c.electronic_temperature);
             c.max_iterations = p.get("max_iterations", c.max_iterations);
             c.charge = p.get("charge", c.charge);
             c.uhf = p.get("uhf", c.uhf);
             positive(c.accuracy, "accuracy");
             positive(c.electronic_temperature, "electronic_temperature");
             positive(c.max_iterations, "max_iterations");
             if (c.uhf < 0)
                 throw std::invalid_argument("uhf must be nonnegative");
             return std::make_unique<rgpot::TBLitePot>(c);
         },
         "libtblite"},
#else
        {"tblite", {}, {}, "rgpot tblite support"},
#endif
#ifdef RGPOT_HAS_DFTD3
        {"d3",
         {},
         [](const RgpotRequest&, Parameters& p) {
             rgpot::D3Config c;
             c.functional = p.get("functional", c.functional);
             c.atm = p.get("atm", c.atm);
             const auto damping = p.get("damping", std::string("bj"));
             if (damping == "zero")
                 c.damping = rgpot::D3Damping::Zero;
             else if (damping != "bj")
                 throw std::invalid_argument("d3 damping must be bj or zero");
             return std::make_unique<rgpot::D3Pot>(c);
         },
         "s-dftd3 dispersion correction"},
#else
        {"d3", {}, {}, "rgpot D3 support (dispersion correction)"},
#endif
#ifdef RGPOT_HAS_DFTD4
        {"d4",
         {},
         [](const RgpotRequest&, Parameters& p) {
             rgpot::D4Config c;
             c.functional = p.get("functional", c.functional);
             c.atm = p.get("atm", c.atm);
             c.charge = p.get("charge", c.charge);
             return std::make_unique<rgpot::D4Pot>(c);
         },
         "dftd4 dispersion correction"},
#else
        {"d4", {}, {}, "rgpot D4 support (dispersion correction)"},
#endif
#ifdef RGPOT_HAS_EXPR
        {"expr", {}, expression, "named rgpot potential terms"},
#else
        {"expr", {}, {}, "rgpot expression support"},
#endif
#ifdef GPR_FACTORY_MOPAC
        {"mopac",
         {},
         [](const RgpotRequest& r, Parameters& p) {
             rgpot::MOPACPot::Config c;
             c.charge = p.get("charge", r.mopac_charge);
             c.spin = p.get("spin", r.mopac_spin);
             c.model = p.get("model", r.mopac_model);
             c.tolerance = p.get("tolerance", c.tolerance);
             c.max_time = p.get("max_time", c.max_time);
             c.engine_path = p.get("engine_path", c.engine_path);
             positive(c.tolerance, "tolerance");
             positive(c.max_time, "max_time");
             auto result = std::make_unique<rgpot::MOPACPot>(c);
             if (!result->available())
                 throw std::runtime_error(
                     "MOPAC unavailable: set MOPACC_LIBRARY to libmopacc.so");
             return result;
         },
         "libmopacc.so"},
#else
        {"mopac", {}, {}, "rgpot MOPAC frontend"},
#endif
#ifdef GPR_FACTORY_NWCHEM
        {"nwchem",
         {},
         [](const RgpotRequest& r, Parameters&) {
             return nativeParams<::NWChemParams, rgpot::NWChemPot>(r);
         },
         "libnwchemc.so; native NWChemParams"},
#else
        {"nwchem", {}, {}, "rgpot NWChem frontend and Cap'n Proto"},
#endif
#ifdef GPR_FACTORY_CPMD
        {"cpmd",
         {},
         [](const RgpotRequest& r, Parameters&) {
             return nativeParams<::CPMDParams, rgpot::CPMDPot>(r);
         },
         "libcpmdc.so; native CPMDParams"},
#else
        {"cpmd", {}, {}, "rgpot CPMD frontend and Cap'n Proto"},
#endif
#ifdef RGPOT_HAS_SKALA
        {"skala",
         {},
         [](const RgpotRequest& r, Parameters& p) {
             rgpot::SkalaConfig c;
             if (!r.basis.empty()) c.basis = r.basis;
             if (!r.xc.empty()) c.xc = r.xc;
             c.basis = p.get("basis", c.basis);
             c.xc = p.get("xc", c.xc);
             c.charge = p.get("charge", r.molecular_charge);
             c.multiplicity = p.get("multiplicity", r.multiplicity);
             c.engine_path = p.get("engine_path", c.engine_path);
             c.nwchem_root = p.get("nwchem_root", c.nwchem_root);
             positive(c.multiplicity, "multiplicity");
             return std::make_unique<rgpot::SkalaPot>(c);
         },
         "libnwchemc.so with Skala"},
#else
        {"skala", {}, {}, "rgpot Skala support"},
#endif
#ifdef RGPOT_HAS_UMA
        {"uma",
         {"omol"},
         [](const RgpotRequest& r, Parameters& p) {
             rgpot::UmaConfig c;
             c.model_path = p.get("model_path", r.model_path);
             c.device = p.get("device", r.device);
             c.task_name = p.get("task_name", r.task_name);
             c.charge = p.get("charge", r.charge);
             c.spin = p.get("spin", r.spin);
             c.cutoff = p.get("cutoff", c.cutoff);
             c.max_neighbors = p.get("max_neighbors", c.max_neighbors);
             if (c.model_path.empty())
                 throw std::invalid_argument(
                     "--model is required for uma/omol");
             positive(c.spin, "spin");
             positive(c.cutoff, "cutoff");
             positive(c.max_neighbors, "max_neighbors");
             requireAotiPackageRunsOnHost(c.model_path);
             return std::make_unique<rgpot::UmaPot>(c);
         },
         "UMA model"},
#else
        {"uma", {"omol"}, {}, "rgpot UMA support"},
#endif
#ifdef RGPOT_HAS_METATOMIC
        {"metatomic",
         {},
         [](const RgpotRequest& r, Parameters& p) {
             rgpot::MetatomicConfig c;
             c.model_path = p.get("model_path", r.model_path);
             c.device = p.get("device", r.device);
             c.length_unit = p.get("length_unit", c.length_unit);
             c.extensions_directory =
                 p.get("extensions_directory", c.extensions_directory);
             c.check_consistency =
                 p.get("check_consistency", c.check_consistency);
             c.uncertainty_threshold =
                 p.get("uncertainty_threshold", c.uncertainty_threshold);
             c.dtype_override = p.get("dtype_override", c.dtype_override);
             c.random_rotation = p.get("random_rotation", c.random_rotation);
             c.n_symmetry_rotations =
                 p.get("n_symmetry_rotations", c.n_symmetry_rotations);
             c.so3_probe_scatter =
                 p.get("so3_probe_scatter", c.so3_probe_scatter);
             const auto determinism =
                 p.get("torch_determinism", std::string("fast"));
             if (determinism == "strict")
                 c.torch_determinism = rgpot::TorchDeterminismPolicy::Strict;
             else if (determinism != "fast")
                 throw std::invalid_argument(
                     "torch_determinism must be fast or strict");
             c.engine_path = p.get("engine_path", c.engine_path);
             c.task_name = p.get("task_name", c.task_name);
             c.charge = p.get("charge", c.charge);
             c.spin = p.get("spin", c.spin);
             c.attach_system_extras =
                 p.get("attach_system_extras", c.attach_system_extras);
             if (c.model_path.empty())
                 throw std::invalid_argument(
                     "--model is required for metatomic");
             if (c.n_symmetry_rotations < 0)
                 throw std::invalid_argument(
                     "n_symmetry_rotations must be nonnegative");
             positive(c.spin, "spin");
             return std::make_unique<rgpot::MetatomicPot>(c);
         },
         "metatomic model"},
#else
        {"metatomic", {}, {}, "rgpot metatomic support"},
#endif
    };
    return table;
}

const Entry* find(const std::string& name)
{
    for (const auto& entry: entries()) {
        if (name == entry.name ||
            std::find(entry.aliases.begin(), entry.aliases.end(), name) !=
                entry.aliases.end())
            return &entry;
    }
    return nullptr;
}

Instance construct(const RgpotRequest& request, Parameters& parameters)
{
    const auto* entry = find(request.potential);
    if (!entry)
        throw std::invalid_argument("unknown potential '" + request.potential +
                                    "'; use --list-potentials");
    if (!entry->make)
        throw std::invalid_argument("potential '" + request.potential +
                                    "' requires " + entry->requirement);
    if (!request.native_parameters.empty() && request.potential != "nwchem" &&
        request.potential != "cpmd")
        throw std::invalid_argument(
            "native Cap'n Proto parameters require nwchem or cpmd on the "
            "direct path");
    auto result = entry->make(request, parameters);
    parameters.check();
    return result;
}
}  // namespace

std::vector<RgpotBackend> rgpotBackends()
{
    std::vector<RgpotBackend> result;
    for (const auto& entry: entries())
        result.push_back({entry.name, entry.aliases,
                          static_cast<bool>(entry.make), entry.requirement});
    return result;
}

bool rgpotBackendAvailable(const std::string& name)
{
    const auto* entry = find(name);
    return entry && static_cast<bool>(entry->make);
}

std::string canonicalRgpotName(const std::string& name)
{
    const auto* entry = find(name);
    return entry ? entry->name : name;
}

std::string formatPotentialCatalog()
{
    std::ostringstream out;
    out << "Potential\tDirect backend\tAliases / requirements\n";
    for (const auto& entry: entries()) {
        out << entry.name << '\t' << (entry.make ? "compiled" : "not compiled")
            << '\t';
        for (const auto& alias: entry.aliases)
            out << alias << ' ';
        out << entry.requirement << '\n';
    }
    out << "lammps\tengine plugin\tliblammps_engine.so, --lammps-params\n"
        << "UMA, CPMD and LAMMPS use the engine path by default; --oracle-path "
           "direct selects the compiled backend.\n"
        << "Compiled frontends can require external libraries or model "
           "files.\n";
    return out.str();
}

std::string readPotentialParameters(const std::string& path)
{
    if (path.empty()) return {};
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
        throw std::invalid_argument("cannot read potential parameters: " +
                                    path);
    return std::string(std::istreambuf_iterator<char>(stream), {});
}

Instance makeRgpotPotential(const RgpotRequest& request)
{
    gpr::rgpot_abi::requireCompatibleLibrary();
    Parameters parameters(toml::parse(request.parameters));
    return construct(request, parameters);
}
}  // namespace pot
