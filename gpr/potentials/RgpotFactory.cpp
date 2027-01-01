// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#include "RgpotFactory.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "AotiPackageIsa.h"
#include "ParameterText.h"
#include "RgpotAbi.h"
#if defined(RGPOT_HAS_METATOMIC) || defined(RGPOT_HAS_UMA)
#include <ATen/Context.h>
#include <ATen/Parallel.h>
#endif
#if __has_include("rgpot/CuH2/CuH2Pot.hpp")
#include "rgpot/CuH2/CuH2Pot.hpp"
#define GPR_FACTORY_CUH2_CPP 1
#endif
#include "rgpot/LennardJones/LJClusterPot.hpp"
#include "rgpot/LennardJones/LJPot.hpp"
#include "rgpot/Morse/MorsePot.hpp"
#include "rgpot/ZBL/ZBLPot.hpp"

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
#if defined(GPRN_HAS_MOPAC) && __has_include("rgpot/MOPACPot/MOPACPot.hpp")
#define GPR_FACTORY_MOPAC 1
#include "rgpot/MOPACPot/MOPACPot.hpp"
#endif
#if defined(USE_CAPNP) && __has_include("rgpot/rpc/Potentials.capnp.h")
#include <capnp/dynamic.h>
#include <capnp/serialize.h>
#include <kj/array.h>

#include "rgpot/rpc/Potentials.capnp.h"
#define GPR_FACTORY_SCHEMA 1
#ifdef RGPOT_HAS_NWCHEM_FRONTEND
#define GPR_FACTORY_NWCHEM 1
#include "rgpot/NWChemPot/NWChemPot.hpp"
#endif
#if __has_include("rgpot/CPMDPot/CPMDPot.hpp")
#define GPR_FACTORY_CPMD 1
#include "rgpot/CPMDPot/CPMDPot.hpp"
#endif
#if __has_include("rgpot/CP2KPot/CP2KPot.hpp") && defined(RGPOT_HAS_CP2K)
#define GPR_FACTORY_CP2K 1
#include "rgpot/CP2KPot/CP2KPot.hpp"
#endif
#if __has_include("rgpot/ORCACPot/ORCACPot.hpp")
#define GPR_FACTORY_ORCA 1
#include "rgpot/ORCACPot/ORCACPot.hpp"
#include "rgpot/PotentialFactory.hpp"
#endif
#endif

namespace pot {
namespace {
using Instance = std::unique_ptr<rgpot::PotentialBase>;

class Parameters {
public:
    explicit Parameters(const RgpotRequest& request)
        : potential_(request.potential),
          overrides_(request.overrides),
          parameters_(request.parameters)
    {
        if (request.config.empty()) return;
#ifdef GPR_FACTORY_SCHEMA
        if (request.config.size() % sizeof(capnp::word) != 0)
            throw std::invalid_argument(
                "PotentialConfig must contain complete Cap'n Proto words");
        words_ = kj::heapArray<capnp::word>(request.config.size() /
                                            sizeof(capnp::word));
        std::memcpy(words_.begin(), request.config.data(),
                    request.config.size());
        reader_ =
            std::make_unique<capnp::FlatArrayMessageReader>(words_.asPtr());
        root_ = reader_->getRoot<::PotentialConfig>();
        if (root_.hasCommon())
            throw std::invalid_argument(
                "Use native backend settings in PotentialConfig; the common "
                "overlay is not supported by this driver");
        auto dynamic = capnp::toDynamic(root_);
        KJ_IF_MAYBE (field, dynamic.which()) {
            const std::string arm = field->getProto().getName().cStr();
            if (arm == "none") return;
            auto name = canonicalRgpotName(request.potential);
            if (name == "lj_cluster") name = "lj";
            if (arm != name)
                throw std::invalid_argument("PotentialConfig arm '" + arm +
                                            "' does not match --potential " +
                                            request.potential);
            values_ = dynamic.get(*field).as<capnp::DynamicStruct>();
#ifdef GPR_SCHEMA_HAS_XTB_CONFIG
            if (arm == "xtb" && request.potential != "xtb" &&
                request.potential != root_.getXtb().getMethod().cStr())
                throw std::invalid_argument(
                    "xTB method conflicts with --potential alias; use "
                    "--potential xtb to select the method from "
                    "PotentialConfig");
#endif
            if (arm == "metatomic" && root_.getMetatomic().getOutputs().size())
                throw std::invalid_argument(
                    "The metatomic oracle requests energy and its forces; "
                    "custom PotentialConfig outputs are not supported");
            configured_ = true;
            return;
        }
        throw std::invalid_argument("Unknown PotentialConfig arm");
#else
        throw std::invalid_argument(
            "--potential-config requires Cap'n Proto support");
#endif
    }

    /// The value of @p key: key=value text first, then the PotentialConfig
    /// arm, then @p fallback.
    template <typename T>
    T get(const char* key, T fallback)
    {
        known_.insert(key);
        if (const auto found = parameters_.find(key);
            found != parameters_.end())
            return parameterFromText<T>(key, found->second);
#ifdef GPR_FACTORY_SCHEMA
        if (!configured_ || overrides_.contains(key)) return fallback;
        std::string field;
        bool upper = false;
        for (char c: std::string(key)) {
            if (c == '_') {
                upper = true;
                continue;
            }
            field += upper ? static_cast<char>(
                                 std::toupper(static_cast<unsigned char>(c)))
                           : c;
            upper = false;
        }
        if (field == "De") field = "de";
        // A schema arm that does not carry this key keeps the caller's
        // fallback. e75577bd's MetatomicParams has no length unit, charge,
        // spin, or task name.
        KJ_IF_MAYBE (found,
                     values_.getSchema().findFieldByName(field.c_str())) {
            (void)found;
        } else {
            return fallback;
        }
        auto value = values_.get(field.c_str());
        T result;
        if constexpr (std::is_same_v<T, std::string>) {
            if (value.getType() == capnp::DynamicValue::ENUM) {
                KJ_IF_MAYBE (enumerant,
                             value.as<capnp::DynamicEnum>().getEnumerant()) {
                    result = enumerant->getProto().getName().cStr();
                } else {
                    throw std::invalid_argument(
                        "Unknown potential configuration enum");
                }
            } else
                result = value.as<capnp::Text>().cStr();
        } else {
            result = value.as<T>();
        }
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::isfinite(result))
                throw std::invalid_argument(
                    std::string("nonfinite potential parameter: ") + key);
        }
        return result;
#else
        return fallback;
#endif
    }

    /// Refuses key=value text for a key the backend did not read.
    void finish() const
    {
        for (const auto& [key, text]: parameters_)
            if (!known_.contains(key))
                throw unknownParameter("potential '" + potential_ + "'", key,
                                       known_);
    }

#ifdef GPR_FACTORY_SCHEMA
    bool configured() const
    {
        return configured_;
    }
    ::PotentialConfig::Reader root() const
    {
        return root_;
    }
    capnp::DynamicStruct::Reader values() const
    {
        return values_;
    }
#endif

private:
    std::string potential_;
    const std::set<std::string>& overrides_;
    const std::map<std::string, std::string>& parameters_;
    std::set<std::string> known_;
#ifdef GPR_FACTORY_SCHEMA
    // Under clang capnp::word can be neither copied nor moved, so a
    // std::vector of words cannot be resized.
    kj::Array<capnp::word> words_;
    std::unique_ptr<capnp::FlatArrayMessageReader> reader_;
    ::PotentialConfig::Reader root_;
    capnp::DynamicStruct::Reader values_;
    bool configured_ = false;
#endif
};

#ifdef GPR_FACTORY_SCHEMA
template <class Reader>
std::vector<unsigned char> serializeConfig(Reader reader)
{
    capnp::MallocMessageBuilder message;
    message.setRoot(reader);
    const auto words = capnp::messageToFlatArray(message);
    const auto bytes = words.asBytes();
    return {bytes.begin(), bytes.end()};
}
#endif

/// Constructs a backend whose settings are resolved. It may refer to the
/// Parameters its maker read.
using Constructor = std::function<Instance()>;
/// Reads and checks the settings of a backend without constructing it.
using Maker = std::function<Constructor(const RgpotRequest&, Parameters&)>;
struct Entry {
    const char* name;
    std::vector<std::string> aliases;
    Maker make;
    const char* requirement;
};

#if defined(RGPOT_HAS_EXPR) && defined(GPR_FACTORY_SCHEMA)
Instance expressionTree(::ExprParams::Reader params);

Instance expressionLeaf(::PotentialSpec::Reader leaf)
{
    RgpotRequest request;
    capnp::MallocMessageBuilder message;
    auto config = message.initRoot<::PotentialConfig>();
    switch (leaf.which()) {
        case ::PotentialSpec::NWCHEM:
            request.potential = "nwchem";
            config.setNwchem(leaf.getNwchem());
            break;
        case ::PotentialSpec::CPMD:
            request.potential = "cpmd";
            config.setCpmd(leaf.getCpmd());
            break;
#ifdef GPR_SCHEMA_HAS_CP2K_CONFIG
        case ::PotentialSpec::CP2K:
            request.potential = "cp2k";
            config.setCp2k(leaf.getCp2k());
            break;
#endif
        case ::PotentialSpec::UMA:
            request.potential = "uma";
            config.setUma(leaf.getUma());
            break;
        case ::PotentialSpec::METATOMIC:
            request.potential = "metatomic";
            config.setMetatomic(leaf.getMetatomic());
            break;
        case ::PotentialSpec::BUILTIN:
            request.potential = leaf.getBuiltin().getName().cStr();
            if (leaf.getBuiltin().getLibrary().size() != 0)
                throw std::invalid_argument(
                    "Native expression leaves do not load engine libraries");
            message.setRoot(leaf.getBuiltin().getConfig());
            break;
        default:
            throw std::invalid_argument(
                "Expression leaf requires a compiled rgpot backend");
    }
    request.config =
        serializeConfig(message.getRoot<::PotentialConfig>().asReader());
    return makeRgpotPotential(request);
}

Instance expressionTree(::ExprParams::Reader params)
{
    if (params.getExpression().size() == 0 || params.getTerms().size() == 0)
        throw std::invalid_argument(
            "expr requires an expression and named terms");
    std::vector<rgpot::ExprPot::Term> children;
    for (auto term: params.getTerms()) {
        auto child = term.getPot();
        if (child.isExpr())
            children.emplace_back(term.getName().cStr(),
                                  expressionTree(child.getExpr()));
        else if (child.isPotential())
            children.emplace_back(term.getName().cStr(),
                                  expressionLeaf(child.getPotential()));
        else
            throw std::invalid_argument(
                "Expression terms must contain a potential or an expression");
    }
    return std::make_unique<rgpot::ExprPot>(params.getExpression().cStr(),
                                            std::move(children));
}

Constructor expression(const RgpotRequest&, Parameters& parameters)
{
    if (!parameters.configured())
        throw std::invalid_argument("expr requires PotentialConfig.expr");
    return
        [&parameters] { return expressionTree(parameters.root().getExpr()); };
}
#endif

#if defined(GPR_FACTORY_NWCHEM) || defined(GPR_FACTORY_CPMD) || \
    defined(GPR_FACTORY_CP2K)
template <class Message, class Backend>
std::unique_ptr<Backend> fromNativeParams(const Parameters& parameters)
{
    if (parameters.configured())
        return std::make_unique<Backend>(parameters.values().as<Message>());
    capnp::MallocMessageBuilder message;
    return std::make_unique<Backend>(message.initRoot<Message>().asReader());
}
#endif

#ifdef GPR_FACTORY_ORCA
std::string trimmedOrca(const std::string& text)
{
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

void appendOrcaWords(std::string& dest, const std::string& words)
{
    if (words.empty()) return;
    dest += (dest.empty() ? "" : " ") + words;
}

// CRLF and a lone CR become '\n' so a later line split stores no 0x0d.
std::string orcaLineEndings(const std::string& text)
{
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '\r') {
            out.push_back(text[i]);
            continue;
        }
        out.push_back('\n');
        if (i + 1 < text.size() && text[i + 1] == '\n') ++i;
    }
    return out;
}

// Same lowering as rgpot PotentialFactory.cc orcacFrom, after keyword
// line endings are folded to '\n'. The first method token is the method
// and the rest join keywords. A one-line keyword value drops one leading
// '!'. A '%' line, or a value that spans lines, keeps each '!' line in
// keywords and the other lines in blocks. An empty method is returned
// empty; ORCACPot records ORCACConfig::method is required and skips
// orcac_create.
rgpot::ORCACConfig orcaSession(Parameters& p)
{
    if (p.get("keep_files", false))
        throw std::invalid_argument(
            "makePotential: ORCACPot does not take ORCAParams "
            "keepFiles; liborcac ABI 1 always removes its "
            "run directory");
    rgpot::ORCACConfig c;
    const std::string method = trimmedOrca(p.get("method", std::string{}));
    const auto split = method.find_first_of(" \t");
    c.method = method.substr(0, split);
    if (split != std::string::npos)
        appendOrcaWords(c.keywords, trimmedOrca(method.substr(split)));
    c.basis = trimmedOrca(p.get("basis", std::string{}));
    const std::string keywords =
        trimmedOrca(orcaLineEndings(p.get("keywords", std::string{})));
    if (keywords.find('\n') == std::string::npos &&
        keywords.rfind('%', 0) != 0) {
        appendOrcaWords(c.keywords, trimmedOrca(keywords.rfind('!', 0) == 0
                                                    ? keywords.substr(1)
                                                    : keywords));
    } else {
        std::size_t start = 0;
        while (start <= keywords.size()) {
            auto end = keywords.find('\n', start);
            if (end == std::string::npos) end = keywords.size();
            const std::string line = keywords.substr(start, end - start);
            const std::string word = trimmedOrca(line);
            if (word.rfind('!', 0) == 0)
                appendOrcaWords(c.keywords, trimmedOrca(word.substr(1)));
            else if (!word.empty())
                c.blocks += line + "\n";
            start = end + 1;
        }
    }
    c.executable = p.get("executable", std::string{});
    c.scratch_dir = p.get("scratch_dir", std::string{});
    c.charge = p.get("charge", 0);
    c.multiplicity = p.get("multiplicity", 1);
    c.nprocs = p.get("nprocs", 1);
    c.maxcore_mb = p.get("maxcore_mb", 1024);
    c.timeout_s = p.get("timeout_s", 3600.0);
    c.restart = p.get("restart", true);
    return c;
}
#endif

#if defined(RGPOT_HAS_METATOMIC) || defined(RGPOT_HAS_UMA)
struct TensorRuntime {
    int intraop_threads;
    int interop_threads;
    bool deterministic_algorithms;
};

TensorRuntime tensorRuntime(const std::string& backend, Parameters& p)
{
    return {p.get("intraop_threads", 1), p.get("interop_threads", 1),
            backend == "uma" && p.get("deterministic_algorithms", false)};
}

void applyTensorRuntime(const TensorRuntime& runtime)
{
    static std::mutex runtime_mutex;
    std::lock_guard lock(runtime_mutex);
    if (runtime.interop_threads > 0 &&
        at::get_num_interop_threads() != runtime.interop_threads)
        at::set_num_interop_threads(runtime.interop_threads);
    if (runtime.intraop_threads > 0) {
        at::set_num_threads(runtime.intraop_threads);
        if (at::get_num_threads() != runtime.intraop_threads)
            throw std::runtime_error(
                "The tensor runtime cannot apply intraopThreads");
    }
    if (runtime.deterministic_algorithms)
        at::globalContext().setDeterministicAlgorithms(true, false);
}
#endif

#ifdef RGPOT_HAS_METATOMIC
rgpot::MetatomicConfig metatomicConfig(const RgpotRequest& r, Parameters& p)
{
    rgpot::MetatomicConfig c;
    c.model_path = p.get("model_path", r.model_path);
    c.device = p.get("device", r.device);
    c.length_unit = p.get("length_unit", c.length_unit);
    c.extensions_directory =
        p.get("extensions_directory", c.extensions_directory);
    c.check_consistency = p.get("check_consistency", c.check_consistency);
    c.uncertainty_threshold =
        p.get("uncertainty_threshold", c.uncertainty_threshold);
    c.dtype_override = p.get("dtype_override", c.dtype_override);
    c.random_rotation = p.get("random_rotation", c.random_rotation);
    c.n_symmetry_rotations =
        p.get("n_symmetry_rotations", c.n_symmetry_rotations);
    c.so3_probe_scatter = p.get("so3_probe_scatter", c.so3_probe_scatter);
    const auto determinism = p.get("torch_determinism", std::string("fast"));
    if (determinism == "strict" || determinism == "deterministic")
        c.torch_determinism = rgpot::TorchDeterminismPolicy::Strict;
    else if (determinism != "fast")
        throw std::invalid_argument("torch_determinism must be fast or strict");
    c.engine_path = p.get("engine_path", c.engine_path);
    c.task_name =
        p.get("task_name",
              r.overrides.contains("task_name") ? r.task_name : c.task_name);
    c.charge = p.get("charge", r.charge);
    c.spin = p.get("spin", r.spin);
    c.attach_system_extras =
        p.get("attach_system_extras", c.attach_system_extras);
    if (c.model_path.empty())
        throw std::invalid_argument(
            "--model is required for metatomic (parameter model_path)");
    if (c.n_symmetry_rotations < 0)
        throw std::invalid_argument("n_symmetry_rotations must be nonnegative");
    requirePositiveParameter("spin", c.spin);
    return c;
}
#endif

const std::vector<Entry>& entries()
{
    static const std::vector<Entry> table = {
        {"lj",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             rgpot::LJConfig c;
             c.u0 = p.get("u0", c.u0);
             c.psi = p.get("psi", c.psi);
             c.cutoff = p.get("cutoff", c.cutoff);
             requirePositiveParameter("u0", c.u0);
             requirePositiveParameter("psi", c.psi);
             requirePositiveParameter("cutoff", c.cutoff);
             return [c] { return std::make_unique<rgpot::LJPot>(c); };
         },
         ""},
        {"lj_cluster",
         {"ljcluster"},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             rgpot::LJClusterConfig c;
             c.u0 = p.get("u0", c.u0);
             c.psi = p.get("psi", c.psi);
             c.cutoff = p.get("cutoff", c.cutoff);
             requirePositiveParameter("u0", c.u0);
             requirePositiveParameter("psi", c.psi);
             requirePositiveParameter("cutoff", c.cutoff);
             return [c] { return std::make_unique<rgpot::LJClusterPot>(c); };
         },
         ""},
        {"morse",
         {"morse_pt"},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             rgpot::MorseConfig c;
             c.De = p.get("De", c.De);
             c.a = p.get("a", c.a);
             c.re = p.get("re", c.re);
             c.cutoff = p.get("cutoff", c.cutoff);
             requirePositiveParameter("De", c.De);
             requirePositiveParameter("a", c.a);
             requirePositiveParameter("re", c.re);
             requirePositiveParameter("cutoff", c.cutoff);
             return [c] { return std::make_unique<rgpot::MorsePot>(c); };
         },
         ""},
        {"zbl",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             rgpot::ZBLConfig c;
             c.cut_inner = p.get("cut_inner", c.cut_inner);
             c.cut_global = p.get("cut_global", c.cut_global);
             requirePositiveParameter("cut_inner", c.cut_inner);
             if (!(c.cut_global > c.cut_inner))
                 throw std::invalid_argument(
                     "ZBL cut_global must exceed cut_inner");
             return [c] { return std::make_unique<rgpot::ZBLPot>(c); };
         },
         ""},
#if defined(GPR_FACTORY_CUH2_CPP) || defined(RGPOT_HAS_FORTRAN_POTS)
        {"cuh2",
         {},
         [](const RgpotRequest&, Parameters&) -> Constructor {
#ifdef GPR_FACTORY_CUH2_CPP
             return [] { return std::make_unique<rgpot::CuH2Pot>(); };
#elif defined(RGPOT_HAS_FORTRAN_POTS)
             return
                 [] { return std::make_unique<rgpot::fortranpots::CuH2Pot>(); };
#endif
         },
         ""},
#else
        {"cuh2", {}, {}, "rgpot CuH2 or Fortran kernels"},
#endif
#ifdef RGPOT_HAS_FORTRAN_POTS
#define FORTRAN_ENTRY(name, aliases, type)                                   \
    {name, aliases,                                                          \
     [](const RgpotRequest&, Parameters&) -> Constructor {                   \
         return [] { return std::make_unique<rgpot::fortranpots::type>(); }; \
     },                                                                      \
     ""}
#else
#define FORTRAN_ENTRY(name, aliases, type)            \
    {                                                 \
        name, aliases, {}, "rgpot Fortran potentials" \
    }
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
         [](const RgpotRequest& r, Parameters& p) -> Constructor {
             rgpot::XTBConfig c;
             const bool alias = r.potential != "xtb";
             const auto method =
                 p.get("method", alias ? r.potential : std::string("gfn2"));
             if (alias && method != r.potential)
                 throw std::invalid_argument(
                     "potential '" + r.potential +
                     "' names its xTB method; use xtb to select method=" +
                     method);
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
             requirePositiveParameter("accuracy", c.accuracy);
             requirePositiveParameter("electronic_temperature",
                                      c.electronic_temperature);
             requirePositiveParameter("max_iterations", c.max_iterations);
             if (c.uhf < 0)
                 throw std::invalid_argument("uhf must be nonnegative");
             return [c] { return std::make_unique<rgpot::XTBPot>(c); };
         },
         "libxtb"},
#else
        {"xtb", {"gfn2", "gfn1", "gfn0", "gfnff"}, {}, "rgpot xTB support"},
#endif
#ifdef RGPOT_HAS_TBLITE
        {"tblite",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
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
             requirePositiveParameter("accuracy", c.accuracy);
             requirePositiveParameter("electronic_temperature",
                                      c.electronic_temperature);
             requirePositiveParameter("max_iterations", c.max_iterations);
             if (c.uhf < 0)
                 throw std::invalid_argument("uhf must be nonnegative");
             return [c] { return std::make_unique<rgpot::TBLitePot>(c); };
         },
         "libtblite"},
#else
        {"tblite", {}, {}, "rgpot tblite support"},
#endif
#ifdef RGPOT_HAS_DFTD3
        {"d3",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             rgpot::D3Config c;
             c.functional = p.get("functional", c.functional);
             c.atm = p.get("atm", c.atm);
             const auto damping = p.get("damping", std::string("bj"));
             if (damping == "zero")
                 c.damping = rgpot::D3Damping::Zero;
             else if (damping != "bj")
                 throw std::invalid_argument("d3 damping must be bj or zero");
             return [c] { return std::make_unique<rgpot::D3Pot>(c); };
         },
         "s-dftd3 dispersion correction"},
#else
        {"d3", {}, {}, "rgpot D3 support (dispersion correction)"},
#endif
#ifdef RGPOT_HAS_DFTD4
        {"d4",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             rgpot::D4Config c;
             c.functional = p.get("functional", c.functional);
             c.atm = p.get("atm", c.atm);
             c.charge = p.get("charge", c.charge);
             return [c] { return std::make_unique<rgpot::D4Pot>(c); };
         },
         "dftd4 dispersion correction"},
#else
        {"d4", {}, {}, "rgpot D4 support (dispersion correction)"},
#endif
#if defined(RGPOT_HAS_EXPR) && defined(GPR_FACTORY_SCHEMA)
        {"expr", {}, expression, "named rgpot potential terms"},
#else
        {"expr", {}, {}, "rgpot expression support"},
#endif
#ifdef GPR_FACTORY_MOPAC
        {"mopac",
         {},
         [](const RgpotRequest& r, Parameters& p) -> Constructor {
             rgpot::MOPACPot::Config c;
             c.charge = p.get("charge", r.mopac_charge);
             c.spin = p.get("spin", r.mopac_spin);
             c.model = p.get("model", r.mopac_model);
             c.tolerance = p.get("tolerance", c.tolerance);
             c.max_time = p.get("max_time", c.max_time);
             c.engine_path = p.get("engine_path", c.engine_path);
             requirePositiveParameter("tolerance", c.tolerance);
             requirePositiveParameter("max_time", c.max_time);
             return [c] {
                 auto result = std::make_unique<rgpot::MOPACPot>(c);
                 if (!result->available())
                     throw PotentialUnavailable(
                         "MOPAC unavailable: set MOPACC_LIBRARY to "
                         "libmopacc.so");
                 return result;
             };
         },
         "libmopacc.so"},
#else
        {"mopac", {}, {}, "rgpot MOPAC frontend"},
#endif
#ifdef GPR_FACTORY_NWCHEM
        {"nwchem",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             return [&p] {
                 auto result =
                     fromNativeParams<::NWChemParams, rgpot::NWChemPot>(p);
                 if (!result->available())
                     throw PotentialUnavailable(
                         "NWChem unavailable: set NWCHEMC_LIBRARY to "
                         "libnwchemc.so");
                 return result;
             };
         },
         "libnwchemc.so; native NWChemParams"},
#else
        {"nwchem", {}, {}, "rgpot NWChem frontend and Cap'n Proto"},
#endif
#ifdef GPR_FACTORY_CPMD
        {"cpmd",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             return [&p] {
                 auto result =
                     fromNativeParams<::CPMDParams, rgpot::CPMDPot>(p);
                 if (!result->available())
                     throw PotentialUnavailable(
                         "CPMD unavailable: libcpmdc did not load or refused "
                         "the session; set CPMDC_LIBRARY to libcpmdc.so");
                 return result;
             };
         },
         "libcpmdc.so; native CPMDParams"},
#else
        {"cpmd", {}, {}, "rgpot CPMD frontend and Cap'n Proto"},
#endif
#ifdef GPR_FACTORY_CP2K
        {"cp2k",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             return [&p] {
                 auto result =
                     fromNativeParams<::CP2KParams, rgpot::CP2KPot>(p);
                 if (!result->available())
                     throw PotentialUnavailable(
                         "CP2K unavailable: " + result->loadError() +
                         "; set CP2KC_LIBRARY to libcp2kc_rgpot.so");
                 return result;
             };
         },
         "libcp2kc_rgpot.so; native CP2KParams"},
#else
        {"cp2k", {}, {}, "rgpot CP2K frontend and Cap'n Proto"},
#endif
#ifdef GPR_FACTORY_ORCA
        {"orca",
         {},
         [](const RgpotRequest&, Parameters& p) -> Constructor {
             const auto session = orcaSession(p);
             if (!p.configured() && session.method.empty())
                 throw std::invalid_argument(
                     "orca requires a method: PotentialConfig.orca or the "
                     "parameter method");
             return [session] {
                 auto result = std::make_unique<rgpot::ORCACPot>(session);
                 // An empty method loads the library, sets load_error, and
                 // returns before orcac_create. Other load failures surface.
                 if (!result->available() &&
                     result->loadError().find(
                         "ORCACConfig::method is required") ==
                         std::string::npos)
                     throw PotentialUnavailable(
                         "ORCA unavailable: " + result->loadError() +
                         "; set ORCAC_LIBRARY to liborcac.so");
                 return result;
             };
         },
         "liborcac.so; PotentialConfig.orca or method"},
#else
        {"orca", {}, {}, "rgpot ORCA frontend and Cap'n Proto"},
#endif
#ifdef RGPOT_HAS_SKALA
        {"skala",
         {},
         [](const RgpotRequest& r, Parameters& p) -> Constructor {
             rgpot::SkalaConfig c;
             if (!r.basis.empty()) c.basis = r.basis;
             if (!r.xc.empty()) c.xc = r.xc;
             c.basis = p.get("basis", c.basis);
             c.xc = p.get("xc", c.xc);
             c.charge = p.get("charge", r.molecular_charge);
             c.multiplicity = p.get("multiplicity", r.multiplicity);
             c.engine_path = p.get("engine_path", c.engine_path);
             c.nwchem_root = p.get("nwchem_root", c.nwchem_root);
             requirePositiveParameter("multiplicity", c.multiplicity);
             return [c] { return std::make_unique<rgpot::SkalaPot>(c); };
         },
         "libnwchemc.so with Skala"},
#else
        {"skala", {}, {}, "rgpot Skala support"},
#endif
#ifdef RGPOT_HAS_UMA
        {"uma",
         {"omol"},
         [](const RgpotRequest& r, Parameters& p) -> Constructor {
             rgpot::UmaConfig c;
             c.model_path = p.get("model_path", r.model_path);
             c.device = p.get("device", r.device);
             c.task_name = p.get("task_name", r.task_name);
             c.charge = p.get("charge", r.charge);
             c.spin = p.get("spin", r.spin);
             const auto cutoff = p.get("cutoff", c.cutoff);
             const auto neighbors = p.get("max_neighbors", c.max_neighbors);
             if (cutoff > 0.0) c.cutoff = cutoff;
             if (neighbors > 0) c.max_neighbors = neighbors;
             if (c.model_path.empty())
                 throw std::invalid_argument(
                     "--model is required for uma/omol (parameter "
                     "model_path)");
             requirePositiveParameter("spin", c.spin);
             requirePositiveParameter("cutoff", c.cutoff);
             requirePositiveParameter("max_neighbors", c.max_neighbors);
             const auto runtime = tensorRuntime("uma", p);
             return [c, runtime] {
                 applyTensorRuntime(runtime);
                 requireAotiPackageRunsOnHost(c.model_path);
                 return std::make_unique<rgpot::UmaPot>(c);
             };
         },
         "UMA model"},
#else
        {"uma", {"omol"}, {}, "rgpot UMA support"},
#endif
#ifdef RGPOT_HAS_METATOMIC
        {"metatomic",
         {},
         [](const RgpotRequest& r, Parameters& p) -> Constructor {
             const auto c = metatomicConfig(r, p);
             const auto runtime = tensorRuntime("metatomic", p);
             return [c, runtime] {
                 applyTensorRuntime(runtime);
                 return makeRgpotMetatomicPotential(c);
             };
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
    const auto constructor = entry->make(request, parameters);
    // A mistyped key is reported before a library or a model is loaded.
    parameters.finish();
    return constructor();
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
        << "UMA, CPMD, CP2K and LAMMPS use the engine path by default; "
           "--oracle-path direct selects the compiled backend.\n"
        << "Compiled frontends can require external libraries or model "
           "files.\n";
    return out.str();
}

std::vector<unsigned char> readPotentialConfig(const std::string& path)
{
    if (path.empty()) return {};
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::invalid_argument("Cannot open PotentialConfig: " + path);
    std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(input), {}};
    if (input.bad() || bytes.empty())
        throw std::invalid_argument("Cannot read PotentialConfig: " + path);
    return bytes;
}

std::vector<unsigned char> potentialConfigArm(
    const std::vector<unsigned char>& config, const std::string& potential)
{
    RgpotRequest request;
    request.potential = potential;
    request.config = config;
    Parameters parameters(request);
#ifdef GPR_FACTORY_SCHEMA
    if (parameters.configured()) return serializeConfig(parameters.values());
#endif
    return {};
}

void applyRgpotConfig(RgpotRequest& request)
{
    Parameters parameters(request);
    const auto name = canonicalRgpotName(request.potential);
#ifdef GPR_FACTORY_SCHEMA
    if (parameters.configured() && !request.overrides.empty()) {
        capnp::MallocMessageBuilder message;
        message.setRoot(parameters.root());
        auto root = capnp::toDynamic(message.getRoot<::PotentialConfig>());
        KJ_IF_MAYBE (field, root.which()) {
            auto native = root.get(*field).as<capnp::DynamicStruct>();
            const auto set = [&](const char* key, const char* field_name,
                                 auto value) {
                if (!request.overrides.contains(key)) return;
                // e75577bd's MetatomicParams has no charge, spin, or task
                // name. Skip an override the pinned schema cannot store.
                KJ_IF_MAYBE (found,
                             native.getSchema().findFieldByName(field_name)) {
                    native.set(*found, value);
                }
            };
            if (name == "uma" || name == "metatomic") {
                set("model_path", "modelPath",
                    capnp::Text::Reader(request.model_path));
                set("device", "device", capnp::Text::Reader(request.device));
                set("task_name", "taskName",
                    capnp::Text::Reader(request.task_name));
                set("charge", "charge", request.charge);
                set("spin", "spin", request.spin);
            } else if (name == "mopac") {
                set("charge", "charge", request.mopac_charge);
                set("spin", "spin", request.mopac_spin);
                set("model", "model", request.mopac_model);
            }
        }
        request.config =
            serializeConfig(message.getRoot<::PotentialConfig>().asReader());
    }
#endif
    if (name == "uma" || name == "metatomic") {
        request.model_path = parameters.get("model_path", request.model_path);
        request.device = parameters.get("device", request.device);
        request.task_name = parameters.get("task_name", request.task_name);
        request.charge = parameters.get("charge", request.charge);
        request.spin = parameters.get("spin", request.spin);
    }
}

void configureRgpotRuntime(const RgpotRequest& request)
{
    const auto name = canonicalRgpotName(request.potential);
    if (name != "uma" && name != "metatomic") return;
#if defined(RGPOT_HAS_METATOMIC) || defined(RGPOT_HAS_UMA)
    Parameters parameters(request);
    applyTensorRuntime(tensorRuntime(name, parameters));
#endif
}

#ifdef RGPOT_HAS_METATOMIC
rgpot::MetatomicConfig makeRgpotMetatomicConfig(const RgpotRequest& request)
{
    Parameters parameters(request);
    return metatomicConfig(request, parameters);
}

std::unique_ptr<rgpot::PotentialBase> makeRgpotMetatomicPotential(
    const rgpot::MetatomicConfig& config)
{
    return std::make_unique<rgpot::MetatomicPot>(config);
}

#endif

std::unique_ptr<rgpot::PotentialBase> makeRgpotPotential(
    const RgpotRequest& request)
{
    if (request.thread_count < 1)
        throw std::invalid_argument("rgpot thread count must be at least one");
    Parameters parameters(request);
    auto potential = construct(request, parameters);
    const auto configure_threads = [&]<class Potential>(Potential& instance) {
        if constexpr (requires {
                          instance.setThreadCount(request.thread_count);
                      })
            instance.setThreadCount(request.thread_count);
    };
    configure_threads(*potential);
    return potential;
}

}  // namespace pot
