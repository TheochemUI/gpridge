// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POTENTIALS_ENGINEREGISTRY_H_
#define GPR_POTENTIALS_ENGINEREGISTRY_H_

#include <future>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "EnginePotential.h"

namespace pot {

/// What a driver knows when it asks for a potential by name.
struct EngineRequest {
    /// Optional canonical rgpot PotentialConfig shared with the direct path.
    std::vector<unsigned char> potential_config;
    std::string potential;           ///< --potential: uma, omol, metatomic, ...
    std::string model_path;          ///< --model
    std::string device = "cpu";      ///< --device
    std::string task_name = "omol";  ///< --task-name (UMA task head)
    int charge = 0;                  ///< --uma-charge
    int spin = 1;                    ///< --uma-spin (multiplicity)
    std::string library;     ///< --potential-library: overrides the table
    std::string engine_dir;  ///< --engine-dir: where the table's names live
    /// --cpmd-scf-max-iter: SCF steps one CPMD force call may spend. The
    /// engine reports a call that reaches it as a failed evaluation, which
    /// the search rejects instead of taking an unconverged energy.
    int cpmd_scf_max_iter = 400;
    /// --cpmd-scf-convergence: CPMD's CONVERGENCE ORBITALS criterion.
    double cpmd_scf_convergence = 1.0e-5;
    /// --cp2k-eps-scf: CP2K's &SCF EPS_SCF for the default cp2k deck.
    double cp2k_eps_scf = 1.0e-9;
    /// --cp2k-max-scf: CP2K's inner &SCF MAX_SCF. A call whose outer loop
    /// ends unconverged is a failed evaluation the search rejects.
    int cp2k_max_scf = 30;
    /// &OUTER_SCF MAX_SCF of the default cp2k deck; 0 drops the outer loop.
    int cp2k_outer_max_scf = 10;
    /// --lammps-params: pair style, coefficients and type map for lammps.
    std::string lammps_params_path;
    /// Directory of the running executable, for the default search; empty
    /// takes it from /proc/self/exe.
    std::string executable_dir;
    /// --potential-params or [oracle.plugin] params_path: a file whose bytes
    /// are the engine's parameters message, handed to rgpot_engine_create
    /// unread. Set, or with params_payload set, the request is a plugin
    /// request: the library is taken as given and the name table is not
    /// consulted, so any engine plugin loads without an entry here.
    std::string params_path;
    /// The parameters message itself ([oracle.plugin] opaquePayload). Wins
    /// over params_path.
    std::vector<unsigned char> params_payload;
    /// [oracle.plugin] pluginName, for the startup report only.
    std::string plugin_name;
};

/// An engine request from key=value settings. Every engine takes library,
/// engine_dir and params_path. UMA reads model_path, task_name, device, charge
/// and spin; metatomic model_path and device; CPMD cpmd_scf_max_iter and
/// cpmd_scf_convergence; CP2K cp2k_eps_scf, cp2k_max_scf and
/// cp2k_outer_max_scf; LAMMPS lammps_params. The file of params_path is the
/// whole message of its engine, so only device, which also selects the torch
/// library to load, is taken beside it. Any other key, a value that does not
/// parse and a missing library, model or LAMMPS file throw
/// std::invalid_argument naming the key.
EngineRequest engineRequestFromSettings(
    const std::string& potential,
    const std::map<std::string, std::string>& settings);

/// A name resolved to an engine library and the capnp params message it takes.
struct EngineBinding {
    std::string library;                ///< path or soname for dlopen
    std::string params_arm;             ///< capnp root struct, e.g. UmaParams
    std::vector<unsigned char> config;  ///< flat-array message
    std::string model_path;             ///< the model the engine will load
    /// Directories looked in for the table's library name, in order. Empty
    /// when the library was given explicitly.
    std::vector<std::string> searched;
};

/// Which route a run takes to its potential, and why.
struct OraclePathChoice {
    bool engine = false;
    std::string reason;
};

/// True when the registry has an engine that loads through the generic
/// rgpot_engine_* table (UMA, CPMD, CP2K, LAMMPS).
bool engineIsGeneric(const std::string& potential);

/// True when the request carries its engine's parameters message (a params
/// path or payload), which makes it a plugin request.
bool engineRequestIsPlugin(const EngineRequest& request);

/// Pick the route. @p requested is "engine" or "direct" as given on the
/// command line, or empty/"auto" for the default: the engine for a potential
/// with a generic engine, the compiled-in backend for the rest, and for all
/// of them when the binary has no Cap'n Proto. An explicit request is always
/// honoured; a missing engine library is then an error, never a fall back.
OraclePathChoice selectOraclePath(const std::string& requested,
                                  const std::string& potential);

/// As above; @p plugin (engineRequestIsPlugin) makes the engine the default
/// for any name, since the request names the library and its parameters.
OraclePathChoice selectOraclePath(const std::string& requested,
                                  const std::string& potential, bool plugin);

/// One startup line (gpr/StartupReport.h): "[startup] oracle path=engine
/// potential=uma reason=\"...\"".
std::string formatOraclePath(const OraclePathChoice& choice,
                             const std::string& potential);

/// Record the choice on the active tracking run as `oracle.path`.
bool recordOraclePath(const OraclePathChoice& choice);

/// Directories searched for a table library when no --engine-dir is given,
/// in order: --engine-dir (listed first when present), $RGPOT_ENGINE_PATH
/// (colon separated), the install prefix's lib and lib64 next to the
/// executable, the executable's own directory, then the build tree's rgpot
/// subproject below it.
std::vector<std::string> engineSearchDirectories(const EngineRequest& request,
                                                 const std::string& potential);

/// True when the registry maps @p potential to an engine params arm.
bool engineRegistryKnows(const std::string& potential);

/// Resolve a potential name to a library and a config message. The library
/// is --potential-library when given, else the table's name under
/// --engine-dir, else under $RGPOT_ENGINE_PATH, else the bare name for the
/// loader's own search (rpath, LD_LIBRARY_PATH). A plugin request takes its
/// config message from params_payload or params_path and needs no table
/// entry; its library is --potential-library, or the table's name when the
/// potential has one, and a bare library name is searched the same way.
bool resolveEngine(const EngineRequest& request, EngineBinding& binding,
                   std::string& err);

/// resolveEngine followed by EnginePotential::open.
std::unique_ptr<EnginePotential> openEngine(const EngineRequest& request,
                                            std::string& err,
                                            EngineBinding* binding = nullptr,
                                            int oracle_threads = 1);

/// What a run needs to state about the engine that answered it.
struct EngineReport {
    std::string library;        ///< as requested of the loader
    std::string resolved_path;  ///< file the loader mapped
    std::string params_arm;     ///< capnp root struct the engine read
    int abi_version = 0;        ///< rgpot_engine_abi_version()
    std::string model_path;     ///< empty for engines that load no model
    std::string model_sha256;   ///< digest of the model file; empty if unread
};

/// Describe a loaded engine. Hashes the model file, so call it once at
/// startup rather than per evaluation.
EngineReport reportEngine(const EnginePotential& engine,
                          const EngineBinding& binding);

/// The same report with the model digest supplied by the caller: the
/// value of startModelDigest(binding.model_path), so no file is read here.
EngineReport reportEngine(const EnginePotential& engine,
                          const EngineBinding& binding,
                          const std::string& model_sha256);

/// Hash a model file on a worker thread. The digest equals the one
/// reportEngine computes, and an empty path yields an empty digest. A
/// driver starts it on the reporting rank before it loads the engine, so
/// the read of the file overlaps the load instead of following it.
std::shared_future<std::string> startModelDigest(const std::string& model_path);

/// One startup line (gpr/StartupReport.h): "[startup] engine library=...
/// abi=1 arm=UmaParams model=... sha256=...".
std::string formatEngineReport(const EngineReport& report);

/// Write the report into the active tracking run as `engine.*` parameters,
/// when one is active. Returns whether a run took it.
bool recordEngineProvenance(const EngineReport& report);

}  // namespace pot

#endif
