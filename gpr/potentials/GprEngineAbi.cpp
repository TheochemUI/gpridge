// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// libgpr_engine.so: the learning GP behind the generic rgpot engine C
// ABI. A host that can dlopen a potential plugin --
// eOn through GenericEngineLoader, ASE through the rgpot bindings --
// gets learn-on-the-fly with no loop ownership and no knowledge of
// the GP: it supplies the oracle through the callbacks struct and
// calls force() as usual.

#define RGPOT_ENGINE_BUILD
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "ActiveGP.h"
#include "AotiPackageIsa.h"
#include "NestedEngineOracle.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/neb/Session.h"
#include "rgpot_engine_c_abi.h"

#if defined(USE_CAPNP) && __has_include("rgpot/rpc/Potentials.capnp.h")
#define GPR_ENGINE_HAS_POTENTIAL_SPEC 1
#include <capnp/message.h>
#include <capnp/serialize.h>

#include "rgpot/rpc/Potentials.capnp.h"

namespace {

/// Re-serialise one arm of a PotentialSpec as the standalone message the
/// arm's own engine expects. Each engine parses its params struct as the
/// root of a flat message, so a nested reader cannot be handed over
/// directly; it has to be copied into a message of its own.
template <typename Reader, typename Builder>
std::vector<unsigned char> reserialise(Reader src)
{
    capnp::MallocMessageBuilder msg;
    msg.setRoot(src);
    const kj::Array<capnp::word> words = capnp::messageToFlatArray(msg);
    const kj::ArrayPtr<const kj::byte> bytes = words.asBytes();
    return std::vector<unsigned char>(bytes.begin(), bytes.end());
}

/// Which arm the spec carries, and the bytes that arm's engine wants.
/// Returns false with `err` set when the arm has no engine plugin.
bool oracleFromSpec(::PotentialSpec::Reader spec, std::string& library,
                    std::vector<unsigned char>& config, std::string& err)
{
    switch (spec.which()) {
        case ::PotentialSpec::UMA:
            // A package compiled for CPU extensions this host lacks would
            // stop at its first force call with SIGILL.
            try {
                pot::requireAotiPackageRunsOnHost(
                    spec.getUma().getModelPath().cStr());
            } catch (const std::exception& error) {
                err = error.what();
                return false;
            }
            library = pot::engineLibraryForSpecArm("uma");
            config = reserialise<::UmaParams::Reader, ::UmaParams::Builder>(
                spec.getUma());
            return true;
        case ::PotentialSpec::METATOMIC:
            library = pot::engineLibraryForSpecArm("metatomic");
            config =
                reserialise<::MetatomicParams::Reader,
                            ::MetatomicParams::Builder>(spec.getMetatomic());
            return true;
        case ::PotentialSpec::NWCHEM:
            library = pot::engineLibraryForSpecArm("nwchem");
            config =
                reserialise<::NWChemParams::Reader, ::NWChemParams::Builder>(
                    spec.getNwchem());
            return true;
        case ::PotentialSpec::CPMD:
            library = pot::engineLibraryForSpecArm("cpmd");
            config = reserialise<::CPMDParams::Reader, ::CPMDParams::Builder>(
                spec.getCpmd());
            return true;
#ifdef GPR_SCHEMA_HAS_CP2K_CONFIG
        case ::PotentialSpec::CP2K:
            library = pot::engineLibraryForSpecArm("cp2k");
            config = reserialise<::CP2KParams::Reader, ::CP2KParams::Builder>(
                spec.getCp2k());
            return true;
#endif
        case ::PotentialSpec::LAMMPS:
            library = pot::engineLibraryForSpecArm("lammps");
            config =
                reserialise<::LammpsParams::Reader, ::LammpsParams::Builder>(
                    spec.getLammps());
            return true;
        case ::PotentialSpec::BUILTIN: {
            const auto b = spec.getBuiltin();
            library = b.getLibrary().size() > 0
                          ? std::string(b.getLibrary().cStr())
                          : pot::engineLibraryForSpecArm(b.getName().cStr());
            if (library.empty()) {
                err = std::string("oracle arm 'builtin' names '") +
                      b.getName().cStr() +
                      "', which has no engine plugin; give it an explicit "
                      "library path";
                return false;
            }
            config.clear();
            return true;
        }
    }
    err = "oracle spec carries no arm";
    return false;
}

}  // namespace
#endif

struct RgpotEnginePot {
    std::shared_ptr<gpr::neb::ActiveLearningSession> session;
    std::unique_ptr<pot::ActiveGP> surrogate;
    RgpotEngineCallbacks callbacks{};
    bool callbacks_set = false;
    pot::ActiveGP::Config config;
    bool session_configured = false;
    std::string reactant_path;
    // Oracle named by the config rather than registered by the host. A
    // host that cannot call set_callbacks -- eOn's loader does not --
    // still gets a usable engine this way.
    std::unique_ptr<pot::NestedEngineOracle> nested_oracle;
};

namespace {

void set_err(char* errbuf, std::size_t errlen, const char* msg)
{
    if (errbuf == nullptr || errlen == 0) return;
    std::snprintf(errbuf, errlen, "%s", msg != nullptr ? msg : "unknown");
}

/// Describe the host's system to the GP.
///
/// The session cannot be configured at create time: the ABI's create
/// call is handed a configuration blob, not a geometry, and the host
/// does not say what it is about to evaluate until it calls force.
/// Every atom is treated as moving, which is what a host asking a
/// potential for forces means by passing them.
void configureSessionForSystem(gpr::neb::ActiveLearningSession& session,
                               long n_atoms, const double* positions,
                               const int* atomic_nrs)
{
    const gpr::Index_t n = static_cast<gpr::Index_t>(n_atoms);
    std::vector<int> unique_species;
    std::vector<int> species_index(static_cast<std::size_t>(n), 0);
    for (gpr::Index_t i = 0; i < n; ++i) {
        const int z = atomic_nrs != nullptr ? atomic_nrs[i] : 1;
        auto found = std::find(unique_species.begin(), unique_species.end(), z);
        if (found == unique_species.end()) {
            species_index[i] = static_cast<int>(unique_species.size());
            unique_species.push_back(z);
        } else {
            species_index[i] =
                static_cast<int>(std::distance(unique_species.begin(), found));
        }
    }

    gpr::AtomsConfiguration cfg;
    cfg.positions.resize(1, 3 * n);
    for (gpr::Index_t i = 0; i < 3 * n; ++i) {
        cfg.positions(0, i) = positions != nullptr ? positions[i] : 0.0;
    }
    cfg.is_frozen.resize(1, n);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n);
    cfg.atomicNrs.resize(1, n);
    cfg.type.resize(1, n);
    for (gpr::Index_t i = 0; i < n; ++i) {
        cfg.id(0, i) = static_cast<int>(i);
        cfg.atomicNrs(0, i) = atomic_nrs != nullptr ? atomic_nrs[i] : 1;
        cfg.type(0, i) = species_index[static_cast<std::size_t>(i)];
    }
    cfg.atoms_mov.resize(n);
    cfg.atoms_mov.type.resize(1, n);
    cfg.atoms_mov.type = cfg.type;
    cfg.atoms_mov.positions.resize(1, 3 * n);
    cfg.atoms_mov.positions = cfg.positions;

    // One pairtype per unordered pair of species present, which is what
    // the covariance function indexes its lengthscales by.
    const gpr::Index_t n_species =
        static_cast<gpr::Index_t>(unique_species.size());
    cfg.pairtype.resize(n_species, n_species);
    cfg.pairtype.setConstant(EMPTY);
    cfg.n_pt = 0;
    aux::ProblemSetUp problem;
    problem.setPairtypeForMovingAtoms(cfg.atoms_mov.type, cfg.n_pt,
                                      cfg.pairtype);

    session.gp_setup = [cfg](gpr::InputParameters& params,
                             gpr::AtomsConfiguration& atoms) {
        atoms = cfg;
        params.report_level.value = 0;
    };
    session.initialise();
}

/// Build the surrogate on first use: the oracle only exists once the
/// host has registered its callbacks.
bool ensure_surrogate(RgpotEnginePot* pot, char* errbuf, std::size_t errlen,
                      long n_atoms, const double* positions,
                      const int* atomic_nrs)
{
    if (pot->surrogate) return true;
    if (pot->nested_oracle != nullptr && !pot->callbacks_set) {
        // Config-named oracle: build the surrogate against the engine the
        // spec pointed at, with no host involvement at all.
        if (pot->surrogate == nullptr) {
            pot->surrogate = std::make_unique<pot::ActiveGP>(
                pot->session, pot->nested_oracle->asOracle(), pot->config);
        }
        return true;
    }
    if (!pot->callbacks_set || pot->callbacks.oracle == nullptr) {
        set_err(errbuf, errlen,
                "gpr engine: no oracle; call rgpot_engine_set_callbacks first");
        return false;
    }
    if (!pot->session_configured) {
        if (n_atoms <= 0) {
            set_err(errbuf, errlen,
                    "gpr engine: cannot configure the model without a system");
            return false;
        }
        try {
            configureSessionForSystem(*pot->session, n_atoms, positions,
                                      atomic_nrs);
            pot->session_configured = true;
        } catch (const std::exception& e) {
            set_err(errbuf, errlen, e.what());
            return false;
        }
    }
    RgpotEngineCallbacks cb = pot->callbacks;
    auto oracle = [cb](long n_atoms, const double* positions,
                       const int* atomic_nrs, const double* box, double* energy,
                       double* forces) -> int {
        return cb.oracle(cb.ctx, n_atoms, positions, atomic_nrs, forces, energy,
                         box);
    };
    try {
        pot->surrogate = std::make_unique<pot::ActiveGP>(
            pot->session, std::move(oracle), pot->config);
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return false;
    }
    if (cb.on_acquire != nullptr) {
        pot->surrogate->setAcquireHook(
            [cb](pot::ActiveGP::AcquireReason reason) {
                rgpot_engine_acquire_reason r = RGPOT_ACQUIRE_VARIANCE;
                switch (reason) {
                    case pot::ActiveGP::AcquireReason::Certify:
                        r = RGPOT_ACQUIRE_CERTIFY;
                        break;
                    case pot::ActiveGP::AcquireReason::Batch:
                        r = RGPOT_ACQUIRE_BATCH;
                        break;
                    case pot::ActiveGP::AcquireReason::Reject:
                        r = RGPOT_ACQUIRE_REJECT;
                        break;
                    default:
                        break;
                }
                cb.on_acquire(cb.ctx, r);
            });
    }
    if (cb.on_model_update != nullptr) {
        pot->surrogate->setModelUpdateHook(
            [cb](std::uint64_t epoch) { cb.on_model_update(cb.ctx, epoch); });
    }
    return true;
}

}  // namespace

extern "C" {

int rgpot_engine_abi_version(void)
{
    return RGPOT_ENGINE_ABI_VERSION;
}

int rgpot_engine_available(void)
{
    return 1;
}

RgpotEnginePot* rgpot_engine_create(const void* config, std::size_t config_len,
                                    char* errbuf, std::size_t errlen)
{
    // The config arm will be a capnp GprParams message whose oracle
    // field is a nested PotentialSpec. Until that schema lands, accept
    // the interim gate struct so a host can at least turn on the
    // convergence certificate; dispatch is on the magic word, so the
    // capnp message can arrive here later without ambiguity. A config
    // that is neither is not silently ignored: a caller that meant to
    // configure the engine and did not would otherwise get a surface
    // that never checks its own convergence claim.
    try {
        auto pot = std::make_unique<RgpotEnginePot>();
        pot->session = std::make_shared<gpr::neb::ActiveLearningSession>();
        if (config != nullptr && config_len > 0) {
#ifdef GPR_ENGINE_HAS_POTENTIAL_SPEC
            // A capnp message is word-aligned and a multiple of a word;
            // the interim struct is neither, in general. Dispatch on that
            // before the magic check so a GprParams message is read as
            // one rather than rejected for the wrong size.
            if (config_len % sizeof(capnp::word) == 0 &&
                config_len != sizeof(RgpotEngineGprGate)) {
                try {
                    const kj::ArrayPtr<const capnp::word> words(
                        reinterpret_cast<const capnp::word*>(config),
                        config_len / sizeof(capnp::word));
                    capnp::FlatArrayMessageReader reader(words);
                    const auto params = reader.getRoot<::GprParams>();

                    if (params.getSigmaLoFactor() > 0.0)
                        pot->config.sigma_lo_factor = params.getSigmaLoFactor();
                    if (params.getSigmaHiFactor() > 0.0)
                        pot->config.sigma_hi_factor = params.getSigmaHiFactor();
                    pot->config.certify_below_force =
                        params.getCertifyBelowForce();
                    pot->config.refit_training_revisions =
                        params.getRefitTrainingRevisions();
                    if (!(pot->config.sigma_hi_factor >=
                          pot->config.sigma_lo_factor)) {
                        set_err(errbuf, errlen,
                                "gpr engine: need sigmaLoFactor <= "
                                "sigmaHiFactor");
                        return nullptr;
                    }

                    std::string library, oerr;
                    std::vector<unsigned char> ocfg;
                    if (!oracleFromSpec(params.getOracle(), library, ocfg,
                                        oerr)) {
                        set_err(errbuf, errlen,
                                ("gpr engine: " + oerr).c_str());
                        return nullptr;
                    }
                    pot->nested_oracle =
                        pot::NestedEngineOracle::open(library, ocfg, oerr);
                    if (pot->nested_oracle == nullptr) {
                        set_err(errbuf, errlen,
                                ("gpr engine: oracle " + oerr).c_str());
                        return nullptr;
                    }
                    return pot.release();
                } catch (const kj::Exception&) {
                    // A zero-filled buffer is not a Cap'n Proto root. The
                    // KJ exception text includes a process-specific stack, so
                    // malformed wire data receives the stable diagnosis below.
                    // Standard exceptions from GprParams validation and nested
                    // engine construction escape to the outer handler with
                    // their actionable message intact.
                    set_err(errbuf, errlen,
                            "gpr engine: config is neither an "
                            "RgpotEngineGprGate nor a GprParams message");
                    return nullptr;
                }
            }
#endif
            if (config_len != sizeof(RgpotEngineGprGate)) {
                set_err(errbuf, errlen,
                        "gpr engine: config is neither an RgpotEngineGprGate "
                        "nor a GprParams message");
                return nullptr;
            }
            RgpotEngineGprGate gate{};
            std::memcpy(&gate, config, sizeof(gate));
            if (gate.magic != RGPOT_ENGINE_GPR_GATE_MAGIC) {
                set_err(errbuf, errlen, "gpr engine: bad config magic");
                return nullptr;
            }
            if (gate.version != RGPOT_ENGINE_GPR_GATE_VERSION) {
                set_err(errbuf, errlen,
                        "gpr engine: unsupported config "
                        "version");
                return nullptr;
            }
            if (!(gate.sigmaLoFactor > 0.0) || !(gate.sigmaHiFactor > 0.0) ||
                gate.sigmaHiFactor < gate.sigmaLoFactor) {
                set_err(errbuf, errlen,
                        "gpr engine: need 0 < sigmaLoFactor <= sigmaHiFactor");
                return nullptr;
            }
            pot->config.sigma_lo_factor = gate.sigmaLoFactor;
            pot->config.sigma_hi_factor = gate.sigmaHiFactor;
            pot->config.certify_below_force = gate.certifyBelowForce;
            pot->config.refit_training_revisions =
                static_cast<std::uint64_t>(gate.refitTrainingRevisions);
        }
        return pot.release();
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return nullptr;
    }
}

void rgpot_engine_destroy(RgpotEnginePot* pot)
{
    delete pot;
}

int rgpot_engine_set_callbacks(RgpotEnginePot* pot,
                               const RgpotEngineCallbacks* callbacks)
{
    if (pot == nullptr || callbacks == nullptr) return -1;
    if (callbacks->oracle == nullptr) return -1;
    pot->callbacks = *callbacks;
    pot->callbacks_set = true;
    pot->surrogate.reset();
    return 0;
}

unsigned long long rgpot_engine_model_state(const RgpotEnginePot* pot)
{
    if (pot == nullptr || !pot->surrogate) return 0;
    return pot->surrogate->modelState();
}

int rgpot_engine_force(RgpotEnginePot* pot, long nAtoms,
                       const double* positions, const int* atomicNrs,
                       double* forces, double* energy, double* variance,
                       const double* box,
                       rgpot_engine_coord_transform transform,
                       void* transform_user)
{
    if (pot == nullptr || positions == nullptr || forces == nullptr ||
        energy == nullptr || nAtoms <= 0) {
        return -1;
    }
    char err[512] = {0};
    if (!ensure_surrogate(pot, err, sizeof err, nAtoms, positions, atomicNrs)) {
        std::fprintf(stderr, "rgpot_engine_force(gpr): %s\n", err);
        return -1;
    }
    std::vector<double> R(positions, positions + 3 * nAtoms);
    std::vector<double> cell(9, 0.0);
    if (box != nullptr) std::copy(box, box + 9, cell.begin());
    if (transform != nullptr) {
        const int rc = transform(transform_user, nAtoms, R.data(), cell.data());
        if (rc != 0) return rc;
    }
    try {
        return pot->surrogate->force(nAtoms, R.data(), atomicNrs, forces,
                                     energy, variance,
                                     box != nullptr ? cell.data() : nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rgpot_engine_force(gpr): %s\n", e.what());
        return -2;
    }
}

int rgpot_engine_force_batch(RgpotEnginePot* pot, long nSystems, long nAtoms,
                             const double* positions, const int* atomicNrs,
                             double* forces, double* energies,
                             double* variances, const double* boxes,
                             rgpot_engine_coord_transform transform,
                             void* transform_user)
{
    if (pot == nullptr || positions == nullptr || forces == nullptr ||
        energies == nullptr || nSystems <= 0 || nAtoms <= 0) {
        return -1;
    }
    char err[512] = {0};
    if (!ensure_surrogate(pot, err, sizeof err, nAtoms, positions, atomicNrs)) {
        std::fprintf(stderr, "rgpot_engine_force_batch(gpr): %s\n", err);
        return -1;
    }
    const std::size_t stride = static_cast<std::size_t>(nAtoms) * 3;
    std::vector<double> R(positions, positions + stride * nSystems);
    std::vector<double> cells(9 * static_cast<std::size_t>(nSystems), 0.0);
    if (boxes != nullptr) {
        std::copy(boxes, boxes + 9 * nSystems, cells.begin());
    }
    if (transform != nullptr) {
        for (long s = 0; s < nSystems; ++s) {
            const int rc =
                transform(transform_user, nAtoms, R.data() + s * stride,
                          cells.data() + s * 9);
            if (rc != 0) return rc;
        }
    }
    try {
        return pot->surrogate->forceBatch(
            nSystems, nAtoms, R.data(), atomicNrs, forces, energies, variances,
            boxes != nullptr ? cells.data() : nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "rgpot_engine_force_batch(gpr): %s\n", e.what());
        return -2;
    }
}

int rgpot_engine_hint(RgpotEnginePot* pot, const void* msg, std::size_t msg_len,
                      char* errbuf, std::size_t errlen)
{
    // The hint arm is the host-initiated incorporation boundary. The
    // capnp payload is reserved for tunables; an empty hint means
    // "incorporate now".
    (void)msg;
    (void)msg_len;
    if (pot == nullptr) {
        set_err(errbuf, errlen, "gpr engine: null potential");
        return -1;
    }
    if (!pot->surrogate) return 0;
    try {
        pot->surrogate->incorporate();
        return 0;
    } catch (const std::exception& e) {
        set_err(errbuf, errlen, e.what());
        return -2;
    }
}

}  // extern "C"
