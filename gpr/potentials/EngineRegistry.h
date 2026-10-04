// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_POTENTIALS_ENGINEREGISTRY_H_
#define GPR_POTENTIALS_ENGINEREGISTRY_H_

#include <memory>
#include <string>
#include <vector>

#include "EnginePotential.h"

namespace pot {

/// What a driver knows when it asks for a potential by name.
struct EngineRequest {
    std::string potential;          ///< --potential: uma, omol, metatomic, ...
    std::string model_path;         ///< --model
    std::string device = "cpu";     ///< --device
    std::string task_name = "omol"; ///< --task-name (UMA task head)
    int charge = 0;                 ///< --uma-charge
    int spin = 1;                   ///< --uma-spin (multiplicity)
    std::string library;            ///< --potential-library: overrides the table
    std::string engine_dir;         ///< --engine-dir: where the table's names live
};

/// A name resolved to an engine library and the capnp params message it takes.
struct EngineBinding {
    std::string library;                  ///< path or soname for dlopen
    std::string params_arm;               ///< capnp root struct, e.g. UmaParams
    std::vector<unsigned char> config;    ///< flat-array message
    std::string model_path;               ///< the model the engine will load
};

/// True when the registry maps @p potential to an engine params arm.
bool engineRegistryKnows(const std::string& potential);

/// Resolve a potential name to a library and a config message. The library
/// is --potential-library when given, else the table's name under
/// --engine-dir, else under $RGPOT_ENGINE_PATH, else the bare name for the
/// loader's own search (rpath, LD_LIBRARY_PATH).
bool resolveEngine(const EngineRequest& request, EngineBinding& binding,
                   std::string& err);

/// resolveEngine followed by EnginePotential::open.
std::unique_ptr<EnginePotential> openEngine(const EngineRequest& request,
                                            std::string& err,
                                            EngineBinding* binding = nullptr);

}  // namespace pot

#endif
