// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "rgpot/Potential.hpp"
#ifdef RGPOT_HAS_METATOMIC
#include "rgpot/MetatomicPot/MetatomicConfig.hpp"
#endif

namespace pot {

/// The request is valid, but the library or engine behind the potential did
/// not load.
class PotentialUnavailable : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Backend inputs shared by the path and single-ended drivers.
struct RgpotRequest {
    std::string potential;
    /// Flat, unpacked rgpot PotentialConfig message. Empty uses native
    /// defaults.
    std::vector<unsigned char> config;
    /// Constructor fields explicitly supplied on the command line.
    std::set<std::string> overrides;
    /// key=value parameters. A key here replaces the PotentialConfig value
    /// and the native default of that key. A key the backend does not read is
    /// refused.
    std::map<std::string, std::string> parameters;
    std::string model_path;
    std::string device = "cpu";
    std::string task_name = "omol";
    int charge = 0;
    int spin = 1;
    int mopac_charge = 0;
    int mopac_spin = 0;
    int mopac_model = 4;
    std::string basis;
    std::string xc;
    int molecular_charge = 0;
    int multiplicity = 1;
    int thread_count = 1;
};

struct RgpotBackend {
    std::string name;
    std::vector<std::string> aliases;
    bool compiled;
    std::string requirement;
};

/// The same table drives construction, name validation and CLI discovery.
std::vector<RgpotBackend> rgpotBackends();
bool rgpotBackendAvailable(const std::string& name);
std::string canonicalRgpotName(const std::string& name);
std::string formatPotentialCatalog();
std::vector<unsigned char> readPotentialConfig(const std::string& path);
/// Validate the selected arm and return its native params message for an
/// engine.
std::vector<unsigned char> potentialConfigArm(
    const std::vector<unsigned char>& config, const std::string& potential);
/// Resolve shared model settings from the typed configuration for reporting.
void applyRgpotConfig(RgpotRequest& request);
/// Apply tensor-runtime settings before constructing a model. Repeated
/// compatible requests share the process runtime; incompatible ones throw.
void configureRgpotRuntime(const RgpotRequest& request);

#ifdef RGPOT_HAS_METATOMIC
rgpot::MetatomicConfig makeRgpotMetatomicConfig(const RgpotRequest& request);
std::unique_ptr<rgpot::PotentialBase> makeRgpotMetatomicPotential(
    const rgpot::MetatomicConfig& config);
#endif

/// Creates one owned rgpot instance. Names this build does not have, mismatched
/// configuration arms and parameters the backend does not take throw
/// std::invalid_argument; a library that does not load throws
/// PotentialUnavailable.
std::unique_ptr<rgpot::PotentialBase> makeRgpotPotential(
    const RgpotRequest& request);

}  // namespace pot
