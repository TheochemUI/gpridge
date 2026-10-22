// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "rgpot/Potential.hpp"

namespace pot {

/// Backend inputs shared by the path and single-ended drivers.
struct RgpotRequest {
    std::string potential;
    /// TOML with the selected backend's constructor fields.
    std::string parameters;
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
    /// Serialized NWChemParams or CPMDParams, preserving the native schema.
    std::vector<unsigned char> native_parameters;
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
std::string readPotentialParameters(const std::string& path);

/// Creates one owned rgpot instance; unavailable names and unused keys throw.
std::unique_ptr<rgpot::PotentialBase> makeRgpotPotential(
    const RgpotRequest& request);

}  // namespace pot
