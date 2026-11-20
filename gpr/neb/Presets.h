// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

#include "gpr/neb/GPNEB.h"
#include "structures/Structures.h"

namespace gpr::neb {

/// A named set of search settings that a caller opts into.
///
/// A preset changes no library default. GPNEBConfig, the schema, gprn and
/// gprd keep their own defaults; a preset is applied on request, to a
/// configuration the caller already holds.
struct Preset {
    std::string_view name;
    /// Force convergence tolerance in eV/Angstrom (NEB conv_tol, dimer
    /// T_dimer).
    double force_tolerance;
    /// GP model profile of a band search. A dimer search keeps its own
    /// profile: with gprd_zbl, gpr_optim.dimer did not converge the
    /// Lennard-Jones pentamer from the start of the how-to guides.
    GPModelProfile band_model_profile;
};

/// The settings of the published runs. The tolerance is 1e-3 Hartree/Bohr:
/// 27.211386 eV/Hartree divided by 0.52917721 Angstrom/Bohr, to seven digits.
inline constexpr Preset kPaperPreset{"paper", 0.0514221,
                                     GPModelProfile::GPRD_ZBL};

inline constexpr std::array<Preset, 1> kPresets{kPaperPreset};

/// The preset called `name`. Throws std::invalid_argument, listing the known
/// names, for any other string.
inline const Preset& findPreset(std::string_view name)
{
    for (const Preset& preset: kPresets) {
        if (preset.name == name) return preset;
    }
    std::string known;
    for (const Preset& preset: kPresets) {
        if (!known.empty()) known += ", ";
        known += preset.name;
    }
    throw std::invalid_argument("unknown preset '" + std::string(name) +
                                "'; known presets: " + known);
}

/// Set the force tolerance and the model profile of a band configuration to
/// those of the preset. Every other field is left as it is.
inline void applyPreset(GPNEBConfig& config, std::string_view name)
{
    const Preset& preset = findPreset(name);
    config.conv_tol = preset.force_tolerance;
    config.model_profile = preset.band_model_profile;
}

}  // namespace gpr::neb
