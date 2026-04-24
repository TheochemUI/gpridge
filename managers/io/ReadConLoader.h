// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef MANAGERS_IO_READCONLOADER_H_
#define MANAGERS_IO_READCONLOADER_H_

#include <array>
#include <string>
#include <unordered_map>

#include "../../structures/Structures.h"

#ifdef USE_READCON
#include "readcon-core.h"
#endif

namespace gpr::io {

void initializeAtomsConfiguration(
    const gpr::Coord& R_init, const gpr::InputParameters& parameters,
    const std::unordered_map<std::string, gpr::Index_t>& atomtypes,
    gpr::AtomsConfiguration& atoms_config);

void setCellDimensionsFromLengthsAndAngles(
    const std::array<double, 3>& cell, const std::array<double, 3>& angles,
    gpr::InputParameters& parameters);

#ifdef USE_READCON
void loadAtomsConfigurationFromFrame(const readcon::CFrame& frame,
                                     gpr::AtomsConfiguration& atoms_config,
                                     gpr::Coord& R_init,
                                     gpr::InputParameters& parameters);
#endif

}  // namespace gpr::io

#endif  // MANAGERS_IO_READCONLOADER_H_
