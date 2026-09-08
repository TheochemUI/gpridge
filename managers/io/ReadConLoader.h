// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef MANAGERS_IO_READCONLOADER_H_
#define MANAGERS_IO_READCONLOADER_H_

#include <array>
#include <istream>
#include <string>
#include <unordered_map>

#include "../../structures/Structures.h"

#ifdef USE_READCON
#include "readcon-core.h"
#endif

namespace gpr::io {

/// Load fixed environment classes from rows: atom index, atomic number, type.
/// Validate every row before replacing types and rebuilding moving/frozen pairs.
void loadEnvironmentAtomTypes(std::istream& input,
                              gpr::AtomsConfiguration& atoms_config,
                              const gpr::InputParameters& parameters);
void loadEnvironmentAtomTypes(const std::string& path,
                              gpr::AtomsConfiguration& atoms_config,
                              const gpr::InputParameters& parameters);

void initializeAtomsConfiguration(
    const gpr::Coord& R_init, const gpr::InputParameters& parameters,
    const std::unordered_map<std::string, gpr::Index_t>& atomtypes,
    gpr::AtomsConfiguration& atoms_config);

//! Full 3x3 cell matrix (row-major; rows are the lattice vectors a, b,
//! c) from .con lengths + angles (degrees, order alpha, beta, gamma).
//! Lower-triangular convention: a along x, b in the xy plane.
std::array<double, 9> cellMatrixFromLengthsAndAngles(
    const std::array<double, 3>& cell, const std::array<double, 3>& angles);

void setCellDimensionsFromLengthsAndAngles(const std::array<double, 3>& cell,
                                           const std::array<double, 3>& angles,
                                           gpr::InputParameters& parameters);

#ifdef USE_READCON
/// Fill the configuration from a readcon frame: positions, frozen flags,
/// ids, atomic numbers, one atom type per element, the cell, then the
/// moving/frozen split and pair types. With a @p product frame of the same
/// atoms, every atom whose covalent bond set differs between the two frames
/// is moved to its element's reactive type (gpr::geometry::assignReactiveAtomTypes)
/// before the pair types are built, so the reactive pairs get their own
/// kernel length scales; @p reactive_atoms receives their indices.
void loadAtomsConfigurationFromFrame(const readcon::CFrame& frame,
                                     gpr::AtomsConfiguration& atoms_config,
                                     gpr::Coord& R_init,
                                     gpr::InputParameters& parameters,
                                     const readcon::CFrame* product = nullptr,
                                     std::vector<int>* reactive_atoms = nullptr);
#endif

}  // namespace gpr::io

#endif  // MANAGERS_IO_READCONLOADER_H_
