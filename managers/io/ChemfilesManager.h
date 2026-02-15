// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  ChemfilesManager.h
//  gpr_dimer
//
//  Molecular file I/O via chemfiles.
//

#ifndef CHEMFILES_MANAGER_H
#define CHEMFILES_MANAGER_H

#ifdef USE_CHEMFILES

#include <string>

#include "../../data_types/Coord.h"
#include "../../structures/Structures.h"

namespace gpr {
namespace io {

/**
 * @brief Reads and writes molecular configurations using chemfiles.
 *
 * Supports any format chemfiles handles (XYZ, PDB, POSCAR, etc.).
 */
class ChemfilesManager {
public:
    /**
     * @brief Read an atomic configuration from a file.
     *
     * Populates atoms_config.positions, atoms_config.is_frozen,
     * atoms_config.atomicNrs, and cell_dimensions from the file.
     * All atoms are marked as MOVING_ATOM by default.
     *
     * @param filename Path to the molecular file
     * @param atoms_config Output configuration structure
     * @param cell_dimensions Output cell vectors (3 x Vector3d)
     */
    void readConfiguration(const std::string& filename,
                           AtomsConfiguration& atoms_config,
                           Eigen::Vector3d (&cell_dimensions)[3]);

    /**
     * @brief Write an atomic configuration to a file.
     *
     * @param filename Path to the output file
     * @param atoms_config The atom configuration (types, frozen status)
     * @param positions The current atomic positions
     * @param cell_dimensions The cell vectors
     */
    void writeConfiguration(const std::string& filename,
                            const AtomsConfiguration& atoms_config,
                            const Coord& positions,
                            const Eigen::Vector3d (&cell_dimensions)[3]);

    /**
     * @brief Append a trajectory frame from an observation.
     *
     * @param filename Path to the trajectory file
     * @param atoms_config The atom configuration
     * @param obs The observation containing positions
     */
    void appendTrajectoryFrame(const std::string& filename,
                               const AtomsConfiguration& atoms_config,
                               const Observation& obs);
};

} /* namespace io */
} /* namespace gpr */

#endif /* USE_CHEMFILES */

#endif /* CHEMFILES_MANAGER_H */
