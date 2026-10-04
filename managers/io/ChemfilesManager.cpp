// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

//
//  ChemfilesManager.cpp
//  gpr_dimer
//

#ifdef USE_CHEMFILES

#include "ChemfilesManager.h"

#include <chemfiles.hpp>
#include <stdexcept>

#include "../../gpr/Enums.h"

namespace gpr {
namespace io {

void ChemfilesManager::readConfiguration(const std::string& filename,
                                         AtomsConfiguration& atoms_config,
                                         Eigen::Vector3d (&cell_dimensions)[3])
{
    chemfiles::Trajectory trajectory(filename, 'r');
    auto frame = trajectory.read();
    auto positions = frame.positions();
    size_t natoms = frame.size();

    // Populate positions (flat: 1 x 3*natoms)
    atoms_config.positions.resize(1, static_cast<Eigen::Index>(3 * natoms));
    atoms_config.is_frozen.resize(1, static_cast<Eigen::Index>(natoms));
    atoms_config.id.resize(1, static_cast<Eigen::Index>(natoms));
    atoms_config.atomicNrs.resize(1, static_cast<Eigen::Index>(natoms));
    atoms_config.atomic_masses.resize(static_cast<Eigen::Index>(natoms));

    for (size_t i = 0; i < natoms; ++i) {
        *(atoms_config.positions.data() + 3 * i) = positions[i][0];
        *(atoms_config.positions.data() + 3 * i + 1) = positions[i][1];
        *(atoms_config.positions.data() + 3 * i + 2) = positions[i][2];

        // Default all atoms to moving
        *(atoms_config.is_frozen.data() + i) = MOVING_ATOM;
        *(atoms_config.id.data() + i) = static_cast<Index_t>(i);

        // Get atomic number from chemfiles
        auto atomic_number = frame[i].atomic_number();
        *(atoms_config.atomicNrs.data() + i) =
            atomic_number ? static_cast<int>(*atomic_number) : 0;
        atoms_config.atomic_masses(static_cast<Eigen::Index>(i)) =
            frame[i].mass();
    }

    // Read cell dimensions
    auto cell = frame.cell();
    auto matrix = cell.matrix();
    for (int r = 0; r < 3; ++r) {
        cell_dimensions[r] =
            Eigen::Vector3d(matrix[r][0], matrix[r][1], matrix[r][2]);
    }
}

void ChemfilesManager::writeConfiguration(
    const std::string& filename, const AtomsConfiguration& atoms_config,
    const Coord& positions, const Eigen::Vector3d (&cell_dimensions)[3])
{
    Eigen::Index natoms = atoms_config.is_frozen.size();
    chemfiles::Frame frame;
    frame.resize(static_cast<size_t>(natoms));

    auto pos = frame.positions();
    for (Eigen::Index i = 0; i < natoms; ++i) {
        pos[static_cast<size_t>(i)][0] = *(positions.data() + 3 * i);
        pos[static_cast<size_t>(i)][1] = *(positions.data() + 3 * i + 1);
        pos[static_cast<size_t>(i)][2] = *(positions.data() + 3 * i + 2);
    }

    // Set cell
    auto cell_matrix = chemfiles::UnitCell(
        {cell_dimensions[0](0), cell_dimensions[1](1), cell_dimensions[2](2)});
    frame.set_cell(cell_matrix);

    chemfiles::Trajectory trajectory(filename, 'w');
    trajectory.write(frame);
}

void ChemfilesManager::appendTrajectoryFrame(
    const std::string& filename, const AtomsConfiguration& atoms_config,
    const Observation& obs)
{
    Eigen::Index natoms = atoms_config.is_frozen.size();
    chemfiles::Frame frame;
    frame.resize(static_cast<size_t>(natoms));

    auto pos = frame.positions();
    for (Eigen::Index i = 0; i < natoms; ++i) {
        pos[static_cast<size_t>(i)][0] = *(obs.R.data() + 3 * i);
        pos[static_cast<size_t>(i)][1] = *(obs.R.data() + 3 * i + 1);
        pos[static_cast<size_t>(i)][2] = *(obs.R.data() + 3 * i + 2);
    }

    chemfiles::Trajectory trajectory(filename, 'a');
    trajectory.write(frame);
}

} /* namespace io */
} /* namespace gpr */

#endif /* USE_CHEMFILES */
