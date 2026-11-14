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
#ifdef USE_READCON
#include <string>

#include "readcon-core.h"
#endif

#include "../../gpr/Enums.h"

#ifdef USE_READCON
namespace {

bool endsWithCon(const std::string& name)
{
    return name.size() >= 4 &&
           name.compare(name.size() - 4, 4, ".con") == 0;
}

void fillFromFrame(const readcon::CFrame& frame,
                   gpr::AtomsConfiguration& atoms_config,
                   Eigen::Vector3d (&cell_dimensions)[3])
{
    const auto natoms = frame.num_atoms;
    atoms_config.positions.resize(1, static_cast<Eigen::Index>(3 * natoms));
    atoms_config.is_frozen.resize(1, static_cast<Eigen::Index>(natoms));
    atoms_config.id.resize(1, static_cast<Eigen::Index>(natoms));
    atoms_config.atomicNrs.resize(1, static_cast<Eigen::Index>(natoms));
    atoms_config.atomic_masses.resize(static_cast<Eigen::Index>(natoms));
    for (std::size_t i = 0; i < natoms; ++i) {
        const auto& atom = frame.atoms[i];
        atoms_config.positions(0, static_cast<Eigen::Index>(3 * i)) = atom.x;
        atoms_config.positions(0, static_cast<Eigen::Index>(3 * i + 1)) = atom.y;
        atoms_config.positions(0, static_cast<Eigen::Index>(3 * i + 2)) = atom.z;
        atoms_config.is_frozen(0, static_cast<Eigen::Index>(i)) =
            atom.is_fixed ? FROZEN_ATOM : MOVING_ATOM;
        atoms_config.id(0, static_cast<Eigen::Index>(i)) =
            static_cast<gpr::Index_t>(atom.atom_id);
        atoms_config.atomicNrs(0, static_cast<Eigen::Index>(i)) =
            static_cast<int>(atom.atomic_number);
        atoms_config.atomic_masses(static_cast<Eigen::Index>(i)) = atom.mass;
    }
    cell_dimensions[0] = Eigen::Vector3d(frame.cell[0], 0.0, 0.0);
    cell_dimensions[1] = Eigen::Vector3d(0.0, frame.cell[1], 0.0);
    cell_dimensions[2] = Eigen::Vector3d(0.0, 0.0, frame.cell[2]);
}

bool readThroughReadcon(const std::string& filename,
                        gpr::AtomsConfiguration& atoms_config,
                        Eigen::Vector3d (&cell_dimensions)[3])
{
    readcon::RKRConFrame* frame =
        endsWithCon(filename) ? readcon::rkr_read_first_frame(filename.c_str())
                              : readcon::rkr_read_chemfiles_first(filename.c_str());
    if (!frame) return false;
    readcon::CFrame* parsed = readcon::rkr_frame_to_c_frame(frame);
    readcon::free_rkr_frame(frame);
    if (!parsed) return false;
    fillFromFrame(*parsed, atoms_config, cell_dimensions);
    readcon::free_c_frame(parsed);
    return true;
}

}  // namespace
#endif

namespace gpr {
namespace io {

void ChemfilesManager::readConfiguration(const std::string& filename,
                                         AtomsConfiguration& atoms_config,
                                         Eigen::Vector3d (&cell_dimensions)[3])
{
#ifdef USE_READCON
    if (readThroughReadcon(filename, atoms_config, cell_dimensions)) return;
#endif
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
#ifdef USE_READCON
    if (endsWithCon(filename)) {
        const double cell[3] = {cell_dimensions[0](0), cell_dimensions[1](1),
                                cell_dimensions[2](2)};
        const double angles[3] = {90.0, 90.0, 90.0};
        const Eigen::Index natoms = atoms_config.is_frozen.size();
        readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
            cell, angles, "Generated by gpridge", nullptr, "", "");
        if (!builder)
            throw std::runtime_error("readcon could not open " + filename);
        for (Eigen::Index i = 0; i < natoms; ++i) {
            const int z = atoms_config.atomicNrs.size() > i
                              ? static_cast<int>(atoms_config.atomicNrs(0, i))
                              : 0;
            const char* symbol = "X";
            if (readcon::rkr_frame_add_atom(
                    builder, symbol, positions(0, 3 * i), positions(0, 3 * i + 1),
                    positions(0, 3 * i + 2),
                    atoms_config.is_frozen(0, i) != MOVING_ATOM,
                    static_cast<std::uint64_t>(i),
                    atoms_config.atomic_masses.size() > i
                        ? atoms_config.atomic_masses(i)
                        : 1.0) != 0) {
                readcon::free_rkr_frame_builder(builder);
                throw std::runtime_error("readcon rejected an atom in " +
                                         filename);
            }
            (void)z;
        }
        readcon::RKRConFrame* frame = readcon::rkr_frame_builder_build(builder);
        if (!frame) throw std::runtime_error("readcon build failed");
        readcon::RKRConFrameWriter* writer =
            readcon::create_writer_from_path_c(filename.c_str());
        if (!writer) {
            readcon::free_rkr_frame(frame);
            throw std::runtime_error("readcon could not write " + filename);
        }
        const readcon::RKRConFrame* frames[] = {frame};
        const int status = readcon::rkr_writer_extend(writer, frames, 1);
        readcon::free_rkr_writer(writer);
        readcon::free_rkr_frame(frame);
        if (status != 0)
            throw std::runtime_error("readcon extend failed for " + filename);
        return;
    }
#endif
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
#ifdef USE_READCON
    if (endsWithCon(filename)) {
        const double cell[3] = {25.0, 25.0, 25.0};
        const double angles[3] = {90.0, 90.0, 90.0};
        const Eigen::Index natoms = atoms_config.is_frozen.size();
        const double energy =
            (obs.E.rows() > 0 && obs.E.cols() > 0) ? obs.E(0, 0) : 0.0;
        readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
            cell, angles, "Generated by gpridge", nullptr, "", "");
        if (!builder)
            throw std::runtime_error("readcon could not append " + filename);
        (void)readcon::rkr_frame_builder_set_energy(builder, energy);
        for (Eigen::Index i = 0; i < natoms; ++i) {
            double force_buf[3];
            const double* force = nullptr;
            if (obs.G.rows() > 0 && obs.G.cols() >= 3 * natoms) {
                force_buf[0] = obs.G(0, 3 * i);
                force_buf[1] = obs.G(0, 3 * i + 1);
                force_buf[2] = obs.G(0, 3 * i + 2);
                force = force_buf;
            }
            const bool fixed = atoms_config.is_frozen(0, i) != MOVING_ATOM;
            if (readcon::rkr_frame_add_atom_full(
                    builder, "X", obs.R(0, 3 * i), obs.R(0, 3 * i + 1),
                    obs.R(0, 3 * i + 2), fixed, fixed, fixed,
                    static_cast<std::uint64_t>(i), 1.0, nullptr, force) != 0) {
                readcon::free_rkr_frame_builder(builder);
                throw std::runtime_error("readcon rejected an atom in " +
                                         filename);
            }
        }
        readcon::RKRConFrame* frame = readcon::rkr_frame_builder_build(builder);
        if (!frame) throw std::runtime_error("readcon build failed");
        readcon::RKRConFrameWriter* writer =
            readcon::create_writer_from_path_append_c(filename.c_str());
        if (!writer) {
            readcon::free_rkr_frame(frame);
            throw std::runtime_error("readcon could not append " + filename);
        }
        const readcon::RKRConFrame* frames[] = {frame};
        const int status = readcon::rkr_writer_extend(writer, frames, 1);
        readcon::free_rkr_writer(writer);
        readcon::free_rkr_frame(frame);
        if (status != 0)
            throw std::runtime_error("readcon extend failed for " + filename);
        return;
    }
#endif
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
