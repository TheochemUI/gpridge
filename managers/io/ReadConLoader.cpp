// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "ReadConLoader.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "../../gpr/Enums.h"
#include "../../gpr/auxiliary/ProblemSetUp.h"
#include "../../data_types/EigenHelpers.h"

namespace gpr::io {

void initializeAtomsConfiguration(
    const gpr::Coord& R_init, const gpr::InputParameters& parameters,
    const std::unordered_map<std::string, gpr::Index_t>& atomtypes,
    gpr::AtomsConfiguration& atoms_config)
{
    aux::ProblemSetUp problem_setup;
    const gpr::Index_t number_of_mov_atoms = atoms_config.countMovingAtoms();
    const gpr::Index_t number_of_fro_atoms =
        static_cast<gpr::Index_t>(atoms_config.is_frozen.size()) -
        number_of_mov_atoms;
    const bool use_legacy_cuh2_types =
        atomtypes.count("H2") && atomtypes.count("Cu");

    atoms_config.atoms_mov.resize(number_of_mov_atoms);
    atoms_config.atoms_froz_inactive.resize(number_of_fro_atoms);
    atoms_config.atoms_mov.type.resize(1, number_of_mov_atoms);
    atoms_config.atoms_froz_inactive.type.resize(1, number_of_fro_atoms);

    if (use_legacy_cuh2_types) {
        atoms_config.atoms_mov.type.setConstant(atomtypes.at("H2"));
        atoms_config.atoms_froz_inactive.type.setConstant(atomtypes.at("Cu"));
    }

    gpr::Index_t counter_f = 0, counter_m = 0;
    for (Eigen::Index n = 0; n < atoms_config.is_frozen.size(); ++n) {
        if (*(atoms_config.is_frozen.data() + n) == MOVING_ATOM) {
            gpr::coord::set(atoms_config.atoms_mov.positions, 0, counter_m,
                            gpr::coord::at(atoms_config.positions,
                                           static_cast<gpr::Index_t>(n)));
            if (!use_legacy_cuh2_types)
                atoms_config.atoms_mov.type(0, counter_m) =
                    atoms_config.type(0, n);
            ++counter_m;
        } else {
            gpr::coord::set(atoms_config.atoms_froz_inactive.positions, 0,
                            counter_f,
                            gpr::coord::at(atoms_config.positions,
                                           static_cast<gpr::Index_t>(n)));
            if (!use_legacy_cuh2_types)
                atoms_config.atoms_froz_inactive.type(0, counter_f) =
                    atoms_config.type(0, n);
            ++counter_f;
        }
    }

    atoms_config.pairtype.resize((gpr::Index_t)atomtypes.size(),
                                 (gpr::Index_t)atomtypes.size());
    atoms_config.pairtype.setConstant(EMPTY);

    problem_setup.setPairtypeForMovingAtoms(
        atoms_config.atoms_mov.type, atoms_config.n_pt, atoms_config.pairtype);

    // Active-frozen-set policy from the input parameters.
    atoms_config.evict_frozen = parameters.evict_frozen.value != 0;
    atoms_config.nn_frozen =
        static_cast<gpr::Index_t>(parameters.nn_frozen.value);
    atoms_config.nn_auto = parameters.nn_auto.value != 0;

    problem_setup.activateFrozenAtoms(R_init, parameters.actdist_fro.value,
                                      atoms_config);
    // Default policy: hold the active set at the radius-seeded size with the
    // nearest-neighbour rule (no effect for molecular systems with no frozen
    // atoms, or when nn_frozen / eviction were set explicitly).
    atoms_config.seedNearestNeighbourFromActive();
}

void setCellDimensionsFromLengthsAndAngles(
    const std::array<double, 3>& cell, const std::array<double, 3>& angles,
    gpr::InputParameters& parameters)
{
    std::fill(std::begin(parameters.cell_dimensions.value),
              std::end(parameters.cell_dimensions.value), 0.0);

    const double alpha = angles[0] * M_PI / 180.0;
    const double beta = angles[1] * M_PI / 180.0;
    const double gamma = angles[2] * M_PI / 180.0;

    const double cos_alpha = std::cos(alpha);
    const double cos_beta = std::cos(beta);
    const double cos_gamma = std::cos(gamma);
    const double sin_gamma = std::sin(gamma);

    parameters.cell_dimensions.value[0] = cell[0];

    parameters.cell_dimensions.value[3] = cell[1] * cos_gamma;
    parameters.cell_dimensions.value[4] = cell[1] * sin_gamma;

    parameters.cell_dimensions.value[6] = cell[2] * cos_beta;

    if (std::abs(sin_gamma) < 1e-12) {
        parameters.cell_dimensions.value[7] = 0.0;
        parameters.cell_dimensions.value[8] = cell[2] * sin(beta);
        return;
    }

    parameters.cell_dimensions.value[7] =
        cell[2] * (cos_alpha - cos_beta * cos_gamma) / sin_gamma;

    const double cz_sq =
        cell[2] * cell[2] -
        parameters.cell_dimensions.value[6] * parameters.cell_dimensions.value[6] -
        parameters.cell_dimensions.value[7] * parameters.cell_dimensions.value[7];
    parameters.cell_dimensions.value[8] = std::sqrt(std::max(0.0, cz_sq));
}

#ifdef USE_READCON
void loadAtomsConfigurationFromFrame(const readcon::CFrame& frame,
                                     gpr::AtomsConfiguration& atoms_config,
                                     gpr::Coord& R_init,
                                     gpr::InputParameters& parameters)
{
    const int n_atoms = static_cast<int>(frame.num_atoms);
    atoms_config.clear();

    atoms_config.positions.resize(1, 3 * n_atoms);
    atoms_config.is_frozen.resize(1, n_atoms);
    atoms_config.id.resize(1, n_atoms);
    atoms_config.atomicNrs.resize(1, n_atoms);
    atoms_config.type.resize(1, n_atoms);

    std::map<uint64_t, gpr::Index_t> z_to_type;
    std::unordered_map<std::string, gpr::Index_t> atomtypes;
    for (int i = 0; i < n_atoms; ++i) {
        const auto Z = frame.atoms[i].atomic_number;
        if (z_to_type.find(Z) == z_to_type.end()) {
            const gpr::Index_t idx =
                static_cast<gpr::Index_t>(z_to_type.size());
            z_to_type[Z] = idx;
            atomtypes["Z" + std::to_string(Z)] = idx;
        }
    }

    for (int i = 0; i < n_atoms; ++i) {
        atoms_config.positions(0, 3 * i) = frame.atoms[i].x;
        atoms_config.positions(0, 3 * i + 1) = frame.atoms[i].y;
        atoms_config.positions(0, 3 * i + 2) = frame.atoms[i].z;
        atoms_config.is_frozen(0, i) =
            frame.atoms[i].is_fixed ? FROZEN_ATOM : MOVING_ATOM;
        atoms_config.id(0, i) =
            static_cast<gpr::Index_t>(frame.atoms[i].atom_id);
        atoms_config.atomicNrs(0, i) =
            static_cast<gpr::Index_t>(frame.atoms[i].atomic_number);
        atoms_config.type(0, i) = z_to_type.at(frame.atoms[i].atomic_number);
    }

    R_init = atoms_config.positions;
    setCellDimensionsFromLengthsAndAngles(
        {frame.cell[0], frame.cell[1], frame.cell[2]},
        {frame.angles[0], frame.angles[1], frame.angles[2]}, parameters);

    initializeAtomsConfiguration(R_init, parameters, atomtypes, atoms_config);
}
#endif

}  // namespace gpr::io
