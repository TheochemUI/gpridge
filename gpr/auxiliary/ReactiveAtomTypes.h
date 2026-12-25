// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr::geometry {

/// Covalent radius in Å (Cordero et al., Dalton Trans. 2008, 2832; the
/// low-spin values for Mn, Fe and Co, sp3 carbon). Throws for an atomic
/// number outside the table.
[[nodiscard]] double covalentRadius(int atomic_number);

/// Chemical bond graph: pair (a, b) is bonded when its minimum-image
/// distance is below 1.25 (R_a + R_b) with R the covalent radii, the
/// conventional bond-perception tolerance. An all-zero cell is vacuum.
[[nodiscard]] std::vector<std::pair<int, int>> covalentBondGraph(
    const Eigen::VectorXd& positions, const std::vector<int>& atomic_numbers,
    const std::array<double, 9>& cell = {});

/// covalentBondGraph joined into one piece: every edge of the relative
/// neighborhood graph whose ends lie in different covalent fragments is
/// added. That graph contains a minimum spanning tree of the distances, so
/// the bonds, angles and dihedrals of the result also place the fragments
/// against each other.
[[nodiscard]] std::vector<std::pair<int, int>> connectedBondGraph(
    const Eigen::VectorXd& positions, const std::vector<int>& atomic_numbers,
    const std::array<double, 9>& cell = {});

struct ReactiveAtomTypes {
    /// Atoms whose bonded neighbour set differs between reactant and
    /// product, in index order.
    std::vector<int> reactive_atoms;
    /// Atom types with every reactive atom moved to the reactive type of
    /// its element; spectator atoms keep their type.
    std::vector<Index_t> types;
    /// Name to type index, extended by one "Z<n>*" entry per element that
    /// has a reactive atom.
    std::unordered_map<std::string, Index_t> atomtypes;
};

/// Split each element's atom type into a spectator and a reactive type.
///
/// The Sexpat kernel fits one length scale per pair of atom types, so with
/// types by element alone the transferring hydrogen shares its C-H length
/// scale with every spectator C-H bond, whose inverse distance barely moves
/// along the path; the fit lands between the two and the misfit surfaces as
/// learned noise far above the oracle's own spread. An atom is reactive when
/// its covalent bond set differs between reactant and product; every such
/// atom of element Z receives the type "Z<Z>*", so the reactive pairs are
/// fitted on their own. Requires matching atom counts and elements.
[[nodiscard]] ReactiveAtomTypes assignReactiveAtomTypes(
    const Eigen::VectorXd& reactant, const Eigen::VectorXd& product,
    const std::vector<int>& atomic_numbers, const std::vector<Index_t>& types,
    const std::unordered_map<std::string, Index_t>& atomtypes,
    const std::array<double, 9>& cell = {});

}  // namespace gpr::geometry
