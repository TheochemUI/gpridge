// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef MANAGERS_IO_READCONLOADER_H_
#define MANAGERS_IO_READCONLOADER_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../gpr/auxiliary/EnvironmentAtomTypes.h"
#include "../../structures/Structures.h"
#include "ReadconAbi.h"
#include "readcon-core.h"

namespace gpr::io {

/// @brief Apply precomputed fixed environment classes and optional base role
/// ties onto @p atoms_config, validating element and base consistency before
/// rebuilding moving/frozen pairs.
void applyEnvironmentAtomTypes(const std::vector<long long>& labels,
                               const std::vector<long long>& bases,
                               gpr::AtomsConfiguration& atoms_config,
                               const gpr::InputParameters& parameters);

/// Load fixed environment classes from rows: atom index, atomic number, type,
/// and optionally the base type (element and reaction role) the class
/// refines, which fills pair_type_parent for tied length scales. Validate
/// every row before replacing types and rebuilding moving/frozen pairs.
void loadEnvironmentAtomTypes(std::istream& input,
                              gpr::AtomsConfiguration& atoms_config,
                              const gpr::InputParameters& parameters);
void loadEnvironmentAtomTypes(const std::string& path,
                              gpr::AtomsConfiguration& atoms_config,
                              const gpr::InputParameters& parameters);

/// @brief Resolve fixed environment types either from an in-process descriptor
/// spec (`knn`, `soap`, `ace`, `knn+soap`, `knn+ace`, or `rgdesc:<spec>`) or
/// from a file path on disk. When @p product_frame is supplied for an
/// in-process spec, both endpoints determine reactive atoms and environment
/// distances.
void loadEnvironmentAtomTypesOrDescriptor(
    const std::string& path_or_spec, gpr::AtomsConfiguration& atoms_config,
    const gpr::InputParameters& parameters,
    const gpr::geometry::EnvironmentFrame* product_frame = nullptr);

/// Split the atoms into moving and frozen sets, number the pair types and
/// activate the frozen atoms near @p R_init. The values of @p atomtypes and
/// the atoms' type numbers index the pair matrix; they may have gaps.
void initializeAtomsConfiguration(
    const gpr::Coord& R_init, const gpr::InputParameters& parameters,
    const std::unordered_map<std::string, gpr::Index_t>& atomtypes,
    gpr::AtomsConfiguration& atoms_config);

/// Dense atom types for @p n_atoms atomic numbers: one type per element,
/// numbered in order of first appearance.
template <typename Type, typename AtomicNr>
[[nodiscard]] std::vector<Type> elementAtomTypes(const AtomicNr* atomic_nrs,
                                                 std::size_t n_atoms)
{
    std::vector<AtomicNr> elements;
    std::vector<Type> types(n_atoms);
    for (std::size_t i = 0; i < n_atoms; ++i) {
        const auto seen =
            std::find(elements.begin(), elements.end(), atomic_nrs[i]);
        types[i] = static_cast<Type>(seen - elements.begin());
        if (seen == elements.end()) elements.push_back(atomic_nrs[i]);
    }
    return types;
}

//! Full 3x3 cell matrix (row-major; rows are the lattice vectors a, b,
//! c) from .con lengths + angles (degrees, order alpha, beta, gamma).
//! Lower-triangular convention: a along x, b in the xy plane.
std::array<double, 9> cellMatrixFromLengthsAndAngles(
    const std::array<double, 3>& cell, const std::array<double, 3>& angles);

void setCellDimensionsFromLengthsAndAngles(const std::array<double, 3>& cell,
                                           const std::array<double, 3>& angles,
                                           gpr::InputParameters& parameters);

/// Fill the configuration from a readcon frame: positions, frozen flags,
/// ids, atomic numbers, one atom type per element, the cell, then the
/// moving/frozen split and pair types. When @p parameters.conf_info points
/// at the frame metadata JSON, a finite `lattice_vectors` basis in that
/// object is the cell and the length and angle lines are the fallback.
/// With a @p product frame of the same
/// atoms, every atom whose covalent bond set differs between the two frames
/// is moved to its element's reactive type
/// (gpr::geometry::assignReactiveAtomTypes) before the pair types are built, so
/// the reactive pairs get their own kernel length scales; @p reactive_atoms
/// receives their indices.
void loadAtomsConfigurationFromFrame(
    const readcon::CFrame& frame, gpr::AtomsConfiguration& atoms_config,
    gpr::Coord& R_init, gpr::InputParameters& parameters,
    const readcon::CFrame* product = nullptr,
    std::vector<int>* reactive_atoms = nullptr);

/// Largest atomic force norm. NaN when any component is non-finite.
[[nodiscard]] inline double maxAtomicForce(const double* forces,
                                           std::size_t n_atoms) noexcept
{
    if (forces == nullptr) return std::numeric_limits<double>::quiet_NaN();
    double fmax = 0.0;
    for (std::size_t atom = 0; atom < n_atoms; ++atom) {
        const double x = forces[3 * atom];
        const double y = forces[3 * atom + 1];
        const double z = forces[3 * atom + 2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            return std::numeric_limits<double>::quiet_NaN();
        fmax = std::max(fmax, std::sqrt(x * x + y * y + z * z));
    }
    return fmax;
}

/// Add one atom. `force` is three doubles, or null when the atom has none.
inline int addAtomWithOptionalForce(readcon::RKRConFrameBuilder* builder,
                                    const char* symbol, double x, double y,
                                    double z, bool fixed, std::uint64_t atom_id,
                                    double mass, const double* force)
{
    gpr::readcon_abi::requireCompatibleLibrary();
    return readcon::rkr_frame_add_atom_full(builder, symbol, x, y, z, fixed,
                                            fixed, fixed, atom_id, mass,
                                            nullptr, force);
}

/// Finite frame energy and one force on every atom. Empty when either is
/// missing: a geometry-only CON does not become a training row.
struct FrameEnergyForces {
    double energy = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> forces;
    bool complete = false;
};

[[nodiscard]] inline FrameEnergyForces frameEnergyForces(
    const readcon::RKRConFrame* frame, const readcon::CFrame& parsed)
{
    gpr::readcon_abi::requireCompatibleLibrary();
    FrameEnergyForces out;
    if (frame == nullptr || parsed.atoms == nullptr || !parsed.has_forces)
        return out;
    const auto n_raw = parsed.num_atoms;
    if (n_raw == 0 || n_raw > std::numeric_limits<std::size_t>::max() / 3)
        return out;
    const std::size_t n = static_cast<std::size_t>(n_raw);
    out.forces.assign(n * 3, 0.0);
    for (std::size_t atom = 0; atom < n; ++atom) {
        const auto& site = parsed.atoms[atom];
        if (!site.has_forces) return FrameEnergyForces{};
        out.forces[3 * atom] = site.fx;
        out.forces[3 * atom + 1] = site.fy;
        out.forces[3 * atom + 2] = site.fz;
    }
    out.energy = readcon::rkr_frame_energy(frame);
    out.complete = std::isfinite(out.energy) &&
                   std::isfinite(maxAtomicForce(out.forces.data(), n));
    if (!out.complete) return FrameEnergyForces{};
    return out;
}

/// @brief Energy gradient stored for one CON force section.
///
/// A CON column is the Cartesian force, the negative of the energy
/// gradient. The model trains on the gradient, so the sign flips once.
/// ObservationArchive applies the same conversion when it reads a force
/// section back.
[[nodiscard]] inline Eigen::VectorXd energyGradientFromConForces(
    const Eigen::VectorXd& forces)
{
    return -forces;
}

#ifdef USE_READCON_DB
/// Copy every `*.con` under `tree` into a new corpus at `corpus_dir`.
/// One trajectory per file, in directory order. Returns the file count.
std::size_t ingestConDirectory(const std::string& corpus_dir,
                               const std::string& tree);
#endif

}  // namespace gpr::io

#endif  // MANAGERS_IO_READCONLOADER_H_
