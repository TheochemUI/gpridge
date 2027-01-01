// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ReadConLoader.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#ifdef USE_READCON_DB
#include <filesystem>

#include "ReadconDbAbi.h"
#include "readcon-db.h"
#endif

#include "../../data_types/EigenHelpers.h"
#include "../../gpr/Enums.h"
#include "../../gpr/auxiliary/MinImage.h"
#include "../../gpr/auxiliary/ProblemSetUp.h"
#include "../../gpr/auxiliary/ReactiveAtomTypes.h"
#include "ConLatticeVectors.inl"

namespace gpr::io {

void applyEnvironmentAtomTypes(const std::vector<long long>& labels,
                               const std::vector<long long>& bases,
                               gpr::AtomsConfiguration& atoms_config,
                               const gpr::InputParameters& parameters)
{
    const Eigen::Index n = atoms_config.atomicNrs.size();
    if (n <= 0 || atoms_config.positions.size() != 3 * n ||
        atoms_config.is_frozen.size() != n) {
        throw std::invalid_argument(
            "environment types require a complete atomic configuration");
    }
    if (static_cast<Eigen::Index>(labels.size()) != n) {
        throw std::invalid_argument(
            "environment types do not cover every atom");
    }
    if (!bases.empty() && static_cast<Eigen::Index>(bases.size()) != n) {
        throw std::invalid_argument(
            "environment types either all carry a base type or none");
    }
    const bool has_bases = !bases.empty() && bases.front() >= 0;
    std::map<long long, int> elements;
    std::map<long long, long long> base_of_label;
    for (Eigen::Index atom = 0; atom < n; ++atom) {
        const long long label = labels[static_cast<std::size_t>(atom)];
        if (label < 0) {
            throw std::invalid_argument(
                "environment types require nonnegative labels");
        }
        const int atomic_number =
            static_cast<int>(atoms_config.atomicNrs(0, atom));
        const auto [it, inserted] = elements.emplace(label, atomic_number);
        if (!inserted && it->second != atomic_number) {
            throw std::invalid_argument(
                "an environment type cannot contain different elements");
        }
        if (!bases.empty()) {
            const long long base = bases[static_cast<std::size_t>(atom)];
            if ((base >= 0) != has_bases) {
                throw std::invalid_argument(
                    "environment types either all carry a base type or none");
            }
            if (has_bases) {
                const auto [bit, binserted] =
                    base_of_label.emplace(label, base);
                if (!binserted && bit->second != base)
                    throw std::invalid_argument(
                        "an environment type cannot refine two base types");
            }
        }
    }

    std::map<long long, gpr::Index_t> compact;
    std::unordered_map<std::string, gpr::Index_t> names;
    for (const auto& [label, element]: elements) {
        const auto type = static_cast<gpr::Index_t>(compact.size());
        compact.emplace(label, type);
        names.emplace(
            "Z" + std::to_string(element) + ":env" + std::to_string(label),
            type);
    }
    gpr::AtomsConfiguration typed;
    typed.copy(atoms_config);
    typed.type.resize(1, n);
    for (Eigen::Index atom = 0; atom < n; ++atom)
        typed.type(0, atom) =
            compact.at(labels[static_cast<std::size_t>(atom)]);
    typed.atoms_froz_active.clear();
    initializeAtomsConfiguration(typed.positions, parameters, names, typed);
    typed.pair_type_parent.clear();
    typed.n_base_pt = 0;
    if (has_bases) {
        // Base pair types in order of first appearance over the pair types.
        std::map<std::pair<long long, long long>, gpr::Index_t> base_pairs;
        typed.pair_type_parent.assign(static_cast<std::size_t>(typed.n_pt),
                                      static_cast<gpr::Index_t>(0));
        std::vector<char> seen(static_cast<std::size_t>(typed.n_pt), 0);
        std::vector<long long> base_of_type(compact.size(), -1);
        for (const auto& [label, type]: compact)
            base_of_type[static_cast<std::size_t>(type)] =
                base_of_label.at(label);
        for (gpr::Index_t a = 0; a < typed.pairtype.rows(); ++a) {
            for (gpr::Index_t b = a; b < typed.pairtype.cols(); ++b) {
                const auto k = typed.pairtype(a, b);
                if (k == EMPTY || k < 0 || k >= typed.n_pt) continue;
                const long long ba = base_of_type[static_cast<std::size_t>(a)];
                const long long bb = base_of_type[static_cast<std::size_t>(b)];
                const auto key =
                    std::make_pair(std::min(ba, bb), std::max(ba, bb));
                const auto found = base_pairs.find(key);
                const gpr::Index_t parent =
                    found != base_pairs.end()
                        ? found->second
                        : base_pairs
                              .emplace(key, static_cast<gpr::Index_t>(
                                                base_pairs.size()))
                              .first->second;
                if (seen[static_cast<std::size_t>(k)] &&
                    typed.pair_type_parent[static_cast<std::size_t>(k)] !=
                        parent)
                    throw std::invalid_argument(
                        "a pair type cannot refine two base pair types");
                typed.pair_type_parent[static_cast<std::size_t>(k)] = parent;
                seen[static_cast<std::size_t>(k)] = 1;
            }
        }
        typed.n_base_pt = static_cast<gpr::Index_t>(base_pairs.size());
    }
    atoms_config.copy(typed);
}

void loadEnvironmentAtomTypes(std::istream& input,
                              gpr::AtomsConfiguration& atoms_config,
                              const gpr::InputParameters& parameters)
{
    const Eigen::Index n = atoms_config.atomicNrs.size();
    if (n <= 0 || atoms_config.positions.size() != 3 * n ||
        atoms_config.is_frozen.size() != n) {
        throw std::invalid_argument(
            "environment types require a complete atomic configuration");
    }
    std::vector<long long> labels;
    std::vector<long long> bases;
    std::string line;
    while (std::getline(input, line)) {
        line.erase(line.find('#') == std::string::npos ? line.size()
                                                       : line.find('#'));
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof()) continue;
        long long atom, atomic_number, label;
        long long base = -1;
        std::string extra;
        if (!(row >> atom >> atomic_number >> label) ||
            atom != static_cast<long long>(labels.size()) || atom >= n ||
            label < 0 || atomic_number != atoms_config.atomicNrs(0, atom)) {
            throw std::invalid_argument(
                "environment types require one ordered index, atomic number, "
                "and nonnegative type per atom");
        }
        // An optional fourth column names the base type (element and
        // reaction role) the environment type refines. Trailing text that
        // is not that integer is rejected; a failed extraction must not
        // look like an absent column.
        row >> std::ws;
        if (row.eof()) {
            base = -1;
        } else if (!(row >> base) || base < 0 || (row >> extra)) {
            throw std::invalid_argument(
                "environment types take one optional nonnegative base "
                "type per atom");
        }
        if (!bases.empty() && (bases.back() < 0) != (base < 0))
            throw std::invalid_argument(
                "environment types either all carry a base type or none");
        labels.push_back(label);
        bases.push_back(base);
    }
    if (input.bad() || static_cast<Eigen::Index>(labels.size()) != n) {
        throw std::invalid_argument(
            "environment types do not cover every atom");
    }
    applyEnvironmentAtomTypes(labels, bases, atoms_config, parameters);
}

void loadEnvironmentAtomTypes(const std::string& path,
                              gpr::AtomsConfiguration& atoms_config,
                              const gpr::InputParameters& parameters)
{
    std::ifstream input(path);
    if (!input)
        throw std::invalid_argument("could not open environment types: " +
                                    path);
    loadEnvironmentAtomTypes(input, atoms_config, parameters);
}

void loadEnvironmentAtomTypesOrDescriptor(
    const std::string& path_or_spec, gpr::AtomsConfiguration& atoms_config,
    const gpr::InputParameters& parameters,
    const gpr::geometry::EnvironmentFrame* product_frame)
{
    if (!gpr::geometry::isInProcessEnvironmentTypesSpec(path_or_spec)) {
        loadEnvironmentAtomTypes(path_or_spec, atoms_config, parameters);
        return;
    }
    gpr::geometry::EnvironmentDescriptorKind kind{};
    if (!gpr::geometry::tryParseEnvironmentDescriptorSpec(path_or_spec, kind)) {
        throw std::invalid_argument(
            "unknown in-process environment descriptor '" + path_or_spec +
            "'; expected knn, soap, ace, knn+soap, or knn+ace");
    }
    const Eigen::Index n = atoms_config.atomicNrs.size();
    if (n <= 0 || atoms_config.positions.size() != 3 * n ||
        atoms_config.is_frozen.size() != n) {
        throw std::invalid_argument(
            "environment types require a complete atomic configuration");
    }
    gpr::geometry::EnvironmentFrame reactant;
    reactant.positions = Eigen::Map<const Eigen::VectorXd>(
        atoms_config.positions.data(), atoms_config.positions.size());
    reactant.atomic_numbers.resize(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i)
        reactant.atomic_numbers[static_cast<std::size_t>(i)] =
            static_cast<int>(atoms_config.atomicNrs(0, i));
    if (!parameters.gp_nonperiodic.value &&
        gpr::geometry::cellIsMicLattice(atoms_config.cell)) {
        std::copy(std::begin(atoms_config.cell), std::end(atoms_config.cell),
                  reactant.cell.begin());
        for (int axis = 0; axis < 3; ++axis) {
            const Eigen::Vector3d row(reactant.cell[3 * axis],
                                      reactant.cell[3 * axis + 1],
                                      reactant.cell[3 * axis + 2]);
            reactant.periodic[static_cast<std::size_t>(axis)] =
                parameters.cell_periodic.value[axis] != 0 &&
                row.squaredNorm() > 0.0;
        }
    }
    std::vector<gpr::geometry::EnvironmentFrame> frames;
    frames.push_back(std::move(reactant));
    if (product_frame != nullptr) frames.push_back(*product_frame);
    gpr::geometry::EnvironmentAtomTypesOptions options;
    options.descriptor = kind;
    const auto assigned =
        gpr::geometry::assignEnvironmentAtomTypes(frames, options);
    applyEnvironmentAtomTypes(assigned.types, assigned.base_types, atoms_config,
                              parameters);
}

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

    // A later call rebuilds both frozen sets. Atoms an earlier call left
    // active are dropped before the radius or nearest-neighbour rule.
    atoms_config.atoms_froz_active.clear();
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

    // Type numbers may have gaps, so the largest one sizes the pair matrix,
    // not how many there are. Pairs that do not occur stay EMPTY.
    Eigen::Index n_types = 0;
    const auto cover = [&n_types](gpr::Index_t type) {
        n_types = std::max(n_types, static_cast<Eigen::Index>(type) + 1);
    };
    for (const auto& named: atomtypes)
        cover(named.second);
    for (const auto* atoms:
         {&atoms_config.atoms_mov, &atoms_config.atoms_froz_inactive}) {
        for (Eigen::Index n = 0; n < atoms->type.size(); ++n)
            cover(atoms->type(0, n));
    }
    atoms_config.pairtype.resize(n_types, n_types);
    atoms_config.pairtype.setConstant(EMPTY);
    atoms_config.n_pt = 0;

    problem_setup.setPairtypeForMovingAtoms(
        atoms_config.atoms_mov.type, atoms_config.n_pt, atoms_config.pairtype);

    // Active-frozen-set policy from the input parameters.
    atoms_config.evict_frozen = parameters.evict_frozen.value != 0;
    atoms_config.nn_frozen =
        static_cast<gpr::Index_t>(parameters.nn_frozen.value);
    atoms_config.nn_auto = parameters.nn_auto.value != 0;

    // Selection and covariance features use the same periodic lattice.
    std::fill(std::begin(atoms_config.cell), std::end(atoms_config.cell), 0.0);
    if (!parameters.gp_nonperiodic.value)
        geometry::copyMicLattice(atoms_config.cell,
                                 parameters.cell_dimensions.value);
    geometry::zeroOpenAxes(atoms_config.cell,
                           {parameters.cell_periodic.value[0] != 0,
                            parameters.cell_periodic.value[1] != 0,
                            parameters.cell_periodic.value[2] != 0});
    problem_setup.activateFrozenAtoms(R_init, parameters.actdist_fro.value,
                                      atoms_config);
    // Default policy: hold the active set at the radius-seeded size with the
    // nearest-neighbour rule (no effect for molecular systems with no frozen
    // atoms, or when nn_frozen / eviction were set explicitly).
    atoms_config.seedNearestNeighbourFromActive();
}

std::array<double, 9> cellMatrixFromLengthsAndAngles(
    const std::array<double, 3>& cell, const std::array<double, 3>& angles)
{
    // An angle that compares equal to 90 is an exact zero cosine, so
    // the 25 A Baker box stays the diagonal cellIsVacuumBox recognises.
    mi_cell box{};
    if (minimage_cell_from_con_box_exact(cell.data(), angles.data(), &box) !=
        0) {
        const char* msg = minimage_last_error();
        throw std::invalid_argument(msg ? std::string(msg)
                                        : "minimage: con box failed");
    }
    return {box.ax, box.ay, box.az, box.bx, box.by,
            box.bz, box.cx, box.cy, box.cz};
}

void setCellDimensionsFromLengthsAndAngles(const std::array<double, 3>& cell,
                                           const std::array<double, 3>& angles,
                                           gpr::InputParameters& parameters)
{
    const std::array<double, 9> m =
        cellMatrixFromLengthsAndAngles(cell, angles);
    std::copy(m.begin(), m.end(), std::begin(parameters.cell_dimensions.value));
}

// The coordinate index and the C frame count are not the same width. A
// count that does not fit in 3N as int, or a positive count with a null
// atom pointer, is rejected before any index or product is formed.
static void requireUsableFrame(const readcon::CFrame& frame, const char* role)
{
    if (frame.num_atoms >
        static_cast<std::size_t>(std::numeric_limits<int>::max() / 3)) {
        throw std::invalid_argument(
            std::string(role) +
            " atom count does not fit in the coordinate index");
    }
    if (frame.num_atoms > 0 && frame.atoms == nullptr) {
        throw std::invalid_argument(
            std::string(role) + " declares atoms but the atom pointer is null");
    }
}

template <class To, class From>
static To checkedNarrow(From value, const char* field)
{
    if (value > static_cast<From>(std::numeric_limits<To>::max())) {
        throw std::invalid_argument(std::string(field) +
                                    " is out of range for this build");
    }
    return static_cast<To>(value);
}

void loadAtomsConfigurationFromFrame(const readcon::CFrame& frame,
                                     gpr::AtomsConfiguration& atoms_config,
                                     gpr::Coord& R_init,
                                     gpr::InputParameters& parameters,
                                     const readcon::CFrame* product,
                                     std::vector<int>* reactive_atoms)
{
    requireUsableFrame(frame, "frame");
    const int n_atoms = static_cast<int>(frame.num_atoms);
    atoms_config.clear();

    atoms_config.positions.resize(1, 3 * n_atoms);
    atoms_config.is_frozen.resize(1, n_atoms);
    atoms_config.id.resize(1, n_atoms);
    atoms_config.atomicNrs.resize(1, n_atoms);
    atoms_config.atomic_masses.resize(n_atoms);
    atoms_config.type.resize(1, n_atoms);

    std::vector<std::uint64_t> atomic_nrs(static_cast<std::size_t>(n_atoms));
    for (int i = 0; i < n_atoms; ++i)
        atomic_nrs[static_cast<std::size_t>(i)] = frame.atoms[i].atomic_number;
    const auto element_types =
        elementAtomTypes<gpr::Index_t>(atomic_nrs.data(), atomic_nrs.size());
    std::unordered_map<std::string, gpr::Index_t> atomtypes;
    for (std::size_t i = 0; i < atomic_nrs.size(); ++i)
        atomtypes["Z" + std::to_string(atomic_nrs[i])] = element_types[i];

    int n_partially_fixed = 0;
    for (int i = 0; i < n_atoms; ++i) {
        atoms_config.positions(0, 3 * i) = frame.atoms[i].x;
        atoms_config.positions(0, 3 * i + 1) = frame.atoms[i].y;
        atoms_config.positions(0, 3 * i + 2) = frame.atoms[i].z;
        // CAtom.is_fixed is true when ANY axis is fixed; gpr's
        // is_frozen is all-or-nothing, so a partially fixed atom
        // becomes fully frozen here. Count and warn below rather than
        // silently over-constraining.
        atoms_config.is_frozen(0, i) =
            frame.atoms[i].is_fixed ? FROZEN_ATOM : MOVING_ATOM;
        if (frame.atoms[i].is_fixed &&
            !(frame.atoms[i].fixed_x && frame.atoms[i].fixed_y &&
              frame.atoms[i].fixed_z))
            ++n_partially_fixed;
        atoms_config.id(0, i) =
            checkedNarrow<gpr::Index_t>(frame.atoms[i].atom_id, "atom_id");
        atoms_config.atomicNrs(0, i) = checkedNarrow<gpr::Index_t>(
            frame.atoms[i].atomic_number, "atomic_number");
        atoms_config.atomic_masses(i) = frame.atoms[i].mass;
        atoms_config.type(0, i) = element_types[static_cast<std::size_t>(i)];
    }
    if (n_partially_fixed > 0)
        std::cerr << "ReadConLoader: " << n_partially_fixed
                  << " atom(s) carry per-axis fixed flags; gpr supports "
                     "only fully frozen atoms and treats them as frozen "
                     "on all axes\n";
    if (frame.has_velocities)
        std::cerr << "ReadConLoader: frame declares a velocities section; "
                     "the GP drivers are static (dimer / NEB) and the "
                     "velocity data is not used\n";

    R_init = atoms_config.positions;
    // CON-cell.1. Callers point conf_info at the frame metadata JSON for
    // this call. A finite lattice_vectors basis there is the cell.
    std::array<double, 9> lattice{};
    const char* metadata_json = parameters.conf_info.value == nullptr
                                    ? nullptr
                                    : parameters.conf_info.value->c_str();
    if (readConLatticeVectors(metadata_json, lattice)) {
        std::copy(lattice.begin(), lattice.end(),
                  std::begin(parameters.cell_dimensions.value));
    } else {
        setCellDimensionsFromLengthsAndAngles(
            {frame.cell[0], frame.cell[1], frame.cell[2]},
            {frame.angles[0], frame.angles[1], frame.angles[2]}, parameters);
    }

    if (reactive_atoms) reactive_atoms->clear();
    if (product) {
        requireUsableFrame(*product, "product frame");
        if (static_cast<int>(product->num_atoms) != n_atoms) {
            std::cerr << "ReadConLoader: product frame has "
                      << product->num_atoms << " atoms, reactant " << n_atoms
                      << "; reactive atom types skipped\n";
        } else {
            bool same_elements = true;
            std::vector<int> Z(static_cast<std::size_t>(n_atoms));
            std::vector<gpr::Index_t> types(static_cast<std::size_t>(n_atoms));
            Eigen::VectorXd x_react(3 * n_atoms), x_prod(3 * n_atoms);
            for (int i = 0; i < n_atoms; ++i) {
                Z[static_cast<std::size_t>(i)] = checkedNarrow<int>(
                    frame.atoms[i].atomic_number, "atomic_number");
                same_elements =
                    same_elements && product->atoms[i].atomic_number ==
                                         frame.atoms[i].atomic_number;
                types[static_cast<std::size_t>(i)] = atoms_config.type(0, i);
                x_react.segment<3>(3 * i) << frame.atoms[i].x, frame.atoms[i].y,
                    frame.atoms[i].z;
                x_prod.segment<3>(3 * i) << product->atoms[i].x,
                    product->atoms[i].y, product->atoms[i].z;
            }
            if (!same_elements) {
                std::cerr << "ReadConLoader: product elements differ from "
                             "the reactant; reactive atom types skipped\n";
            } else {
                std::array<double, 9> cell{};
                if (!parameters.gp_nonperiodic.value)
                    std::copy(std::begin(parameters.cell_dimensions.value),
                              std::begin(parameters.cell_dimensions.value) + 9,
                              cell.begin());
                const auto reactive = gpr::geometry::assignReactiveAtomTypes(
                    x_react, x_prod, Z, types, atomtypes, cell);
                for (int i = 0; i < n_atoms; ++i)
                    atoms_config.type(0, i) =
                        reactive.types[static_cast<std::size_t>(i)];
                atomtypes = reactive.atomtypes;
                if (reactive_atoms) *reactive_atoms = reactive.reactive_atoms;
            }
        }
    }

    initializeAtomsConfiguration(R_init, parameters, atomtypes, atoms_config);
}

#ifdef USE_READCON_DB
std::size_t ingestConDirectory(const std::string& corpus_dir,
                               const std::string& tree)
{
    gpr::readcon_db_abi::requireCompatibleLibrary();
    namespace fs = std::filesystem;
    fs::create_directories(corpus_dir);
    readcon_db::Corpus corpus(corpus_dir.c_str());
    std::vector<fs::path> files;
    for (const auto& entry: fs::recursive_directory_iterator(tree)) {
        std::error_code ec;
        const fs::file_status status = entry.symlink_status(ec);
        if (ec || !fs::is_regular_file(status)) continue;
        if (entry.path().extension() != ".con") continue;
        files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    std::size_t ingested = 0;
    for (const auto& file: files) {
        std::error_code ec;
        const fs::file_status again = fs::symlink_status(file, ec);
        if (ec || !fs::is_regular_file(again))
            throw std::runtime_error("ingest refused a non-regular file " +
                                     file.string());
        uint32_t n = 0;
        const int status = rkrdb_append_trajectory(
            corpus.id(), static_cast<uint64_t>(ingested + 1),
            file.string().c_str(), &n);
        if (status != RKRDB_OK || n == 0)
            throw std::runtime_error("ingest failed for " + file.string());
        ++ingested;
    }
    return ingested;
}
#endif

}  // namespace gpr::io
