// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <cstdlib>
#include <set>

#include "drivers/gprd/Gprd.h"

namespace gprd::driver {

// warm-start.org: "A table that already holds every atom is sliced down
// to the moving coordinates." The search width is the packed moving
// row. A table that is already that width, a non-positive search width,
// and every other width are left unchanged.
void sliceFullAtomSeedToMovingColumns(gpr::Observation& observations,
                                      const gpr::AtomsConfiguration& atoms,
                                      Eigen::Index moving_cols)
{
    if (observations.R.rows() <= 0 || moving_cols <= 0 ||
        observations.R.cols() == moving_cols || moving_cols % 3 != 0)
        return;
    const Eigen::Index n_atoms = atoms.is_frozen.size();
    if (n_atoms <= 0 || observations.R.cols() % 3 != 0 ||
        observations.R.cols() / 3 != n_atoms ||
        observations.G.rows() != observations.R.rows() ||
        observations.G.cols() != observations.R.cols())
        return;
    const auto* flags = atoms.is_frozen.data();
    Eigen::Index counted = 0;
    for (Eigen::Index atom = 0; atom < n_atoms; ++atom)
        if (flags[atom] == MOVING_ATOM) ++counted;
    if (counted != moving_cols / 3) return;

    gpr::FieldMatrixd positions(observations.R.rows(), moving_cols);
    gpr::FieldMatrixd gradients(observations.R.rows(), moving_cols);
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row) {
        Eigen::Index moving = 0;
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
            if (flags[atom] != MOVING_ATOM) continue;
            for (Eigen::Index axis = 0; axis < 3; ++axis) {
                positions(row, 3 * moving + axis) =
                    observations.R(row, 3 * atom + axis);
                gradients(row, 3 * moving + axis) =
                    observations.G(row, 3 * atom + axis);
            }
            ++moving;
        }
    }
    observations.R = std::move(positions);
    observations.G = std::move(gradients);
}

#ifdef GPRD_HAS_RGPOT_CUH2
// ---------------------------------------------------------------------------
// Legacy CuH2 setup (unchanged, used when no --pos is given)
// ---------------------------------------------------------------------------

void setUpProblemCuH2(atmd::AtomicDimer& atomic_dimer, bool gp_nonperiodic,
                      int max_outer_iterations)
{
    std::map<std::string, gpr::Coord*> dict_coord;
    std::map<std::string, gpr::FieldMatrixd*> dict_field;

    gpr::io::FileManager fm;
    aux::ProblemSetUp problem_setup;
    gpr::Coord R_init;
    gpr::Coord orient_init, orient_start;
    gpr::Coord R_sp;
    gpr::FieldMatrixd conf;
    gpr::InputParameters parameters;
    gpr::AtomsConfiguration atoms_config;

    atoms_config.clear();

#ifdef USE_CAPNP
    try {
        gpr::io::loadParametersFromCapnp("input/capnp_params.bin", parameters);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Fatal Error: ") + e.what());
    }
#else
    fm.readInputFile("input/input.dat", parameters);
#endif
    parameters.gp_nonperiodic.value = gp_nonperiodic ? 1 : 0;

    dict_coord["orient_init"] = &orient_init;
    dict_coord["orient_start"] = &orient_start;
    fm.readDataFile("input/orients_CuH2.dat", dict_coord);
    dict_coord.clear();

    dict_coord["R_sp"] = &R_sp;
    fm.readDataFile("input/displacedH2.dat", dict_coord);
    dict_coord.clear();

    dict_field["conf"] = &conf;
    fm.readDataFile("input/CuH2-init_PES_point.dat", dict_field);
    dict_field.clear();

    atoms_config.assignFromField(conf);

    R_init.resize(1, R_sp.cols());
    const int n_dist = static_cast<int>(sizeof(parameters.dist_sp.value) /
                                        sizeof(parameters.dist_sp.value[0]));
    if (parameters.i_dist.value < 0 || parameters.i_dist.value >= n_dist ||
        parameters.i_run.value < 0 || R_sp.cols() <= 0 ||
        orient_start.rows() <= parameters.i_run.value ||
        orient_start.cols() != R_sp.cols() || atoms_config.id.size() < 2) {
        throw std::invalid_argument(
            "CuH2 i_dist, i_run, orientation, or atom count is out of range");
    }
    const double dist_sp = parameters.dist_sp.value[parameters.i_dist.value];
    for (Eigen::Index n = 0; n < R_sp.cols(); ++n) {
        *(R_init.data() + n) =
            *(R_sp.data() + n) +
            dist_sp * orient_start(parameters.i_run.value, n);
    }

    std::unordered_map<std::string, gpr::Index_t> atomtypes = {{"H2", 0},
                                                               {"Cu", 1}};
    atoms_config.type.resize(1, atoms_config.id.size());
    atoms_config.type.setConstant(atomtypes["Cu"]);
    *(atoms_config.type.data() + atoms_config.type.size() - 2) =
        atomtypes["H2"];
    *(atoms_config.type.data() + atoms_config.type.size() - 1) =
        atomtypes["H2"];

    atoms_config.atomicNrs.resize(1, atoms_config.id.size());
    atoms_config.atomicNrs.setConstant(29);
    atoms_config.atomicNrs(0, atoms_config.atomicNrs.size() - 2) = 1;
    atoms_config.atomicNrs(0, atoms_config.atomicNrs.size() - 1) = 1;
    gpr::io::initializeAtomsConfiguration(R_init, parameters, atomtypes,
                                          atoms_config);

    gpr::Observation init_observations;
    gpr::Observation init_middle_point;
    init_observations.clear();
    init_middle_point.clear();
    init_middle_point.R = R_init;

    if (max_outer_iterations > 0)
        parameters.num_bigiter.value = max_outer_iterations;
    atomic_dimer.initialize(parameters, init_observations, init_middle_point,
                            orient_init, atoms_config);
    if (parameters.use_prune.value) {
        gpr::cite::please_cite(gpr::cite::CiteKey::GprPruning);
    }
}

#endif

DimerSeedReport dimer_seed;

bool gp_state_write_failed = false;

namespace {

// max(28, 2(n+1)) for the n element pairs of the moving atoms.
double otgpdMovingElementPriorNu(const gpr::AtomsConfiguration& atoms)
{
    std::set<int> elements;
    const Eigen::Index count = atoms.atomicNrs.size();
    const bool flagged = atoms.is_frozen.size() == count;
    for (Eigen::Index i = 0; i < count; ++i) {
        if (flagged && atoms.is_frozen(0, i) != MOVING_ATOM) continue;
        elements.insert(static_cast<int>(atoms.atomicNrs(0, i)));
    }
    const int k = static_cast<int>(elements.size());
    const int pairs = k * (k + 1) / 2;
    return static_cast<double>(std::max(28, 2 * (pairs + 1)));
}

}  // namespace

void setUpProblemFromCon(
    const char* con_file, const char* config_file, const char* orient_file,
    atmd::AtomicDimer& atomic_dimer, gpr::InputParameters& parameters,
    std::vector<int>* z_out, std::array<double, 9>* box_out,
    const char* seed_archive_dir, const char* environment_types_path,
    bool check_gradient, bool gp_nonperiodic, const char* curvature_mode,
    int report_level_override, bool seed_con_forces, const char* gp_state_path,
    int max_outer_iterations, bool otgpd_preset)
{
    // Load parameters
#ifdef USE_CAPNP
    if (config_file) {
        gpr::io::UnifiedConfigMessage config(
            config_file, gpr::io::UnifiedConfigMethod::Dimer);
        gpr::io::applyDimerConfigFromCapnp(config.reader(), parameters);
        if (config.reader().getUncertainty().getStablePosteriorVariance())
            gpr::linalg::configureStablePosteriorVariance(true);
    }
#else
    if (config_file) {
        gpr::io::FileManager fm;
        fm.readInputFile(config_file, parameters);
    }
    (void)config_file;
#endif
    if (report_level_override >= 0)
        parameters.report_level.value = report_level_override;
    if (curvature_mode && *curvature_mode) {
        parameters.curvature_mode.value = curvature_mode;
    }
    if (check_gradient) parameters.check_derivative.value = "true";
    parameters.gp_nonperiodic.value = gp_nonperiodic ? 1 : 0;

    // Read geometry from .con file
    ::gpr::readcon_abi::requireCompatibleLibrary();
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(con_file);
    if (!frame) {
        throw std::runtime_error(std::string("could not read .con file: ") +
                                 (con_file != nullptr ? con_file : ""));
    }
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    if (!cf) {
        readcon::free_rkr_frame(frame);
        throw std::runtime_error(std::string("could not parse frame from: ") +
                                 (con_file != nullptr ? con_file : ""));
    }

    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    // loadAtomsConfigurationFromFrame already populates
    // atoms_froz_inactive; keep the helper-based path.
    const FrameMetadata metadata(parameters, frame);
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init,
                                             parameters);
    const auto con_measurement = gpr::io::frameEnergyForces(frame, *cf);
    Eigen::VectorXd con_forces;
    if (con_measurement.complete) {
        con_forces = Eigen::Map<const Eigen::VectorXd>(
            con_measurement.forces.data(),
            static_cast<Eigen::Index>(con_measurement.forces.size()));
    }

    if (environment_types_path) {
        gpr::io::loadEnvironmentAtomTypesOrDescriptor(environment_types_path,
                                                      atoms_config, parameters);
        std::cout << "GP environment pair types: " << atoms_config.n_pt
                  << " tied to " << atoms_config.n_base_pt
                  << " base pair types\n";
    } else if (seed_archive_dir && *seed_archive_dir) {
        std::ifstream kernel(std::string(seed_archive_dir) + "/kernel.txt");
        if (kernel && gpr::io::readSeedKernelAtomTypes(kernel, atoms_config,
                                                       parameters)) {
            std::cout << "GP archived pair types: " << atoms_config.n_pt
                      << "\n";
        }
    }

    // Composition and cell for the observation archive, captured before
    // the frame is freed. The row is packed moving coordinates when the
    // configuration mixes moving and held atoms, one Z per moving atom
    // in file order, the same walk that packs R_init and the list gprn
    // stores. A configuration with no frozen atoms, or with every atom
    // frozen, is not packed and keeps the full list.
    if (z_out) {
        z_out->clear();
        const Eigen::Index n = atoms_config.atomicNrs.size();
        bool any_moving = false;
        bool any_held = false;
        const bool flagged = atoms_config.is_frozen.size() == n;
        if (flagged) {
            for (Eigen::Index i = 0; i < n; ++i) {
                if (atoms_config.is_frozen(0, i) == MOVING_ATOM)
                    any_moving = true;
                else
                    any_held = true;
            }
        }
        const bool packed_row = flagged && any_moving && any_held;
        for (Eigen::Index i = 0; i < n; ++i) {
            if (packed_row && atoms_config.is_frozen(0, i) != MOVING_ATOM)
                continue;
            z_out->push_back(static_cast<int>(atoms_config.atomicNrs(0, i)));
        }
    }
    if (box_out) {
        std::copy(std::begin(parameters.cell_dimensions.value),
                  std::end(parameters.cell_dimensions.value), box_out->begin());
    }

    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);

    // Initial orientation: read from file or generate random
    int n_atoms = static_cast<int>(atoms_config.id.size());
    gpr::Coord orient(1, 3 * n_atoms);
    orient.setZero();
    if (orient_file) {
        // direction.dat: N_atoms lines of "dx dy dz"
        std::ifstream ofs(orient_file);
        if (!ofs) {
            throw std::runtime_error(
                std::string("could not open orient file: ") + orient_file);
        }
        for (int i = 0; i < n_atoms; ++i) {
            double component_x = 0.0;
            double component_y = 0.0;
            double component_z = 0.0;
            if (!(ofs >> component_x >> component_y >> component_z) ||
                !std::isfinite(component_x) || !std::isfinite(component_y) ||
                !std::isfinite(component_z)) {
                throw std::runtime_error(
                    std::string("could not read orient file: ") + orient_file);
            }
            orient(0, 3 * i) = component_x;
            orient(0, 3 * i + 1) = component_y;
            orient(0, 3 * i + 2) = component_z;
        }
    } else {
        std::mt19937 rng(42);
        std::normal_distribution<double> normal(0.0, 1.0);
        for (int i = 0; i < 3 * n_atoms; ++i)
            orient(0, i) = normal(rng);
    }
    double onorm = orient.norm();
    if (onorm > 1e-15) orient /= onorm;
    // The initial row is the moving atoms. A full-atom orientation file
    // still has one line per atom; keep the moving lines.
    if (atoms_config.atoms_mov.positions.cols() > 0 &&
        atoms_config.atoms_mov.positions.cols() != orient.cols()) {
        gpr::Coord packed(1, atoms_config.atoms_mov.positions.cols());
        packed.setZero();
        const int n_moving = static_cast<int>(packed.cols() / 3);
        int moving = 0;
        for (int i = 0; i < n_atoms && moving < n_moving; ++i) {
            if (atoms_config.is_frozen(0, i) != MOVING_ATOM) continue;
            packed(0, 3 * moving + 0) = orient(0, 3 * i + 0);
            packed(0, 3 * moving + 1) = orient(0, 3 * i + 1);
            packed(0, 3 * moving + 2) = orient(0, 3 * i + 2);
            ++moving;
        }
        orient = packed;
        const double packed_norm = orient.norm();
        if (packed_norm > 1e-15) orient /= packed_norm;
    }
    if (orient_file != nullptr && n_atoms > 0 &&
        (!orient.allFinite() || !(orient.norm() > 0.0))) {
        throw std::invalid_argument(
            std::string("orientation must be finite and nonzero: ") +
            orient_file);
    }
    // updateConf reads this row as packed moving coordinates. The loader
    // keeps every atom so a band can pair the frame.
    if (atoms_config.atoms_mov.positions.size() > 0 &&
        R_init.cols() != atoms_config.atoms_mov.positions.cols()) {
        if (con_forces.size() == R_init.cols()) {
            Eigen::VectorXd packed(atoms_config.atoms_mov.positions.cols());
            int moving = 0;
            const int n_atoms = static_cast<int>(atoms_config.is_frozen.size());
            for (int i = 0; i < n_atoms && moving < packed.size() / 3; ++i) {
                if (atoms_config.is_frozen(0, i) != MOVING_ATOM) continue;
                packed.segment<3>(3 * moving) = con_forces.segment<3>(3 * i);
                ++moving;
            }
            con_forces = std::move(packed);
        }
        R_init = atoms_config.atoms_mov.positions;
    }

    gpr::Observation init_observations;
    gpr::Observation init_middle_point;
    init_observations.clear();
    init_middle_point.clear();
    init_middle_point.R = R_init;
#ifdef USE_READCON_DB
    // Seed the training set with observations another search already
    // paid for (the band that placed this guess). Energies enter raw;
    // the dimer shifts every training energy by the midpoint's energy.
    if (seed_archive_dir && *seed_archive_dir && z_out && box_out) {
        // The band's final training set when the band wrote one; else
        // every archived oracle call.
        std::string seed_dir = seed_archive_dir;
        if (std::filesystem::is_directory(seed_dir + "/training")) {
            seed_dir += "/training";
        }
        auto seed_group = gpr::linalg::MpiContext::local();
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (initialized) seed_group = gpr::linalg::MpiContext::world();
#endif
        // LMDB owns process-shared locks. One reader broadcasts the seed
        // rows before the dimer enters collective model initialization.
        gpr::neb::ObservationArchive seed(seed_dir, *z_out, *box_out,
                                          seed_group);
        const auto rows = seed.fetchAll();
        const Eigen::Index dof = R_init.cols();
        Eigen::Index kept = 0;
        init_observations.R.resize(static_cast<Eigen::Index>(rows.size()), dof);
        init_observations.E.resize(static_cast<Eigen::Index>(rows.size()), 1);
        init_observations.G.resize(static_cast<Eigen::Index>(rows.size()), dof);
        for (const auto& row: rows) {
            if (row.positions.size() != dof || row.gradient.size() != dof ||
                !row.positions.allFinite() || !row.gradient.allFinite() ||
                !std::isfinite(row.energy)) {
                continue;
            }
            init_observations.R.row(kept) = row.positions.transpose();
            init_observations.E(kept, 0) = row.energy;
            init_observations.G.row(kept) = row.gradient.transpose();
            if ((row.positions.array() == R_init.row(0).transpose().array())
                    .all()) {
                init_middle_point.E =
                    gpr::FieldMatrixd::Constant(1, 1, row.energy);
                init_middle_point.G = row.gradient.transpose();
            }
            ++kept;
        }
        init_observations.R.conservativeResize(kept, dof);
        init_observations.E.conservativeResize(kept, 1);
        init_observations.G.conservativeResize(kept, dof);
        if (seed_group.rank == 0)
            std::cerr << "Seeded " << kept << " of " << rows.size()
                      << " archived observations from " << seed_dir
                      << std::endl;
    }
#else
    (void)seed_archive_dir;
#endif
    if (seed_con_forces && con_measurement.complete &&
        con_forces.size() == R_init.cols() && con_forces.allFinite()) {
        // CON stores forces. The model trains on the gradient, so the
        // sign flips once, as ObservationArchive does on the way back.
        const Eigen::VectorXd con_gradient =
            gpr::io::energyGradientFromConForces(con_forces);
        bool already = false;
        for (Eigen::Index row = 0; row < init_observations.R.rows(); ++row) {
            if (init_observations.R.cols() == con_forces.size() &&
                (init_observations.R.row(row).transpose().array() ==
                 R_init.row(0).transpose().array())
                    .all()) {
                already = true;
                break;
            }
        }
        if (!already) {
            const Eigen::Index row = init_observations.R.rows();
            init_observations.R.conservativeResize(row + 1, R_init.cols());
            init_observations.E.conservativeResize(row + 1, 1);
            init_observations.G.conservativeResize(row + 1, R_init.cols());
            init_observations.R.row(row) = R_init.row(0);
            init_observations.E(row, 0) = con_measurement.energy;
            init_observations.G.row(row) = con_gradient.transpose();
        }
        if (init_middle_point.E.size() == 0) {
            init_middle_point.E =
                gpr::FieldMatrixd::Constant(1, 1, con_measurement.energy);
            init_middle_point.G = con_gradient.transpose();
        }
    }
    if (seed_archive_dir && *seed_archive_dir) {
        const auto handed = gpr::neb::readForceStopHandoff(
            seed_archive_dir, Eigen::VectorXd(R_init.row(0).transpose()));
        if (handed && !handed->deferred) {
            const int added = gpr::neb::appendForceStopObservations(
                init_observations, *handed);
            const bool mode =
                gpr::neb::seedDimerModeFromForceStop(orient, *handed);
            if (added > 0 || mode)
                std::cerr << "Force-stop handoff: observations=" << added
                          << " mode=" << (mode ? "lowest" : "unchanged")
                          << std::endl;
        }
    }

    if (gp_state_path && *gp_state_path) {
        auto state = gpr::io::loadTrainedGpState(gp_state_path);
        // The midpoint row is already the moving atoms. A table that
        // already holds every atom is sliced down to the moving
        // coordinates before the width check.
        sliceFullAtomSeedToMovingColumns(state.observations, atoms_config,
                                         R_init.cols());
        gpr::io::refuseNonFiniteSeedRows(state.observations, R_init.cols());
        const Eigen::Index first = init_observations.R.rows();
        init_observations.append(state.observations);
        dimer_seed.prior = static_cast<int>(init_observations.R.rows() - first);
        dimer_seed.seeded = true;
        dimer_seed.file = gp_state_path;
        dimer_seed.hash = gpr::sha256File(gp_state_path);
    }

    if (otgpd_preset) {
        parameters.prior_nu.value = otgpdMovingElementPriorNu(atoms_config);
        atomic_dimer.setOtgpdSearch(true);
    }
    if (max_outer_iterations > 0)
        parameters.num_bigiter.value = max_outer_iterations;
    atomic_dimer.initialize(parameters, init_observations, init_middle_point,
                            orient, atoms_config);
    if (parameters.use_prune.value) {
        gpr::cite::please_cite(gpr::cite::CiteKey::GprPruning);
    }
}

}  // namespace gprd::driver
