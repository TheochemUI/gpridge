// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "data_types/EigenHelpers.h"
#include "gpr/AtomicDimer.h"
#include "gpr/AtomicDimerExitStatus.h"
#include "gpr/CitationsRegistry.hpp"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/MlflowFileStore.h"
#include "gpr/auxiliary/PairCutoff.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/auxiliary/ReactiveAtomTypes.h"
#include "gpr/auxiliary/Sha256.h"
#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/LocalExecutor.h"
#include "gpr/linalg/TrainingProduct.h"
#include "gpr/ml/PhaseTimers.h"
#include "gpr/neb/OCINEBController.h"
#include "gpr/neb/OracleStencil.h"
#include "gpr/neb/VibrationalIndexGate.h"
#include "gpr/optimization/FragmentRotations.h"
#include "gpr/optimization/SecantHessian.h"
#include "gpr/optimization/StencilIndex.h"
#include "gpr/potentials/AotiPackageIsa.h"
#include "gpr/potentials/EngineRegistry.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "managers/MpiLifetime.h"
#include "managers/io/FileManager.h"
#include "managers/io/GpState.h"
#include "managers/io/ReadConLoader.h"
#include "managers/io/SeedKernel.h"
// rgpot's Fortran 2018 kernel carries the CuH2Pot name under
// rgpot::fortranpots; older rgpot ships the legacy header. Support both,
// with the same __has_include gate as the CuH2 tests.
#if __has_include("rgpot/CuH2/CuH2Pot.hpp")
#define GPRD_HAS_RGPOT_CUH2 1
#include "rgpot/CuH2/CuH2Pot.hpp"
namespace gprd::detail {
using CuH2Pot = rgpot::CuH2Pot;
}
#elif __has_include("rgpot/fortran/FortranPots.hpp")
#define GPRD_HAS_RGPOT_CUH2 1
#include "rgpot/fortran/FortranPots.hpp"
namespace gprd::detail {
using CuH2Pot = rgpot::fortranpots::CuH2Pot;
}
#endif
#include "gpr/AbiReport.h"
#include "gpr/StartupReport.h"
#include "gpr/potentials/RgpotAbi.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

#ifdef USE_CAPNP
#include <capnp/message.h>
#include <capnp/serialize.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "managers/io/CapnProtoManager.h"
#include "managers/io/UnifiedConfigMessage.h"
#endif

#include "gpr/cli/CliNumber.h"
#include "gpr/cli/PotentialOptions.h"
#include "managers/io/ReadconAbi.h"
#include "readcon-core.h"

namespace {

using Argum::BasicColorizer;
using Argum::ColorScheme;
constexpr auto colorScheme = Argum::defaultColorScheme();
BasicColorizer<char> colorizer(colorScheme);

bool shouldReportProcessStatus()
{
#ifdef GPR_LINALG_SCALAPACK
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized != 0) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank == 0;
    }
#endif
    return true;
}

#ifndef USE_CAPNP
[[maybe_unused]] bool hasBinaryConfigExtension(const char* path)
{
    if (path == nullptr) return false;
    const std::string config_path(path);
    constexpr const char* extension = ".bin";
    constexpr std::size_t extension_size = 4;
    return config_path.size() >= extension_size &&
           config_path.compare(config_path.size() - extension_size,
                               extension_size, extension) == 0;
}
#endif

[[maybe_unused]] const char* nullableCStr(const std::string& value) noexcept
{
    return value.empty() ? nullptr : value.c_str();
}

double parseCliDouble(std::string_view value)
{
    return gpr::cli::requireCliDouble(nullptr, value);
}

int parseCliInt(std::string_view value)
{
    return gpr::cli::requireCliInt(nullptr, value);
}

bool parseCliBool(std::string_view flag, std::string_view value)
{
    if (value == "true" || value == "1" || value == "yes" || value == "on")
        return true;
    if (value == "false" || value == "0" || value == "no" || value == "off")
        return false;
    throw std::invalid_argument(std::string(flag) +
                                " expects true or false, got '" +
                                std::string(value) + "'");
}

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

// Points conf_info at one frame's metadata JSON for a single load.
struct FrameMetadata {
    gpr::InputParameters& parameters;
    std::string* saved;
    std::string text;

    FrameMetadata(gpr::InputParameters& params, readcon::RKRConFrame* frame)
        : parameters(params), saved(params.conf_info.value)
    {
        char* raw = frame == nullptr ? nullptr
                                     : readcon::rkr_frame_metadata_json(frame);
        if (raw != nullptr) {
            text.assign(raw);
            readcon::rkr_free_string(raw);
        }
        parameters.conf_info.value = text.empty() ? nullptr : &text;
    }

    ~FrameMetadata()
    {
        parameters.conf_info.value = saved;
    }

    FrameMetadata(const FrameMetadata&) = delete;
    FrameMetadata& operator=(const FrameMetadata&) = delete;
};

}  // namespace

// ---------------------------------------------------------------------------
// Legacy CuH2 setup (unchanged, used when no --pos is given)
// ---------------------------------------------------------------------------

#ifdef GPRD_HAS_RGPOT_CUH2
void setUpProblemCuH2(atmd::AtomicDimer& atomic_dimer,
                      bool gp_nonperiodic = false,
                      int max_outer_iterations = -1)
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
        std::cerr << "Fatal Error: " << e.what() << '\n';
        exit(EXIT_FAILURE);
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
    double dist_sp = parameters.dist_sp.value[parameters.i_dist.value];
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

// ---------------------------------------------------------------------------
// Generic .con path (via readcon-core)
// ---------------------------------------------------------------------------

struct DimerSeedReport {
    bool seeded = false;
    std::string file;
    std::string hash;
    int prior = 0;
    std::string state_dir;
};

DimerSeedReport dimer_seed;
bool gp_state_write_failed = false;

void setUpProblemFromCon(
    const char* con_file, const char* config_file, const char* orient_file,
    atmd::AtomicDimer& atomic_dimer, gpr::InputParameters& parameters,
    std::vector<int>* z_out = nullptr, std::array<double, 9>* box_out = nullptr,
    const char* seed_archive_dir = nullptr,
    const char* environment_types_path = nullptr, bool check_gradient = false,
    bool gp_nonperiodic = false, const char* curvature_mode = nullptr,
    int report_level_override = -1, bool seed_con_forces = false,
    const char* gp_state_path = nullptr, int max_outer_iterations = -1)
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
        std::cerr << "Error: could not read .con file: " << con_file << "\n";
        exit(EXIT_FAILURE);
    }
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    if (!cf) {
        readcon::free_rkr_frame(frame);
        std::cerr << "Error: could not parse frame from: " << con_file << "\n";
        exit(EXIT_FAILURE);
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
        gpr::io::loadEnvironmentAtomTypes(environment_types_path, atoms_config,
                                          parameters);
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
            std::cerr << "Error: could not open orient file: " << orient_file
                      << "\n";
            exit(EXIT_FAILURE);
        }
        for (int i = 0; i < n_atoms; ++i)
            ofs >> orient(0, 3 * i) >> orient(0, 3 * i + 1) >>
                orient(0, 3 * i + 2);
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

    if (max_outer_iterations > 0)
        parameters.num_bigiter.value = max_outer_iterations;
    atomic_dimer.initialize(parameters, init_observations, init_middle_point,
                            orient, atoms_config);
    if (parameters.use_prune.value) {
        gpr::cite::please_cite(gpr::cite::CiteKey::GprPruning);
    }
}

// ---------------------------------------------------------------------------
// CLI parsing
// ---------------------------------------------------------------------------

struct CliArgs {
    std::string pos_file;  // --pos pos.con
    std::string oracle_stencil_output;
    double oracle_stencil_step = gpr::optim::defaultStencilStep();
    double oracle_stencil_noise = 0.0;
    std::string vibrational_stencil = "full";
    bool vibrational_stencil_set = false;
    /// Continuations the search may take from a midpoint whose weak modes
    /// the complete stencil cannot certify positive.
    int weak_mode_continuations = 3;
    std::string config_file;  // --config params.bin
    std::string gp_environment_types;
    bool gp_active_posterior = false;
    bool gp_environment_residuals = false;
    bool gp_atomic_environments = false;
    bool gp_additive_pair_residuals = false;
    bool gp_ls_seed_chemical_floor = false;
    std::string gp_prior_mean_statistic = "mean";
    double gp_pair_cutoff = 0.0;
    double gp_pair_cutoff_width = 0.0;
    std::string orient_file;  // --orient direction.dat
    // --gp-observation-archive off|auto|<dir>. auto derives the
    // corpus directory from the --pos file's directory.
    std::string gp_observation_archive = "auto";
    std::string gp_seed_archive;                // --gp-seed-archive <dir>
    std::string gp_init;                        // --gp-init <gp-state.npz>
    std::string restart;                        // --restart <dir>
    std::string gp_population_prior;            // --gp-population-prior <file>
    std::string gp_seed_noise = "destination";  // --gp-seed-noise
    std::string gp_fit_only;
    bool gp_fit_warm_start = false;
    bool gp_fit_full_data = false;
    bool gp_fit_check_gradient = false;
    bool gp_nonperiodic = false;
    std::string secant_hessian_method = "bofill";
    bool secant_hessian_consistency = false;
    bool secant_quadratic_mean = false;
    bool secant_seed_curvature = false;
    double secant_consistency_tolerance = 0.25;
    double secant_fd_step = 1e-3;
    bool gp_seed_con_forces = false;
    bool dimer_project_rotations = true;
    // --dimer-index-recovery: measure the Hessian index at a force-converged
    // point inside the search and leave a higher-index point. With false the
    // search stops at force convergence and an independent validation of the
    // returned point carries the index.
    bool dimer_index_recovery = true;
    // --force-stop-certificate: certify the midpoint the force loop stopped
    // on with a Cartesian stencil, refining and escaping a higher-order
    // point. Off unless asked; --oracle-stencil asks for it. Without it the
    // dimer's own index stencil decides the force stop.
    bool force_stop_certificate = false;
    // --dimer-energy-floor: absolute energy (eV) of the higher search
    // endpoint; no first-order saddle between the endpoints lies below it.
    double dimer_energy_floor = std::numeric_limits<double>::quiet_NaN();
    // --dimer-index-frequency-resolution: wavenumber (cm^-1) below which the
    // in-search index test treats a mode as flat.
    double dimer_index_frequency_resolution = 0.0;
    // --gp-dimer-trace off|auto|<dir>. auto = <pos dir>/dimer-trace.
    // Distinct from the training observation archive.
    std::string gp_dimer_trace = "off";
    std::string model_path;  // --model path/to/model.pt2
    std::string potential =
        "lj";  // --potential xtb|gfn2|gfnff|lj|cuh2|metatomic|nwchem|uma|omol
    bool potential_set = false;
    std::string potential_config;
    std::vector<unsigned char> potential_parameters;
    std::set<std::string> potential_overrides;
    // --oracle-path engine|direct: reach the potential through its rgpot
    // engine plugin, or through the backend compiled into this binary.
    // "auto" (unset) takes the engine where one loads through the generic
    // table and the compiled-in backend elsewhere.
    std::string oracle_path = "auto";
    std::string potential_library;  // --potential-library PATH (engine path)
    // --potential-params FILE or [oracle.plugin]: the engine's parameters
    // message; set, any engine library loads without a table entry.
    std::string potential_params;
    std::vector<unsigned char> potential_payload;  // [oracle.plugin] payload
    std::string plugin_name;                       // [oracle.plugin] name
    std::string engine_dir;              // --engine-dir DIR (engine path)
    std::string device = "cpu";          // --device cpu|cuda  (metatomic / uma)
    std::string task_name = "omol";      // --task-name (UMA task head)
    int uma_charge = 0;                  // --uma-charge
    int uma_spin = 1;                    // --uma-spin (multiplicity)
    int cpmd_scf_max_iter = 400;         // --cpmd-scf-max-iter
    double cpmd_scf_convergence = 1e-5;  // --cpmd-scf-convergence
    int cp2k_max_scf = 30;               // --cp2k-max-scf
    double cp2k_eps_scf = 1e-9;          // --cp2k-eps-scf
    std::string lammps_params;           // --lammps-params FILE
    int mopac_charge = 0;
    int mopac_spin = 0;
    int mopac_model = 4;
    std::string nwchem_basis = "sto-3g";  // --nwchem-basis
    std::string nwchem_theory = "scf";    // --nwchem-theory
    std::string nwchem_scf_type = "rhf";  // --nwchem-scf-type
    std::string nwchem_dft_xc;            // --nwchem-dft-xc
    double nwchem_dft_energy_convergence =
        0.0;                      // --nwchem-dft-energy-convergence
    int nwchem_charge = 0;        // --nwchem-charge
    int nwchem_multiplicity = 1;  // --nwchem-multiplicity
    std::string curvature_mode;   // --curvature-mode, see its help
    // The same record gpr_dimer_config_defaults() reads, so a flag left
    // unset cannot drift from the C API.
    double actdist_fro = gpr::gprdUnflaggedDimerOptions().actdist_fro;
    bool evict_frozen = gpr::gprdUnflaggedDimerOptions().evict_frozen != 0;
    int nn_frozen = gpr::gprdUnflaggedDimerOptions().nn_frozen;
    bool nn_auto = gpr::gprdUnflaggedDimerOptions().nn_auto != 0;
    int linalg_threads = 1;         // --linalg-threads
    double max_wall_seconds = 0.0;  // --max-wall-seconds
    gpr::linalg::DistributedFactorization linalg_mode =
        gpr::linalg::DistributedFactorization::Reproducible;  // --linalg-mode
    long oracle_batch_chunk = 0;  // --oracle-batch-chunk K
    int kernel_threads = 1;       // --kernel-threads
    std::string environment_gpu_library;
    std::string training_product_library;
    std::string variance_convention = "latent";  // --gp-variance-convention
    bool stable_posterior_variance = false;      // --stable-posterior-variance
    std::string uncertainty_mode;  // --uncertainty-mode map|bma|laplace|eb|svgd
    std::string hyperparameter_mode;  // --hyperparameter-mode
                                      // scg|inla|map_lbfgs|rgmin_scg
    std::string
        hyperparameter_objective;   // --hyperparameter-objective nlml|loo
    bool use_hssvd = true;          // --gp-hssvd: stable-basis GP solver
    bool principled_nugget = true;  // --principled-nugget: shared NEB default
    // --gp-subset-failure-escalation: refit on every row after a failed
    // subset fit (true) or keep the subset estimator (false)
    bool subset_failure_escalation = true;
    double gp_initial_log_move = 1.0;  // --gp-initial-log-move
    bool gp_initial_log_move_whole_session =
        true;  // --gp-initial-log-move-scope
    // --gp-skip-unchanged-subset-fit: hold theta when an append leaves the
    // fit subset as the last converged fit left it
    bool skip_unchanged_subset_fit = false;
    double kappa_max = 0.0;  // --kappa-max: machine precision default
    bool use_hssvd_objective_contractions =
        true;  // --gp-hssvd-objective-contractions
    // Spectrum-rank truncation: the fixture kernel carries 99.9
    // percent of its energy in rank 40 of 215, so chopping the
    // dual basis at 1e-6 keeps trajectories bit-identical while
    // cutting the per-fit eigendecomposition (~10 percent wall).
    double hssvd_dual_chop_tol = 1e-6;     // --gp-hssvd-dual-chop-tol <tol>
    int hssvd_dual_randomized_sketch = 0;  // --gp-hssvd-dual-randomized-sketch
    // Dual-route eigendecomposition by default: the stable-basis
    // factorization otherwise eigendecomposes the full N x N kernel
    // every outer iteration (30 percent of the np=1 NEB wall on the
    // Baker probes); the dual operates on the nobs x nobs kernel at
    // identical conditioning quality and is the production-record
    // configuration.
    bool hssvd_dual_lapack_rrr = true;    // --gp-hssvd-dual-lapack-rrr
    int hssvd_local_active_set_size = 0;  // --gp-hssvd-local-active-set-size
    int hssvd_local_posterior_active_set_size =
        0;  // --gp-hssvd-local-posterior-active-set-size
    bool disable_output_norm = false;       // --gp-no-output-norm
    bool output_scale_floor = false;        // --gp-output-scale-floor
    bool use_zbl_prior_mean = false;        // --gp-zbl-prior-mean
    bool use_rigid_null_deflation = false;  // --gp-rigid-null-deflation
    bool use_ff_prior_mean = false;         // --gp-ff-prior-mean
    bool learn_noise = false;               // --gp-learn-noise (NLML only)
    double robust_nu = 0.0;                 // --gp-robust-nu (0 = Gaussian)
    // Two-sided log-Gaussian length-scale prior. The band path enables this
    // (GPNEB.h use_ls_prior, default true) while GaussianProcessRegression
    // itself defaults it off, so a dimer that never set it fitted without a
    // prior and the length scales were free to collapse.
    bool ls_prior = true;  // --ls-prior
    // Log-normal prior on magnSigma2. Off keeps the half-Student-t /
    // half-Cauchy magnitude prior. --gp-lognormal-magn-prior
    bool lognormal_magn_prior = false;
    // --gp-model-profile chemgp|gprd_zbl|extended
    std::string model_profile = "extended";
    double variance_accept_tau = 0.0;  // --variance-accept-tau <threshold>
    // Sentinel < 0 means "use the auto default policy" (which is
    // mode-dependent: 1e-4 for SVGD/LAPLACE/EB, 0 for MAP/BMA).
    // 0 explicitly disables the relative gate even on calibrated modes.
    double variance_accept_tau_relative =
        -1.0;                            // --variance-accept-tau-relative
    double theta_shift_skip_tol = 0.0;   // --theta-shift-skip-tol
    bool theta_shift_skip_auto = false;  // --theta-shift-skip-auto
    bool gp_map_warm_start = false;      // --gp-map-warm-start
    int scalapack_block_size = 0;        // --scalapack-block-size
    int scalapack_nprow = 0;             // --scalapack-nprow
    bool gp_anneal_stage = false;        // --gp-anneal-stage
    int gp_anneal_budget = 0;            // --gp-anneal-budget (0 = last fit's)
    int gp_anneal_replicas = 4;          // --gp-anneal-replicas
    int gp_anneal_every = 0;             // --gp-anneal-every (0 = on evidence)
    int gp_variance_subset = 0;     // --gp-variance-subset (-1 = footprint)
    int gp_max_observations = 128;  // --gp-max-observations (0 = unbounded)
    int report_level =
        gpr::gprdUnflaggedDimerOptions().report_level;  // --report-level <N>
    bool report_level_provided = false;
    double dimer_imspe_soft_threshold = 0.0;  // --dimer-imspe-soft-threshold
    int dimer_imspe_history_size =
        -1;  // --dimer-imspe-history-size; <0 keeps the dimer default
    bool dimer_pre_oracle_emd_near_skip =
        false;  // --dimer-pre-oracle-emd-near-skip [true|false]
    int dimer_hssvd_analytic_curvature =
        -1;  // --dimer-hssvd-analytic-curvature [true|false]
    // FPS-EMD is a hyperparameter subset (Goswami & Jonsson,
    // ChemPhysChem 27 (2025), doi:10.1002/cphc.202500730). It lives
    // in selectOptimizationSubset / fps_history: keep the two latest
    // points and greedy-maximin the rest on fps_metric (default EMD).
    // Full X stays for prediction. gprd has no prune CLI; magnitude
    // |G| eviction is not this method.

    // PSIS-Laplace switch for the LAPLACE_SLICE arm. Default false:
    // production stays on the validated slice path. Set true to use
    // the Pareto-Smoothed Importance-Sampled Laplace approximation
    // (Vehtari 2024 PSIS, arXiv:1507.02646 v9 + standard Laplace
    // proposal). PSIS replaces the slice's M*~5 Cholesky burst with K
    // Cholesky decomps + a Pareto k_hat reliability check; expected
    // 3-5x speedup on the variance arm at PET-MAD scale. SymPy proof
    // of weighted LOTV identity: python/tests/test_sympy_psis_laplace.py.
    bool use_psis_laplace = false;  // --use-psis-laplace {true|false}

    // Deterministic axial grid for the PSIS-Laplace sampler. When true
    // (and --use-psis-laplace true) the K samples are placed at
    // theta_MAP +/- sigma_j e_j on the principal axes of H^{-1}, the
    // standard INLA Gaussian-mode quadrature (Rue 2009 sec 3.2;
    // GPstuff INLA mode 0). Bench-validated np-reproducible at
    // PET-MAD d016, fixing the np-fragility of random IS draws. SymPy
    // proof of the delta-method LOTV identity:
    // python/tests/test_sympy_inla_delta.py.
    bool use_psis_deterministic =
        true;  // --use-psis-deterministic {true|false}

    // Analytical INLA-Delta variance estimator (Rue 2009 sec 3.2;
    // GPstuff INLA mode 0 'gaussian'). When true (and
    // --use-psis-laplace true) replaces the per-call sampling /
    // quadrature loop with the closed-form delta-method variance:
    //   Var[mu(x*) | y] = Var_MAP(x*) + g(x*)^T H^{-1} g(x*).
    // SymPy proof D1-D7 in python/tests/test_sympy_inla_delta.py.
    // Per-call cost O(p N n_q) (no per-call Cholesky, no per-call
    // sampling burst); the slice / PSIS sample loop is skipped
    // entirely. Targets the bench-confirmed bottleneck of the
    // PSIS-deterministic path (per-call variance loop dominates wall
    // at PET-MAD scale).
    bool use_delta_method = false;  // --use-delta-method {true|false}

    // Random Fourier Features (RFF) layered predict path. When > 0
    // and the LAPLACE_SLICE arm is active, replaces the cheap-mean
    // MAP cross-cov + matvec with a Bayesian linear regression in a
    // D_rff-dimensional random cosine feature space. Per-call cost
    // drops from O(N (D+1)) to O(D_rff D) (constant in N). Layered
    // ON TOP of EMD pruning + LAPLACE_SLICE INLA-Delta. Default 0 (RFF off,
    // bit-identical to main).
    int rff_features = 0;                 // --rff-features <D_rff> (-1 = auto)
    double rff_force_tol_fraction = 0.0;  // --rff-force-tol-fraction
    bool profile_dimer_times = false;     // --profile-dimer-times [true|false]
    int max_outer_iterations = -1;        // --max-outer-iterations
    // --uncertainty-aware-rotation: UA-Dimer rotational projection in the
    // surrogate's Sigma^-1 force-variance metric (arXiv 2605.24401).
    double dimer_kappa_beta = 0.0;
    bool uncertainty_aware_rotation = false;
    bool profile_energy_split = false;  // --profile-energy-split [true|false]
    bool profile_gradient_split =
        false;                        // --profile-gradient-split [true|false]
    int eval_image1_each_phase = -1;  // --eval-image1-each-phase {true|false}
    // auto keeps the norm the search already has. An empty string is the
    // same choice for a CliArgs built without the member initializer.
    std::string convergence_force_norm = "auto";  // --convergence-force-norm
    // 0 leaves T_dimer from the parameter file or the built-in default.
    double converged_force = 0.0;  // --converged-force <eV/A>
    // ---- Tracking (MLflow) ----
    std::string mlflow_store;
    std::string mlflow_tracking_uri;
    std::string mlflow_experiment;
    std::string mlflow_run_name;
    std::vector<std::string> mlflow_tags;
    double mlflow_timeout_seconds = 10.0;
    bool no_cite = false;  // --no-cite
};

CliArgs parseCli(int argc, char** argv)
{
    CliArgs args;
    const char* progname = (argc ? argv[0] : "gprd");

    using namespace Argum;
    Parser parser;

    parser.add(Option("--training-product-library")
                   .argName("PATH|scheme2:ENGINE")
                   .help("Scheme II product for training matrices: a GPU "
                         "library path, or scheme2:fp64 / scheme2:int8 for "
                         "the CPU engines (options :moduli=N :bits=B "
                         ":provider=mkl|onednn|builtin :library=PATH). With "
                         "--linalg-mode reproducible the distributed tile "
                         "factorization and solves take their products from "
                         "the CPU engine.")
                   .handler([&](std::string_view value) {
                       args.training_product_library = value;
                   }));

    parser.add(Option("--predict-sum")
                   .argName("compensated|scheme1|scheme2|kernel_float")
                   .help("Predict product. compensated sums each TwoProductFMA "
                         "expansion and rounds once, and is the default. "
                         "scheme1 is Ozaki Scheme I, scheme2 is Ozaki Scheme "
                         "II, and kernel_float is the Scheme II product formed "
                         "with kernel_float vectors.")
                   .handler([](std::string_view value) {
                       const std::string text(value);
                       if (!gpr::linalg::selectPredictProduct(text.c_str())) {
                           std::cerr << "unknown --predict-sum " << text
                                     << "\n";
                           std::exit(2);
                       }
                   }));

    parser.add(
        Option("--help").help("show this help message and exit").handler([&]() {
            auto helpText = parser.formatHelp(progname);
            std::cout << colorizer.heading("gprd - Help") << "\n\n";
            std::cout << helpText;
            std::exit(0);
        }));

    parser.add(
        Option("--version").help("print version information").handler([&]() {
            std::cout << colorizer.heading("gprd") << " (gpridge)\n";
            std::exit(0);
        }));
    parser.add(
        Option("--no-cite")
            .help("suppress end-of-run citation banner on standard error "
                  "(GPRIDGE_NO_CITE=1 also suppresses it)")
            .handler([&]() { args.no_cite = true; }));

    parser.add(
        Option("--pos")
            .argName("FILE")
            .help("input positions file")
            .handler([&](std::string_view value) { args.pos_file = value; }));
    parser.add(Option("--config")
                   .argName("FILE")
                   .help("config/parameters file (.bin etc)")
                   .handler([&](std::string_view value) {
                       args.config_file = value;
                   }));
    parser.add(Option("--orient")
                   .argName("FILE")
                   .help("orientation file")
                   .handler([&](std::string_view value) {
                       args.orient_file = value;
                   }));
    parser.add(Option("--mlflow-store")
                   .argName("DIR")
                   .help("MLflow file store directory (mlruns) written "
                         "directly by this process")
                   .handler([&](std::string_view value) {
                       args.mlflow_store = value;
                   }));
    parser.add(Option("--mlflow-tracking-uri")
                   .argName("URI")
                   .help("running MLflow tracking server (for example "
                         "http://localhost:5000) the run is streamed to")
                   .handler([&](std::string_view value) {
                       args.mlflow_tracking_uri = value;
                   }));
    parser.add(Option("--mlflow-experiment")
                   .argName("NAME")
                   .help("MLflow experiment name")
                   .handler([&](std::string_view value) {
                       args.mlflow_experiment = value;
                   }));
    parser.add(Option("--mlflow-run-name")
                   .argName("NAME")
                   .help("MLflow run name")
                   .handler([&](std::string_view value) {
                       args.mlflow_run_name = value;
                   }));
    parser.add(Option("--mlflow-tag")
                   .argName("KEY=VALUE")
                   .help("MLflow run tag (repeatable)")
                   .handler([&](std::string_view value) {
                       args.mlflow_tags.emplace_back(value);
                   }));
    parser.add(Option("--mlflow-timeout-seconds")
                   .argName("SECONDS")
                   .help("timeout per MLflow REST request")
                   .handler([&](std::string_view value) {
                       args.mlflow_timeout_seconds = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-environment-types")
                   .argName("FILE")
                   .help("fixed environment types: atom index, atomic number, "
                         "and type per row")
                   .handler([&](std::string_view value) {
                       args.gp_environment_types = value;
                   }));
    parser.add(Option("--gp-seed-con-forces")
                   .argName("BOOL")
                   .help("seed training from a finite energy and a complete "
                         "force section already stored in the input CON. "
                         "Default false: the oracle evaluates that geometry, "
                         "which is what a geometry-only CON does.")
                   .handler([&](std::string_view value) {
                       args.gp_seed_con_forces =
                           parseCliBool("--gp-seed-con-forces", value);
                   }));
    parser.add(Option("--gp-nonperiodic")
                   .argName("BOOL")
                   .help("use an isolated molecular GP and exclude rigid "
                         "rotations independently of the CON vacuum box")
                   .handler([&](std::string_view value) {
                       args.gp_nonperiodic =
                           parseCliBool("--gp-nonperiodic", value);
                   }));
    parser.add(Option("--dimer-project-rotations")
                   .argName("BOOL")
                   .help("exclude molecular rigid rotations from measured "
                         "dimer orientation searches; default true")
                   .handler([&](std::string_view value) {
                       args.dimer_project_rotations =
                           parseCliBool("--dimer-project-rotations", value);
                   }));
    parser.add(Option("--dimer-energy-floor")
                   .argName("EV")
                   .help("absolute energy of the higher search endpoint; a "
                         "measured partitioned-RFO refinement that steps "
                         "below it is abandoned for the order-one restart")
                   .handler([&](std::string_view value) {
                       args.dimer_energy_floor = parseCliDouble(value);
                       if (!std::isfinite(args.dimer_energy_floor))
                           throw std::invalid_argument(
                               "--dimer-energy-floor expects a finite energy");
                   }));
    parser.add(Option("--force-stop-certificate")
                   .argName("BOOL")
                   .help("certify the midpoint whose true force is under "
                         "tolerance: measure one Cartesian stencil, accept a "
                         "first-order saddle and leave a higher-order point "
                         "along its extra negative mode; false keeps the "
                         "dimer's own stencil at the force stop, which "
                         "refuses a point without exactly one negative mode "
                         "but does not refine or leave it; default false, "
                         "implied by --oracle-stencil")
                   .handler([&](std::string_view value) {
                       args.force_stop_certificate =
                           parseCliBool("--force-stop-certificate", value);
                   }));
    parser.add(Option("--dimer-index-recovery")
                   .argName("BOOL")
                   .help("measure the Hessian index at a force-converged "
                         "point inside the search and leave a higher-index "
                         "point; false retains force and dimer-mode "
                         "convergence without transverse index checks; "
                         "default true")
                   .handler([&](std::string_view value) {
                       args.dimer_index_recovery =
                           parseCliBool("--dimer-index-recovery", value);
                   }));
    parser.add(
        Option("--dimer-index-frequency-resolution")
            .argName("CM-1")
            .help("wavenumber below which the in-search index test "
                  "treats a mode as flat; default 0, the stencil error alone")
            .handler([&](std::string_view value) {
                const double parsed = parseCliDouble(value);
                if (!std::isfinite(parsed) || parsed < 0.0)
                    throw std::invalid_argument(
                        "--dimer-index-frequency-resolution expects a "
                        "nonnegative wavenumber");
                args.dimer_index_frequency_resolution = parsed;
            }));
    parser.add(Option("--gp-active-posterior")
                   .argName("BOOL")
                   .help("fit active corrections to a retained full GP "
                         "when minimum-mode predictions remain trusted")
                   .handler([&](std::string_view value) {
                       args.gp_active_posterior =
                           parseCliBool("--gp-active-posterior", value);
                   }));
    parser.add(
        Option("--gp-atomic-environments")
            .argName("BOOL")
            .help("fit a variational GP using representative atomic SOAP "
                  "environments, retaining all energy and force observations "
                  "(default false)")
            .handler([&](std::string_view value) {
                args.gp_atomic_environments =
                    parseCliBool("--gp-atomic-environments", value);
            }));
    parser.add(Option("--gp-environment-residuals")
                   .argName("BOOL")
                   .help("compare pair, SOAP and pair+SOAP active corrections "
                         "using conditional NLML and whole-geometry LOO")
                   .handler([&](std::string_view value) {
                       args.gp_environment_residuals =
                           parseCliBool("--gp-environment-residuals", value);
                   }));
    parser.add(
        Option("--gp-additive-pair-residuals")
            .argName("BOOL")
            .help("compare an additive two-body correction, one squared "
                  "exponential per pair type on the inverse distance summed "
                  "over pairs, alone and on top of the pair correction "
                  "(default false)")
            .handler([&](std::string_view value) {
                args.gp_additive_pair_residuals =
                    parseCliBool("--gp-additive-pair-residuals", value);
            }));
    parser.add(
        Option("--gp-ls-seed-chemical-floor")
            .argName("BOOL")
            .help("seed each pair-type length scale no shorter than the "
                  "descriptor scale of its covalent radii; a supplied-seed "
                  "cluster of rows spans far less than one length scale and "
                  "its spread seeds a collapsed kernel (default false)")
            .handler([&](std::string_view value) {
                args.gp_ls_seed_chemical_floor =
                    parseCliBool("--gp-ls-seed-chemical-floor", value);
            }));
    parser.add(Option("--gp-prior-mean-statistic")
                   .argName("mean|max")
                   .help("statistic of the residual training energies the "
                         "GP reverts to away from its data (default mean)")
                   .handler([&](std::string_view value) {
                       if (value != "mean" && value != "max")
                           throw std::invalid_argument(
                               "--gp-prior-mean-statistic expects mean or max");
                       args.gp_prior_mean_statistic = std::string(value);
                   }));
    parser.add(Option("--gp-observation-archive")
                   .argName("MODE")
                   .help("off|auto|<dir>: readcon-db archive of every "
                         "accurate observation (auto = <pos dir>/obs-archive)")
                   .handler([&](std::string_view value) {
                       args.gp_observation_archive = std::string(value);
                   }));
    parser.add(Option("--gp-population-prior")
                   .argName("FILE")
                   .help("population prior table of log length scales per "
                         "element pair (gpr/prior/PopulationPrior.h)")
                   .handler([&](std::string_view value) {
                       args.gp_population_prior = std::string(value);
                   }));
    parser.add(Option("--gp-seed-archive")
                   .argName("DIR")
                   .help("readcon-db archive whose rows (raw energies, as a "
                         "band writes them) seed the dimer's training set")
                   .handler([&](std::string_view value) {
                       args.gp_seed_archive = std::string(value);
                   }));
    parser.add(Option("--gp-init")
                   .argName("FILE")
                   .help("load a trained GP from this gp-state.npz before "
                         "the search; its rows are prior data, not oracle "
                         "calls")
                   .handler([&](std::string_view value) {
                       args.gp_init = std::string(value);
                   }));
    parser.add(Option("--restart")
                   .argName("DIR")
                   .help("load gp-state.npz from a previous run directory, "
                         "or the gp-state.npz beside a previous output file")
                   .handler([&](std::string_view value) {
                       args.restart = std::string(value);
                   }));
    parser.add(
        Option("--gp-seed-noise")
            .argName("POLICY")
            .help("destination|archive: likelihood noise for the seeded GP")
            .handler([&](std::string_view value) {
                if (value != "destination" && value != "archive")
                    throw std::invalid_argument(
                        "--gp-seed-noise expects destination or archive");
                args.gp_seed_noise = std::string(value);
            }));
    parser.add(Option("--gp-fit-only")
                   .argName("REPORT")
                   .help("fit seeded observations without oracle calls and "
                         "write a JSON report")
                   .handler([&](std::string_view value) {
                       args.gp_fit_only = std::string(value);
                   }));
    parser.add(Option("--gp-fit-warm-start")
                   .help("fit-only: start from the checked archived kernel")
                   .handler([&]() { args.gp_fit_warm_start = true; }));
    parser.add(Option("--gp-fit-full-data")
                   .help("fit-only: optimize on every archived observation")
                   .handler([&]() { args.gp_fit_full_data = true; }));
    parser.add(Option("--gp-fit-check-gradient")
                   .help("fit-only: audit the fitted MAP gradient with bounded "
                         "finite differences")
                   .handler([&]() { args.gp_fit_check_gradient = true; }));
    parser.add(Option("--gp-dimer-trace")
                   .argName("MODE")
                   .help("off|auto|<dir>: readcon-db dimer trajectory corpus "
                         "(auto = <pos dir>/dimer-trace)")
                   .handler([&](std::string_view value) {
                       args.gp_dimer_trace = std::string(value);
                   }));
    parser.add(
        Option("--oracle-stencil")
            .argName("PATH")
            .help("measure an independent Cartesian saddle stencil "
                  "across MPI ranks and write raw energies and gradients")
            .handler([&](std::string_view value) {
                args.oracle_stencil_output = value;
            }));
    parser.add(Option("--vibrational-stencil")
                   .argName("full|vibrational")
                   .help("full (default) displaces every Cartesian coordinate "
                         "of a true-oracle Hessian stencil; vibrational "
                         "displaces only the vibrational directions and can "
                         "call a borderline mode resolved where full calls it "
                         "unresolved")
                   .handler([&](std::string_view value) {
                       gpr::optim::VibrationalStencil mode;
                       if (!gpr::optim::parseVibrationalStencil(value, mode))
                           throw std::invalid_argument(
                               "--vibrational-stencil requires full or "
                               "vibrational, got " +
                               std::string(value));
                       args.vibrational_stencil =
                           gpr::optim::vibrationalStencilName(mode);
                       args.vibrational_stencil_set = true;
                   }));
    parser.add(
        Option("--oracle-stencil-step")
            .argName("ANGSTROM")
            .help("finite positive Cartesian validation displacement")
            .handler([&](std::string_view value) {
                args.oracle_stencil_step = parseCliDouble(value);
                if (!(args.oracle_stencil_step > 0.0) ||
                    !std::isfinite(args.oracle_stencil_step))
                    throw std::invalid_argument(
                        "--oracle-stencil-step must be finite and positive");
            }));
    parser.add(
        Option("--oracle-stencil-noise")
            .argName("MULTIPLIER")
            .help("noise floor of the validation certificate's refined "
                  "curvatures, in multiples of the coarse-minus-fine spread "
                  "(3.6 is three standard deviations for a noisy oracle); "
                  "0 trusts the oracle as exact")
            .handler([&](std::string_view value) {
                args.oracle_stencil_noise = parseCliDouble(value);
                if (!(args.oracle_stencil_noise >= 0.0) ||
                    !std::isfinite(args.oracle_stencil_noise))
                    throw std::invalid_argument(
                        "--oracle-stencil-noise must be finite and not "
                        "negative");
            }));
    parser.add(
        Option("--weak-mode-continuations")
            .argName("COUNT")
            .help("continuations along the softest weak mode from a midpoint "
                  "whose weak modes the complete stencil cannot certify "
                  "positive; default 3; 0 returns it at once")
            .handler([&](std::string_view value) {
                const double count = parseCliDouble(value);
                if (!(count >= 0.0) || count != std::floor(count) ||
                    count > 1000.0)
                    throw std::invalid_argument(
                        "--weak-mode-continuations must be a nonnegative "
                        "integer");
                args.weak_mode_continuations = static_cast<int>(count);
            }));
    gpr::cli::addPotentialOptions(parser, args, [](std::string_view value) {
        return std::string(value);
    });
    parser.add(Option("--gp-variance-convention")
                   .argName("NAME")
                   .help("reported posterior variance: latent (nugget-free, "
                         "every backend agrees) or predictive (classic, nugget "
                         "included); default latent")
                   .handler([&](std::string_view value) {
                       args.variance_convention = std::string(value);
                   }));
    parser.add(Option("--stable-posterior-variance")
                   .help("use cancellation-free posterior variances and the "
                         "local spectral floor; default off")
                   .handler([&]() { args.stable_posterior_variance = true; }));
    parser.add(
        Option("--linalg-threads")
            .argName("N")
            .help("dense linear-algebra threads: Eigen, OpenBLAS, OpenMP "
                  "(default 1)")
            .handler([&](std::string_view value) {
                args.linalg_threads = parseCliInt(value);
            }));
    parser.add(
        Option("--max-wall-seconds")
            .argName("S")
            .help("absolute wall-clock budget for the search, oracle calls and "
                  "certificates; expiry returns the best measured state with "
                  "stop reason wall-clock limit; 0 disables (default 0)")
            .handler([&](std::string_view value) {
                args.max_wall_seconds = parseCliDouble(value);
                if (!std::isfinite(args.max_wall_seconds) ||
                    args.max_wall_seconds < 0.0)
                    throw std::invalid_argument(
                        "--max-wall-seconds must be finite and nonnegative");
            }));
    parser.add(
        Option("--linalg-mode")
            .argName("NAME")
            .help("distributed factorization: reproducible (tile-ordered "
                  "kernels, same bits at every rank and thread count) or "
                  "library (ScaLAPACK/SLATE routines); the HS-SVD kernel "
                  "eigensolve runs Eigen's self-adjoint solver on the host "
                  "in both modes; library mode uses cuSOLVER at one rank "
                  "when a GPU is present, and ScaLAPACK pdsyev from order 1 "
                  "across ranks when unconstrained reductions are enabled; "
                  "in-process Eigen and BLAS products remain "
                  "single-threaded in both modes; default reproducible")
            .handler([&](std::string_view value) {
                const auto mode =
                    gpr::linalg::parseDistributedFactorization(value);
                if (!mode)
                    throw std::invalid_argument(
                        "--linalg-mode requires reproducible or library");
                args.linalg_mode = *mode;
            }));
    parser.add(
        Option("--oracle-batch-chunk")
            .argName("K")
            .help("oracle points per batch chunk shared out over the MPI "
                  "ranks: 0 evaluates every point a rank owns in one call, "
                  "K cuts a step into contiguous chunks of K (default 0)")
            .handler([&](std::string_view value) {
                args.oracle_batch_chunk = parseCliInt(value);
            }));
    parser.add(
        Option("--kernel-threads")
            .argName("N")
            .help("independent kernel-block threads per MPI rank (default 1)")
            .handler([&](std::string_view value) {
                args.kernel_threads = parseCliInt(value);
            }));
    parser.add(
        Option("--environment-gpu-library")
            .argName("PATH")
            .help(
                "stdpar GPU library for environment GP fitting and prediction")
            .handler([&](std::string_view value) {
                args.environment_gpu_library = value;
            }));
    parser.add(Option("--nwchem-basis")
                   .argName("NAME")
                   .help("NWChem Gaussian basis (default sto-3g)")
                   .handler([&](std::string_view value) {
                       args.nwchem_basis = value;
                   }));
    parser.add(Option("--nwchem-theory")
                   .argName("NAME")
                   .help("NWChem theory: scf|dft|b3lyp|blyp|... (default scf)")
                   .handler([&](std::string_view value) {
                       args.nwchem_theory = value;
                   }));
    parser.add(Option("--nwchem-scf-type")
                   .argName("NAME")
                   .help("HF: rhf|uhf|rohf; DFT: XC name e.g. b3lyp "
                         "(not uhf). Default rhf")
                   .handler([&](std::string_view value) {
                       args.nwchem_scf_type = value;
                   }));
    parser.add(Option("--nwchem-dft-xc")
                   .argName("NAME")
                   .help("DFT XC (e.g. b3lyp); promoted into scf-type when "
                         "scf-type is still rhf|uhf|rohf")
                   .handler([&](std::string_view value) {
                       args.nwchem_dft_xc = value;
                   }));
    parser.add(Option("--nwchem-dft-energy-convergence")
                   .argName("TOL")
                   .help("optional DFT energy convergence in Hartree "
                         "(0 = NWChem default)")
                   .handler([&](std::string_view value) {
                       args.nwchem_dft_energy_convergence =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--nwchem-charge")
                   .argName("N")
                   .help("total charge (default 0)")
                   .handler([&](std::string_view value) {
                       args.nwchem_charge = parseCliInt(value);
                   }));
    parser.add(Option("--nwchem-multiplicity")
                   .argName("N")
                   .help("spin multiplicity 2S+1 (default 1; use 2 for "
                         "doublets). Open shell is mult, not scf-type uhf")
                   .handler([&](std::string_view value) {
                       args.nwchem_multiplicity = parseCliInt(value);
                   }));
    parser.add(
        Option("--curvature-mode")
            .argName("MODE")
            .help("curvature-mode exact|finite_difference|nlml_hessian_vector")
            .handler(
                [&](std::string_view value) { args.curvature_mode = value; }));
    parser.add(Option("--actdist-fro")
                   .argName("A")
                   .help("frozen-atom activation radius")
                   .handler([&](std::string_view value) {
                       args.actdist_fro = parseCliDouble(value);
                   }));
    parser.add(Option("--evict-frozen").help("evict-frozen").handler([&]() {
        args.evict_frozen = true;
    }));
    parser.add(Option("--nn-frozen")
                   .argName("N")
                   .help("Keep N frozen atoms nearest to any moving atom, at "
                         "least three "
                         "that do not lie on one line")
                   .handler([&](std::string_view value) {
                       args.nn_frozen = parseCliInt(value);
                   }));
    parser.add(Option("--radius-only")
                   .help("radius-only (disables nn_auto)")
                   .handler([&]() { args.nn_auto = false; }));
    parser.add(Option("--uncertainty-mode")
                   .argName("MODE")
                   .help("uncertainty-mode "
                         "map|bma|laplace|laplace-slice|eb|svgd")
                   .handler([&](std::string_view value) {
                       args.uncertainty_mode = value;
                   }));
    parser.add(
        Option("--hyperparameter-mode")
            .argName("MODE")
            .help("hyperparameter-mode "
                  "scg|inla|map_lbfgs|rgmin_scg|rgmin:<method> (methods: "
                  "lbfgs bfgs sr1 sr2 steepest adam bb fire fire2 dogleg "
                  "and the NLCG family)")
            .handler([&](std::string_view value) {
                args.hyperparameter_mode = value;
            }));
    parser.add(Option("--hyperparameter-objective")
                   .argName("OBJ")
                   .help("hyperparameter-objective nlml|loo")
                   .handler([&](std::string_view value) {
                       args.hyperparameter_objective = value;
                   }));

    parser.add(Option("--variance-accept-tau")
                   .argName("TAU")
                   .help("variance-accept-tau")
                   .handler([&](std::string_view value) {
                       args.variance_accept_tau = parseCliDouble(value);
                   }));
    parser.add(Option("--variance-accept-tau-relative")
                   .argName("TAU")
                   .help("variance-accept-tau-relative")
                   .handler([&](std::string_view value) {
                       args.variance_accept_tau_relative =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--theta-shift-skip-tol")
                   .argName("TOL")
                   .help("theta-shift-skip-tol")
                   .handler([&](std::string_view value) {
                       args.theta_shift_skip_tol = parseCliDouble(value);
                   }));
    parser.add(Option("--theta-shift-skip-auto")
                   .argName("[BOOL]")
                   .help("theta-shift-skip-auto [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.theta_shift_skip_auto =
                           !v || parseCliBool("--theta-shift-skip-auto", *v);
                   }));
    parser.add(Option("--scalapack-block-size")
                   .argName("N")
                   .help("ScaLAPACK block size of the distributed kernel "
                         "factorization; 0 uses the backend default")
                   .handler([&](std::string_view value) {
                       args.scalapack_block_size = parseCliInt(value);
                       if (args.scalapack_block_size < 0)
                           throw std::invalid_argument(
                               "--scalapack-block-size requires a "
                               "non-negative integer");
                   }));
    parser.add(Option("--scalapack-nprow")
                   .argName("N")
                   .help("ScaLAPACK process-grid row count; 0 uses the "
                         "backend default")
                   .handler([&](std::string_view value) {
                       args.scalapack_nprow = parseCliInt(value);
                       if (args.scalapack_nprow < 0)
                           throw std::invalid_argument(
                               "--scalapack-nprow requires a non-negative "
                               "integer");
                   }));
    parser.add(Option("--gp-map-warm-start")
                   .argName("[BOOL]")
                   .help("transplant the previous MAP fit's curvature record "
                         "into the next fit (taken when it describes the new "
                         "objective); false opens each fit afresh at the "
                         "previous optimum [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.gp_map_warm_start =
                           !v || parseCliBool("--gp-map-warm-start", *v);
                   }));
    parser.add(Option("--gp-anneal-stage")
                   .argName("[BOOL]")
                   .help("anneal box-ensemble stage before the local "
                         "hyperparameter fit [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.gp_anneal_stage =
                           !v || parseCliBool("--gp-anneal-stage", *v);
                   }));
    parser.add(Option("--gp-anneal-budget")
                   .argName("N")
                   .help("work units of the anneal stage (0 = what the last "
                         "local fit spent)")
                   .handler([&](std::string_view value) {
                       args.gp_anneal_budget = parseCliInt(value);
                   }));
    parser.add(Option("--gp-anneal-replicas")
                   .argName("N")
                   .help("chains of the anneal stage (4)")
                   .handler([&](std::string_view value) {
                       args.gp_anneal_replicas = parseCliInt(value);
                   }));
    parser.add(Option("--gp-anneal-every")
                   .argName("N")
                   .help("run the stage on every N-th full fit (0 = on the "
                         "first and on evidence against the surrogate)")
                   .handler([&](std::string_view value) {
                       args.gp_anneal_every = parseCliInt(value);
                   }));
    parser.add(Option("--gp-variance-subset")
                   .argName("N|auto")
                   .help("posterior variances conditioned on the nearest N "
                         "training configurations only, or on the search "
                         "footprint (auto); 0 = the full solve")
                   .handler([&](std::string_view value) {
                       args.gp_variance_subset =
                           value == "auto" ? -1 : parseCliInt(value);
                   }));
    parser.add(Option("--gp-max-observations")
                   .argName("N")
                   .help("dimer: condition the GP on at most N "
                         "configurations, chosen by FPS-EMD (the latest, then "
                         "the farthest in EMD); 0 = every configuration")
                   .handler([&](std::string_view value) {
                       args.gp_max_observations =
                           std::max(0, parseCliInt(value));
                   }));
    parser.add(Option("--report-level")
                   .argName("N")
                   .help("report-level")
                   .handler([&](std::string_view value) {
                       args.report_level = std::max(0, parseCliInt(value));
                       args.report_level_provided = true;
                   }));

    parser.add(Option("--dimer-imspe-soft-threshold")
                   .argName("TH")
                   .help("dimer-imspe-soft-threshold")
                   .handler([&](std::string_view value) {
                       args.dimer_imspe_soft_threshold = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-imspe-history-size")
                   .argName("SZ")
                   .help("dimer-imspe-history-size")
                   .handler([&](std::string_view value) {
                       args.dimer_imspe_history_size = parseCliInt(value);
                   }));
    parser.add(
        Option("--dimer-pre-oracle-emd-near-skip")
            .argName("[BOOL]")
            .help("dimer-pre-oracle-emd-near-skip [true|false] (bare=true)")
            .handler([&](std::optional<std::string_view> v) {
                args.dimer_pre_oracle_emd_near_skip =
                    !v || parseCliBool("--dimer-pre-oracle-emd-near-skip", *v);
            }));
    // The in-tree L-BFGS translation was removed; the bounded rgmin session
    // is the only translation step. true is accepted so old command lines
    // still run, and false is an error that says so.
    parser.add(Option("--dimer-rgmin-translation")
                   .argName("BOOL")
                   .help("Deprecated. The dimer translation always takes a "
                         "bounded rgmin step, and false is an error")
                   .handler([&](std::string_view value) {
                       if (!parseCliBool("--dimer-rgmin-translation", value))
                           throw std::invalid_argument(
                               "--dimer-rgmin-translation false selected the "
                               "removed in-tree L-BFGS translation; the rgmin "
                               "translation is the only path, drop the flag");
                   }));
    parser.add(Option("--dimer-hssvd-analytic-curvature")
                   .argName("[BOOL]")
                   .help("dimer-hssvd-analytic-curvature [true|false] (bare=1)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.dimer_hssvd_analytic_curvature =
                           !v ||
                           parseCliBool("--dimer-hssvd-analytic-curvature", *v);
                   }));

    parser.add(Option("--eval-image1-each-phase")
                   .argName("BOOL")
                   .help("eval-image1-each-phase {true|false}")
                   .handler([&](std::string_view value) {
                       args.eval_image1_each_phase =
                           parseCliBool("--eval-image1-each-phase", value) ? 1
                                                                           : 0;
                   }));
    parser.add(Option("--convergence-force-norm")
                   .argName("NORM")
                   .help("Force norm compared with the convergence threshold. "
                         "auto keeps the norm of this search; l2, linf and "
                         "max_force_on_atom select one. Default auto.")
                   .handler([&](std::string_view value) {
                       args.convergence_force_norm = value;
                   }));
    parser.add(Option("--converged-force")
                   .argName("EV_PER_A")
                   .help("true-PES force norm that ends the search, in eV/A; "
                         "overrides T_dimer")
                   .handler([&](std::string_view value) {
                       args.converged_force = parseCliDouble(value);
                       if (!(std::isfinite(args.converged_force) &&
                             args.converged_force > 0.0))
                           throw std::invalid_argument(
                               "converged-force must be finite and positive");
                   }));

    parser.add(Option("--secant-hessian-method")
                   .argName("bfgs|sr1|bofill")
                   .help("True-gradient secant update for the dimer and the "
                         "measured P-RFO walk. One of bfgs, sr1, bofill. "
                         "Default bofill. The summary always prints the "
                         "secant counters.")
                   .handler([&](std::string_view value) {
                       args.secant_hessian_method = std::string(value);
                   }));
    parser.add(Option("--secant-hessian-consistency")
                   .argName("[BOOL]")
                   .help("Compare the GP Hessian action with the true-force "
                         "secant and buy one force probe when they disagree. "
                         "Default false.")
                   .handler([&](std::optional<std::string_view> value) {
                       args.secant_hessian_consistency =
                           !value ||
                           parseCliBool("--secant-hessian-consistency", *value);
                   }));
    parser.add(Option("--secant-quadratic-mean")
                   .argName("[BOOL]")
                   .help("Use the accepted secant quadratic as the GP prior "
                         "mean, added to a ZBL or Morse prior when that prior "
                         "is on. Default false.")
                   .handler([&](std::optional<std::string_view> value) {
                       args.secant_quadratic_mean =
                           !value ||
                           parseCliBool("--secant-quadratic-mean", *value);
                   }));
    parser.add(Option("--secant-seed-curvature")
                   .argName("[BOOL]")
                   .help("Seed the dimer orientation, the measured P-RFO "
                         "Hessian and the surrogate index probe from the "
                         "true-force secant. Saddle seeds reject bfgs because "
                         "its positive-only updates can erase the negative "
                         "mode. Default false.")
                   .handler([&](std::optional<std::string_view> value) {
                       args.secant_seed_curvature =
                           !value ||
                           parseCliBool("--secant-seed-curvature", *value);
                   }));
    parser.add(Option("--secant-consistency-tolerance")
                   .argName("FRACTION")
                   .help("Relative directional mismatch that still trusts "
                         "the GP curvature. Default 0.25.")
                   .handler([&](std::string_view value) {
                       args.secant_consistency_tolerance =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--secant-fd-step")
                   .argName("ANGSTROM")
                   .help("One-sided true-force displacement bought when the "
                         "GP curvature is untrusted. Default 0.001.")
                   .handler([&](std::string_view value) {
                       args.secant_fd_step = parseCliDouble(value);
                   }));

    parser.add(
        Option("--gp-hssvd")
            .argName("[BOOL]")
            .help("gp-hssvd (stable-basis GP solver); bare or [true|false]")
            .handler([&](std::optional<std::string_view> v) {
                args.use_hssvd = !v || parseCliBool("--gp-hssvd", *v);
            }));
    parser.add(Option("--principled-nugget")
                   .argName("[BOOL]")
                   .help("scale-aware kernel diagonal regularization; "
                         "[true|false] (default=true)")
                   .handler([&](std::optional<std::string_view> value) {
                       args.principled_nugget =
                           !value ||
                           parseCliBool("--principled-nugget", *value);
                   }));
    parser.add(Option("--gp-subset-failure-escalation")
                   .argName("[BOOL]")
                   .help("refit on every retained row after a hyperparameter "
                         "fit on the farthest-point subset fails to converge; "
                         "false keeps the subset estimator and escalates only "
                         "when its objective is not evaluable "
                         "[true|false] (default=true)")
                   .handler([&](std::optional<std::string_view> value) {
                       args.subset_failure_escalation =
                           !value ||
                           parseCliBool("--gp-subset-failure-escalation",
                                        *value);
                   }));
    parser.add(Option("--gp-skip-unchanged-subset-fit")
                   .argName("[BOOL]")
                   .help("skip the hyperparameter fit when an append leaves "
                         "the fit subset and theta as the last converged fit "
                         "left them [true|false] (default=false)")
                   .handler([&](std::optional<std::string_view> value) {
                       args.skip_unchanged_subset_fit =
                           !value ||
                           parseCliBool("--gp-skip-unchanged-subset-fit",
                                        *value);
                   }));
    parser.add(Option("--gp-initial-log-move")
                   .argName("DISTANCE")
                   .help("largest distance, in log-hyperparameter units, the "
                         "first step of a cold rgmin MAP fit may move the "
                         "parameters; 0 leaves the first step to the solver "
                         "(default=1)")
                   .handler([&](std::string_view value) {
                       args.gp_initial_log_move = parseCliDouble(value);
                       if (!std::isfinite(args.gp_initial_log_move) ||
                           args.gp_initial_log_move < 0.0)
                           throw std::invalid_argument(
                               "--gp-initial-log-move requires a finite "
                               "value >= 0");
                   }));
    parser.add(Option("--gp-initial-log-move-scope")
                   .argName("SCOPE")
                   .help("how --gp-initial-log-move is applied: session "
                         "lowers the opening step of each line search in a "
                         "cold session so its first trial moves at most the "
                         "distance; first-step caps the first step of a cold "
                         "fit only (default=session)")
                   .handler([&](std::string_view value) {
                       if (value == "first-step")
                           args.gp_initial_log_move_whole_session = false;
                       else if (value == "session")
                           args.gp_initial_log_move_whole_session = true;
                       else
                           throw std::invalid_argument(
                               "--gp-initial-log-move-scope requires "
                               "first-step or session");
                   }));
    parser.add(Option("--kappa-max")
                   .argName("K")
                   .help("condition-number cap under --principled-nugget; "
                         "<=1 selects the machine precision default")
                   .handler([&](std::string_view value) {
                       args.kappa_max = parseCliDouble(value);
                       if (!std::isfinite(args.kappa_max))
                           throw std::invalid_argument(
                               "--kappa-max requires a finite value");
                   }));
    parser.add(
        Option("--gp-hssvd-objective-contractions")
            .argName("[BOOL]")
            .help("gp-hssvd-objective-contractions [true|false] (bare=true)")
            .handler([&](std::optional<std::string_view> v) {
                args.use_hssvd_objective_contractions =
                    !v || parseCliBool("--gp-hssvd-objective-contractions", *v);
            }));
    parser.add(Option("--gp-hssvd-dual-chop-tol")
                   .argName("TOL")
                   .help("gp-hssvd-dual-chop-tol")
                   .handler([&](std::string_view value) {
                       args.hssvd_dual_chop_tol = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-hssvd-dual-randomized-sketch")
                   .argName("N")
                   .help("gp-hssvd-dual-randomized-sketch")
                   .handler([&](std::string_view value) {
                       args.hssvd_dual_randomized_sketch = parseCliInt(value);
                   }));
    parser.add(Option("--gp-hssvd-dual-lapack-rrr")
                   .argName("[BOOL]")
                   .help("gp-hssvd-dual-lapack-rrr [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.hssvd_dual_lapack_rrr =
                           !v || parseCliBool("--gp-hssvd-dual-lapack-rrr", *v);
                   }));
    parser.add(Option("--gp-hssvd-local-active-set-size")
                   .argName("N")
                   .help("gp-hssvd-local-active-set-size")
                   .handler([&](std::string_view value) {
                       args.hssvd_local_active_set_size = parseCliInt(value);
                   }));
    parser.add(Option("--gp-hssvd-local-posterior-active-set-size")
                   .argName("N")
                   .help("gp-hssvd-local-posterior-active-set-size")
                   .handler([&](std::string_view value) {
                       args.hssvd_local_posterior_active_set_size =
                           parseCliInt(value);
                   }));
    parser.add(Option("--gp-no-output-norm")
                   .argName("[BOOL]")
                   .help("gp-no-output-norm [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.disable_output_norm =
                           !v || parseCliBool("--gp-no-output-norm", *v);
                   }));
    parser.add(Option("--gp-output-scale-floor")
                   .argName("[BOOL]")
                   .help("floor the output standardization scale at the "
                         "energy the gradient data imply "
                         "[true|false] (default=false)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.output_scale_floor =
                           !v || parseCliBool("--gp-output-scale-floor", *v);
                   }));
    parser.add(Option("--gp-zbl-prior-mean")
                   .argName("[BOOL]")
                   .help("gp-zbl-prior-mean [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.use_zbl_prior_mean =
                           !v || parseCliBool("--gp-zbl-prior-mean", *v);
                   }));
    parser.add(
        Option("--gp-rigid-null-deflation")
            .argName("[BOOL]")
            .help("deflate rigid-motion nullspace modes from free-system "
                  "training kernels [true|false] (default=false; requires "
                  "--principled-nugget false; unsupported on ScaLAPACK)")
            .handler([&](std::optional<std::string_view> v) {
                args.use_rigid_null_deflation =
                    !v || parseCliBool("--gp-rigid-null-deflation", *v);
            }));
    parser.add(Option("--gp-ff-prior-mean")
                   .argName("[BOOL]")
                   .help("gp-ff-prior-mean [true|false] (bare=true); Teng "
                         "Morse force-field prior, default off")
                   .handler([&](std::optional<std::string_view> v) {
                       args.use_ff_prior_mean =
                           !v || parseCliBool("--gp-ff-prior-mean", *v);
                   }));
    parser.add(Option("--gp-pair-cutoff")
                   .argName("ANGSTROM")
                   .help("Sexpat cutoff radius; zero keeps unbounded pairs")
                   .handler([&](std::string_view value) {
                       args.gp_pair_cutoff = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-pair-cutoff-width")
                   .argName("ANGSTROM")
                   .help("C2 shell width; zero selects min(1 A, cutoff / 5)")
                   .handler([&](std::string_view value) {
                       args.gp_pair_cutoff_width = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-learn-noise")
                   .argName("[BOOL]")
                   .help("gp-learn-noise [true|false] (bare=true); learn the "
                         "likelihood noise under the NLML objective")
                   .handler([&](std::optional<std::string_view> v) {
                       args.learn_noise =
                           !v || parseCliBool("--gp-learn-noise", *v);
                   }));
    parser.add(Option("--gp-robust-nu")
                   .argName("NU")
                   .help("Student-t degrees of freedom of the robust row "
                         "model (one EM sweep per full-data rebuild); 0 "
                         "keeps the Gaussian likelihood")
                   .handler([&](std::string_view value) {
                       args.robust_nu = parseCliDouble(value);
                   }));
    parser.add(Option("--ls-prior")
                   .argName("[BOOL]")
                   .help("ls-prior [true|false] (bare=true, default true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.ls_prior = !v || parseCliBool("--ls-prior", *v);
                   }));
    parser.add(Option("--gp-lognormal-magn-prior")
                   .argName("[BOOL]")
                   .help("gp-lognormal-magn-prior [true|false] (bare=true, "
                         "default false); log-normal prior on magnSigma2")
                   .handler([&](std::optional<std::string_view> v) {
                       args.lognormal_magn_prior =
                           !v || parseCliBool("--gp-lognormal-magn-prior", *v);
                   }));
    parser.add(Option("--gp-model-profile")
                   .argName("NAME")
                   .help("gp-model-profile {chemgp|gprd_zbl|extended}")
                   .handler([&](std::string_view value) {
                       args.model_profile = std::string(value);
                   }));

    parser.add(Option("--use-psis-laplace")
                   .argName("BOOL")
                   .help("use-psis-laplace {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_psis_laplace =
                           parseCliBool("--use-psis-laplace", value);
                   }));
    parser.add(Option("--use-psis-deterministic")
                   .argName("BOOL")
                   .help("use-psis-deterministic {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_psis_deterministic =
                           parseCliBool("--use-psis-deterministic", value);
                   }));
    parser.add(Option("--use-delta-method")
                   .argName("BOOL")
                   .help("use-delta-method {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_delta_method =
                           parseCliBool("--use-delta-method", value);
                   }));

    parser.add(Option("--rff-features")
                   .argName("D")
                   .help("rff-features <D|auto>")
                   .handler([&](std::string_view value) {
                       if (value == "auto") {
                           args.rff_features = -1;
                       } else {
                           const int parsed = parseCliInt(value);
                           if (parsed < 0) {
                               throw std::invalid_argument(
                                   "--rff-features must be a non-negative "
                                   "integer or auto");
                           }
                           args.rff_features = parsed;
                       }
                   }));
    parser.add(Option("--rff-force-tol-fraction")
                   .argName("FRACTION")
                   .help("rff-force-tol-fraction <fraction in [0, 1)>")
                   .handler([&](std::string_view value) {
                       args.rff_force_tol_fraction = parseCliDouble(value);
                   }));

    parser.add(Option("--profile-dimer-times")
                   .argName("[BOOL]")
                   .help("profile-dimer-times [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_dimer_times =
                           !v || parseCliBool("--profile-dimer-times", *v);
                   }));
    parser.add(Option("--max-outer-iterations")
                   .argName("N")
                   .help("positive cap on the dimer outer loop, on the "
                         "legacy path and on the --pos path. Omit the "
                         "flag to keep the configured cap, which starts "
                         "at 300. A cap of 1 stops after the opening "
                         "outer iteration. The wall time from iteration "
                         "0 to iteration 1 needs a cap of at least 2.")
                   .handler([&](std::string_view value) {
                       int n = 0;
                       const char* end = value.data() + value.size();
                       const auto [ptr, error] =
                           std::from_chars(value.data(), end, n);
                       if (error != std::errc{} || ptr != end || n < 1)
                           throw std::invalid_argument(
                               "--max-outer-iterations expects a positive "
                               "integer");
                       args.max_outer_iterations = n;
                   }));
    parser.add(
        Option("--dimer-kappa-beta")
            .argName("LENGTH")
            .help("Basin constrained kappa dimer switching length (0 disables; "
                  "paper uses 5 A)")
            .handler([&](std::string_view value) {
                args.dimer_kappa_beta = parseCliDouble(value);
                if (!std::isfinite(args.dimer_kappa_beta) ||
                    args.dimer_kappa_beta < 0.0)
                    throw std::invalid_argument(
                        "dimer-kappa-beta must be finite and nonnegative");
            }));
    parser.add(Option("--uncertainty-aware-rotation")
                   .argName("[BOOL]")
                   .help("UA-Dimer: rotate against the surrogate's force"
                         " variance metric [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.uncertainty_aware_rotation =
                           !v ||
                           parseCliBool("--uncertainty-aware-rotation", *v);
                   }));
    parser.add(Option("--profile-energy-split")
                   .argName("[BOOL]")
                   .help("profile-energy-split [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_energy_split =
                           !v || parseCliBool("--profile-energy-split", *v);
                   }));
    parser.add(Option("--profile-gradient-split")
                   .argName("[BOOL]")
                   .help("profile-gradient-split [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_gradient_split =
                           !v || parseCliBool("--profile-gradient-split", *v);
                   }));

    try {
        parser.parse(argc, argv);
    } catch (const ParsingException& ex) {
        std::cerr << colorizer.error(ex.message()) << '\n';
        std::cerr << colorizer.warning(parser.formatUsage(progname)) << '\n';
        std::exit(1);
    }

#ifdef USE_CAPNP
    // [oracle] of a TOML --config names the oracle as it does for gprn. A
    // flag given on the command line wins over the file. The same file's
    // vibrational stencil is the baseline unless --vibrational-stencil
    // was passed. isTomlConfigPath is the gate: a non-TOML path such as
    // params.bin is left unread.
    if (gpr::io::isTomlConfigPath(args.config_file)) {
        gpr::io::OracleSelection oracle;
        try {
            gpr::io::UnifiedConfigMessage message(
                args.config_file, gpr::io::UnifiedConfigMethod::Dimer);
            oracle = gpr::io::readOracleSelection(message.reader());
            if (!args.vibrational_stencil_set &&
                message.reader().getMethod().isDimer()) {
                const auto mode = message.reader()
                                      .getMethod()
                                      .getDimer()
                                      .getVibrationalStencil();
                args.vibrational_stencil =
                    mode == gpr::schema::VibrationalStencil::VIBRATIONAL
                        ? "vibrational"
                        : "full";
            }
            // [run].gp_init is the same seed gprn copies. A --gp-init flag
            // was already stored and wins over the file.
            if (args.gp_init.empty()) {
                const auto stored = message.reader().getGpInit();
                if (stored.size() > 0) args.gp_init = stored.cStr();
            }
        } catch (const std::exception& error) {
            std::cerr << "--config " << args.config_file << ": " << error.what()
                      << "\n";
            std::exit(1);
        }
        if (!args.potential_set && !oracle.potential.empty()) {
            args.potential = oracle.potential;
            args.potential_set = true;
        }
        if (args.potential_parameters.empty())
            args.potential_parameters = std::move(oracle.potential_config);
        if (args.potential_library.empty())
            args.potential_library = oracle.library_path;
        if (args.potential_params.empty()) {
            args.potential_params = oracle.params_path;
            args.potential_payload = std::move(oracle.opaque_payload);
        }
        if (args.plugin_name.empty()) args.plugin_name = oracle.plugin_name;
    }
#endif

    if (!args.gp_environment_types.empty() && args.pos_file.empty())
        throw std::invalid_argument("--gp-environment-types requires --pos");
    if (!args.oracle_stencil_output.empty() && args.pos_file.empty())
        throw std::invalid_argument("--oracle-stencil requires --pos");
    if (args.gp_seed_noise == "archive" && args.gp_seed_archive.empty())
        throw std::invalid_argument(
            "--gp-seed-noise archive requires --gp-seed-archive");
    if (!args.gp_fit_only.empty() &&
        (args.pos_file.empty() || args.gp_seed_archive.empty()))
        throw std::invalid_argument(
            "--gp-fit-only requires --pos and --gp-seed-archive");
    if ((args.gp_fit_warm_start || args.gp_fit_full_data ||
         args.gp_fit_check_gradient) &&
        args.gp_fit_only.empty())
        throw std::invalid_argument("fit policy flags require --gp-fit-only");
    gpr::detail::validateRigidNullDeflationConfiguration(
        args.use_rigid_null_deflation, args.principled_nugget);
    return args;
}

// Argv only. The library type is xts::optimize::Method.
static bool rgminMethodFromArg(std::string_view name, rgmin_method_t& out)
{
    if (name == "lbfgs") {
        out = RGMIN_LBFGS;
        return true;
    }
    if (name == "bfgs") {
        out = RGMIN_BFGS;
        return true;
    }
    if (name == "sr1") {
        out = RGMIN_SR1;
        return true;
    }
    if (name == "sr2") {
        out = RGMIN_SR2;
        return true;
    }
    if (name == "steepest") {
        out = RGMIN_STEEPEST;
        return true;
    }
    if (name == "adam") {
        out = RGMIN_ADAM;
        return true;
    }
    if (name == "bb") {
        out = RGMIN_BB;
        return true;
    }
    if (name == "fire") {
        out = RGMIN_FIRE;
        return true;
    }
    if (name == "fire2") {
        out = RGMIN_FIRE2;
        return true;
    }
    if (name == "dogleg") {
        out = RGMIN_DOGLEG;
        return true;
    }
    if (name == "polak_ribiere") {
        out = RGMIN_POLAK_RIBIERE;
        return true;
    }
    if (name == "fletcher_reeves") {
        out = RGMIN_FLETCHER_REEVES;
        return true;
    }
    if (name == "hestenes_stiefel") {
        out = RGMIN_HESTENES_STIEFEL;
        return true;
    }
    if (name == "dai_yuan") {
        out = RGMIN_DAI_YUAN;
        return true;
    }
    if (name == "conjugate_descent") {
        out = RGMIN_CONJUGATE_DESCENT;
        return true;
    }
    if (name == "hager_zhang") {
        out = RGMIN_HAGER_ZHANG;
        return true;
    }
    if (name == "liu_storey") {
        out = RGMIN_LIU_STOREY;
        return true;
    }
    if (name == "fr_pr") {
        out = RGMIN_FR_PR;
        return true;
    }
    return false;
}

void applyHyperparameterMode(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    if (cli.hyperparameter_mode.empty() || !dimer.getGPRModel()) return;
    if (cli.hyperparameter_mode == "map_lbfgs" ||
        cli.hyperparameter_mode == "lbfgs" || cli.hyperparameter_mode == "bb") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::MAP_LBFGS);
    } else if (cli.hyperparameter_mode == "scg") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::SCG);
    } else if (cli.hyperparameter_mode == "inla") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::INLA);
    } else if (cli.hyperparameter_mode == "rgmin_scg") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_SCG);
    } else if (cli.hyperparameter_mode.rfind("rgmin:", 0) == 0) {
        rgmin_method_t m{};
        const std::string name = cli.hyperparameter_mode.substr(6);
        if (!rgminMethodFromArg(name, m)) {
            throw std::runtime_error(
                "unknown rgmin method in --hyperparameter-mode: " + name);
        }
        dimer.getGPRModel()->setRgminMethod(m);
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::RGMIN_OPT);
    } else {
        throw std::invalid_argument("unknown --hyperparameter-mode value: " +
                                    cli.hyperparameter_mode);
    }
}

gpr::HyperparameterObjectiveMode parseHyperparameterObjectiveMode(
    const std::string& objective)
{
    if (objective == "loo" || objective == "loocv" || objective == "loo_cv") {
        return gpr::HyperparameterObjectiveMode::LOO;
    }
    if (objective == "local-loo" || objective == "local_loo") {
        return gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    }
    return gpr::HyperparameterObjectiveMode::NLML;
}

gpr::GPModelProfile parseModelProfile(const std::string& profile)
{
    if (profile == "chemgp" || profile == "chem_gp" || profile == "CHEMGP") {
        return gpr::GPModelProfile::CHEMGP;
    }
    if (profile == "gprd_zbl" || profile == "gprd-zbl" ||
        profile == "GPRD_ZBL" || profile == "zbl") {
        return gpr::GPModelProfile::GPRD_ZBL;
    }
    if (profile == "extended" || profile == "EXTENDED")
        return gpr::GPModelProfile::EXTENDED;
    throw std::invalid_argument("unknown --gp-model-profile value: " + profile);
}

int parseConvergenceForceNorm(const std::string& norm)
{
    if (norm.empty() || norm == "l2" || norm == "l2_norm" || norm == "l2Norm")
        return static_cast<int>(ConvergenceNormType::L2_NORM);
    if (norm == "linf" || norm == "linf_norm" || norm == "linfNorm")
        return static_cast<int>(ConvergenceNormType::LINF_NORM);
    if (norm == "max_force_on_atom" || norm == "maxForceOnAtom")
        return static_cast<int>(ConvergenceNormType::MAX_FORCE_ON_ATOM);
    throw std::invalid_argument("unknown convergence force norm: " + norm);
}

void applyGpCliOptions(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    auto* gp = dimer.getGPRModel();
    if (!gp) return;
    const gpr::PairCutoff validate_cutoff(cli.gp_pair_cutoff,
                                          cli.gp_pair_cutoff_width);
    if (dimer.atoms_config.pair_cutoff != cli.gp_pair_cutoff ||
        dimer.atoms_config.pair_cutoff_width != cli.gp_pair_cutoff_width) {
        dimer.atoms_config.pair_cutoff = cli.gp_pair_cutoff;
        dimer.atoms_config.pair_cutoff_width = cli.gp_pair_cutoff_width;
        gp->updateConfiguration(dimer.atoms_config);
    }

    // Runtime GP switches require the descriptor created by AtomicDimer
    // initialization on the self-owned path.
    if (!cli.uncertainty_mode.empty()) {
        if (cli.uncertainty_mode == "laplace") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::LAPLACE);
        } else if (cli.uncertainty_mode == "laplace-slice" ||
                   cli.uncertainty_mode == "laplace_slice") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::LAPLACE_SLICE);
            gp->setUsePsisLaplace(cli.use_psis_laplace);
            gp->setUsePsisDeterministicGrid(cli.use_psis_deterministic);
            gp->setUseDeltaMethod(cli.use_delta_method);
        } else if (cli.uncertainty_mode == "eb") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::EB);
        } else if (cli.uncertainty_mode == "svgd") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::SVGD);
        } else if (cli.uncertainty_mode == "bma") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::BMA);
        } else if (cli.uncertainty_mode == "map") {
            gp->setUncertaintyMode(gpr::UncertaintyMode::MAP);
        } else {
            throw std::invalid_argument("unknown --uncertainty-mode value: " +
                                        cli.uncertainty_mode);
        }
    }

    const gpr::HyperparameterObjectiveMode hyperparameter_objective =
        parseHyperparameterObjectiveMode(cli.hyperparameter_objective);
    if (cli.hssvd_dual_chop_tol > 0.0)
        gp->setHssvdDualChopTolerance(cli.hssvd_dual_chop_tol);
    if (cli.hssvd_dual_randomized_sketch > 0)
        gp->setHssvdDualRandomizedSketch(cli.hssvd_dual_randomized_sketch);
    gp->setHssvdDualLapackRrr(cli.hssvd_dual_lapack_rrr);
    if (cli.hssvd_local_active_set_size > 0)
        gp->setHssvdLocalActiveSetSize(cli.hssvd_local_active_set_size);
    if (cli.hssvd_local_posterior_active_set_size > 0)
        gp->setHssvdLocalPosteriorActiveSetSize(
            cli.hssvd_local_posterior_active_set_size);
    if (cli.disable_output_norm) gp->setDisableOutputNormalization(true);
    gp->setOutputScaleFloor(cli.output_scale_floor);
    gp->setUseZBLPriorMean(cli.use_zbl_prior_mean);
    gpr::detail::validateRigidNullDeflationConfiguration(
        cli.use_rigid_null_deflation, cli.principled_nugget);
    if (!cli.principled_nugget) gp->setPrincipledNugget(false);
    if (!cli.use_rigid_null_deflation) gp->setRigidNullDeflation(false);
    gp->setRigidNullDeflation(cli.use_rigid_null_deflation);
    gp->setUseFFPriorMean(cli.use_ff_prior_mean);
    gp->setUseLsPrior(cli.ls_prior);
    gp->setUseLogNormalMagnPrior(cli.lognormal_magn_prior);
    if (!cli.gp_population_prior.empty()) {
        std::ifstream table(cli.gp_population_prior);
        gpr::priors::PopulationPrior population;
        if (!table || !population.read(table)) {
            std::cerr << "Error: population prior table unreadable: "
                      << cli.gp_population_prior << "\n";
            std::exit(2);
        }
        gp->setPopulationPrior(std::move(population));
    }
    if (cli.theta_shift_skip_tol > 0.0) {
        gp->setObjectiveStationaritySkipThreshold(cli.theta_shift_skip_tol);
    }
    gp->setObjectiveStationaritySkipAuto(cli.theta_shift_skip_auto);
    gp->setVarianceSubsetConfigurations(std::max(0, cli.gp_variance_subset));
    gp->setVarianceSubsetFootprint(cli.gp_variance_subset < 0);
    gp->setAnnealStage(
        cli.gp_anneal_stage,
        static_cast<std::size_t>(std::max(0, cli.gp_anneal_budget)),
        static_cast<std::size_t>(std::max(1, cli.gp_anneal_replicas)),
        static_cast<std::size_t>(std::max(0, cli.gp_anneal_every)),
        0u);  // gprd has no seed flag: one deterministic stage
    if (cli.profile_energy_split) gp->setProfileEnergySplit(true);
    if (cli.profile_gradient_split) gp->setProfileGradientSplit(true);

    // The profile supplies defaults; explicit objective and factorization
    // choices apply to the resulting model, as in the NEB entry point.
    // The RFF count is uncertainty-mode-agnostic: the cutoff-gated
    // replacement serves the mean and the variance for every arm, and
    // the default arm is MAP, which is what an omitted --uncertainty-mode
    // leaves in place. Store the request before the profile. chemgp and
    // gprd_zbl clear a fixed count; automatic selection is put back after.
    if (cli.rff_features == -1) {
        if (!std::isfinite(cli.rff_force_tol_fraction) ||
            cli.rff_force_tol_fraction < 0.0 ||
            cli.rff_force_tol_fraction >= 1.0) {
            std::cerr << "--rff-force-tol-fraction must be in [0, 1)\n";
            std::exit(1);
        }
        gp->enableRFFFeatureSelection(cli.rff_force_tol_fraction);
    } else {
        gp->setRFFFeaturesRequested(cli.rff_features);
    }
    gp->setModelProfile(parseModelProfile(cli.model_profile));
    if (cli.rff_features == -1) {
        gp->enableRFFFeatureSelection(cli.rff_force_tol_fraction);
    }
    if (!cli.hyperparameter_objective.empty()) {
        gp->setHyperparameterObjectiveMode(hyperparameter_objective);
    }
    const bool objective_requires_hssvd =
        gp->getHyperparameterObjectiveMode() ==
        gpr::HyperparameterObjectiveMode::LOO;
    gp->setHssvdBackend(cli.use_hssvd || objective_requires_hssvd);
    gp->setPrincipledNugget(cli.principled_nugget);
    gp->setSubsetFailureEscalation(cli.subset_failure_escalation);
    gp->setRgminInitialLogMove(cli.gp_initial_log_move);
    gp->setRgminInitialLogMoveWholeSession(
        cli.gp_initial_log_move_whole_session);
    gp->setRgminWarmStart(cli.gp_map_warm_start);
    if (cli.scalapack_block_size > 0)
        gp->setScalapackBlockSize(cli.scalapack_block_size);
    if (cli.scalapack_nprow > 0) gp->setScalapackNprow(cli.scalapack_nprow);
    gp->setSkipUnchangedSubsetFit(cli.skip_unchanged_subset_fit);
    gp->setKappaMax(cli.kappa_max);
    gp->setHssvdObjectiveContractions(cli.use_hssvd_objective_contractions ||
                                      objective_requires_hssvd);
    gp->setActivePosteriorRefits(cli.gp_active_posterior);
    gp->setEnvironmentResiduals(cli.gp_environment_residuals);
    gp->setAtomicEnvironmentModel(cli.gp_atomic_environments);
    gp->setAdditivePairResiduals(cli.gp_additive_pair_residuals);
    gp->setLengthScaleSeedChemicalFloor(cli.gp_ls_seed_chemical_floor);
    gp->setPriorMeanStatistic(cli.gp_prior_mean_statistic == "max"
                                  ? gpr::PriorMeanStatistic::Maximum
                                  : gpr::PriorMeanStatistic::Mean);
    // Keyed on the effective objective after the profile: the
    // trailing-noise gradient lives in the NLML paths only.
    gp->getLikGaussian().setOptimizeSigma2(
        cli.learn_noise && gp->getHyperparameterObjectiveMode() ==
                               gpr::HyperparameterObjectiveMode::NLML);
    gp->setRobustNu(cli.robust_nu);
    if (cli.variance_convention == "latent") {
        gp->setVarianceConvention(
            gpr::GaussianProcessRegression::VarianceConvention::Latent);
    } else if (cli.variance_convention == "predictive") {
        gp->setVarianceConvention(
            gpr::GaussianProcessRegression::VarianceConvention::Predictive);
    } else {
        std::cerr << "Unknown value for --gp-variance-convention: '"
                  << cli.variance_convention << "'\n";
        std::exit(1);
    }

    applyHyperparameterMode(cli, dimer);
}

/// Start the dimer's kernel from the band that placed the guess: the
/// band writes kernel.txt beside its observation archive; a matching
/// lengthscale vector (same atom types) is taken over together with the
/// signal and constant variances. The noise policy selects the archive or
/// the destination profile's physical likelihood variance.
static bool applySeedKernel(const char* seed_archive_dir,
                            atmd::AtomicDimer& dimer,
                            bool require_identity = false,
                            bool preserve_source_noise = false)
{
    if (!seed_archive_dir || !*seed_archive_dir) return false;
    gpr::GaussianProcessRegression* gp = dimer.getGPRModel();
    if (!gp) return false;
    std::ifstream in(std::string(seed_archive_dir) + "/kernel.txt");
    if (!in) return false;
    if (!gpr::io::readSeedKernel(in, *gp, dimer.atoms_config, require_identity,
                                 preserve_source_noise)) {
        std::cerr << "Seed kernel is incompatible with the atomic model: "
                  << seed_archive_dir << "/kernel.txt\n";
        return false;
    }
    dimer.preserveSeedKernel();
    const auto& cov = gp->getSexpAtCovarianceFunction();
    std::cerr << "Seed kernel from " << seed_archive_dir
              << "/kernel.txt: magnSigma2=" << cov.getMagnSigma2()
              << " lengthscales=" << cov.getLengthScaleRef().size()
              << " physical_noise=" << gp->getSigma2() << " noise_policy="
              << (preserve_source_noise ? "archive" : "destination")
              << std::endl;
    return true;
}

gpr::optim::SecantHessianConfig secantConfigFromCli(const CliArgs& cli)
{
    gpr::optim::SecantHessianConfig config;
    if (cli.secant_hessian_method == "bfgs")
        config.method = gpr::optim::SecantHessianMethod::BFGS;
    else if (cli.secant_hessian_method == "sr1")
        config.method = gpr::optim::SecantHessianMethod::SR1;
    else if (cli.secant_hessian_method == "bofill")
        config.method = gpr::optim::SecantHessianMethod::Bofill;
    else
        throw std::invalid_argument(
            "--secant-hessian-method requires bfgs, sr1, or bofill");
    if (!std::isfinite(cli.secant_consistency_tolerance) ||
        cli.secant_consistency_tolerance < 0.0)
        throw std::invalid_argument(
            "--secant-consistency-tolerance must be finite and nonnegative");
    if (!std::isfinite(cli.secant_fd_step) || !(cli.secant_fd_step > 0.0))
        throw std::invalid_argument(
            "--secant-fd-step must be finite and positive");
    config.consistency_check = cli.secant_hessian_consistency;
    config.quadratic_prior_mean = cli.secant_quadratic_mean;
    config.seed_curvature = cli.secant_seed_curvature;
    config.consistency_relative_tolerance = cli.secant_consistency_tolerance;
    config.finite_difference_step = cli.secant_fd_step;
    return config;
}

void applyDimerCliOptions(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    dimer.setSecantHessianConfig(secantConfigFromCli(cli));
    dimer.setMaxWallSeconds(cli.max_wall_seconds);
    dimer.setMaxObservations(cli.gp_max_observations);
    if (cli.converged_force > 0.0)
        dimer.setConvergenceForce(cli.converged_force);
    dimer.setOracleBatchChunk(cli.oracle_batch_chunk);
    // Documented default auto leaves the norm this search already has:
    // the parameter file, or L2 when that file does not select one.
    if (!cli.convergence_force_norm.empty() &&
        cli.convergence_force_norm != "auto") {
        try {
            dimer.setConvergenceForceNorm(
                parseConvergenceForceNorm(cli.convergence_force_norm));
        } catch (const std::invalid_argument& err) {
            std::cerr << "Error: " << err.what() << "\n";
            std::exit(2);
        }
    }
    if (cli.variance_accept_tau > 0.0) {
        dimer.setVarianceAcceptTau(cli.variance_accept_tau);
    }
    if (cli.variance_accept_tau_relative > 0.0) {
        dimer.setVarianceAcceptTauRelative(cli.variance_accept_tau_relative);
    } else if (cli.variance_accept_tau_relative < 0.0 &&
               (cli.use_psis_laplace || cli.use_delta_method) &&
               (cli.uncertainty_mode == "laplace-slice" ||
                cli.uncertainty_mode == "laplace_slice")) {
        dimer.setVarianceAcceptTauRelative(1.0e-5);
    }
    if (cli.dimer_imspe_soft_threshold > 0.0) {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.imspe_soft_threshold = cli.dimer_imspe_soft_threshold;
        dimer.setVarianceGateConfig(vg);
    }
    if (cli.dimer_imspe_history_size >= 0) {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.imspe_history_size = std::max(0, cli.dimer_imspe_history_size);
        dimer.setVarianceGateConfig(vg);
    }
    if (cli.dimer_pre_oracle_emd_near_skip) {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.pre_oracle_emd_near_skip = cli.dimer_pre_oracle_emd_near_skip;
        dimer.setVarianceGateConfig(vg);
    }
    const bool use_hssvd_analytic_curvature =
        cli.dimer_hssvd_analytic_curvature >= 0
            ? cli.dimer_hssvd_analytic_curvature != 0
            : cli.use_hssvd;
    if (cli.eval_image1_each_phase >= 0)
        dimer.setEvaluateImage1EachPhase(cli.eval_image1_each_phase != 0);
    else if (cli.use_hssvd)
        dimer.setEvaluateImage1EachPhase(gpr::defaultDimerImage1EachPhase(
            cli.use_hssvd, use_hssvd_analytic_curvature));
    dimer.setUseHssvdAnalyticCurvature(use_hssvd_analytic_curvature);
    // A requested Cartesian stencil owns terminal index recovery. Its full
    // Hessian and weak-mode refinements decide acceptance in execute_search;
    // measuring a projected Hessian first duplicates oracle evaluations.
    dimer.setRejectHigherIndexSurrogateConvergence(cli.dimer_index_recovery);
    dimer.setSaddleEnergyFloor(cli.dimer_energy_floor);
    dimer.setExternalTerminalCertificate(!cli.oracle_stencil_output.empty());
    {
        gpr::optim::VibrationalStencil mode =
            gpr::optim::VibrationalStencil::Full;
        if (!gpr::optim::parseVibrationalStencil(cli.vibrational_stencil,
                                                 mode)) {
            std::cerr << "Error: --vibrational-stencil requires full or "
                         "vibrational\n";
            std::exit(2);
        }
        dimer.setVibrationalStencil(mode);
    }
    dimer.setIndexFrequencyResolution(cli.dimer_index_frequency_resolution);
    // UA-Dimer: rotate against the surrogate's force-variance metric.
    dimer.setKappaDimer(cli.dimer_kappa_beta);
    dimer.setUncertaintyAwareRotation(cli.uncertainty_aware_rotation);
    dimer.setProjectMeasuredRotations(cli.dimer_project_rotations);
    if (cli.profile_dimer_times) dimer.setProfileDimerTimes(true);
}

#ifdef USE_READCON_DB
void attachDimerTraceCorpus(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    if (!shouldReportProcessStatus()) return;
    if (cli.gp_dimer_trace == "off" || cli.gp_dimer_trace.empty()) return;
    std::string dir = cli.gp_dimer_trace;
    if (dir == "auto") {
        const auto slash = cli.pos_file.find_last_of('/');
        dir = (slash == std::string::npos ? std::string(".")
                                          : cli.pos_file.substr(0, slash)) +
              "/dimer-trace";
    }
    try {
        dimer.setTraceCorpus(dir);
    } catch (const std::exception& e) {
        std::cerr << "dimer trace corpus disabled: " << e.what() << std::endl;
    }
}
#endif

// ---------------------------------------------------------------------------
// NWChem recipe helpers (tested via GprdCliTest)
// ---------------------------------------------------------------------------

// libnwchemc maps scfType to dft:xc when theory is DFT and scfType is not
// rhf/uhf/rohf. Open shell is multiplicity, not uhf.
struct NwchemNormalizedRecipe {
    std::string theory;
    std::string scf_type;
    std::string xc;
    std::string dft_input_block;  // empty when not DFT
};

bool isNwchemDftTheory(const std::string& theory)
{
    return theory == "dft" || theory == "sodft" || theory == "b3lyp" ||
           theory == "blyp" || theory == "pbe0" || theory == "pbe" ||
           theory == "hf" || theory == "svwn";
}

bool isNwchemHfScfType(const std::string& scf_type)
{
    return scf_type == "rhf" || scf_type == "uhf" || scf_type == "rohf" ||
           scf_type.empty();
}

NwchemNormalizedRecipe normalizeNwchemRecipe(const CliArgs& cli)
{
    NwchemNormalizedRecipe out;
    out.theory = cli.nwchem_theory;
    out.scf_type = cli.nwchem_scf_type;
    out.xc = cli.nwchem_dft_xc;

    if (isNwchemDftTheory(out.theory) && !out.xc.empty()) {
        if (isNwchemHfScfType(out.scf_type)) out.scf_type = out.xc;
    } else if (isNwchemDftTheory(out.theory) && out.xc.empty() &&
               !isNwchemHfScfType(out.scf_type)) {
        out.xc = out.scf_type;
    } else if (!isNwchemDftTheory(out.theory) && out.theory == "scf" &&
               !out.xc.empty()) {
        out.theory = "dft";
        if (isNwchemHfScfType(out.scf_type)) out.scf_type = out.xc;
    }

    if (out.theory == "dft" || out.theory == "sodft" || !out.xc.empty()) {
        const std::string xc_out =
            !out.xc.empty()
                ? out.xc
                : (!isNwchemHfScfType(out.scf_type) ? out.scf_type
                                                    : std::string("b3lyp"));
        std::string block = "dft\n  xc " + xc_out + "\n  iterations 200\n";
        if (cli.nwchem_multiplicity > 1) block += "  odft\n";
        if (cli.nwchem_dft_energy_convergence > 0.0) {
            block += "  convergence energy " +
                     std::to_string(cli.nwchem_dft_energy_convergence) + "\n";
        }
        block += "end\n";
        out.dft_input_block = std::move(block);
        if (out.xc.empty()) out.xc = xc_out;
    }
    return out;
}

// The host eigensolver is Eigen's self-adjoint solver. This oracle still
// clears the historical dual-RRR flag.
void applyNwchemSafeGpDefaults(CliArgs& cli)
{
    if (cli.potential != "nwchem") return;
    cli.hssvd_dual_lapack_rrr = false;
}

int fitSeededObservations(atmd::AtomicDimer& dimer,
                          const std::string& report_path, bool warm_start,
                          bool full_data)
{
    gpr::Observation observations;
    observations.R = dimer.getMidPointCoordForAllObservationPointsRef();
    observations.E = dimer.getEnergyForAllObservationPointsRef();
    observations.G = dimer.getGradientForAllObservationPointsRef();
    if (observations.R.rows() == 0 ||
        observations.E.rows() != observations.R.rows() ||
        observations.G.rows() != observations.R.rows() ||
        !observations.R.allFinite() || !observations.E.allFinite() ||
        !observations.G.allFinite()) {
        std::cerr
            << "Error: fit-only mode requires finite archived observations.\n";
        return 2;
    }
    auto* gp = dimer.getGPRModel();
    if (!warm_start)
        gp->setHyperparameters(observations, dimer.atoms_config, true, true,
                               true);
    if (full_data) gp->setOptimizationSubsetHistory(0);
    const Eigen::VectorXd initial_parameters =
        gp->getSexpAtCovarianceFunction().combineParameters();
    gpr::PhaseTimers::reset();
    gp->resetProfileSplitTotals();
    const auto start = std::chrono::steady_clock::now();
    gp->optimize(observations);
    const double fit_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    gp->logProfileSplitSummary();
    // Snapshot the fit before training-error predictions enter the timers.
    // Scopes overlap: objective includes assembly and gradient, and condition
    // includes the full-data factorization. Their durations are not additive.
    using Timers = gpr::PhaseTimers;
    const auto& split = gp->profileSplitTotals();
    const std::vector<std::pair<const char*, double>> local_metrics{
        {"fit_seconds", fit_seconds},
        {"assembly_seconds", Timers::assembly_seconds},
        {"factorization_seconds", Timers::factorization_seconds},
        {"objective_seconds", Timers::objective_seconds},
        {"gradient_seconds", Timers::gradient_seconds},
        {"gradient_inverse_seconds", Timers::gradient_inverse_seconds},
        {"gradient_blocks_seconds", Timers::gradient_blocks_seconds},
        {"gradient_accumulate_seconds", Timers::gradient_accumulate_seconds},
        {"subset_seconds", Timers::subset_seconds},
        {"condition_seconds", Timers::condition_seconds},
        {"cholesky_seconds", Timers::cholesky_seconds},
        {"pair_covariance_seconds", Timers::pair_covariance_seconds},
        {"pair_contraction_seconds", Timers::pair_contraction_seconds},
        {"predict_seconds", Timers::predict_seconds},
        {"variance_seconds", Timers::variance_seconds},
        {"objective_count", static_cast<double>(Timers::objective_count)},
        {"objective_rows", static_cast<double>(Timers::objective_rows)},
        {"objective_channels", static_cast<double>(Timers::objective_channels)},
        {"gradient_count", static_cast<double>(Timers::gradient_count)},
        {"geometry_builds", static_cast<double>(Timers::geometry_builds)},
        {"factorization_count",
         static_cast<double>(Timers::factorization_count)},
        {"factorization_rows", static_cast<double>(Timers::factorization_rows)},
        {"pair_contraction_tiles",
         static_cast<double>(
             Timers::pair_contraction_tiles.load(std::memory_order_relaxed))},
        {"rss_peak_mb", Timers::rss_peak_mb},
        {"energy_covariance_seconds", split.energy_covariance_seconds},
        {"energy_factor_seconds", split.energy_factor_seconds},
        {"energy_posterior_seconds", split.energy_posterior_seconds},
        {"gradient_alpha_seconds", split.gradient_alpha_seconds},
        {"gradient_inverse_split_seconds", split.gradient_inverse_seconds},
        {"gradient_const_seconds", split.gradient_const_seconds},
        {"gradient_sexpat_seconds", split.gradient_sexpat_seconds},
        {"energy_split_calls", static_cast<double>(split.energy_calls)},
        {"gradient_split_calls", static_cast<double>(split.gradient_calls)},
    };
    std::vector<double> rank_metrics;
    rank_metrics.reserve(local_metrics.size());
    for (const auto& metric: local_metrics)
        rank_metrics.push_back(metric.second);
    std::vector<double> all_metrics = rank_metrics;
    int fit_ranks = 1;
#ifdef GPR_LINALG_SCALAPACK
    const auto fit_context = gp->mpiContext();
    fit_ranks = fit_context.nprocs;
    if (fit_ranks > 1) {
        all_metrics.resize(
            fit_context.rank == 0 ? local_metrics.size() * fit_ranks : 0);
        if (MPI_Gather(rank_metrics.data(),
                       static_cast<int>(rank_metrics.size()), MPI_DOUBLE,
                       all_metrics.data(),
                       static_cast<int>(rank_metrics.size()), MPI_DOUBLE, 0,
                       fit_context.comm) != MPI_SUCCESS)
            throw std::runtime_error("cannot collect GP fit phase metrics");
    }
#endif
    const Eigen::VectorXd fitted_parameters =
        gp->getSexpAtCovarianceFunction().combineParameters();
    double energy_error2 = 0.0, force_error2 = 0.0;
    for (Eigen::Index row = 0; row < observations.R.rows(); ++row) {
        gpr::Observation query;
        query.R = observations.R.row(row);
        gp->calculatePotentialDispatched(query);
        energy_error2 += std::pow(query.E(0, 0) - observations.E(row, 0), 2);
        force_error2 +=
            (query.G.row(0) - observations.G.row(row)).squaredNorm();
    }
    const double energy_rmse = std::sqrt(energy_error2 / observations.R.rows());
    const double force_rmse = std::sqrt(force_error2 / observations.G.size());
    const bool finite = fitted_parameters.allFinite() &&
                        std::isfinite(energy_rmse) && std::isfinite(force_rmse);
    if (shouldReportProcessStatus()) {
        std::ofstream report(report_path);
        if (!report)
            throw std::runtime_error("cannot open GP fit report: " +
                                     report_path);
        double reported_fit_seconds = fit_seconds;
        // The fit completes when its slowest rank finishes. Each rank keeps
        // its own phase durations in the detailed metrics below.
        for (int rank = 0; rank < fit_ranks; ++rank)
            reported_fit_seconds = std::max(
                reported_fit_seconds, all_metrics[rank * local_metrics.size()]);
        report << std::setprecision(17);
        const auto number = [&](double value) {
            if (std::isfinite(value))
                report << value;
            else
                report << "null";
        };
        const auto parameters = [&](const Eigen::VectorXd& values) {
            report << '[';
            for (Eigen::Index i = 0; i < values.size(); ++i) {
                if (i) report << ',';
                number(values(i));
            }
            report << ']';
        };
        report << "{\n  \"fit_kind\": \"" << (warm_start ? "warm" : "cold")
               << "\",\n  \"configured_subset_history\": "
               << gp->getOptimizationSubsetHistory()
               << ",\n  \"full_data_requested\": "
               << (full_data ? "true" : "false")
               << ",\n  \"oracle_calls\": " << dimer.getTotalForceCalls()
               << ",\n  \"observations\": " << observations.R.rows()
               << ",\n  \"optimizer_failed\": "
               << (gp->failedOptim() ? "true" : "false")
               << ",\n  \"fit_seconds\": " << reported_fit_seconds
               << ",\n  \"training_energy_rmse\": ";
        number(energy_rmse);
        report << ",\n  \"training_force_component_rmse\": ";
        number(force_rmse);
        report << ",\n  \"initial_log_parameters\": ";
        parameters(initial_parameters);
        report << ",\n  \"fitted_log_parameters\": ";
        parameters(fitted_parameters);
        report << ",\n  \"fit_phase_metrics_by_rank\": [";
        for (int rank = 0; rank < fit_ranks; ++rank) {
            if (rank) report << ',';
            report << "\n    {\"rank\": " << rank;
            for (std::size_t i = 0; i < local_metrics.size(); ++i) {
                report << ", \"" << local_metrics[i].first << "\": ";
                number(all_metrics[rank * local_metrics.size() + i]);
            }
            report << '}';
        }
        report << "\n  ]";
        report << "\n}\n";
    }
    return finite && !gp->failedOptim() && dimer.getTotalForceCalls() == 0 ? 0
                                                                           : 2;
}

/// The last complete Cartesian stencil of the run: the moving coordinates
/// it was centred on and the evaluations it cost.
struct MeasuredStencil {
    Eigen::VectorXd centre;
    long calls = 0;
};

MeasuredStencil& lastMeasuredStencil()
{
    static MeasuredStencil last;
    return last;
}

/// Evaluations of the stencil centred on the reported midpoint. That
/// stencil certified the result, so its cost is the validation's. A
/// stencil that refused a midpoint, a refinement probe and an escape are
/// search cost and stay in the search total.
long certificateCalls(const Eigen::VectorXd& reported_midpoint)
{
    const MeasuredStencil& last = lastMeasuredStencil();
    return gpr::optim::sameStencilGeometry(last.centre, reported_midpoint)
               ? last.calls
               : 0;
}

void reportDimerSearch(atmd::AtomicDimer& atomic_dimer, bool index_certified)
{
    // Final saddle estimate in a parseable block so single-ended campaigns
    // can align it against a reference geometry (IRA) without re-deriving
    // it from the trajectory. The search total is every oracle evaluation
    // of the run that produced the reported midpoint; the stencil that
    // certified that midpoint is reported on its own line.
    const long provider_calls = gpr::neb::reduceOracleProviderCalls(
        static_cast<int>(pot::oracleEvaluations()));
    const long certificate_calls =
        certificateCalls(atomic_dimer.getFinalCoordOfMidPoint());
    const long oracle_calls = provider_calls - certificate_calls;
    if (shouldReportProcessStatus()) {
        const Eigen::VectorXd x_final = atomic_dimer.getFinalCoordOfMidPoint();
        const auto energy_zero = atomic_dimer.getEnergyZeroLevel();
        const double zero = energy_zero.size() > 0 ? energy_zero(0, 0) : 0.0;
        atmd::writeDimerCampaignSummary(
            std::cout, atomic_dimer.getFinalEnergy() + zero,
            atomic_dimer.getConverged() && index_certified, zero);
        std::cout << "Oracle calls (dimer total): " << oracle_calls << "\n";
        std::cout << "Seeded: " << (dimer_seed.seeded ? "yes" : "no") << "\n";
        if (dimer_seed.seeded) {
            std::cout << "Seed file: " << dimer_seed.file << "\n";
            std::cout << "Seed sha256: " << dimer_seed.hash << "\n";
        }
        std::cout << "Prior observations: " << dimer_seed.prior << "\n";
        if (!dimer_seed.state_dir.empty())
            if (auto* model = atomic_dimer.getGPRModel()) {
                try {
                    gpr::Observation trained;
                    trained.R =
                        atomic_dimer
                            .getMidPointCoordForAllObservationPointsRef();
                    trained.E =
                        atomic_dimer.getEnergyForAllObservationPointsRef();
                    // The search stores energies relative to its first oracle
                    // call. The file keeps the absolute oracle energies, the
                    // same shift the band harvester adds back. The output
                    // mean was fit in that relative frame, so the snapshot
                    // records it shifted by the same constant. The model
                    // that is still running is left unchanged; a reload
                    // standardizes the absolute rows with the saved mean.
                    if (zero != 0.0) trained.E.array() += zero;
                    trained.G =
                        atomic_dimer.getGradientForAllObservationPointsRef();
                    const double absolute_mean = model->outputMean() + zero;
                    const double output_scale = model->outputScale();
                    std::optional<double> recorded_mean;
                    if (zero != 0.0 && std::isfinite(absolute_mean) &&
                        std::isfinite(output_scale) && output_scale > 0.0)
                        recorded_mean = absolute_mean;
                    const auto path = dimer_seed.state_dir + "/gp-state.npz";
                    gpr::io::saveTrainedGpState(path, *model, trained,
                                                model->getAtomsConfig(),
                                                recorded_mean);
                    std::ofstream provenance(dimer_seed.state_dir +
                                             "/seed-provenance.txt");
                    provenance
                        << "seeded: " << (dimer_seed.seeded ? "yes" : "no")
                        << "\n";
                    if (dimer_seed.seeded) {
                        provenance << "seed_file: " << dimer_seed.file << "\n";
                        provenance << "seed_sha256: " << dimer_seed.hash
                                   << "\n";
                    }
                    provenance << "prior_observations: " << dimer_seed.prior
                               << "\n";
                } catch (const std::exception& error) {
                    gp_state_write_failed = true;
                    std::cerr
                        << "could not write gp-state.npz: " << error.what()
                        << '\n';
                }
            }
        gpr::optim::writeSecantCurvatureCounts(std::cout,
                                               atomic_dimer.secantCounts());
        if (atomic_dimer.getRelaxationTerminationReason() ==
            atmd::DimerRelaxationTerminationReason::WallClockLimit)
            std::cout << "wall-clock limit reached\n";
        if (certificate_calls > 0)
            std::cout << "Oracle calls (certificate): " << certificate_calls
                      << "\n";
        std::cout << "Final midpoint energy (eV): " << std::setprecision(12)
                  << atomic_dimer.getFinalEnergy() << "\n";
        std::cout << "Final midpoint force norm: "
                  << atomic_dimer.getFinalForceNormForConvergence() << "\n";
        std::cout << "Final midpoint curvature: "
                  << atomic_dimer.getFinalCurvature()
                  << "  (measured dimer direction)\n";
        std::cout << "Final midpoint coordinates (" << x_final.size() / 3
                  << " atoms):\n";
        for (Eigen::Index a = 0; a + 2 < x_final.size(); a += 3) {
            std::cout << "  " << std::setprecision(17) << x_final(a) << " "
                      << x_final(a + 1) << " " << x_final(a + 2) << "\n";
        }
        std::cout << "End of final midpoint coordinates\n";
    }
    std::cout << std::flush;
}

/// Outcome of the complete stencil at a converged midpoint, decided as the
/// independent validation decides it.
struct StencilVerdict {
    bool certified = false;
    bool higher_order = false;
    /// Weak modes exist beside a certified negative mode, and the positive
    /// restriction's lower bound is not above zero after the adaptive
    /// refinement.
    bool weak_uncertified = false;
    /// The second negative mode is a weak mode (see
    /// StencilIndexCertificate::weak_higher_order).
    bool weak_higher_order = false;
    bool weak_modes_present = false;
    double weak_lower_bound = 0.0;
    /// Where the search continues from such a midpoint: the unit Cartesian
    /// direction of the softest weak mode, signed so that its curvature
    /// rises, and the displacement expected to lift the bound above zero.
    Eigen::VectorXd weak_direction;
    double weak_length = 0.0;
    Eigen::MatrixXd cartesian_hessian;
    Eigen::MatrixXd mass_weighted_basis;
    gpr::neb::CartesianOracleStencil stencil;
    bool index_evaluated = false;
    double negative_upper = std::numeric_limits<double>::infinity();
    double negative_pair_upper = std::numeric_limits<double>::infinity();
    Eigen::VectorXd kick;
    /// The second negative mode is weak, or coarse within twice the
    /// resolution; such a midpoint is left by a measured second-order
    /// refinement from the stencil Hessian.
    bool soft_higher_order = false;
    gpr::Observation refinement_rows;
    /// Probes retained by certifyAdaptiveStencilIndex. Columns of
    /// ~refinement_points~ are positions; rows of ~refinement_gradients~
    /// match them.
    Eigen::MatrixXd refinement_points;
    Eigen::MatrixXd refinement_gradients;
    int refinement_calls = 0;
    int stencil_calls = 0;
    /// Finite-difference resolution of the stencil's mass-weighted Hessian.
    double resolution = 0.0;
};

/// The weak-pair probe at a midpoint reached by a weak-mode continuation:
/// gpr::optim::probePairRitz on the dimer's mode and the continued weak
/// direction, with the oracle rows it measured.
struct WeakPairProbe {
    gpr::optim::PairRitzProbe ritz;
    int calls = 0;
    gpr::Observation rows;
};

WeakPairProbe probeWeakPair(const CliArgs& cli, atmd::AtomicDimer& dimer,
                            const std::array<double, 9>& cell,
                            pot::PotentialWrapper& potential,
                            const Eigen::VectorXd& weak_direction)
{
    WeakPairProbe out;
    const auto& atoms = dimer.atoms_config;
    gpr::Coord positions;
    aux::ProblemSetUp setup;
    setup.updateConf(dimer.getFinalCoordOfMidPoint().transpose(), atoms,
                     positions);
    const gpr::Coord& orientation = dimer.getFinalOrientation();
    if (orientation.rows() < 1 || orientation.cols() != positions.cols())
        return out;
    (void)cell;
    const auto calls_before = dimer.getTotalForceCalls();
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        if (!dimer.measureCurvatureProbes(points.transpose(), potential,
                                          out.rows))
            return Eigen::MatrixXd{};
        return Eigen::MatrixXd(out.rows.G);
    };
    out.ritz = gpr::optim::probePairRitz(
        positions.row(0).transpose(), atoms.atomic_masses,
        orientation.row(0).transpose(), weak_direction, cli.oracle_stencil_step,
        gradients);
    out.calls = static_cast<int>(dimer.getTotalForceCalls() - calls_before);
    return out;
}

bool publishDimerOracleStencil(const CliArgs& cli,
                               const gpr::neb::CartesianOracleStencil& stencil,
                               const std::vector<int>& numbers,
                               const std::array<double, 9>& cell, int calls,
                               const StencilVerdict* verdict)
{
    if (verdict != nullptr && verdict->index_evaluated &&
        shouldReportProcessStatus())
        std::cout << "Cartesian saddle certificate: first_order="
                  << verdict->certified
                  << " higher_order=" << verdict->higher_order
                  << " negative_upper=" << verdict->negative_upper
                  << " positive_lower=" << verdict->weak_lower_bound
                  << " negative_pair_upper=" << verdict->negative_pair_upper
                  << '\n';
    int written = 1;
    if (shouldReportProcessStatus()) {
        try {
            gpr::neb::CartesianStencilRefinement refinement;
            const gpr::neb::CartesianStencilRefinement* recorded = nullptr;
            if (verdict != nullptr && verdict->refinement_points.cols() > 0 &&
                verdict->refinement_gradients.rows() ==
                    verdict->refinement_points.cols()) {
                refinement.positions = verdict->refinement_points.transpose();
                refinement.gradients = verdict->refinement_gradients;
                refinement.negative_upper = verdict->negative_upper;
                refinement.positive_lower = verdict->weak_lower_bound;
                refinement.negative_pair_upper = verdict->negative_pair_upper;
                refinement.first_order = verdict->certified;
                refinement.higher_order = verdict->higher_order;
                recorded = &refinement;
            }
            gpr::neb::writeCartesianOracleStencil(
                gpr::neb::oracleStencilDestination(cli.oracle_stencil_output,
                                                   cli.pos_file),
                stencil, numbers, cell, calls, recorded);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            written = 0;
        }
        std::cout << "Cartesian validation stencil: calls=" << calls
                  << " wall_s=" << std::setprecision(17) << stencil.wall_seconds
                  << " complete=" << stencil.complete() << '\n';
    }
#ifdef GPR_HAVE_MPI
    int mpi_active = 0;
    MPI_Initialized(&mpi_active);
    if (mpi_active) MPI_Bcast(&written, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
    return written != 0;
}

bool fullRawRefinementCandidate(const atmd::AtomicDimer& dimer,
                                const gpr::Observation& raw)
{
    const auto& atoms = dimer.atoms_config;
    const Eigen::Index dimension = atoms.positions.cols();
    if (!dimer.lastRefinementReachedIndexOne() || dimension == 0 ||
        dimension % 3 != 0 || atoms.positions.rows() != 1 ||
        !atoms.positions.allFinite() || raw.R.rows() != 1 ||
        raw.R.cols() != dimension || !raw.R.allFinite() || raw.E.rows() != 1 ||
        raw.E.cols() != 1 || !raw.E.allFinite() || raw.G.rows() != 1 ||
        raw.G.cols() != dimension || !raw.G.allFinite() ||
        atoms.is_frozen.rows() != 1 ||
        atoms.is_frozen.cols() != dimension / 3 ||
        (atoms.is_frozen.array() != MOVING_ATOM).any() ||
        atoms.atomicNrs.size() != dimension / 3 ||
        atoms.atomic_masses.size() != dimension / 3 ||
        !atoms.atomic_masses.allFinite() ||
        (atoms.atomic_masses.array() <= 0.0).any())
        return false;
    gpr::Coord expanded;
    aux::ProblemSetUp setup;
    setup.updateConf(raw.R, atoms, expanded);
    if (expanded.rows() != 1 || expanded.cols() != dimension ||
        !(expanded.array() == raw.R.array()).all())
        return false;
    const auto zero = dimer.getEnergyZeroLevel();
    if (zero.rows() != 1 || zero.cols() != 1 || !zero.allFinite()) return false;
    const double relative_energy = raw.E(0, 0) - zero(0, 0);
    return std::isfinite(relative_energy) &&
           std::isfinite(relative_energy + zero(0, 0)) &&
           relative_energy + zero(0, 0) == raw.E(0, 0) &&
           dimer.convergenceForceNorm(raw.R.row(0), raw.G.row(0)) <
               dimer.getConvergenceForce();
}

/// Symmetric secant update (Murtagh-Sargent and Powell-symmetric-Broyden,
/// weighted by the angle between the residual and the step) of a Cartesian
/// Hessian from a measured displacement ~s~ and gradient change ~y~.
void bofillUpdate(Eigen::MatrixXd& matrix, const Eigen::VectorXd& s,
                  const Eigen::VectorXd& y)
{
    (void)gpr::optim::SecantHessian::update(
        matrix, gpr::optim::SecantHessianMethod::Bofill, s, y);
}

/// The surrogate's verdict on a converged midpoint, checked by the
/// four-call weak-pair probe before the complete stencil is spent. The
/// posterior mean's Hessian proposes the second mode; the probe measures
/// the Ritz pair of the dimer's mode and that proposal, which by
/// Courant--Fischer proves a second negative mode when its larger value is
/// below minus the measurement's asymmetry. A proven midpoint hands the
/// Hessian, corrected along the two measured directions, to the measured
/// refinement when the second mode is soft by the stencil's criterion.
struct SurrogateIndexProbe {
    bool proposed = false;
    bool proven = false;
    bool soft = false;
    double lower = 0.0;
    double upper = 0.0;
    double tolerance = 0.0;
    int calls = 0;
    /// Directions probed beside the dimer's mode, and how many of them
    /// are turns about an acyclic bond.
    int directions = 0;
    int turning_bonds = 0;
    Eigen::MatrixXd cartesian_hessian;
    gpr::Observation rows;
    /// Why no proposal was made, when none was.
    std::string declined;
};

SurrogateIndexProbe probeSurrogateIndex(const CliArgs& cli,
                                        atmd::AtomicDimer& dimer,
                                        const std::array<double, 9>& cell,
                                        pot::PotentialWrapper& potential)
{
    SurrogateIndexProbe out;
    const auto& atoms = dimer.atoms_config;
    gpr::Coord positions;
    aux::ProblemSetUp setup;
    setup.updateConf(dimer.getFinalCoordOfMidPoint().transpose(), atoms,
                     positions);
    const Eigen::VectorXd center = positions.row(0).transpose();
    const Eigen::Index dof = center.size();
    const Eigen::VectorXd& masses = atoms.atomic_masses;
    const gpr::Coord& orientation = dimer.getFinalOrientation();
    if (dof < 6 || masses.size() * 3 != dof || orientation.rows() < 1 ||
        orientation.cols() != dof) {
        out.declined = "no midpoint orientation to pair with";
        return out;
    }
    Eigen::VectorXd root(dof);
    for (Eigen::Index k = 0; k < dof; ++k)
        root(k) = std::sqrt(masses(k / 3));
    // Candidate soft directions beside the dimer's mode: the turn of the
    // smaller side of every acyclic covalent bond, the generic soft modes
    // of a molecule, then the surrogate's second mode. The surrogate has
    // no data along a spectator torsion and ranks it high; the chemical
    // bond graph names it outright. (The Gabriel graph the charts use
    // joins non-bonded neighbours too and puts every bond on a cycle.)
    std::vector<Eigen::VectorXd> candidates;
    candidates.push_back(orientation.row(0).transpose());
    if (cli.secant_seed_curvature) {
        // A secant that resolves no negative mode adds no candidate; the
        // dimer's own direction is already the first one.
        std::optional<Eigen::VectorXd> seeded =
            gpr::optim::secantResolvedNegativeMode(dimer.secantHessian());
        if (seeded && seeded->size() == dof) {
            if (seeded->dot(candidates.front()) < 0.0) *seeded *= -1.0;
            candidates.insert(candidates.begin() + 1, std::move(*seeded));
        }
    }
    std::vector<int> numbers(atoms.atomicNrs.data(),
                             atoms.atomicNrs.data() + atoms.atomicNrs.size());
    std::vector<std::pair<int, int>> bonds;
    if (static_cast<Eigen::Index>(numbers.size()) * 3 == dof) {
        try {
            bonds = gpr::geometry::covalentBondGraph(center, numbers, cell);
        } catch (const std::exception&) {
        }
    }
    const auto rotations =
        gpr::optim::fragmentRotationDirections(center, bonds);
    for (Eigen::Index j = 0; j < rotations.directions.cols(); ++j)
        candidates.push_back(rotations.directions.col(j));
    out.turning_bonds = static_cast<int>(rotations.directions.cols());
    Eigen::MatrixXd hessian = dimer.gpMeanHessianAtMidpoint();
    if (hessian.rows() == dof && hessian.cols() == dof) {
        const auto proposal =
            gpr::optim::analyzeStencilIndex(hessian, center, masses);
        if (proposal.valid && proposal.modes.cols() > 1) {
            const Eigen::VectorXd direction =
                proposal.modes.col(1).cwiseQuotient(root);
            if (direction.allFinite() && direction.norm() > 0.0)
                candidates.push_back(direction.normalized());
        }
    } else {
        hessian.resize(0, 0);
    }
    if (cli.secant_seed_curvature && hessian.rows() == dof &&
        hessian.cols() == dof && dimer.secantHessian().available()) {
        const Eigen::MatrixXd unseeded_hessian = hessian;
        const auto seed_status = gpr::optim::seedHessianFromSecant(
            hessian, dimer.secantHessian(), Eigen::MatrixXd::Ones(dof, dof),
            gpr::optim::SecantSeedSupport::MeasuredSteps);
        if (seed_status != gpr::optim::SecantSeedStatus::Seeded) {
            hessian = unseeded_hessian;
            std::cout << "[secant-seed] surrogate-index probe keeps the "
                         "unseeded Hessian: "
                      << gpr::optim::secantSeedStatusName(seed_status) << "\n";
        }
    }
    if (candidates.size() < 2) {
        out.declined = "no turning bond and no surrogate mode to probe";
        return out;
    }
    Eigen::MatrixXd span(dof, static_cast<Eigen::Index>(candidates.size()));
    for (std::size_t j = 0; j < candidates.size(); ++j)
        span.col(static_cast<Eigen::Index>(j)) = candidates[j];
    out.proposed = true;
    out.directions = static_cast<int>(candidates.size()) - 1;
    const auto calls_before = dimer.getTotalForceCalls();
    const auto gradients = [&](const Eigen::MatrixXd& points) {
        if (!dimer.measureCurvatureProbes(points.transpose(), potential,
                                          out.rows))
            return Eigen::MatrixXd{};
        return Eigen::MatrixXd(out.rows.G);
    };
    const auto probe = gpr::optim::probeSubspaceRitz(
        center, masses, span, cli.oracle_stencil_step, gradients);
    out.calls = static_cast<int>(dimer.getTotalForceCalls() - calls_before);
    if (!probe.measured || probe.values.size() < 2) {
        out.proposed = false;
        out.declined = "subspace probe not measured";
        return out;
    }
    out.lower = probe.values(0);
    out.upper = probe.values(1);
    out.tolerance = probe.asymmetry;
    if (!(probe.values(1) < -out.tolerance)) return out;
    out.proven = true;
    if (hessian.size() == 0) return out;
    // Every measured Hessian action corrects the surrogate along the
    // direction it displaced; the refinement starts from that model.
    for (Eigen::Index j = 0; j + 1 < probe.points.cols(); j += 2) {
        const Eigen::VectorXd s = probe.points.col(j) - probe.points.col(j + 1);
        const Eigen::VectorXd y =
            (probe.gradients.row(j) - probe.gradients.row(j + 1)).transpose();
        if (s.allFinite() && y.allFinite()) bofillUpdate(hessian, s, y);
    }
    out.cartesian_hessian = hessian;
    // The stencil's criterion for a soft second mode: the force the model
    // makes over one translation limit along it stays inside the
    // convergence threshold, in the configured norm.
    Eigen::VectorXd along = probe.directions.col(1);
    if (along.norm() > 0.0) {
        along *= dimer.getMaxStepLength() / along.norm();
        const Eigen::RowVectorXd response = (hessian * along).transpose();
        out.soft = dimer.convergenceForceNorm(center.transpose(), response) <=
                   dimer.getConvergenceForce();
    }
    return out;
}

bool measureDimerOracleStencil(const CliArgs& cli,
                               const atmd::AtomicDimer& dimer,
                               const std::array<double, 9>& cell,
                               pot::PotentialWrapper& potential,
                               StencilVerdict* verdict = nullptr,
                               const gpr::Observation* raw_candidate = nullptr,
                               bool publish = true)
{
    // Calls of the stencil alone: the validation reuses exactly these rows.
    const auto& atoms = dimer.atoms_config;
    gpr::Coord positions;
    aux::ProblemSetUp setup;
    if (raw_candidate != nullptr)
        setup.updateConf(raw_candidate->R, atoms, positions);
    else
        setup.updateConf(dimer.getFinalCoordOfMidPoint().transpose(), atoms,
                         positions);
    std::vector<int> numbers(atoms.atomicNrs.data(),
                             atoms.atomicNrs.data() + atoms.atomicNrs.size());
    int local_calls = 0;
    const auto handed = gpr::neb::readForceStopHandoff(
        cli.gp_seed_archive, positions.row(0).transpose());
    const auto oracle = [&](const Eigen::VectorXd& point) {
        if (handed && handed->positions.cols() > 0 &&
            handed->gradients.rows() == handed->positions.cols()) {
            const Eigen::Index nearest =
                gpr::optim::forceStopHeldColumn(handed->positions, point);
            if (nearest >= 0) {
                const double energy =
                    nearest < static_cast<Eigen::Index>(handed->energies.size())
                        ? handed->energies[static_cast<std::size_t>(nearest)]
                        : 0.0;
                return std::pair<double, Eigen::VectorXd>{
                    energy, handed->gradients.row(nearest).transpose()};
            }
        }
        double energy = 0.0;
        Eigen::VectorXd forces(point.size());
        if (dimer.wallClockLimitReached()) throw gpr::WallClockLimitReached{};
        ++local_calls;
        potential.force(numbers.size(), point.data(), numbers.data(),
                        forces.data(), &energy, nullptr, cell.data());
        return std::pair<double, Eigen::VectorXd>{energy, -forces};
    };
    // full measures every coordinate. vibrational keeps the complement of
    // rigid motion, and a lone atom is measured in every coordinate either way.
    gpr::optim::VibrationalStencil stencil_mode =
        gpr::optim::VibrationalStencil::Full;
    if (!gpr::optim::parseVibrationalStencil(cli.vibrational_stencil,
                                             stencil_mode))
        throw std::invalid_argument(
            "--vibrational-stencil requires full or vibrational");
    const Eigen::VectorXd stencil_center = positions.row(0).transpose();
    const Eigen::MatrixXd directions =
        gpr::neb::oracleStencilDirections(stencil_center, &atoms, stencil_mode);
    gpr::neb::CartesianOracleStencil stencil;
    if (raw_candidate != nullptr) {
        const gpr::neb::CartesianOracleCenter measured{
            raw_candidate->R.row(0).transpose(), raw_candidate->E(0, 0),
            raw_candidate->G.row(0).transpose()};
        stencil = gpr::neb::evaluateCartesianOracleStencil(
            positions.row(0).transpose(), cli.oracle_stencil_step, directions,
            oracle, measured);
    } else {
        stencil = gpr::neb::evaluateCartesianOracleStencil(
            positions.row(0).transpose(), cli.oracle_stencil_step, directions,
            oracle);
    }
    const int stencil_local_calls = local_calls;
    const Eigen::MatrixXd columns =
        verdict != nullptr && atoms.atomic_masses.size() * 3 == positions.cols()
            ? gpr::neb::stencilHessianColumns(stencil)
            : Eigen::MatrixXd();
    if (columns.rows() == positions.cols()) {
        const Eigen::Index dof = positions.cols();
        const Eigen::VectorXd center = positions.row(0).transpose();
        const double h = cli.oracle_stencil_step;
        const Eigen::VectorXd& masses = atoms.atomic_masses;
        const auto index = gpr::optim::analyzeStencilIndex(
            columns, center, masses, &stencil.directions);
        verdict->resolution = index.resolution;
        const auto gradients = [&](const Eigen::MatrixXd& points) {
            const auto state =
                gpr::neb::detail::evaluateOwnedOraclePositions(points, oracle);
            gpr::Observation& rows = verdict->refinement_rows;
            const Eigen::Index offset = rows.R.rows();
            rows.R.conservativeResize(offset + points.cols(), points.rows());
            rows.R.bottomRows(points.cols()) = points.transpose();
            rows.E.conservativeResize(offset + points.cols(), 1);
            for (Eigen::Index i = 0; i < points.cols(); ++i)
                rows.E(offset + i, 0) =
                    state.energy[static_cast<std::size_t>(i)];
            rows.G.conservativeResize(offset + points.cols(), points.rows());
            rows.G.bottomRows(points.cols()) = state.gradient;
            for (char valid: state.valid)
                if (!valid)
                    return Eigen::MatrixXd(Eigen::MatrixXd::Constant(
                        1, 1, std::numeric_limits<double>::quiet_NaN()));
            return Eigen::MatrixXd(state.gradient);
        };
        const auto certificate = gpr::optim::certifyAdaptiveStencilIndex(
            index, center, masses, h, gradients, cli.oracle_stencil_noise);
        verdict->refinement_points = certificate.refinement_points;
        verdict->refinement_gradients = certificate.refinement_gradients;
        verdict->index_evaluated = true;
        verdict->certified = certificate.first_order;
        verdict->higher_order = certificate.higher_order;
        verdict->negative_upper = certificate.negative_upper;
        verdict->negative_pair_upper = certificate.negative_pair_upper;
        verdict->mass_weighted_basis = index.modes;
        Eigen::VectorXd root(dof);
        for (Eigen::Index k = 0; k < dof; ++k)
            root(k) = std::sqrt(masses(k / 3));
        if (certificate.hessian.rows() == dof &&
            certificate.hessian.cols() == dof &&
            certificate.hessian.allFinite())
            verdict->cartesian_hessian =
                root.asDiagonal() * certificate.hessian * root.asDiagonal();
        verdict->weak_modes_present = certificate.refined_positive_modes > 0 &&
                                      certificate.negative_upper < 0.0;
        verdict->weak_lower_bound = certificate.positive_lower;
        verdict->weak_uncertified = verdict->weak_modes_present &&
                                    !certificate.first_order &&
                                    !certificate.higher_order;
        verdict->weak_higher_order =
            certificate.higher_order && certificate.weak_higher_order;
        if (verdict->weak_uncertified || verdict->weak_higher_order) {
            // The refinement rows measure the Cartesian third derivative.
            // The continuation converts it to the bound's mass-weighted
            // units before choosing a displacement.
            const auto continuation = gpr::optim::weakModeContinuation(
                certificate, stencil.observations.gradient.row(0).transpose(),
                index.resolution, dimer.getMaxStepLength());
            if (continuation.valid) {
                verdict->weak_direction = continuation.direction;
                verdict->weak_length = continuation.length;
            } else {
                verdict->weak_uncertified = false;
                verdict->weak_higher_order = false;
            }
        }
        if (certificate.higher_order) {
            verdict->kick = certificate.escape.cwiseQuotient(root).normalized();
            // A second negative curvature is soft, like a weak one, when
            // the force the measured Hessian makes over one translation
            // limit along the coarse second mode stays inside the
            // convergence threshold, in the configured force norm: a
            // force-driven search stops anywhere along it.
            bool soft = certificate.weak_higher_order;
            if (!soft && index.modes.cols() > 1) {
                Eigen::VectorXd along = index.modes.col(1).cwiseQuotient(root);
                along *= dimer.getMaxStepLength() / along.norm();
                const Eigen::RowVectorXd response =
                    (verdict->cartesian_hessian * along).transpose();
                soft =
                    dimer.convergenceForceNorm(center.transpose(), response) <=
                    dimer.getConvergenceForce();
            }
            verdict->soft_higher_order = soft;
        }
    }
    const int calls = gpr::neb::reduceOracleProviderCalls(stencil_local_calls);
    if (verdict != nullptr) {
        verdict->refinement_calls = gpr::neb::reduceOracleProviderCalls(
            local_calls - stencil_local_calls);
        verdict->stencil_calls = calls;
    }
    const bool complete = stencil.complete();
    if (complete) {
        MeasuredStencil& last = lastMeasuredStencil();
        last.centre = raw_candidate != nullptr
                          ? Eigen::VectorXd(raw_candidate->R.row(0).transpose())
                          : Eigen::VectorXd(dimer.getFinalCoordOfMidPoint());
        last.calls = calls;
    }
    const bool written =
        !publish ||
        publishDimerOracleStencil(cli, stencil, numbers, cell, calls, verdict);
    if (verdict != nullptr) verdict->stencil = std::move(stencil);
    return written && complete;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

void executeDimerSearch(atmd::AtomicDimer& atomic_dimer,
                        pot::PotentialWrapper& potential, CliArgs& cli,
                        std::array<double, 9>& validation_cell,
                        bool& oracle_stencil_ok)
try {
    // A stencil of an earlier search in this process certifies nothing here.
    lastMeasuredStencil() = MeasuredStencil{};
    atomic_dimer.setSecantHessianConfig(secantConfigFromCli(cli));
    // A requested certificate is measured, refined and published here.
    // Otherwise execute() measures its own index stencil before it claims a
    // saddle.
    const bool certificate_requested =
        cli.force_stop_certificate || !cli.oracle_stencil_output.empty();
    if (certificate_requested) atomic_dimer.setForceStopCertificateStep(0.0);
    const gpr::optim::ForceStopStencilPlan force_stop =
        gpr::optim::planForceStopStencil(gpr::optim::SaddleSearchFamily::Dimer,
                                         certificate_requested);
    for (int escapes = 0;; ++escapes) {
        atomic_dimer.execute(potential);
        if (atomic_dimer.getRelaxationTerminationReason() ==
            atmd::DimerRelaxationTerminationReason::WallClockLimit) {
            oracle_stencil_ok = false;
            reportDimerSearch(atomic_dimer, false);
            return;
        }
        if (!gpr::optim::forceStopCertificatePlanned(force_stop)) {
            reportDimerSearch(atomic_dimer, true);
            return;
        }
        const bool force_already_under_tolerance =
            atomic_dimer.getConverged() &&
            atomic_dimer.getFinalForceNormForConvergence() <
                atomic_dimer.getConvergenceForce();
        if (force_already_under_tolerance && force_stop.measure_stencil &&
            !force_stop.resume_force_loop) {
            // The force loop has stopped. One Cartesian stencil certifies
            // the geometry. More than one negative mode is refined along
            // those modes only, then certified by one more stencil.
            Eigen::VectorXd cached_center;
            StencilVerdict cached_verdict;
            bool have_cached_stencil = false;
            const auto measure_once = [&](StencilVerdict& verdict) {
                const Eigen::VectorXd center =
                    atomic_dimer.getFinalCoordOfMidPoint();
                if (have_cached_stencil &&
                    gpr::optim::sameStencilGeometry(center, cached_center)) {
                    verdict = cached_verdict;
                    verdict.stencil_calls = 0;
                    verdict.refinement_calls = 0;
                    return true;
                }
                const bool measured = measureDimerOracleStencil(
                    cli, atomic_dimer, validation_cell, potential, &verdict);
                if (measured && verdict.stencil.complete()) {
                    have_cached_stencil = true;
                    cached_center = center;
                    cached_verdict = verdict;
                }
                return measured;
            };
            const auto accept = [&](const StencilVerdict& verdict,
                                    bool measured) {
                const bool first_order = measured && verdict.certified &&
                                         !verdict.higher_order &&
                                         verdict.stencil.complete();
                if (!gpr::optim::forceStopStencilCertifies(measured,
                                                           first_order))
                    return false;
                // measure_once publishes the measured stencil. Its cached
                // verdict refers to the same artifact and spends no new calls.
                oracle_stencil_ok = true;
                return oracle_stencil_ok;
            };
            StencilVerdict current;
            const Eigen::Index dof =
                atomic_dimer.getFinalCoordOfMidPoint().size();
            const auto outcome = gpr::optim::runForceStopCertificate(
                [&]() {
                    gpr::optim::ForceStopMeasurement measured;
                    const bool have = measure_once(current);
                    measured.measured = have && current.stencil.complete();
                    measured.higher_order = have && current.higher_order;
                    measured.first_order = have && current.certified &&
                                           !current.higher_order &&
                                           current.stencil.complete();
                    measured.calls =
                        current.stencil_calls + current.refinement_calls;
                    if (shouldReportProcessStatus()) {
                        std::cout
                            << "Force tolerance stop: one Cartesian stencil"
                            << " first_order=" << measured.first_order
                            << " higher_order=" << measured.higher_order
                            << ".\n";
                        std::cout.flush();
                    }
                    if (measured.first_order) accept(current, have);
                    return measured;
                },
                [&]() {
                    if (current.cartesian_hessian.rows() != dof ||
                        current.cartesian_hessian.cols() != dof)
                        return -1;
                    if (shouldReportProcessStatus())
                        std::cout << "Force tolerance stop: higher-order "
                                     "stencil; refining along the soft "
                                     "modes.\n";
                    if (!atomic_dimer.refineSaddleFromMeasuredHessian(
                            current.cartesian_hessian, potential, nullptr,
                            current.resolution, /*complete_stencil=*/true))
                        return -1;
                    if (atomic_dimer.getFinalForceNormForConvergence() <
                        atomic_dimer.getConvergenceForce())
                        atomic_dimer.execute(potential);
                    if (!(atomic_dimer.getConverged() &&
                          atomic_dimer.getFinalForceNormForConvergence() <
                              atomic_dimer.getConvergenceForce()))
                        return -1;
                    // The index-one model is not the certificate. Measure
                    // the refined geometry. A positive return keeps that
                    // stencil; zero would accept the model and hide a
                    // higher-order reading.
                    return 1;
                },
                force_stop);
            if (outcome.certified && outcome.soft_refinements > 0 &&
                outcome.measurements == 1)
                oracle_stencil_ok = true;
            else if (!outcome.certified && outcome.needs_min_mode_escape &&
                     escapes < gpr::optim::forceStopMinModeEscapes() &&
                     atomic_dimer.restartFromHigherOrderPoint(
                         current.cartesian_hessian, current.kick,
                         current.refinement_rows, potential)) {
                if (shouldReportProcessStatus())
                    std::cout << "Force tolerance stop: higher-order "
                                 "certificate; min-mode escape.\n";
                continue;
            } else if (!outcome.certified) {
                oracle_stencil_ok = false;
            }
            reportDimerSearch(atomic_dimer, oracle_stencil_ok);
            return;
        }
        break;
    }
    // The complete stencil is the acceptance measurement. A midpoint it
    // shows to be a higher-order saddle is not a result: the search
    // leaves it by an order-one search from that Hessian and runs
    // again, and the stencil is measured at the new midpoint. The
    // number of physical directions bounds the restarts. The search
    // is reported once, for the midpoint the last stencil measured.
    const Eigen::Index restarts =
        cli.dimer_index_recovery ? atomic_dimer.getFinalCoordOfMidPoint().size()
                                 : 0;
    const auto commit_refinement_candidate = [&](const gpr::Observation& raw) {
        const auto all_eligible = [&](const gpr::Observation& row) {
            int eligible =
                fullRawRefinementCandidate(atomic_dimer, row) ? 1 : 0;
#ifdef GPR_HAVE_MPI
            int mpi_active = 0;
            MPI_Initialized(&mpi_active);
            if (mpi_active &&
                MPI_Allreduce(MPI_IN_PLACE, &eligible, 1, MPI_INT, MPI_MIN,
                              MPI_COMM_WORLD) != MPI_SUCCESS)
                eligible = 0;
#endif
            return eligible != 0;
        };
        if (!all_eligible(raw)) return false;
        gpr::Observation canonical;
        canonical.R = gpr::neb::detail::broadcastRootVector(
                          Eigen::VectorXd(raw.R.row(0).transpose()))
                          .transpose();
        const Eigen::VectorXd energy = gpr::neb::detail::broadcastRootVector(
            Eigen::VectorXd::Constant(1, raw.E(0, 0)));
        canonical.E = gpr::FieldMatrixd::Constant(1, 1, energy(0));
        canonical.G = gpr::neb::detail::broadcastRootVector(
                          Eigen::VectorXd(raw.G.row(0).transpose()))
                          .transpose();
        if (!all_eligible(canonical)) return false;
        StencilVerdict candidate;
        const bool measured =
            measureDimerOracleStencil(cli, atomic_dimer, validation_cell,
                                      potential, &candidate, &canonical, false);
        const bool committed = atomic_dimer.commitExternallyCertifiedRefinement(
            canonical, candidate.cartesian_hessian,
            candidate.mass_weighted_basis, measured && candidate.certified);
        if (committed) {
            const auto& atoms = atomic_dimer.atoms_config;
            const std::vector<int> numbers(
                atoms.atomicNrs.data(),
                atoms.atomicNrs.data() + atoms.atomicNrs.size());
            oracle_stencil_ok = publishDimerOracleStencil(
                cli, candidate.stencil, numbers, validation_cell,
                candidate.stencil_calls, &candidate);
            if (shouldReportProcessStatus())
                std::cout << "Measured refinement endpoint accepted by "
                             "the complete Cartesian certificate.\n";
            return true;
        }
        oracle_stencil_ok = false;
        if (shouldReportProcessStatus())
            std::cout << "Measured refinement candidate stencil: calls="
                      << candidate.stencil_calls
                      << " refinement_calls=" << candidate.refinement_calls
                      << " wall_s=" << std::setprecision(17)
                      << candidate.stencil.wall_seconds
                      << " complete=" << candidate.stencil.complete()
                      << " first_order=" << candidate.certified
                      << "; continuing the search.\n";
        return false;
    };
    int weak_continuations = 0;
    // The last continuation: its direction, length and the resolution
    // of the stencil that chose it.
    Eigen::VectorXd continued_direction;
    double continued_length = 0.0;
    double continued_resolution = 0.0;
    for (Eigen::Index round = 0;; ++round) {
        if (!atomic_dimer.getConverged()) {
            // A relaxation that stopped on a measured index-zero midpoint
            // leaves the complete measured Hessian there. The order-one
            // refinement that leaves higher-order midpoints climbs its
            // softest mode from it, within the same restart bound.
            const Eigen::MatrixXd hessian =
                atomic_dimer.getMeasuredIndexZeroHessian();
            if (hessian.size() == 0 || round >= restarts) break;
            if (shouldReportProcessStatus())
                std::cout << "Measured index-zero midpoint: order-one "
                             "refinement from the complete measured "
                             "Hessian.\n";
            continued_direction.resize(0);
            gpr::Observation raw_candidate;
            if (!atomic_dimer.refineSaddleFromMeasuredHessian(
                    hessian, potential, &raw_candidate,
                    atomic_dimer.getMeasuredIndexZeroResolution(),
                    /*complete_stencil=*/true))
                break;
            if (commit_refinement_candidate(raw_candidate)) break;
            atomic_dimer.execute(potential);
            continue;
        }
        // A converged initial result receives the complete acceptance
        // stencil. Recovery candidates use measured chemical and
        // surrogate directions to detect a second negative mode before
        // repeating that stencil, within the same restart bound.
        if (round > 0 && round < restarts && continued_direction.size() == 0) {
            const auto surrogate = probeSurrogateIndex(
                cli, atomic_dimer, validation_cell, potential);
            if (!surrogate.proposed && shouldReportProcessStatus())
                std::cout << "Surrogate index probe: " << surrogate.declined
                          << "; measuring the complete stencil.\n";
            if (surrogate.proposed && shouldReportProcessStatus())
                std::cout << "Surrogate index probe: " << surrogate.directions
                          << " directions (" << surrogate.turning_bonds
                          << " turning bonds), lowest Ritz curvatures "
                          << std::setprecision(8) << surrogate.lower << ", "
                          << surrogate.upper << " (tolerance "
                          << surrogate.tolerance << ") in " << surrogate.calls
                          << " calls; "
                          << (surrogate.proven
                                  ? (surrogate.soft
                                         ? "soft second negative mode, "
                                           "measured refinement from the "
                                           "corrected surrogate Hessian."
                                         : "second negative mode, "
                                           "measuring the complete "
                                           "stencil.")
                                  : "no second negative mode proven, "
                                    "measuring the complete stencil.")
                          << "\n";
            if (surrogate.proven && surrogate.soft &&
                atomic_dimer.refineSaddleFromMeasuredHessian(
                    surrogate.cartesian_hessian, potential,
                    surrogate.tolerance)) {
                atomic_dimer.execute(potential);
                continue;
            }
        }
        // A midpoint reached by a weak-mode continuation is refused by
        // the four-call weak-pair probe while the pair still carries a
        // second negative curvature; the complete stencil is measured
        // only where the probe cannot refuse, or once the
        // continuations are spent.
        if (continued_direction.size() > 0 &&
            weak_continuations < cli.weak_mode_continuations) {
            const auto probe = probeWeakPair(cli, atomic_dimer, validation_cell,
                                             potential, continued_direction);
            const double tolerance =
                std::max(continued_resolution, probe.ritz.asymmetry);
            if (probe.ritz.measured && probe.ritz.upper < -tolerance) {
                if (shouldReportProcessStatus())
                    std::cout << "Weak-pair probe: Ritz curvatures "
                              << std::setprecision(8) << probe.ritz.lower
                              << ", " << probe.ritz.upper << " below -"
                              << tolerance << " in " << probe.calls
                              << " calls; second negative mode, "
                                 "continuing without the complete "
                                 "stencil.\n";
                ++weak_continuations;
                if (!atomic_dimer.restartAlongWeakMode(continued_direction,
                                                       continued_length,
                                                       probe.rows, potential))
                    break;
                atomic_dimer.execute(potential);
                continue;
            }
            if (shouldReportProcessStatus() && probe.ritz.measured)
                std::cout << "Weak-pair probe: Ritz curvatures "
                          << std::setprecision(8) << probe.ritz.lower << ", "
                          << probe.ritz.upper << " (tolerance " << tolerance
                          << ") in " << probe.calls
                          << " calls; measuring the complete stencil.\n";
        }
        StencilVerdict verdict;
        oracle_stencil_ok = measureDimerOracleStencil(
            cli, atomic_dimer, validation_cell, potential, &verdict);
        oracle_stencil_ok = oracle_stencil_ok && verdict.certified;
        if (verdict.weak_modes_present && shouldReportProcessStatus())
            std::cout << "Stencil weak modes: positive lower bound "
                      << std::setprecision(8) << verdict.weak_lower_bound
                      << ", "
                      << (verdict.weak_higher_order
                              ? "negative within the weak block"
                          : verdict.higher_order     ? "higher order"
                          : verdict.weak_uncertified ? "uncertified"
                                                     : "certified")
                      << ".\n";
        // A higher-order midpoint is left while the restarts allow: by
        // a measured second-order refinement from the stencil Hessian
        // when its second negative mode is soft, by the order-one search
        // otherwise. A midpoint whose weak modes the stencil cannot
        // certify positive is continued from along the softest weak
        // mode, where its curvature rises, a bounded number of times.
        const auto action = gpr::optim::nextStencilAction(
            verdict.higher_order && round < restarts, verdict.weak_higher_order,
            verdict.weak_uncertified, weak_continuations,
            cli.weak_mode_continuations);
        if (action == gpr::optim::StencilAction::AcceptUncertified) {
            // The bound is reached: the point is returned with the
            // verdict on record, not as a certified saddle.
            if (shouldReportProcessStatus())
                std::cout << "Weak-mode certification: uncertified after "
                          << weak_continuations
                          << " continuations; positive lower bound "
                          << std::setprecision(8) << verdict.weak_lower_bound
                          << ".\n";
            if (auto* tracker = gpr::track::activeRun()) {
                tracker->logParam("weak_modes_certified", "false");
                tracker->logParam("weak_modes_lower_bound",
                                  std::to_string(verdict.weak_lower_bound));
                tracker->flush();
            }
            break;
        }
        if (action == gpr::optim::StencilAction::Accept) {
            if (weak_continuations > 0 && shouldReportProcessStatus())
                std::cout << "Weak-mode certification: "
                          << (verdict.certified ? "certified" : "not certified")
                          << " after " << weak_continuations
                          << " continuations.\n";
            break;
        }
        if (action == gpr::optim::StencilAction::ContinueUncertified) {
            // Bounded continuation leaves index certification to the
            // complete stencil. The higher-order escape enables the
            // broader in-search recovery path.
            continued_direction = verdict.weak_direction;
            continued_length = verdict.weak_length;
            continued_resolution = verdict.resolution;
            if (!atomic_dimer.restartAlongWeakMode(
                    verdict.weak_direction, verdict.weak_length,
                    verdict.refinement_rows, potential))
                break;
        } else if (verdict.soft_higher_order) {
            // The second negative mode is soft: the stencil Hessian
            // seeds a measured second-order refinement, and the
            // refinement rows, all within one stencil step of the
            // midpoint it leaves, stay out of the training set.
            continued_direction.resize(0);
            // A refinement that steps below the saddle energy floor or
            // beyond its reach has left the saddle region; the
            // order-one restart from the same stencil Hessian takes
            // over at the refused midpoint. A refinement that moved and
            // ended, with or without an index-one model, hands its end
            // point to the next search.
            gpr::Observation raw_candidate;
            const bool refined = atomic_dimer.refineSaddleFromMeasuredHessian(
                verdict.cartesian_hessian, potential, &raw_candidate,
                verdict.resolution, /*complete_stencil=*/true);
            if (refined && commit_refinement_candidate(raw_candidate)) break;
            if (refined && !atomic_dimer.lastRefinementReachedIndexOne() &&
                shouldReportProcessStatus())
                std::cout << "Soft second mode: the measured refinement "
                             "ended without an index-one model; the "
                             "search continues from its end point.\n";
            if (!refined) {
                if (shouldReportProcessStatus())
                    std::cout << "Soft second mode: the measured "
                                 "refinement left the saddle region; "
                                 "order-one restart from the stencil "
                                 "Hessian.\n";
                if (!atomic_dimer.restartFromHigherOrderPoint(
                        verdict.cartesian_hessian, verdict.kick,
                        verdict.refinement_rows, potential))
                    break;
            }
        } else {
            // A higher-order restart leaves the continued line.
            continued_direction.resize(0);
            if (!atomic_dimer.restartFromHigherOrderPoint(
                    verdict.cartesian_hessian, verdict.kick,
                    verdict.refinement_rows, potential))
                break;
        }
        atomic_dimer.execute(potential);
    }
    reportDimerSearch(atomic_dimer, oracle_stencil_ok);
} catch (const gpr::WallClockLimitReached&) {
    atomic_dimer.stopForWallClockLimit();
    oracle_stencil_ok = false;
    reportDimerSearch(atomic_dimer, false);
}

static int runGprd(int argc, char** argv)
{
    // BLAS threading default: this binary parallelizes across MPI
    // ranks, and the GP host code issues large numbers of small dense
    // Parallelism policy: see main_neb.cpp. Default BLAS/OMP to one thread
    // per rank (env wins); real scaling is MPI across ranks. OMP on our
    // disjoint-write loops is safe; BLAS T is a GEMM-association input --
    // algorithm must be basin-stable under that, not "pin the world to 1".
    setenv("OPENBLAS_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("MKL_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("OMP_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("RAYON_NUM_THREADS", "1", /*overwrite=*/0);

    gpr::MpiLifetime mpi_lifetime(argc, argv);
    pot::resetOracleEvaluations();
    gp_state_write_failed = false;

    auto cli = parseCli(argc, argv);
    gpr::linalg::configureStablePosteriorVariance(
        cli.stable_posterior_variance);
    gpr::abi::requireAllOrExit();
    if (shouldReportProcessStatus()) {
        for (const auto& line: gpr::abi::reportLines())
            std::cout << line << "\n";
        std::cout << gpr::startup::annealLine(cli.gp_anneal_stage) << "\n";
    }

    gpr::linalg::configureDistributedFactorization(cli.linalg_mode);
    gpr::linalg::configureLinalgThreads(cli.linalg_threads);
    gpr::linalg::configureTileThreads(cli.linalg_threads);
    if (shouldReportProcessStatus())
        std::cout << gpr::startup::linalgLine(
                         gpr::linalg::distributedFactorizationName(
                             cli.linalg_mode),
                         cli.linalg_threads)
                  << "\n";
    if (cli.kernel_threads > 1 && cli.linalg_threads > 1)
        throw std::invalid_argument(
            "parallel kernel blocks require --linalg-threads 1");
    gpr::linalg::configureKernelThreads(cli.kernel_threads);
    gpr::linalg::configureEnvironmentGpu(cli.environment_gpu_library);
    gpr::linalg::configureTrainingProductLibrary(cli.training_product_library);
    applyNwchemSafeGpDefaults(cli);
    atmd::AtomicDimer atomic_dimer;
    std::array<double, 9> validation_cell{};
    bool oracle_stencil_ok = cli.oracle_stencil_output.empty();
    std::unique_ptr<gpr::track::MlflowRun> tracking_run;
    if (shouldReportProcessStatus()) {
        gpr::track::MlflowRun::Options options;
        options.store = cli.mlflow_store;
        options.tracking_uri = cli.mlflow_tracking_uri;
        options.experiment = cli.mlflow_experiment;
        options.run_name = cli.mlflow_run_name;
        options.timeout_seconds = cli.mlflow_timeout_seconds;
        for (const auto& tag: cli.mlflow_tags) {
            const std::size_t eq = tag.find('=');
            if (eq == std::string::npos) continue;
            options.tags[tag.substr(0, eq)] = tag.substr(eq + 1);
        }
        options.tags["stage"] = "search";
        options.tags["binary"] = "gprd";
        tracking_run = gpr::track::MlflowRun::start(options);
        if (tracking_run) {
            std::string argv_line;
            for (int i = 1; i < argc; ++i)
                argv_line += (i > 1 ? " " : "") + std::string(argv[i]);
            tracking_run->logParam("argv", argv_line);
            tracking_run->logParam("pos_file", cli.pos_file);
            tracking_run->logParam("config_file", cli.config_file);
            tracking_run->logParam("orient_file", cli.orient_file);
            tracking_run->logParam("linalg_threads",
                                   static_cast<long>(cli.linalg_threads));
            tracking_run->logParam("kernel_threads",
                                   static_cast<long>(cli.kernel_threads));
            tracking_run->logParam("environment_gpu_library",
                                   cli.environment_gpu_library);
            tracking_run->logParam("training_product_library",
                                   cli.training_product_library);
            tracking_run->flush();
            const std::filesystem::path pos = cli.pos_file;
            std::ofstream((pos.has_parent_path() ? pos.parent_path()
                                                 : std::filesystem::path(".")) /
                          "mlflow.run.json")
                << tracking_run->identityJson() << "\n";
            gpr::track::setActiveRun(tracking_run.get());
        }
    }

    if (!cli.pos_file.empty()) {
        gpr::InputParameters parameters;
        gpr::CanonicalDimerDefaultOptions dimer_defaults =
            gpr::gprdUnflaggedDimerOptions();
        dimer_defaults.report_level = cli.report_level;
        dimer_defaults.actdist_fro = cli.actdist_fro;
        dimer_defaults.evict_frozen = cli.evict_frozen ? 1 : 0;
        dimer_defaults.nn_frozen = cli.nn_frozen;
        dimer_defaults.nn_auto = cli.nn_auto ? 1 : 0;
        gpr::applyGprdDimerDefaults(parameters, dimer_defaults);

#ifndef USE_CAPNP
        if (hasBinaryConfigExtension(nullableCStr(cli.config_file))) {
            std::cerr << "Error: --config " << cli.config_file
                      << " is a binary Cap'n Proto config and requires "
                         "building with -Duse_capnp=true\n";
            return 1;
        }
#endif
        std::vector<int> archive_z;
        std::array<double, 9> archive_box{};
        std::string gp_state_path;
        dimer_seed.state_dir = gpr::io::outputDirectory(cli.pos_file);
        try {
            if (!cli.gp_init.empty() || !cli.restart.empty()) {
                std::string from_init;
                std::string from_restart;
                if (!cli.gp_init.empty())
                    from_init = gpr::io::resolveGpStatePath(cli.gp_init, false);
                if (!cli.restart.empty())
                    from_restart =
                        gpr::io::resolveGpStatePath(cli.restart, true);
                if (!from_init.empty() && !from_restart.empty() &&
                    std::filesystem::canonical(from_init) !=
                        std::filesystem::canonical(from_restart)) {
                    std::cerr << "--gp-init and --restart name different GP "
                                 "files\n";
                    mpi_lifetime.finalize();
                    return 2;
                }
                gp_state_path = !from_init.empty() ? from_init : from_restart;
            }
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            mpi_lifetime.finalize();
            return 2;
        }
        setUpProblemFromCon(
            cli.pos_file.c_str(), nullableCStr(cli.config_file),
            nullableCStr(cli.orient_file), atomic_dimer, parameters, &archive_z,
            &archive_box, nullableCStr(cli.gp_seed_archive),
            nullableCStr(cli.gp_environment_types), cli.gp_fit_check_gradient,
            cli.gp_nonperiodic, nullableCStr(cli.curvature_mode),
            cli.report_level_provided ? cli.report_level : -1,
            cli.gp_seed_con_forces,
            gp_state_path.empty() ? nullptr : gp_state_path.c_str(),
            cli.max_outer_iterations);
        std::copy_n(parameters.cell_dimensions.value, validation_cell.size(),
                    validation_cell.begin());
        applyGpCliOptions(cli, atomic_dimer);
        applyDimerCliOptions(cli, atomic_dimer);
        const bool has_seed_kernel = applySeedKernel(
            nullableCStr(cli.gp_seed_archive), atomic_dimer,
            !cli.gp_environment_types.empty(), cli.gp_seed_noise == "archive");
        if (dimer_seed.seeded) {
            if (auto* model = atomic_dimer.getGPRModel()) {
                try {
                    if (gpr::io::applyTrainedGpState(
                            *model,
                            gpr::io::loadTrainedGpState(dimer_seed.file),
                            model->getAtomsConfig(), true))
                        atomic_dimer.preserveSeedKernel();
                    else
                        std::cerr << "saved GP kernel does not match this "
                                     "search; seed observations were loaded\n";
                } catch (const std::exception& error) {
                    std::cerr << error.what() << '\n';
                    mpi_lifetime.finalize();
                    return 2;
                }
            }
        }
        if (cli.gp_seed_noise == "archive" && !has_seed_kernel) {
            std::cerr << "Error: archive noise requires a compatible seed "
                         "kernel with a positive recorded variance.\n";
            mpi_lifetime.finalize();
            return 1;
        }
        if (!cli.gp_fit_only.empty()) {
            if (cli.gp_fit_warm_start && !has_seed_kernel) {
                std::cerr
                    << "Error: a warm fit requires a compatible seed kernel.\n";
                mpi_lifetime.finalize();
                return 2;
            }
            const int status = fitSeededObservations(
                atomic_dimer, cli.gp_fit_only, cli.gp_fit_warm_start,
                cli.gp_fit_full_data);
            mpi_lifetime.finalize();
            return status;
        }
#ifdef USE_READCON_DB
        // Every accurate acquisition outlives the active training set:
        // the corpus records what the oracle paid for, so FPS subsets
        // and restarts stay non-destructive. Same contract as gprn.
        std::unique_ptr<gpr::neb::ObservationArchive> observation_archive;
        if (shouldReportProcessStatus() &&
            cli.gp_observation_archive != "off" && !archive_z.empty()) {
            std::string archive_dir = cli.gp_observation_archive;
            if (archive_dir == "auto") {
                const auto slash = cli.pos_file.find_last_of('/');
                archive_dir = (slash == std::string::npos
                                   ? std::string(".")
                                   : cli.pos_file.substr(0, slash)) +
                              "/obs-archive";
            }
            // A mismatched library is an error, not a disabled archive.
            ::gpr::readcon_db_abi::requireCompatibleLibrary();
            try {
                observation_archive =
                    std::make_unique<gpr::neb::ObservationArchive>(
                        archive_dir, archive_z, archive_box);
                atomic_dimer.setObservationArchive(observation_archive.get());
            } catch (const std::exception& e) {
                std::cerr << "observation archive disabled: " << e.what()
                          << std::endl;
            }
        }
        attachDimerTraceCorpus(cli, atomic_dimer);
#endif

        ::gpr::rgpot_abi::requireCompatibleLibrary();
        const bool oracle_plugin =
            !cli.potential_params.empty() || !cli.potential_payload.empty();
        const pot::OraclePathChoice oracle_choice = pot::selectOraclePath(
            cli.oracle_path, cli.potential, oracle_plugin);
        if (shouldReportProcessStatus()) {
            std::cout << pot::formatOraclePath(oracle_choice, cli.potential)
                      << "\n";
        }
        pot::recordOraclePath(oracle_choice);
        auto native_request = gpr::cli::potentialRequest(cli);
        if (oracle_choice.engine) {
            pot::EngineRequest request;
            request.potential = cli.potential;
            request.model_path = native_request.model_path;
            request.device = native_request.device;
            request.task_name = native_request.task_name;
            request.charge = native_request.charge;
            request.spin = native_request.spin;
            request.potential_config = native_request.config;
            request.library = cli.potential_library;
            request.engine_dir = cli.engine_dir;
            request.params_path = cli.potential_params;
            request.params_payload = cli.potential_payload;
            request.plugin_name = cli.plugin_name;
            request.cpmd_scf_max_iter = cli.cpmd_scf_max_iter;
            request.cpmd_scf_convergence = cli.cpmd_scf_convergence;
            request.cp2k_max_scf = cli.cp2k_max_scf;
            request.cp2k_eps_scf = cli.cp2k_eps_scf;
            request.lammps_params_path = cli.lammps_params;
            // The reporting rank hashes the model on a worker thread while
            // the engine loads it; the other ranks state no digest.
            const bool reporting = shouldReportProcessStatus();
            std::shared_future<std::string> model_digest;
            if (reporting)
                model_digest = pot::startModelDigest(request.model_path);
            pot::configureRgpotRuntime(native_request);
            std::string engine_error;
            pot::EngineBinding binding;
            std::shared_ptr<pot::EnginePotential> engine = pot::openEngine(
                request, engine_error, &binding, cli.linalg_threads);
            if (!engine) {
                std::cerr << "Error: oracle path engine: " << engine_error
                          << "\n";
                mpi_lifetime.finalize();
                return 1;
            }
            if (reporting) {
                const pot::EngineReport engine_report =
                    pot::reportEngine(*engine, binding, model_digest.get());
                std::cout << pot::formatEngineReport(engine_report) << "\n";
                pot::recordEngineProvenance(engine_report);
            }
            auto potential = pot::EnginePotential::wrap(engine);
            executeDimerSearch(atomic_dimer, potential, cli, validation_cell,
                               oracle_stencil_ok);
        } else {
#ifdef USE_CAPNP
            if (native_request.potential == "nwchem" &&
                native_request.config.empty()) {
                const NwchemNormalizedRecipe recipe =
                    normalizeNwchemRecipe(cli);
                ::capnp::MallocMessageBuilder message;
                auto params =
                    message.initRoot<::PotentialConfig>().initNwchem();
                params.setBasis(cli.nwchem_basis);
                params.setTheory(recipe.theory);
                params.setScfType(recipe.scf_type);
                params.setCharge(cli.nwchem_charge);
                params.setMultiplicity(cli.nwchem_multiplicity);
                if (!recipe.dft_input_block.empty())
                    params.initInputBlocks(1).set(0, recipe.dft_input_block);
                auto words = capnp::messageToFlatArray(message);
                const auto bytes = words.asBytes();
                native_request.config.assign(bytes.begin(), bytes.end());
            }
#endif
#if defined(RGPOT_HAS_METATOMIC) || defined(RGPOT_HAS_UMA)
            if (native_request.potential == "uma" ||
                native_request.potential == "omol" ||
                native_request.potential == "metatomic")
                pot::configureRgpotRuntime(native_request);
#endif
            std::shared_ptr<rgpot::PotentialBase> backend =
                pot::makeRgpotPotential(native_request);
            auto potential =
                pot::PotentialWrapper::from_rgpot(std::move(backend));
            executeDimerSearch(atomic_dimer, potential, cli, validation_cell,
                               oracle_stencil_ok);
        }
    } else {
        if (cli.potential_set) {
            std::cerr << "Error: --potential requires --pos\n";
            mpi_lifetime.finalize();
            return 1;
        }
        // Legacy CuH2 path (no --pos)
#ifdef GPRD_HAS_RGPOT_CUH2
        setUpProblemCuH2(atomic_dimer, cli.gp_nonperiodic,
                         cli.max_outer_iterations);
        applyGpCliOptions(cli, atomic_dimer);
        applyDimerCliOptions(cli, atomic_dimer);
        const bool has_seed_kernel =
            applySeedKernel(nullableCStr(cli.gp_seed_archive), atomic_dimer,
                            false, cli.gp_seed_noise == "archive");
        if (cli.gp_seed_noise == "archive" && !has_seed_kernel) {
            std::cerr << "Error: archive noise requires a compatible seed "
                         "kernel with a positive recorded variance.\n";
            mpi_lifetime.finalize();
            return 1;
        }
#ifdef USE_READCON_DB
        attachDimerTraceCorpus(cli, atomic_dimer);
#endif
        gprd::detail::CuH2Pot cuh2;
        auto potential = pot::PotentialWrapper::from_rgpot(cuh2);
        try {
            executeDimerSearch(atomic_dimer, potential, cli, validation_cell,
                               oracle_stencil_ok);
        } catch (const std::exception& ex) {
            std::cerr << "Error: potential evaluation failed: " << ex.what()
                      << '\n';
            mpi_lifetime.finalize();
            return 2;
        }
#else
        if (cli.max_outer_iterations > 0)
            std::cerr << "Error: --max-outer-iterations applies on a dimer "
                         "search. This build has no legacy CuH2 path; pass "
                         "--pos.\n";
        else
            std::cerr << "Error: legacy CuH2 path requires rgpot CuH2Pot.hpp; "
                         "pass --pos for other potentials\n";
        mpi_lifetime.finalize();
        return 1;
#endif
    }

    const int search_exit_code = atmd::convergenceExitCode(atomic_dimer);
    const int exit_code = search_exit_code == EXIT_SUCCESS && !oracle_stencil_ok
                              ? 2
                              : search_exit_code;
    if (tracking_run) {
        auto& t = *tracking_run;
        t.logMetric("search.oracle_total", atomic_dimer.getTotalForceCalls());
        t.logMetric("search.outer_iterations", atomic_dimer.getIterations());
        t.logMetric("search.converged", exit_code == EXIT_SUCCESS ? 1.0 : 0.0);
        t.logMetric("search.final_energy_ev", atomic_dimer.getFinalEnergy());
        t.logMetric("search.final_force",
                    atomic_dimer.getFinalForceNormForConvergence());
        t.logMetric("search.final_curvature", atomic_dimer.getFinalCurvature());
        t.setTag("search.converged", exit_code == EXIT_SUCCESS ? "yes" : "no");
        t.finish(gpr::track::MlflowRun::Status::Finished);
        gpr::track::setActiveRun(nullptr);
    }
    if (!oracle_stencil_ok && shouldReportProcessStatus())
        std::cerr << "Error: Cartesian stencil does not certify a first-order "
                     "saddle\n";
    if (search_exit_code != EXIT_SUCCESS && shouldReportProcessStatus()) {
        std::cerr << "Error: dimer search did not converge after "
                  << atomic_dimer.getIterations()
                  << " relaxation phases; final convergence force = "
                  << atomic_dimer.getFinalForceNormForConvergence() << '\n';
    }

    if (shouldReportProcessStatus()) {
        // Where the host time went, from the model's phase timers, in the
        // band driver's format: the hyperparameter objective, the
        // factorizations of the conditioned model, the predictions, the
        // residual model, and the oracle, so a campaign's breakdown closes.
        const auto phase_totals = gpr::PhaseTimers::runTotals();
        std::cout << "communication_seconds="
                  << phase_totals.communication_seconds << "\n";
        std::cout << "GP phase times: objective "
                  << phase_totals.objective_seconds << "s across "
                  << phase_totals.objective_count << " evaluations (assembly "
                  << phase_totals.assembly_seconds << "s, gradient "
                  << phase_totals.gradient_seconds << "s); factorization "
                  << phase_totals.factorization_seconds << "s across "
                  << phase_totals.factorization_count << " (cholesky "
                  << phase_totals.cholesky_seconds << "s); predict "
                  << phase_totals.predict_seconds << "s across "
                  << phase_totals.predict_count << " (variance "
                  << phase_totals.variance_seconds << "s across "
                  << phase_totals.variance_count << "); residual "
                  << phase_totals.residual_seconds << "s, correction "
                  << phase_totals.correction_seconds << "s, conditioning "
                  << phase_totals.condition_seconds << "s, subset "
                  << phase_totals.subset_seconds << "s, support "
                  << phase_totals.support_seconds << "s (refit "
                  << phase_totals.support_refit_seconds << "s), projection "
                  << (phase_totals.projection_assembly_seconds +
                      phase_totals.projection_factor_seconds +
                      phase_totals.projection_cross_seconds +
                      phase_totals.projection_solve_seconds +
                      phase_totals.projection_schur_seconds)
                  << "s across " << phase_totals.projection_count << ", oracle "
                  << phase_totals.oracle_seconds << "s\n";
        std::cout << "GP fit partition: setup " << phase_totals.setup_seconds
                  << "s, cache " << phase_totals.cache_seconds
                  << "s, descriptor " << phase_totals.descriptor_seconds
                  << "s, posterior " << phase_totals.posterior_seconds
                  << "s, curvature " << phase_totals.curvature_seconds
                  << "s, energy " << phase_totals.energy_seconds
                  << "s, optimizer schedule " << phase_totals.schedule_seconds
                  << "s\n";
#ifdef GPR_LINALG_KOKKOS
#define GPR_DEVICE_STRINGIFY_(x) #x
#define GPR_DEVICE_STRINGIFY(x) GPR_DEVICE_STRINGIFY_(x)
        // Whether the GP ran on the device: fits conditioned there against
        // fits that fell back to the host, and what crossed the boundary.
        std::cout << gpr::DeviceResidency::report(
                         GPR_DEVICE_STRINGIFY(GPR_KOKKOS_EXECUTION_KIND))
                  << "\n";
#undef GPR_DEVICE_STRINGIFY
#undef GPR_DEVICE_STRINGIFY_
#endif
        gpr::cite::please_cite(gpr::cite::CiteKey::GprDimer);
        gpr::cite::emit_citations(std::cerr, {}, cli.no_cite);
    }
    mpi_lifetime.finalize();
    if (gp_state_write_failed && exit_code == EXIT_SUCCESS) return EXIT_FAILURE;
    return exit_code;
}

int main(int argc, char** argv)
{
    // An exception that escapes the driver ends the run with its message
    // and exit status 1, not std::terminate's abort and core dump.
    try {
        return runGprd(argc, argv);
    } catch (const std::exception& error) {
        return gpr::reportFatal("gprd", error.what());
    } catch (...) {
        return gpr::reportFatal("gprd", "unknown exception");
    }
}
