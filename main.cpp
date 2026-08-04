// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "data_types/EigenHelpers.h"
#include "gpr/AtomicDimer.h"
#include "gpr/AtomicDimerExitStatus.h"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "managers/io/FileManager.h"
#include "managers/io/ReadConLoader.h"
#include "rgpot/CuH2/CuH2Pot.hpp"
#include "rgpot/LennardJones/LJPot.hpp"
#ifdef RGPOT_HAS_XTB
#include "rgpot/XTBPot/XTBPot.hpp"
#endif
#ifdef RGPOT_HAS_METATOMIC
#include <ATen/Parallel.h>

#include "rgpot/MetatomicPot/MetatomicPot.hpp"
#endif

#if defined(RGPOT_HAS_NWCHEM_FRONTEND) && \
    __has_include("rgpot/NWChemPot/NWChemPot.hpp") && \
    __has_include("rgpot/rpc/Potentials.capnp.h")
#define GPRD_HAS_RGPOT_NWCHEM 1
#endif

#ifdef GPRD_HAS_RGPOT_NWCHEM
#include "rgpot/NWChemPot/NWChemPot.hpp"
#endif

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
#endif

#ifdef USE_READCON
#include "readcon-core.h"
#endif

#include "thirdparty/argum.h"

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
    return std::atof(std::string(value).c_str());
}

int parseCliInt(std::string_view value)
{
    return std::atoi(std::string(value).c_str());
}

bool cliFalse(std::string_view value) noexcept
{
    return value == "false" || value == "0" || value == "no" || value == "off";
}

bool cliTrue(std::string_view value) noexcept
{
    return value == "true" || value == "1" || value == "yes" || value == "on";
}

}  // namespace

#ifdef RGPOT_HAS_METATOMIC
namespace {

void configureMetatomicTorchThreads()
{
    // Force libtorch single-threaded regardless of OMP_NUM_THREADS.
    //
    // Multi-threaded libtorch on CPU is non-deterministic for the
    // index_add_-shaped accumulations PET-MAD's message-passing layers
    // emit: thread scheduling order varies, FP addition is non-
    // associative, the model's forward-pass output drifts by ~1e-3 to
    // 1e-5 across consecutive runs. That FP drift compounds through
    // SCG -> dimer-trajectory iter count, so the wall-time bench shape
    // becomes a function of the thread scheduler rather than the
    // algorithm. This is the same mechanism documented in the metatrain
    // PhACE regression note (vault: Software/Metatrain/
    // phace_regression_determinism.org). The fix mirrors that note's
    // prescription: at::set_num_threads(1) makes the model evaluator
    // deterministic on any x86-64 host given a fixed wheel.
    //
    // OMP_NUM_THREADS still flows through to Eigen, OpenBLAS, and
    // Distance.cpp's #pragma omp parallel for blocks; those paths are
    // deterministic at >1 threads (independent loop iterations, no
    // index_add_-shaped reductions), so they retain the threading
    // benefit without breaking trajectory reproducibility.
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
}

}  // namespace
#endif

// ---------------------------------------------------------------------------
// Legacy CuH2 setup (unchanged, used when no --pos is given)
// ---------------------------------------------------------------------------

void setUpProblemCuH2(atmd::AtomicDimer& atomic_dimer)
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

    atomic_dimer.initialize(parameters, init_observations, init_middle_point,
                            orient_init, atoms_config);
}

// ---------------------------------------------------------------------------
// Generic .con path (via readcon-core)
// ---------------------------------------------------------------------------

#ifdef USE_READCON
void setUpProblemFromCon(const char* con_file, const char* config_file,
                         const char* orient_file,
                         atmd::AtomicDimer& atomic_dimer,
                         gpr::InputParameters& parameters)
{
    // Load parameters
#ifdef USE_CAPNP
    if (config_file) {
        gpr::io::loadParametersFromCapnp(config_file, parameters);
    }
#else
    if (config_file) {
        gpr::io::FileManager fm;
        fm.readInputFile(config_file, parameters);
    }
    (void)config_file;
#endif

    // Read geometry from .con file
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
    // The post-PR-168 loadAtomsConfigurationFromFrame helper already
    // populates atoms_froz_inactive, fixing the same gap that 6573f951
    // patched inline; keep the helper-based path.
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init,
                                             parameters);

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

    gpr::Observation init_observations;
    gpr::Observation init_middle_point;
    init_observations.clear();
    init_middle_point.clear();
    init_middle_point.R = R_init;

    atomic_dimer.initialize(parameters, init_observations, init_middle_point,
                            orient, atoms_config);
}
#endif  // USE_READCON

// ---------------------------------------------------------------------------
// CLI parsing
// ---------------------------------------------------------------------------

struct CliArgs {
    std::string pos_file;     // --pos pos.con
    std::string config_file;  // --config params.bin
    std::string orient_file;  // --orient direction.dat
    std::string model_path;   // --model path/to/model.pt
    std::string potential =
        "xtb";  // --potential xtb|gfn2|gfnff|lj|cuh2|metatomic|nwchem
    std::string device = "cpu";  // --device cpu|cuda  (metatomic backend)
    std::string nwchem_basis = "sto-3g";  // --nwchem-basis
    std::string nwchem_theory = "scf";    // --nwchem-theory
    std::string nwchem_scf_type = "rhf";  // --nwchem-scf-type
    std::string nwchem_dft_xc;            // --nwchem-dft-xc
    double nwchem_dft_energy_convergence =
        0.0;                      // --nwchem-dft-energy-convergence
    // SCF convergence threshold on the HF path; non-positive leaves the
    // engine default in place.
    double nwchem_scf_thresh = 0.0;  // --nwchem-scf-thresh
    // Engine iteration cap for both the HF and DFT paths. The engine default
    // of 30 aborts the search on geometries away from equilibrium.
    int nwchem_maxiter = 200;  // --nwchem-maxiter
    int nwchem_charge = 0;        // --nwchem-charge
    int nwchem_multiplicity = 1;  // --nwchem-multiplicity
    std::string curvature_mode;  // --curvature-mode exact|finite_difference
    double actdist_fro =
        30.3;  // --actdist-fro <A>: frozen-atom activation radius
    bool evict_frozen = false;  // --evict-frozen: non-monotonic radius window
    int nn_frozen = 0;          // --nn-frozen <N>: fixed-N nearest frozen set
    bool nn_auto = true;  // --radius-only disables radius-seeded NN default
    std::string uncertainty_mode;  // --uncertainty-mode map|bma|laplace|eb|svgd
    std::string hyperparameter_mode;  // --hyperparameter-mode scg|inla
    std::string
        hyperparameter_objective;  // --hyperparameter-objective nlml|loo
    bool use_hssvd = true;         // --gp-hssvd: stable-basis GP solver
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
    bool disable_output_norm = false;  // --gp-no-output-norm
    bool use_zbl_prior_mean = false;   // --gp-zbl-prior-mean
    // --gp-model-profile chemgp|gprd_zbl|extended
    std::string model_profile = "extended";
    double variance_accept_tau = 0.0;  // --variance-accept-tau <threshold>
    // Sentinel < 0 means "use the auto default policy" (which is
    // mode-dependent: 1e-4 for SVGD/LAPLACE/EB, 0 for MAP/BMA).
    // 0 explicitly disables the relative gate even on calibrated modes.
    double variance_accept_tau_relative =
        -1.0;                                 // --variance-accept-tau-relative
    // Excursion radius floor as a fraction of the median training spread.
    // --dimer-excursion-radius-frac
    double dimer_excursion_radius_frac = 0.0;
    // Anchor of the self-tuning excursion radius. --dimer-excursion-tau
    double dimer_excursion_tau = -1.0;
    // Robust signal-variance seed. --gp-robust-magn-seed
    bool gp_robust_magn_seed = false;
    // Riemannian minimum mode. --dimer-riemannian-min-mode
    // Default matches AtomicDimer's, so the flag works both ways.
    bool dimer_riemannian_min_mode = false;
    // Data-distance bound fraction. --dimer-data-distance-frac
    double dimer_data_distance_frac = 0.0;
    // Walk rail anchored on the interatomic scale.
    // --dimer-data-distance-interatomic [true|false]
    bool dimer_data_distance_interatomic = false;
    // Warm-start SCG iteration cap; 0 = full refits. --gp-warm-start-max-iter
    int gp_warm_start_max_iter = -1;
    // Adaptive influence pruning. --dimer-prune [true|false]
    bool dimer_prune = false;
    // Published refit behavior. --gp-full-refits [true|false]
    bool gp_full_refits = false;
    // Monotone surrogate stop threshold. --dimer-monotone-threshold
    // Default matches AtomicDimer's, so --dimer-monotone-threshold false
    // selects the published current-anchor form.
    bool dimer_monotone_threshold = false;
    bool dimer_surrogate_claim_gate = false;
    bool dimer_published_force_metric = true;
    bool gp_refresh_signal_prior = false;
    bool dimer_adaptive_es_threshold = true;
    std::string dimer_es_dist_metric = "emd";
    bool dimer_outer_trust_rejection = false;
    // Relax the inner walk to a hundredth of the anchor force rather than
    // the published tenth. With a corridor bounding the excursion the
    // deeper relaxation buys more true progress per oracle call: measured
    // over two disjoint samples of the Hermes set the calls fall 129 to 116
    // and 207 to 200. Overrides the fixture, which carries the published 10.
    double dimer_tolerance_divisor = 100.0;
    bool dimer_classic_excursion_bound = false;
    bool gp_published_magn_ceiling = true;
    double gp_lengthscale_floor = -1.0;
    bool dimer_oracle_admission_gate = true;
    double dimer_max_energy = 10.0;
    bool dimer_adaptive_depth = true;
    double dimer_miscalibration_tolerance = 200.0;
    /// Inner surrogate-walk iterations per phase. The configured 200 caps
    /// 68 of 110 phases on the tail cells and every truncation hands the
    /// oracle a mid-oscillation geometry; at 1000 no phase caps, four
    /// never-converged tail cells fall, and the 500-cell fleet gains 47
    /// conversions single-pass at better paired calls. Surrogate-only
    /// cost.
    int dimer_inner_max_iter = 1000;
    // Two oracle-driven rotations; the calibrated posterior finishes the
    // alignment inside the relaxation phases. Measured 143 to 125 calls
    // over five paired cells against the published six.
    int dimer_init_rotations = 2;
    double dimer_inner_stagnation_tol = 0.0;
    // Per-iteration HDF5 walk trace. --gp-hdf5-trace [true|false]
    bool gp_hdf5_trace = false;
    // Classic MAP barrier-strength floor; 0 = published annealed schedule.
    // --gp-barrier-floor
    double gp_barrier_floor = -1.0;
    // Max-progress acquisition. --dimer-acquisition-progress [true|false]
    bool dimer_acquisition_progress = false;
    // Measurement-placement rail. --dimer-measure-distance-frac
    double dimer_measure_distance_frac = 0.0;
    // --dimer-walk-mode classic|certified. Classic is the published loop:
    // relax on the surrogate until it converges, no posterior gating.
    std::string dimer_walk_mode;
    double theta_shift_skip_tol = 0.0;        // --theta-shift-skip-tol
    bool theta_shift_skip_auto = false;       // --theta-shift-skip-auto
    int report_level = 2;                     // --report-level <N>
    double dimer_imspe_soft_threshold = 0.0;  // --dimer-imspe-soft-threshold
    int dimer_imspe_history_size =
        -1;  // --dimer-imspe-history-size; <0 keeps the dimer default
    bool dimer_pre_oracle_emd_near_skip =
        false;  // --dimer-pre-oracle-emd-near-skip [true|false]
    int dimer_hssvd_analytic_curvature =
        -1;  // --dimer-hssvd-analytic-curvature [true|false]
    // FPS-EMD pruning of the GP training set (Goswami & Jonsson 2026
    // ChemPhysChem, arxiv 2510.06030 -- the published method for this
    // repo). Default true: production runs cap n_obs at Msub <= 30 via
    // farthest-point-sampling on the Wasserstein-1 atom-pair distance,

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
    // PET-MAD d016, fixing the np-fragility of random IS draws (vault
    // note INLA_Delta_Design_2026_05.org). SymPy proof of the
    // delta-method LOTV identity:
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
    // ON TOP of EMD pruning + LAPLACE_SLICE INLA-Delta -- see vault
    // note RFF_LayeredPredict_2026_05.org. Default 0 (RFF off,
    // bit-identical to main).
    int rff_features = 0;               // --rff-features <D_rff>
    bool profile_dimer_times = false;   // --profile-dimer-times [true|false]
    // --dimer-acquisition [true|false]: spend the oracle call on the most
    // informative geometry the surrogate walk visited, not on its endpoint.
    bool dimer_acquisition = false;
    bool profile_energy_split = false;  // --profile-energy-split [true|false]
    bool profile_gradient_split =
        false;                        // --profile-gradient-split [true|false]
    int eval_image1_each_phase = -1;  // --eval-image1-each-phase {true|false}
    std::string convergence_force_norm;  // --convergence-force-norm <norm>
};

CliArgs parseCli(int argc, char** argv)
{
    CliArgs args;
    const char* progname = (argc ? argv[0] : "gprd");

    using namespace Argum;
    Parser parser;

    parser.add(
        Option("--help").help("show this help message and exit").handler([&]() {
            auto helpText = parser.formatHelp(progname);
            std::cout << colorizer.heading("gprd - Help") << "\n\n";
            std::cout << helpText;
            std::exit(0);
        }));

    parser.add(
        Option("--version").help("print version information").handler([&]() {
            std::cout << colorizer.heading("gprd") << " (gpr_optim)\n";
            std::exit(0);
        }));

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
    parser.add(
        Option("--model")
            .argName("PATH")
            .help("model path (for metatomic)")
            .handler([&](std::string_view value) { args.model_path = value; }));

    parser.add(
        Option("--potential")
            .argName("NAME")
            .help("lj|cuh2|xtb|gfn2|gfnff|metatomic|nwchem (build-dependent)")
            .handler([&](std::string_view value) { args.potential = value; }));
    parser.add(
        Option("--device")
            .argName("DEV")
            .help("metatomic device: cpu|cuda")
            .handler([&](std::string_view value) { args.device = value; }));
    parser.add(Option("--nwchem-basis")
                   .argName("NAME")
                   .help("NWChem Gaussian basis (default sto-3g)")
                   .handler([&](std::string_view value) {
                       args.nwchem_basis = value;
                   }));
    parser.add(
        Option("--nwchem-theory")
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
    parser.add(Option("--nwchem-maxiter")
                   .argName("N")
                   .help("nwchem-maxiter <int> (SCF/DFT iteration cap)")
                   .handler([&](std::string_view value) {
                       args.nwchem_maxiter = parseCliInt(value);
                   }));
    parser.add(Option("--nwchem-scf-thresh")
                   .argName("THRESH")
                   .help("nwchem-scf-thresh <float> (HF SCF convergence)")
                   .handler([&](std::string_view value) {
                       args.nwchem_scf_thresh = parseCliDouble(value);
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
    parser.add(Option("--curvature-mode")
                   .argName("MODE")
                   .help("curvature-mode exact|finite_difference")
                   .handler([&](std::string_view value) {
                       args.curvature_mode = value;
                   }));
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
                   .help("nn-frozen count")
                   .handler([&](std::string_view value) {
                       args.nn_frozen = parseCliInt(value);
                   }));
    parser.add(Option("--radius-only")
                   .help("radius-only (disables nn_auto)")
                   .handler([&]() { args.nn_auto = false; }));
    parser.add(Option("--uncertainty-mode")
                   .argName("MODE")
                   .help("uncertainty-mode map|bma|laplace|eb|svgd")
                   .handler([&](std::string_view value) {
                       args.uncertainty_mode = value;
                   }));
    parser.add(Option("--hyperparameter-mode")
                   .argName("MODE")
                   .help("hyperparameter-mode scg|inla")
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
    parser.add(Option("--dimer-measure-distance-frac")
                   .argName("FRAC")
                   .help("dimer-measure-distance-frac")
                   .handler([&](std::string_view value) {
                       args.dimer_measure_distance_frac =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-acquisition-progress")
                   .argName("BOOL")
                   .help("dimer-acquisition-progress [true|false] (bare=true)")
                   .handler([&](std::string_view value) {
                       args.dimer_acquisition_progress = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-prune")
                   .argName("BOOL")
                   .help("dimer-prune [true|false] (bare=true)")
                   .handler([&](std::string_view value) {
                       args.dimer_prune = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-data-distance-interatomic")
                   .argName("BOOL")
                   .help("dimer-data-distance-interatomic [true|false] "
                         "(bare=true): anchor the walk rail on the median "
                         "interatomic scale instead of observation spread")
                   .handler([&](std::string_view value) {
                       args.dimer_data_distance_interatomic =
                           !cliFalse(value);
                   }));
    parser.add(Option("--gp-barrier-floor")
                   .argName("V")
                   .help("gp-barrier-floor (0 = published annealed schedule)")
                   .handler([&](std::string_view value) {
                       args.gp_barrier_floor = parseCliDouble(value);
                   }));
    parser.add(Option("--gp-hdf5-trace")
                   .argName("BOOL")
                   .help("gp-hdf5-trace [true|false] (bare=true): dump the "
                         "per-iteration walk trace to gpr_optim_out.h5")
                   .handler([&](std::string_view value) {
                       args.gp_hdf5_trace = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-monotone-threshold")
                   .argName("BOOL")
                   .help("dimer-monotone-threshold [true|false] (bare=true, "
                         "default false): the published current-anchor stop "
                         "threshold; true pins it at the best midpoint force "
                         "seen so far")
                   .handler([&](std::string_view value) {
                       args.dimer_monotone_threshold = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-surrogate-claim-gate")
                   .argName("BOOL")
                   .help("dimer-surrogate-claim-gate [true|false] (bare=true, "
                         "default true): a surrogate convergence claim must "
                         "exceed the posterior spread to become the "
                         "continuation anchor; false restores the published "
                         "unconditional chaining")
                   .handler([&](std::string_view value) {
                       args.dimer_surrogate_claim_gate = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-published-force-metric")
                   .argName("BOOL")
                   .help("dimer-published-force-metric [true|false] "
                         "(bare=true, default true): measure the inner "
                         "relaxation phase on the largest force component, as "
                         "the published loop does, leaving the configured norm "
                         "for the final criterion")
                   .handler([&](std::string_view value) {
                       args.dimer_published_force_metric = !cliFalse(value);
                   }));
    parser.add(Option("--gp-refresh-signal-prior")
                   .argName("BOOL")
                   .help("gp-refresh-signal-prior [true|false] (bare=true, "
                         "default false): refresh the scale of the prior on "
                         "the signal variance from the current energy range "
                         "every relaxation phase, as the published loop does")
                   .handler([&](std::string_view value) {
                       args.gp_refresh_signal_prior = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-adaptive-es-threshold")
                   .argName("BOOL")
                   .help("dimer-adaptive-es-threshold [true|false] "
                         "(bare=true, default true): grow the early-stop rail "
                         "with the observation count, capped by a size "
                         "dependent limit, as the published constructor does")
                   .handler([&](std::string_view value) {
                       args.dimer_adaptive_es_threshold = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-es-dist-metric")
                   .argName("NAME")
                   .help("dimer-es-dist-metric emd|max1dlog|rmsd: metric the "
                         "early-stop rail measures distance to the "
                         "observations in")
                   .handler([&](std::string_view value) {
                       args.dimer_es_dist_metric = std::string(value);
                   }));
    parser.add(Option("--dimer-outer-trust-rejection")
                   .argName("BOOL")
                   .help("dimer-outer-trust-rejection [true|false] "
                         "(bare=true, default false): re-enter the next phase "
                         "from the anchor and narrow the corridor when a phase "
                         "hands back a worse measured force")
                   .handler([&](std::string_view value) {
                       args.dimer_outer_trust_rejection = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-tolerance-divisor")
                   .argName("D")
                   .help("dimer-tolerance-divisor D (default 100): inner "
                         "relaxation tolerance is the anchor force over D")
                   .handler([&](std::string_view value) {
                       args.dimer_tolerance_divisor = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-classic-excursion-bound")
                   .argName("BOOL")
                   .help("dimer-classic-excursion-bound [true|false] "
                         "(bare=true, default false): bound how far a classic "
                         "relaxation phase may travel from its anchor")
                   .handler([&](std::string_view value) {
                       args.dimer_classic_excursion_bound = !cliFalse(value);
                   }));
    parser.add(Option("--gp-published-magn-ceiling")
                   .argName("BOOL")
                   .help("gp-published-magn-ceiling [true|false] (bare=true, "
                         "default true): the published classic objective, a "
                         "hard log-barrier at log(magnSigma2)=log(2) with the "
                         "data-count strength, in place of the MAP penalty "
                         "layer")
                   .handler([&](std::string_view value) {
                       args.gp_published_magn_ceiling = !cliFalse(value);
                   }));
    parser.add(Option("--gp-lengthscale-floor")
                   .argName("F")
                   .help("gp-lengthscale-floor F: floor on the fitted kernel "
                         "length scales (0 disables; negative keeps the "
                         "dimer's stencil-diameter default)")
                   .handler([&](std::string_view value) {
                       args.gp_lengthscale_floor = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-oracle-admission-gate")
                   .argName("BOOL")
                   .help("dimer-oracle-admission-gate [true|false] (bare=true, "
                         "default true): reject an oracle row that is an EMD "
                         "near-duplicate of an existing observation; a "
                         "duplicate row makes the covariance singular and the "
                         "posterior it poisons contradicts its own data")
                   .handler([&](std::string_view value) {
                       args.dimer_oracle_admission_gate = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-max-energy")
                   .argName("E")
                   .help("dimer-max-energy E (default 10, the published "
                         "max_energy): reject oracle rows more than E above "
                         "the first measured energy; non-positive disables")
                   .handler([&](std::string_view value) {
                       args.dimer_max_energy = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-adaptive-depth")
                   .argName("BOOL")
                   .help("dimer-adaptive-depth [true|false] (bare=true, "
                         "default true): scale the next phase's relaxation "
                         "depth by the last handback's measured-to-claimed "
                         "force ratio")
                   .handler([&](std::string_view value) {
                       args.dimer_adaptive_depth = !cliFalse(value);
                   }));
    parser.add(Option("--dimer-miscalibration-tolerance")
                   .argName("T")
                   .help("dimer-miscalibration-tolerance T (default 200): "
                         "adaptive depth divisor is T over the surrogate's "
                         "force miscalibration (measured over claimed at "
                         "the last handback), clamped to [10, divisor]; "
                         "larger T keeps full depth under a more "
                         "over-confident surrogate")
                   .handler([&](std::string_view value) {
                       args.dimer_miscalibration_tolerance =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-honesty-scale")
                   .argName("T")
                   .help("alias for --dimer-miscalibration-tolerance")
                   .handler([&](std::string_view value) {
                       args.dimer_miscalibration_tolerance =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-inner-max-iter")
                   .argName("N")
                   .help("dimer-inner-max-iter N: cap on inner surrogate "
                         "iterations per relaxation phase (overrides the "
                         "configured num_iter); surrogate-only cost")
                   .handler([&](std::string_view value) {
                       args.dimer_inner_max_iter =
                           static_cast<int>(parseCliDouble(value));
                   }));
    parser.add(Option("--dimer-init-rotations")
                   .argName("N")
                   .help("dimer-init-rotations N: cap the oracle-driven "
                         "initial rotations (negative keeps the configured "
                         "budget); the relaxation phases' GP rotations "
                         "finish the alignment")
                   .handler([&](std::string_view value) {
                       args.dimer_init_rotations =
                           static_cast<int>(parseCliDouble(value));
                   }));
    parser.add(Option("--dimer-inner-stagnation-tol")
                   .argName("TOL")
                   .help("dimer-inner-stagnation-tol TOL: stop the inner walk "
                         "when successive iterations stop reducing the "
                         "surrogate force by this relative amount")
                   .handler([&](std::string_view value) {
                       args.dimer_inner_stagnation_tol = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-riemannian-min-mode")
                   .argName("BOOL")
                   .help("dimer-riemannian-min-mode [true|false] (bare=true, default "
                         "true): "
                         "solve the minimum mode by Riemannian trust-region "
                         "Newton on the sphere instead of a dense projected "
                         "eigensolve")
                   .handler([&](std::string_view value) {
                       args.dimer_riemannian_min_mode = !cliFalse(value);
                   }));
    parser.add(Option("--gp-robust-magn-seed")
                   .argName("BOOL")
                   .help("gp-robust-magn-seed [true|false] (bare=true): seed "
                         "the signal variance from a scaled MAD of the "
                         "observed energies instead of their range, so one "
                         "overshoot cannot inflate it permanently")
                   .handler([&](std::string_view value) {
                       args.gp_robust_magn_seed = !cliFalse(value);
                   }));
    parser.add(Option("--gp-full-refits")
                   .argName("BOOL")
                   .help("gp-full-refits [true|false] (bare=true): full SCG "
                         "refit every phase, no stationarity skip")
                   .handler([&](std::string_view value) {
                       args.gp_full_refits = !cliFalse(value);
                   }));
    parser.add(Option("--gp-warm-start-max-iter")
                   .argName("N")
                   .help("gp-warm-start-max-iter (0 = full refits)")
                   .handler([&](std::string_view value) {
                       args.gp_warm_start_max_iter = parseCliInt(value);
                   }));
    parser.add(Option("--dimer-data-distance-frac")
                   .argName("FRAC")
                   .help("dimer-data-distance-frac")
                   .handler([&](std::string_view value) {
                       args.dimer_data_distance_frac = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-excursion-tau")
                   .argName("TAU")
                   .help("dimer-excursion-tau")
                   .handler([&](std::string_view value) {
                       args.dimer_excursion_tau = parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-excursion-radius-frac")
                   .argName("FRAC")
                   .help("dimer-excursion-radius-frac")
                   .handler([&](std::string_view value) {
                       args.dimer_excursion_radius_frac =
                           parseCliDouble(value);
                   }));
    parser.add(Option("--dimer-walk-mode")
                   .argName("MODE")
                   .help("dimer-walk-mode classic|certified|hybrid")
                   .handler([&](std::string_view value) {
                       args.dimer_walk_mode = std::string(value);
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
                       args.theta_shift_skip_auto = true;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.theta_shift_skip_auto = false;
                       }
                   }));
    parser.add(Option("--report-level")
                   .argName("N")
                   .help("report-level")
                   .handler([&](std::string_view value) {
                       args.report_level = std::max(0, parseCliInt(value));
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
                args.dimer_pre_oracle_emd_near_skip = true;
                if (v.has_value()) {
                    auto s = *v;
                    if (s == "false" || s == "0")
                        args.dimer_pre_oracle_emd_near_skip = false;
                }
            }));
    parser.add(Option("--dimer-hssvd-analytic-curvature")
                   .argName("[BOOL]")
                   .help("dimer-hssvd-analytic-curvature [true|false] (bare=1)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.dimer_hssvd_analytic_curvature = 1;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.dimer_hssvd_analytic_curvature = 0;
                       }
                   }));

    parser.add(Option("--eval-image1-each-phase")
                   .argName("BOOL")
                   .help("eval-image1-each-phase {true|false}")
                   .handler([&](std::string_view value) {
                       args.eval_image1_each_phase = cliFalse(value) ? 0 : 1;
                   }));
    parser.add(Option("--convergence-force-norm")
                   .argName("NORM")
                   .help("convergence-force-norm l2|linf|max_force_on_atom")
                   .handler([&](std::string_view value) {
                       args.convergence_force_norm = value;
                   }));

    parser.add(
        Option("--gp-hssvd")
            .argName("[BOOL]")
            .help("gp-hssvd (stable-basis GP solver); bare or [true|false]")
            .handler([&](std::optional<std::string_view> v) {
                args.use_hssvd = true;
                if (v.has_value()) {
                    auto s = *v;
                    if (s == "false" || s == "0") args.use_hssvd = false;
                }
            }));
    parser.add(
        Option("--gp-hssvd-objective-contractions")
            .argName("[BOOL]")
            .help("gp-hssvd-objective-contractions [true|false] (bare=true)")
            .handler([&](std::optional<std::string_view> v) {
                args.use_hssvd_objective_contractions = true;
                if (v.has_value()) {
                    auto s = *v;
                    if (s == "false" || s == "0")
                        args.use_hssvd_objective_contractions = false;
                }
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
                       args.hssvd_dual_lapack_rrr = true;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.hssvd_dual_lapack_rrr = false;
                       }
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
                       args.disable_output_norm = true;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.disable_output_norm = false;
                       }
                   }));
    parser.add(Option("--gp-zbl-prior-mean")
                   .argName("[BOOL]")
                   .help("gp-zbl-prior-mean [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.use_zbl_prior_mean = true;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.use_zbl_prior_mean = false;
                       }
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
                       args.use_psis_laplace = cliTrue(value);
                   }));
    parser.add(Option("--use-psis-deterministic")
                   .argName("BOOL")
                   .help("use-psis-deterministic {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_psis_deterministic = !cliFalse(value);
                   }));
    parser.add(Option("--use-delta-method")
                   .argName("BOOL")
                   .help("use-delta-method {true|false}")
                   .handler([&](std::string_view value) {
                       args.use_delta_method = cliTrue(value);
                   }));

    parser.add(Option("--rff-features")
                   .argName("D")
                   .help("rff-features <D_rff>")
                   .handler([&](std::string_view value) {
                       args.rff_features = parseCliInt(value);
                   }));

    parser.add(Option("--dimer-acquisition")
                   .argName("BOOL")
                   .help("dimer-acquisition [true|false] (bare=true)")
                   .handler([&](std::string_view value) {
                       args.dimer_acquisition = !cliFalse(value);
                   }));
    parser.add(Option("--profile-dimer-times")
                   .argName("[BOOL]")
                   .help("profile-dimer-times [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_dimer_times = true;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.profile_dimer_times = false;
                       }
                   }));
    parser.add(Option("--profile-energy-split")
                   .argName("[BOOL]")
                   .help("profile-energy-split [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_energy_split = true;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.profile_energy_split = false;
                       }
                   }));
    parser.add(Option("--profile-gradient-split")
                   .argName("[BOOL]")
                   .help("profile-gradient-split [true|false] (bare=true)")
                   .handler([&](std::optional<std::string_view> v) {
                       args.profile_gradient_split = true;
                       if (v.has_value()) {
                           auto s = *v;
                           if (s == "false" || s == "0")
                               args.profile_gradient_split = false;
                       }
                   }));

    try {
        parser.parse(argc, argv);
    } catch (const ParsingException& ex) {
        std::cerr << colorizer.error(ex.message()) << '\n';
        std::cerr << colorizer.warning(parser.formatUsage(progname)) << '\n';
        std::exit(1);
    }

    return args;
}

void applyHyperparameterMode(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    if (cli.hyperparameter_mode.empty() || !dimer.getGPRModel()) return;

    if (cli.gp_robust_magn_seed) {
        dimer.getGPRModel()->setRobustMagnSeed(true);
    }
    if (cli.hyperparameter_mode == "map_lbfgs" ||
        cli.hyperparameter_mode == "lbfgs" || cli.hyperparameter_mode == "bb") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::MAP_LBFGS);
    } else if (cli.hyperparameter_mode == "scg") {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::SCG);
    } else {
        dimer.getGPRModel()->setHyperparameterOptimizationMode(
            gpr::HyperparameterOptimizationMode::INLA);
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
        profile == "GPRD_ZBL") {
        return gpr::GPModelProfile::GPRD_ZBL;
    }
    // An explicit unknown name falling through silently selected EXTENDED for
    // months: every run requesting gprd_zbl fitted without the classic
    // magnitude prior and the signal variance exploded to ~1.6e4 at N=2.
    if (!profile.empty() && profile != "extended" && profile != "EXTENDED") {
        throw std::invalid_argument("unknown gp model profile: " + profile);
    }
    return gpr::GPModelProfile::EXTENDED;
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
        } else {
            gp->setUncertaintyMode(gpr::UncertaintyMode::MAP);
        }
        // RFF request is uncertainty-mode-agnostic: the cutoff-gated
        // RFF-replace path serves mean AND variance from the RFF
        // posterior for every mode (MAP included). Above the design
        // cutoff it replaces the exact eigensolve; below it is dormant
        // (bit-identical). Set outside the laplace-slice branch so the
        // MAP campaign large-rank cells (gpr_optim-13rv) use it too.
        gp->setRFFFeaturesRequested(cli.rff_features);
    }

    const gpr::HyperparameterObjectiveMode hyperparameter_objective =
        parseHyperparameterObjectiveMode(cli.hyperparameter_objective);
    const bool objective_requires_hssvd =
        hyperparameter_objective == gpr::HyperparameterObjectiveMode::LOO;
    if (!cli.hyperparameter_objective.empty()) {
        gp->setHyperparameterObjectiveMode(hyperparameter_objective);
    }
    if (cli.use_hssvd || objective_requires_hssvd) gp->setHssvdBackend(true);
    gp->setHssvdObjectiveContractions(cli.use_hssvd_objective_contractions ||
                                      objective_requires_hssvd);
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
    gp->setUseZBLPriorMean(cli.use_zbl_prior_mean);
    if (cli.theta_shift_skip_tol > 0.0) {
        gp->setObjectiveStationaritySkipThreshold(cli.theta_shift_skip_tol);
    }
    gp->setObjectiveStationaritySkipAuto(cli.theta_shift_skip_auto);
    if (cli.profile_energy_split) gp->setProfileEnergySplit(true);
    if (cli.profile_gradient_split) gp->setProfileGradientSplit(true);

    // Apply last so classic profiles (CHEMGP, GPRD_ZBL) override independent
    // knobs above as one indivisible GP configuration.
    gp->setModelProfile(parseModelProfile(cli.model_profile));
    gp->setPublishedMagnCeiling(cli.gp_published_magn_ceiling);
    if (cli.gp_lengthscale_floor >= 0.0)
        gp->setLengthscaleFloor(cli.gp_lengthscale_floor);
    if (cli.gp_barrier_floor >= 0.0) {
        gp->setClassicBarrierFloor(cli.gp_barrier_floor);
    }
    if (cli.gp_full_refits) {
        // Published refit behavior: every phase re-optimizes from scratch,
        // no stationarity gate, no warm-start cap. Overrides the profile.
        gp->setObjectiveStationaritySkipAuto(false);
        gp->setWarmStartMaxIterations(0);
    }

    applyHyperparameterMode(cli, dimer);
}

void applyDimerCliOptions(const CliArgs& cli, atmd::AtomicDimer& dimer)
{
    if (!cli.convergence_force_norm.empty()) {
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
    if (cli.dimer_excursion_radius_frac > 0.0) {
        dimer.setSurrogateExcursionRadiusFraction(
            cli.dimer_excursion_radius_frac);
    }
    if (cli.dimer_excursion_tau >= 0.0) {
        dimer.setSurrogateExcursionTau(cli.dimer_excursion_tau);
    }
    if (cli.dimer_data_distance_frac > 0.0) {
        dimer.setDataDistanceFraction(cli.dimer_data_distance_frac);
    }
    if (cli.dimer_data_distance_interatomic) {
        dimer.setDataDistanceInteratomic(true);
    }
    dimer.setMonotoneSurrogateThreshold(cli.dimer_monotone_threshold);
    dimer.setSurrogateClaimGate(cli.dimer_surrogate_claim_gate);
    dimer.setPublishedSurrogateForceMetric(cli.dimer_published_force_metric);
    dimer.setRefreshSignalPriorEachPhase(cli.gp_refresh_signal_prior);
    dimer.setAdaptiveEarlyStopThreshold(cli.dimer_adaptive_es_threshold);
    dimer.setOuterTrustRejection(cli.dimer_outer_trust_rejection);
    dimer.setClassicExcursionBound(cli.dimer_classic_excursion_bound);
    dimer.setInnerStagnationTolerance(cli.dimer_inner_stagnation_tol);
    dimer.setOracleAdmissionGate(cli.dimer_oracle_admission_gate);
    dimer.setMaxEnergyAboveStart(cli.dimer_max_energy);
    dimer.setAdaptiveDepth(cli.dimer_adaptive_depth);
    dimer.setMiscalibrationTolerance(cli.dimer_miscalibration_tolerance);
    if (cli.dimer_inner_max_iter > 0)
        dimer.setMaxInnerIterations(
            static_cast<gpr::Index_t>(cli.dimer_inner_max_iter));
    if (cli.dimer_init_rotations >= 0)
        dimer.setMaxInitialRotations(cli.dimer_init_rotations);
    if (cli.dimer_tolerance_divisor > 0.0)
        dimer.setSurrogateToleranceDivisor(cli.dimer_tolerance_divisor);
    if (!cli.dimer_es_dist_metric.empty()) {
        if (cli.dimer_es_dist_metric == "emd")
            dimer.setEarlyStopDistanceMetric(DistanceMetricType::EMD);
        else if (cli.dimer_es_dist_metric == "rmsd")
            dimer.setEarlyStopDistanceMetric(DistanceMetricType::RMSD);
        else if (cli.dimer_es_dist_metric == "max1dlog" ||
                 cli.dimer_es_dist_metric == "max_1d_log")
            dimer.setEarlyStopDistanceMetric(DistanceMetricType::MAX_1D_LOG);
    }
    dimer.setRiemannianMinMode(cli.dimer_riemannian_min_mode);
    if (cli.gp_hdf5_trace) {
        dimer.setHdf5TracePath("gpr_optim_out.h5");
        dimer.setHdf5TraceEnabled(true);
    }
    if (cli.gp_warm_start_max_iter >= 0 && dimer.getGPRModel()) {
        dimer.getGPRModel()->setWarmStartMaxIterations(
            cli.gp_warm_start_max_iter);
    }
    if (cli.dimer_prune) {
        dimer.setAdaptivePrune(true);
    }
    if (cli.dimer_acquisition_progress) {
        dimer.setSurrogateAcquisition(true);
        dimer.setSurrogateAcquisitionProgress(true);
        std::fprintf(stderr, "[ACQ_PROG] enabled via CLI\n");
    }
    if (cli.dimer_measure_distance_frac > 0.0) {
        dimer.setMeasureDistanceFraction(cli.dimer_measure_distance_frac);
    }
    if (cli.dimer_walk_mode == "classic") {
        dimer.setClassicSurrogateWalk(true);
    } else if (cli.dimer_walk_mode == "hybrid") {
        dimer.setHybridResolvedWalk(true);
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
    if (cli.profile_dimer_times) dimer.setProfileDimerTimes(true);
    dimer.setSurrogateAcquisition(cli.dimer_acquisition);
}

// ---------------------------------------------------------------------------
// NWChem recipe helpers (tested via GprdCliTest)
// ---------------------------------------------------------------------------

// libnwchemc maps scfType to dft:xc when theory is DFT and scfType is not
// rhf/uhf/rohf. Open shell is multiplicity, not uhf.
struct NwchemNormalizedRecipe {
    std::string theory;
    std::string scf_type;
    std::string xc;
    // Engine block appended to the NWChem input: a dft stanza for DFT
    // theories, an scf stanza for closed- and open-shell HF. Empty only when
    // neither applies.
    std::string dft_input_block;
};

/// NWChem reals must survive as written: std::to_string uses %f, so a
/// threshold of 1e-8 renders as "0.000000" and the engine reads zero.
std::string formatNwchemReal(double value)
{
    std::array<char, 32> buf{};
    std::snprintf(buf.data(), buf.size(), "%.10g", value);
    return std::string(buf.data());
}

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
        std::string block = "dft\n  xc " + xc_out + "\n  iterations " +
                            std::to_string(cli.nwchem_maxiter) + "\n";
        if (cli.nwchem_multiplicity > 1) block += "  odft\n";
        if (cli.nwchem_dft_energy_convergence > 0.0) {
            block += "  convergence energy " +
                     formatNwchemReal(cli.nwchem_dft_energy_convergence) + "\n";
        }
        block += "end\n";
        out.dft_input_block = std::move(block);
        if (out.xc.empty()) out.xc = xc_out;
    } else if (out.theory == "scf") {
        // A gradient call must not abort mid-search. The engine default SCF
        // cap of 30 is exhausted by a dimer geometry away from equilibrium,
        // and libnwchemc answers a non-convergent SCF with MPI_ABORT, which
        // kills the whole search rather than returning a recoverable error.
        // Both theories therefore carry the same explicit cap.
        std::string block =
            "scf\n  maxiter " + std::to_string(cli.nwchem_maxiter) + "\n";
        if (cli.nwchem_scf_thresh > 0.0) {
            block += "  thresh " + formatNwchemReal(cli.nwchem_scf_thresh) +
                     "\n";
        }
        if (cli.nwchem_multiplicity > 1) {
            block += "  uhf\n  nopen " +
                     std::to_string(cli.nwchem_multiplicity - 1) + "\n";
        }
        block += "end\n";
        out.dft_input_block = std::move(block);
    }
    return out;
}

// libnwchemc ships LAPACK symbols that clash with the dual-RRR eigensolve.
void applyNwchemSafeGpDefaults(CliArgs& cli)
{
    if (cli.potential != "nwchem") return;
    cli.hssvd_dual_lapack_rrr = false;
}

void finalizeMpiIfNeeded()
{
#ifdef GPR_LINALG_SCALAPACK
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized == 0) {
        MPI_Finalize();
    }
#endif
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv)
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

#ifdef GPR_LINALG_SCALAPACK
    MPI_Init(&argc, &argv);
#endif

    auto cli = parseCli(argc, argv);
    applyNwchemSafeGpDefaults(cli);
    atmd::AtomicDimer atomic_dimer;

    if (!cli.pos_file.empty()) {
#ifdef USE_READCON
        gpr::InputParameters parameters;
        gpr::CanonicalDimerDefaultOptions dimer_defaults;
        dimer_defaults.report_level = cli.report_level;
        dimer_defaults.actdist_fro = cli.actdist_fro;
        dimer_defaults.evict_frozen = cli.evict_frozen ? 1 : 0;
        dimer_defaults.nn_frozen = cli.nn_frozen;
        dimer_defaults.nn_auto = cli.nn_auto ? 1 : 0;
        gpr::applyCanonicalReadconDimerDefaults(parameters, dimer_defaults);
        parameters.gp_sigma2.value = 1e-5;
        // Principled bounded nugget (was 0.0 + data-dependent rescue ladder,
        // which floated cond(K) -> max|alpha| over 1e5-1e8). Outputs are
        // standardized to unit signal variance, so 1e-4 is a scale-free
        // relative nugget bounding cond ~1/eps. Mirrors main_neb.cpp (gprn).
        parameters.jitter_sigma2.value = 1e-4;
        parameters.sigma2.value = 1e-7;
        parameters.magnSigma2.value = 0.0;
        parameters.constSigma2.value = 0.0;
        parameters.prior_mu.value = 0;
        parameters.prior_nu.value = 20;
        parameters.prior_s2.value = 1;
        parameters.optimization_alg.value = "SCG_opt";
        parameters.max_iter.value = 400;
        parameters.tolerance_func.value = 1e-3;
        parameters.tolerance_sol.value = 1e-3;
        parameters.lambda_limit.value = 1e16;
        parameters.lambda.value = 100.0;
        parameters.check_derivative.value = "false";
        if (!cli.curvature_mode.empty()) {
            parameters.curvature_mode.value = cli.curvature_mode;
        }
        // FPS-EMD pruning is the published method (Goswami & Jonsson
        // 2026 ChemPhysChem, arxiv 2510.06030); production default is
        // on, --no-prune / --use-prune false disables for unpruned
        // baseline benches.

#ifndef USE_CAPNP
        if (hasBinaryConfigExtension(nullableCStr(cli.config_file))) {
            std::cerr << "Error: --config " << cli.config_file
                      << " is a binary Cap'n Proto config and requires "
                         "building with -Duse_capnp=true\n";
            return 1;
        }
#endif
        setUpProblemFromCon(cli.pos_file.c_str(), nullableCStr(cli.config_file),
                            nullableCStr(cli.orient_file), atomic_dimer,
                            parameters);
        applyGpCliOptions(cli, atomic_dimer);
        applyDimerCliOptions(cli, atomic_dimer);

        if (cli.potential == "lj") {
            rgpot::LJPot lj;
            auto potential = pot::PotentialWrapper::from_rgpot(lj);
            atomic_dimer.execute(potential);
        } else if (cli.potential == "cuh2") {
            rgpot::CuH2Pot cuh2;
            auto potential = pot::PotentialWrapper::from_rgpot(cuh2);
            atomic_dimer.execute(potential);
#ifdef RGPOT_HAS_XTB
        } else if (cli.potential == "xtb" || cli.potential == "gfn2") {
            rgpot::XTBPot xtb;
            auto potential = pot::PotentialWrapper::from_rgpot(xtb);
            atomic_dimer.execute(potential);
        } else if (cli.potential == "gfnff") {
            rgpot::XTBConfig cfg;
            cfg.method = rgpot::GFNMethod::GFNFF;
            rgpot::XTBPot xtb(cfg);
            auto potential = pot::PotentialWrapper::from_rgpot(xtb);
            atomic_dimer.execute(potential);
#endif
#ifdef RGPOT_HAS_METATOMIC
        } else if (cli.potential == "metatomic") {
            if (cli.model_path.empty()) {
                std::cerr
                    << "Error: --model required for metatomic potential\n";
                return 1;
            }
            configureMetatomicTorchThreads();
            rgpot::MetatomicConfig mcfg;
            mcfg.model_path = cli.model_path;
            mcfg.device = cli.device;
            rgpot::MetatomicPot mpot(mcfg);
            auto potential = pot::PotentialWrapper::from_rgpot(mpot);
            atomic_dimer.execute(potential);
#endif
#ifdef GPRD_HAS_RGPOT_NWCHEM
        } else if (cli.potential == "nwchem") {
#ifndef USE_CAPNP
            std::cerr << "Error: --potential nwchem requires -Duse_capnp=true\n";
            finalizeMpiIfNeeded();
            return 1;
#else
            const NwchemNormalizedRecipe recipe = normalizeNwchemRecipe(cli);
            ::capnp::MallocMessageBuilder msg;
            auto params = msg.initRoot<::NWChemParams>();
            params.setBasis(cli.nwchem_basis);
            params.setTheory(recipe.theory);
            params.setScfType(recipe.scf_type);
            params.setCharge(cli.nwchem_charge);
            params.setMultiplicity(cli.nwchem_multiplicity);
            if (!recipe.dft_input_block.empty()) {
                auto blocks = params.initInputBlocks(1);
                blocks.set(0, recipe.dft_input_block);
            }

            rgpot::NWChemPot nwp(params.asReader());
            if (!nwp.available()) {
                std::cerr
                    << "Error: NWChemPot unavailable; set NWCHEMC_LIBRARY "
                       "(or RGPOT_NWCHEMC_ENGINE) to libnwchemc.so\n";
                finalizeMpiIfNeeded();
                return 1;
            }
            auto potential = pot::PotentialWrapper::from_rgpot(nwp);
            try {
                atomic_dimer.execute(potential);
            } catch (const std::exception& ex) {
                std::cerr << "Error: NWChem potential evaluation failed: "
                          << ex.what() << '\n';
                finalizeMpiIfNeeded();
                return 2;
            }
#endif
#endif
        } else {
            std::cerr << "Unknown potential: " << cli.potential << "\n";
            finalizeMpiIfNeeded();
            return 1;
        }
#else
        std::cerr << "Error: --pos requires building with -Duse_readcon=true\n";
        return 1;
#endif
    } else {
        // Legacy CuH2 path (no CLI args)
        setUpProblemCuH2(atomic_dimer);
        applyGpCliOptions(cli, atomic_dimer);
        applyDimerCliOptions(cli, atomic_dimer);
        rgpot::CuH2Pot cuh2;
        auto potential = pot::PotentialWrapper::from_rgpot(cuh2);
        try {
            atomic_dimer.execute(potential);
        } catch (const std::exception& ex) {
            std::cerr << "Error: potential evaluation failed: " << ex.what()
                      << '\n';
            finalizeMpiIfNeeded();
            return 2;
        }
    }

    const int exit_code = atmd::convergenceExitCode(atomic_dimer);
    if (exit_code != EXIT_SUCCESS && shouldReportProcessStatus()) {
        std::cerr << "Error: dimer search did not converge after "
                  << atomic_dimer.getIterations()
                  << " relaxation phases; final convergence force = "
                  << atomic_dimer.getFinalForceNormForConvergence() << '\n';
    }

    finalizeMpiIfNeeded();
    return exit_code;
}
