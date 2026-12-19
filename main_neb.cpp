// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// gprn :: GP-accelerated NEB chain driver. Sibling to gprd (the dimer
// driver in main.cpp). Reads two .con frames (reactant + product) via
// readcon-core, builds an N-image linear interpolation between them
// (or IDPP if requested), and runs gpr::neb::gpNEB to relax the chain
// against a wrapped potential. Writes the converged path to an HDF5
// file via H5Dumper using the same /<group>/<idx>/{positions,
// energy, gradient} layout gprd uses, so the orchestrator's
// parse_gprd_log.py reads both fixtures uniformly.

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(RGPOT_HAS_NWCHEM_FRONTEND) &&             \
    __has_include("rgpot/NWChemPot/NWChemPot.hpp") && \
                  __has_include("rgpot/rpc/Potentials.capnp.h")
#define GPRN_HAS_RGPOT_NWCHEM 1
#endif

#ifdef GPRN_HAS_RGPOT_NWCHEM
#include <capnp/message.h>
#include <capnp/serialize.h>

#include "rgpot/rpc/Potentials.capnp.h"
#endif

#include "gpr/CitationsRegistry.hpp"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ChainRealign.h"
#include "gpr/auxiliary/IRAAlign.h"
#include "gpr/auxiliary/LebedevLaikov.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/auxiliary/MlflowFileStore.h"
#include "gpr/auxiliary/PairCutoff.h"
#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/linalg/LocalExecutor.h"
#include "gpr/linalg/TeamFactor.h"
#include "gpr/linalg/TrainingProduct.h"
#include "gpr/ml/PhaseTimers.h"
#include "gpr/ml/RgminOpt.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/LazyPotentialOracle.h"
#include "gpr/neb/MetatomicSO3Policy.h"
#include "gpr/neb/NEBPath.h"
#include "gpr/neb/OCINEBController.h"
#include "gpr/neb/OieOracleConsensus.h"
#include "gpr/neb/OracleStencil.h"
#include "gpr/neb/RgMinMode.h"
#include "gpr/neb/RgSellaMin.h"
#include "gpr/neb/RgSellaSaddle.h"
#include "gpr/neb/RgsaddleClient.h"
#include "gpr/neb/SaddlePolish.h"
#include "gpr/neb/Session.h"
#include "gpr/neb/VibrationalIndexGate.h"
#include "gpr/optimization/EndpointConnectivity.h"
#include "gpr/optimization/SecantHessian.h"
#include "gpr/potentials/AotiPackageIsa.h"
#include "gpr/potentials/EngineRegistry.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "managers/MpiLifetime.h"
#include "managers/io/H5Dump.h"
#ifdef USE_CAPNP
#include "managers/io/CapnProtoManager.h"
#include "managers/io/UnifiedConfigMessage.h"
#endif
#include "gpr/AbiReport.h"
#include "gpr/StartupReport.h"
#include "gpr/potentials/RgpotAbi.h"
#include "managers/io/ConLatticeVectors.inl"
#include "managers/io/ReadConLoader.h"  // brings in structures/Structures.h
#ifdef USE_READCON_DB
#include "readcon-db.h"
#endif
#include "gpr/auxiliary/Sha256.h"
#include "managers/io/GpState.h"
#include "managers/io/SeedKernel.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

#include "gpr/cli/CliNumber.h"
#include "gpr/cli/PotentialOptions.h"
#include "managers/io/ReadconAbi.h"
#include "readcon-core.h"
#include "thirdparty/magic_enum.hpp"

namespace gpr {
// Defined in gpr/ml/gp/CovarianceAssembly.cpp: cumulative geometry-rebuild
// wall, surfaced in the end-of-run telemetry for attribution.
extern double g_geom_build_seconds;
// Defined in gpr/ml/gp/EnergyGradient.cpp: conditioning diagnostics
// (running max of cond(K) and max|alpha| across SCG NLML evaluations).
extern double g_max_cond_k;
extern double g_max_abs_alpha;
}  // namespace gpr

namespace {

using Argum::BasicColorizer;
using Argum::ColorScheme;
constexpr auto colorScheme = Argum::defaultColorScheme();
BasicColorizer<char> colorizer(colorScheme);

using gpr::neb::MetatomicSO3Policy;

// Unknown values error out instead of silently mapping to the default: a
// misspelled mode running the wrong arm wastes an entire campaign before
// anyone notices (every strict enum parser below shares this policy).
[[noreturn]] void rejectFlagValue(const char* flag, const std::string& value)
{
    std::cerr << "Unknown value for " << flag << ": '" << value << "'\n";
    std::exit(1);
}

gpr::neb::AcquisitionType parseAcquisitionType(const std::string& s)
{
    if (s == "ucb") return gpr::neb::AcquisitionType::UCB;
    if (s == "imspe") return gpr::neb::AcquisitionType::IMSPE;
    if (s == "ei") return gpr::neb::AcquisitionType::ExpectedImprovement;
    if (s == "max_variance") return gpr::neb::AcquisitionType::MaxVariance;
    if (s == "max_force") return gpr::neb::AcquisitionType::MaxForce;
    if (s == "thompson") return gpr::neb::AcquisitionType::ThompsonSampling;
    if (s == "priorityCascade" || s == "priority_cascade")
        return gpr::neb::AcquisitionType::PriorityCascade;
    if (s == "tpe") return gpr::neb::AcquisitionType::TPE;
    if (s == "psbax") return gpr::neb::AcquisitionType::PSBAX;
    std::cerr << "unknown --acquisition value: " << s << "\n";
    std::exit(1);
}

// magic_enum::case_insensitive matches "raw"/"adaptive"/"always" directly
// against the Raw/Adaptive/Always enumerator names (eOn's
// magic_enum::enum_cast<PotType>(..., magic_enum::case_insensitive) idiom).
MetatomicSO3Policy parseMetatomicSO3Policy(std::string_view value)
{
    if (auto e = magic_enum::enum_cast<MetatomicSO3Policy>(
            value, magic_enum::case_insensitive)) {
        return *e;
    }
    std::cerr << "invalid --metatomic-so3-policy: " << value
              << " (expected raw|adaptive|always)\n";
    std::exit(1);
}

bool validOracleSessionPathCheckpoint(
    const gpr::neb::NEBOracleSessionCheckpoint& checkpoint)
{
    return checkpoint.positions.rows() >= 2 &&
           checkpoint.positions.cols() > 0 && checkpoint.positions.allFinite();
}

class OracleSurfaceTransitionPath {
public:
    bool observe(const gpr::neb::NEBOracleSessionCheckpoint& checkpoint)
    {
        if (available_ || !validOracleSessionPathCheckpoint(checkpoint)) {
            return false;
        }
        checkpoint_ = checkpoint;
        // A focal image selected on one physical surface has no authority on
        // its replacement. The measured initial chain selects its own saddle.
        checkpoint_.focal_image_index = -1;
        available_ = true;
        return true;
    }

    [[nodiscard]] const gpr::neb::NEBOracleSessionCheckpoint* checkpoint()
        const noexcept
    {
        return available_ ? &checkpoint_ : nullptr;
    }

private:
    bool available_ = false;
    gpr::neb::NEBOracleSessionCheckpoint checkpoint_;
};

bool installOracleSessionPathCheckpoint(
    gpr::neb::GPNEBConfig& config,
    const gpr::neb::NEBOracleSessionCheckpoint& checkpoint)
{
    if (!validOracleSessionPathCheckpoint(checkpoint)) return false;
    config.initial_path = checkpoint.positions;
    config.has_initial_path = true;
    config.oracle_transition_focal_image = checkpoint.focal_image_index;
    return true;
}

struct CliArgs {
    const char* gp_environment_types = nullptr;
    const char* gp_population_prior = nullptr;  // --gp-population-prior <file>
    const char* reactant_file = nullptr;        // --reactant r.con
    const char* product_file = nullptr;         // --product p.con
    const char* oracle_stencil_output = nullptr;
    double oracle_stencil_step = gpr::optim::defaultStencilStep();
    // TOML supplies defaults; binary config overrides its NEB/MMF subset.
    const char* config_file = nullptr;  // --config run.toml | params.bin
#ifdef USE_CAPNP
    bool config_is_toml = false;
    gpr::io::GpInitializationOverrides gp_initialization;
#endif
    int n_images = 8;  // --nimages
    bool potential_set = false;
    std::string potential_config;
    std::vector<unsigned char> potential_parameters;
    std::set<std::string> potential_overrides;
    std::string potential = "lj";      // --potential
    const char* model_path = nullptr;  // --model
    std::string nebmode = "gp_oie";    // --nebmode
                                     // standard|aie|oie|gp_aie|gp_oie|gp_local
    bool climbing_image = true;  // --climbing-image
    bool climbing_image_converged_only =
        true;  // --climbing-image-converged-only
    // --kernel-support-freezes-band
    bool kernel_support_freezes_band = true;
    double ci_activation_tol = 0.5;  // --ci-activation-tol (eOn ci_after = 0.5)
    double ci_activation_factor =
        0.8;  // --ci-activation-factor (eOn ci_after_rel = 0.8)
    std::string convergence_force_norm = "auto";
    double converged_force = 0.05;  // --converged-force eV/A
    int max_iterations = 200;       // --max-iterations
    int linalg_threads = 1;         // --linalg-threads
    gpr::linalg::DistributedFactorization linalg_mode =
        gpr::linalg::DistributedFactorization::Reproducible;  // --linalg-mode
    long oracle_batch_chunk = 0;  // --oracle-batch-chunk K
    int kernel_threads = 1;       // --kernel-threads
    std::string environment_gpu_library;
    std::string training_product_library;
    double spring_constant = 5.0;       // --spring-constant (k_max). The
                                        // eOn energy-weighted taper varies
                                        // k between 0.1*k_max and k_max by
                                        // image energy. 5.0 is the eOn
                                        // default; at 0.1 a steep exothermic
                                        // band tears within one relaxation
                                        // and hides the barrier inside one
                                        // segment (Baker 25_hcnh2).
    double spring_constant_min = -1.0;  // --spring-constant-min
                                        // (k_min for variable spring;
                                        //  < 0 = derive 0.1 * k_max -> 0.972,
                                        //  matching eOn ew_ksp_min)
    int neb_max_inner_iter = 0;  // --neb-max-inner-iter; nonpositive uses
                                 // condition-driven GP relaxation
    bool oie_fixed_point_measured_step =
        true;  // --oie-fixed-point-measured-step true|false
    bool oie_fixed_point_reparam =
        true;                            // --oie-fixed-point-reparam true|false
    bool oie_hook_reparam = true;        // --oie-hook-reparam true|false
    double lbfgs_max_move = 0.1;         // --neb-lbfgs-max-move: unweighted
                                         // per-atom Cartesian cap (Angstrom),
                                         // not an eOn mass-weighted Matter
                                         // displacement. Numeric default 0.1.
    int lbfgs_memory = 20;               // --neb-lbfgs-memory
    double gp_local_fraction = 0.1;      // --gp-local-fraction
    double gp_local_radius = 0.0;        // --gp-local-radius
    int gp_local_window = 16;            // --gp-local-window
    double gp_local_trust = 0.3;         // --gp-local-trust
    int gp_local_inner_max = 20;         // --gp-local-inner-max
    int gp_local_refit_iters = 0;        // --gp-local-refit-iters
    bool gp_local_sweep = false;         // --gp-local-sweep
    int gp_local_refit_every = 4;        // --gp-local-refit-every
    double gp_local_noise = 1e-3;        // --gp-local-noise
    double gp_local_pair_cutoff = 9.5;   // --gp-local-pair-cutoff
    double gp_local_pair_spacing = 0.0;  // --gp-local-pair-spacing
    int gp_local_cycles = 2;             // --gp-local-cycles
    double gp_local_pair_split = 7.0;    // --gp-local-pair-split
    double gp_local_pair_tail_refresh = 0.0;  // --gp-local-pair-tail-refresh
    double gp_local_far_trust = 0.5;          // --gp-local-far-trust
    bool gp_local_residual = true;            // --gp-local-residual
    bool gp_local_keep_memory = true;         // --gp-local-keep-memory
    bool gp_local_phase = true;               // --gp-local-phase
    bool gp_local_safeguard = true;           // --gp-local-safeguard
    double gp_local_grow_radius = 3.0;        // --gp-local-grow-radius
    bool gp_local_jacobi = false;             // --gp-local-jacobi
    int gp_local_batch = 1;                   // --gp-local-batch
    int gp_local_batch_growth = 8;            // --gp-local-batch-growth
    int gp_local_batch_max = 3;               // --gp-local-batch-max
    int gp_local_sweep_images = 0;            // --gp-local-sweep-images
    bool gp_local_initial_sweep = true;       // --gp-local-initial-sweep
    double gp_local_inner_tol = 0.5;          // --gp-local-inner-tol
    double gp_local_far_refresh = 0.05;       // --gp-local-far-refresh
    std::string band_engine = "rg-lbfgs";     // --neb-band-engine
    double lbfgs_inverse_curvature = 0.01;    // --neb-lbfgs-inverse-curvature
    double lbfgs_finite_difference = 1e-6;    // --neb-lbfgs-finite-difference
    bool lbfgs_auto_scale = true;             // --neb-lbfgs-auto-scale
    bool lbfgs_angle_reset = true;            // --neb-lbfgs-angle-reset
    bool lbfgs_distance_reset = true;         // --neb-lbfgs-distance-reset
    int lbfgs_sketch_history =
        0;  // --neb-lbfgs-sketch-history (0 = std L-BFGS)
    uint64_t lbfgs_sketch_seed = 1;  // --neb-lbfgs-sketch-seed
    int lbfgs_sketch_h0_rank = 0;  // --neb-lbfgs-sketch-h0-rank (0 = scalar H0)
    double lbfgs_sketch_h0_eps = 1e-3;  // --neb-lbfgs-sketch-h0-eps
    // Matches GPNEBConfig::kDefaultLbfgsNewtonAgreement.
    double lbfgs_newton_agreement = 2.0;  // --neb-lbfgs-newton-agreement
    int reparam_period = 0;               // --neb-reparam-period (compat)
    double reparam_tol = -1.0;            // --neb-reparam-tol (compat)
    bool eon_inner_mode = false;          // --neb-eon-inner-mode
    // OCINEB: interleaved NEB + MMF dimer bursts on the CI image.
    // Faithful port of the eOn OCINEBController; every state knob
    // present in eOn is exposed.
    bool use_mmf = false;  // --use-mmf
    gpr::neb::MmfHandoffPolicy mmf_handoff_policy =
        gpr::neb::MmfHandoffPolicy::Auto;
    bool rg_minmode_dimer = false;     // --rg-minmode-dimer
    double mmf_trigger_force = 0.0;    // --mmf-trigger-force (0 = off)
    double mmf_trigger_factor = 0.31;  // --mmf-trigger-factor (lambda_rel)
    long mmf_max_steps = 0;            // --mmf-max-steps (0 = condition)
    double mmf_angle_tol = 0.85;       // --mmf-angle-tol
    int mmf_max_phases = 0;            // --mmf-max-phases (0 = condition)
    int mmf_max_inner_iter = 0;        // --mmf-max-inner-iter (dimer inner)
    double dimer_kappa_beta = 0.0;
    int mmf_max_rot_iter = 10;          // --mmf-max-rot-iter
    bool mmf_eval_image1 = true;        // --mmf-eval-image1
    double mmf_perturb = 0.05;          // --mmf-perturb (A along mode)
    bool mmf_keep_improving = true;     // --mmf-keep-improving (keep
                                        // partial burst when force drops)
    bool endpoint_assign = true;        // --endpoint-assign: align the
                                        // product onto the reactant frame
                                        // before interpolation via the IRA
                                        // rigid transform, but ONLY when the
                                        // match keeps the identity atom
                                        // correspondence (rotation/translation
                                        // of a mis-framed endpoint, e.g.
                                        // 03_h2co or collinear HCN). When IRA
                                        // wants to permute atoms the endpoints
                                        // are used as given (see below). The
                                        // baker fixtures are not all written in
                                        // a common frame, so this is needed;
                                        // eOn relies on pre-aligned inputs
                                        // instead.
    double endpoint_assign_kmax = 1.8;  // --endpoint-assign-kmax
                                        // (libira km_factor; feeds only
                                        // the --midrun-realign hook;
                                        // endpoint assignment itself is
                                        // pure Kabsch+Hungarian)
    bool midrun_realign = false;        // --midrun-realign (IRA-align
                                        // each image onto its
                                        // predecessor at the reparam
                                        // cadence; GP-transparent, see
                                        // gpr/auxiliary/ChainRealign.h)
    bool use_idpp = false;              // --idpp
    bool use_sidpp = true;             // --sidpp (sequential IDPP; eOn default)
    bool sidpp_requested = false;      // --sidpp true was given on the
                                       // command line; selects SIDPP
                                       // seeding without --idpp
    double sidpp_alpha = 0.33;         // --sidpp-alpha
    bool geodesic_retraction = false;  // --geodesic-retraction <bool>
    bool sidpp_geodesic = false;       // --sidpp-geodesic (inverse-
                                       // distance interp, Zhu-
                                       // Thompson-Martinez 2019)
    bool use_relative_neighborhood_graph =
        false;                              // --relative-neighborhood-graph
    bool use_geodesic_image_prior = false;  // --gp-geodesic-image-prior
    bool use_geometric_spring = false;      // --geometric-spring
    // --uncertainty-aware-projection: remove the tangent component of the
    // band force in the surrogate's Sigma^{-1} metric (UA-NEB).
    bool uncertainty_aware_projection = false;
    gpr::neb::AcquisitionType acquisition =
        gpr::neb::AcquisitionType::TPE;  // --acquisition
    bool use_three_phase_picker = true;  // --no-three-phase-picker
    bool seed_full_chain = false;        // --seed-full-chain
    int evals_per_iter = 1;              // --oie-evals
    unsigned int seed = 42;              // --seed
    std::string secant_hessian_method = "bofill";
    bool secant_hessian_consistency = false;
    bool secant_quadratic_mean = false;
    bool secant_seed_curvature = false;
    double secant_consistency_tolerance = 0.25;
    double secant_fd_step = 1.0e-3;
    const char* output = "gpr_neb_out.h5";  // --output
    const char* con_output = nullptr;       // --write-con neb.con (multi-
                                            // frame readcon spec-v3 path
                                            // with per-image energy +
                                            // neb_band/neb_bead metadata)
    // --trace-band-history: record a per-outer band trace (energies, per-image
    // posterior energy variance, hyperparameters) into the h5 /trace group and,
    // when --write-con is also given, into the spec-v3 trace file. Off by
    // default (Trace.bandHistory = false in the unified schema).
    bool trace_band_history = false;         // --trace-band-history
    bool full_h5 = false;                    // --full-h5
    bool gp_trace = true;                    // --gp-trace
    const char* trace_con_output = nullptr;  // --trace-con neb_trace.con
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
    int cpmd_scf_max_iter = 400;         // --cpmd-scf-max-iter
    double cpmd_scf_convergence = 1e-5;  // --cpmd-scf-convergence
    int cp2k_max_scf = 30;               // --cp2k-max-scf
    double cp2k_eps_scf = 1e-9;          // --cp2k-eps-scf
    std::string lammps_params;           // --lammps-params FILE
    int uma_spin = 1;                    // --uma-spin (multiplicity)
    int mopac_charge = 0;                // --mopac-charge
    int mopac_spin = 0;                  // --mopac-spin (OpenMOPAC excitations)
    int mopac_model = 4;                 // --mopac-model (4 = AM1)
    long metatomic_rotations = 0;  // --metatomic-rotations N (SO(3) averaging)
    // --metatomic-lebedev N: opt-in Lebedev-Laikov node set (6, 14, or 26)
    // for SO(3) averaging. 0 keeps the rotation-count path unchanged.
    int metatomic_lebedev = 0;
    // --oracle-ira-align: rigid IRA frame immediately before each oracle
    // energy evaluation. Default off, so a rotated geometry is evaluated
    // as given.
    bool oracle_ira_align = false;
    bool metatomic_so3_probe = false;      // --metatomic-so3-probe true|false
    bool metatomic_deterministic = false;  // --metatomic-deterministic bool
    MetatomicSO3Policy metatomic_so3_policy =
        MetatomicSO3Policy::Adaptive;  // --metatomic-so3-policy
    // --max-wall-seconds S: one absolute budget shared by the search,
    // oracle calls, refinements and certificates. An unconverged attempt
    // may restart only while that same budget remains. 0 disables.
    double max_wall_seconds = 0.0;
    // Certificate-driven band refinement. A converged band whose CI-adjacent
    // perpendicular true force exceeds --band-certificate-force-scale is
    // under-resolved at the ridge and is searched again at double the image
    // count, up to --band-refinements times. --first-attempt-wall-seconds caps
    // the coarsest attempt so a band that grinds without converging yields to
    // refinement instead of spending the whole cell.
    int band_refinements = 0;  // --band-refinements
    double band_certificate_force_scale =
        gpr::neb::GPNEBConfig{}.band_certificate_force_scale;
    bool gp_manifold_chart = false;  // --gp-manifold-chart
    bool gp_nonperiodic = false;
    bool gp_seed_con_forces = false;
    bool remove_molecular_rigid_motion = false;  // --molecular-rigid-motion
    double gp_frozen_activation_distance =
        0.0;  // --gp-frozen-activation-distance
    int nn_frozen = 0;
    bool nn_auto = true;
    bool evict_frozen = false;
    bool gp_active_posterior = false;
    bool gp_environment_residuals = false;
    std::string gp_metric_kernel = "off";  // --gp-metric-kernel
    bool gp_metric_kernel_only = false;    // --gp-metric-kernel-only
    bool gp_atomic_environments = false;
    bool gp_additive_pair_residuals = false;  // --gp-additive-pair-residuals
    std::string gp_prior_mean_statistic = "mean";  // --gp-prior-mean-statistic
    double gp_pair_cutoff = 0.0;
    double gp_pair_cutoff_width = 0.0;
    double saddle_polish_force = 0.0;  // --saddle-polish-force
    bool ci_index_certificate = gpr::neb::GPNEBConfig{}.ci_index_certificate;
    // --force-stop-certificate: certify the stopped climbing image with a
    // Cartesian stencil. Off unless asked; --oracle-stencil asks for it.
    bool force_stop_certificate =
        gpr::neb::GPNEBConfig{}.force_stop_certificate;
    bool band_midpoint_certificate =
        gpr::neb::GPNEBConfig{}.band_midpoint_certificate;
    bool hold_refined_spacing = true;  // --neb-hold-refined-spacing
    bool band_leak_bound = false;      // --band-leak-bound
    // --irc-certificate. On by default. Off skips the walk and prints
    // ball=skipped graph=skipped so the process can exit at convergence.
    bool irc_certificate = true;
    // --irc-saddle-hessian. measured builds the Cartesian stencil.
    // model uses the fitted mean Hessian when that stencil was not stored.
    std::string irc_saddle_hessian = "measured";
    std::string vibrational_stencil = "full";
    bool gp_reactive_types = true;            // --gp-reactive-types
    int saddle_polish_max_steps = 8;          // --saddle-polish-max-steps
    double first_attempt_wall_seconds = 0.0;  // --first-attempt-wall-seconds
    // --metatomic-uncertainty thr (eV). Any value > 0 requests the model's
    // own per-atom energy_uncertainty head (silently disabled when the model
    // lacks that output); the reported mean feeds the oracle noise RMS used
    // by model-noise-floor certification. Default on: the signal comes from
    // the model itself, not from this gate value.
    double metatomic_uncertainty = 1.0;

    // ---- Mirror of gprd CLI (main.cpp lines 234-298, 387-441) ----------
    // The gprn binary forwards each of these onto the GP-OIE GPNEBConfig
    // so the bench downstream can flip between MAP / LAPLACE_SLICE /
    // PSIS-Laplace / INLA-Delta / RFF arms via the same flag spelling
    // it uses with gprd.
    const char* uncertainty_mode = nullptr;      // --uncertainty-mode
    std::string variance_convention = "latent";  // --gp-variance-convention
    bool stable_posterior_variance = false;      // --stable-posterior-variance
    const char* hyperparameter_mode = nullptr;   // --hyperparameter-mode
    const char* rgsaddle_library = nullptr;      // --rgsaddle-library
    const char* index_test = nullptr;            // --index-test dimer|lanczos
    bool rgsaddle_refine = false;                // --rgsaddle-refine
    bool sella_min = false;                      // --sella-min
    const char* hyperparameter_objective =
        nullptr;                          // --hyperparameter-objective
    bool use_psis_laplace = false;        // --use-psis-laplace
    bool use_psis_deterministic = true;   // --use-psis-deterministic
    bool use_delta_method = false;        // --use-delta-method
    int rff_features = 0;                 // --rff-features ( -1 = auto )
    double rff_force_tol_fraction = 0.0;  // --rff-force-tol-fraction
    bool gp_local_tier = false;           // --gp-local-tier
    bool use_hssvd_solver = true;         // --gp-hssvd
    bool use_hssvd_objective_contractions =
        true;  // --gp-hssvd-objective-contractions
    // Spectrum-rank truncation: the fixture kernel carries 99.9
    // percent of its energy in rank 40 of 215, so chopping the
    // dual basis at 1e-6 keeps trajectories bit-identical while
    // cutting the per-fit eigendecomposition (~10 percent wall).
    double hssvd_dual_chop_tol = 1e-6;     // --gp-hssvd-dual-chop-tol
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
        0;                        // --gp-hssvd-local-posterior-active-set-size
    int per_image_min_train = 3;  // --neb-per-image-min-train
    int per_image_knn = 10;       // --neb-per-image-knn
    bool disable_output_norm = false;       // --gp-no-output-norm
    bool output_scale_floor = false;        // --gp-output-scale-floor
    bool use_zbl_prior_mean = false;        // --gp-zbl-prior-mean
    bool use_rigid_null_deflation = false;  // --gp-rigid-null-deflation
    bool use_ff_prior_mean = false;         // --gp-ff-prior-mean
    bool gp_learn_noise = false;            // --gp-learn-noise (NLML only)
    double gp_robust_nu = 0.0;              // --gp-robust-nu (0 = Gaussian)
    bool gp_fit_step_stop = true;           // --gp-fit-step-stop
    bool gp_virtual_obs = false;            // --gp-virtual-obs
    double gp_virtual_obs_noise = 0.04;     // --gp-virtual-obs-noise
    bool gp_drift_budget = true;            // --gp-drift-budget
    bool gp_channel_survey = false;         // --gp-channel-survey
    bool gp_geodesic_prior = false;         // --gp-geodesic-prior
    bool gp_chem_hyper = false;             // --gp-chem-hyper
    bool gp_adaptive_prune = true;          // --gp-adaptive-prune
    // --gp-observation-archive off|auto|<dir>. auto derives a
    // readcon-db corpus directory beside --output.
    std::string gp_observation_archive = "auto";
    std::string gp_init;
    std::string restart;
    int gp_adaptive_prune_growth = 5;        // --gp-adaptive-prune-growth
    int gp_adaptive_prune_max = 0;           // --gp-adaptive-prune-max
    bool gp_resolution_dedup = true;         // --gp-resolution-dedup
    bool gp_endpoint_symmetry = false;       // --gp-endpoint-symmetry
    int gp_refit_cadence = 5;                // --gp-refit-cadence
    bool gp_outer_budget_per_image = false;  // --gp-outer-budget-per-image
    double gp_variance_spread_factor = 0.0;  // --gp-variance-spread-factor
    // --gp-model-profile chemgp|gprd_zbl|extended
    std::string model_profile = "extended";
    int scalapack_block_size = 0;         // --scalapack-block-size
    int scalapack_nprow = 0;              // --scalapack-nprow
    bool profile_predict_mean = false;    // --profile-predict-mean
    bool profile_energy_split = false;    // --profile-energy-split
    bool profile_gradient_split = false;  // --profile-gradient-split
    double theta_shift_skip_tol = 0.0;    // --theta-shift-skip-tol
    bool theta_shift_skip_auto = false;   // --theta-shift-skip-auto
    int gp_fps_history = 10;              // --gp-fps-history (0 = all rows)
    bool gp_map_warm_start = false;       // --gp-map-warm-start
    bool gp_anneal_stage = false;         // --gp-anneal-stage
    int gp_anneal_budget = 0;             // --gp-anneal-budget (0 = last fit's)
    int gp_anneal_replicas = 4;           // --gp-anneal-replicas
    int gp_anneal_every = 0;              // --gp-anneal-every (0 = on evidence)
    int gp_variance_subset = 0;           // --gp-variance-subset (0 = full)
    double ci_stencil_step =
        gpr::optim::defaultStencilStep();  // --ci-stencil-step
    double gp_opt_tol = 1e-3;              // --gp-opt-tol (SCG func+sol)
    int gp_report_level = 0;               // --gp-report-level (0 quiet,
                                           // 1 warnings, 2 fit summaries,
                                           // 3 deep internals)
    std::string trust_metric = "emd";      // --trust-metric
    // Fixed-EMD certificate by default. The library default agrees; this CLI
    // default is the one that reaches the config.
    bool use_adaptive_trust = false;     // --use-adaptive-trust
    bool rho_trust = false;              // --rho-trust (CGT agreement radius)
    double trust_radius = 0.5;           // --trust-radius
    double trust_adaptive_A = 1.3;       // --trust-adaptive-A
    double trust_adaptive_floor = 0.25;  // --trust-adaptive-floor
    double trust_t_min = 0.15;           // --trust-t-min
    // Off by default; the trust certificate and absolute variance gate carry
    // the extrapolation guard.
    double inner_unc_relative = 0.0;  // --inner-unc-relative
    double unc_convergence = -1.0;    // --unc-convergence (<0 keeps
                                      // the engine default)
    bool restricted_variance_acquisition =
        false;                     // --restricted-variance-acquisition (qog0)
    double ucb_kappa = -1.0;       // --ucb-kappa (<0 default)
    int use_triplet = -1;          // --use-triplet (-1 default)
    int dimer_use_global_gp = -1;  // --dimer-use-global-gp
    int dimer_analytic_curvature = -1;  // --dimer-analytic-curvature
    int hutch_num_probes = -1;          // --gp-hutch-probes (<0 default)
    double inner_conv_tol = -1.0;       // --inner-conv-tol (<0 default)
    double gp_tol_divisor = -1.0;       // --gp-tol-divisor (<0 default)
    int num_bigiter_initparam = -1;     // --num-bigiter-initparam
    double trust_delta_explore = 0.35;  // --trust-delta-explore
    int trust_half_life = 50;           // --trust-half-life
    double trust_ratio_at_limit = 0.4;  // --trust-ratio-at-limit
    bool use_prune = false;             // deprecated compatibility field
    double variance_accept_tau = 0.0;   // --variance-accept-tau
    double variance_accept_tau_relative =
        -1.0;                               // --variance-accept-tau-relative
                                            // (Sentinel < 0 = leave the
                                            // OCINEBConfig default; >= 0
                                            // overrides the dimer's
                                            // relative variance gate.)
    double mmf_imspe_soft_threshold = 0.0;  // --mmf-imspe-soft-threshold
    double imspe_refit_skip_relative_tol =
        0.0;  // --imspe-refit-skip-relative-tol
    // Scale-free trust region + GP conditioning knobs (replace the former
    // GPR_SCALEFREE_TRUST / GPR_SCALEFREE_TAU / GPR_LS_PRIOR /
    // GPR_PRINCIPLED_NUGGET / GPR_KAPPA_MAX env toggles). No env vars.
    bool scalefree_trust =
        false;  // --scalefree-trust (off: image-count invariant)
    double scalefree_tau = 0.5;             // --scalefree-tau
    bool ls_prior = true;                   // --ls-prior (default on; Karvonen)
    bool lognormal_magn_prior = false;      // --gp-lognormal-magn-prior
    bool ls_seed_chemical_floor = false;    // --gp-ls-seed-chemical-floor
    bool principled_nugget = true;          // --principled-nugget (Marchildon)
    bool subset_failure_escalation = true;  // --gp-subset-failure-escalation
    double gp_initial_log_move = 1.0;       // --gp-initial-log-move
    bool gp_initial_log_move_session = true;  // --gp-initial-log-move-scope
    bool skip_unchanged_subset_fit = false;   // --gp-skip-unchanged-subset-fit
    bool evidence_refit_trigger = false;      // --gp-evidence-refit-trigger
    double kappa_max = 0.0;                   // --kappa-max
    std::string nwchem_basis = "sto-3g";      // --nwchem-basis
    std::string nwchem_theory = "scf";        // --nwchem-theory
    std::string nwchem_scf_type = "rhf";      // --nwchem-scf-type
    std::string nwchem_dft_xc;                // --nwchem-dft-xc
    double nwchem_dft_energy_convergence =
        0.0;                      // --nwchem-dft-energy-convergence
    int nwchem_charge = 0;        // --nwchem-charge
    int nwchem_multiplicity = 1;  // --nwchem-multiplicity
    // --dump-cli-args: print every CliArgs field as a sorted key=value
    // listing, then exit 0. Parity harness for the argum CLI port: the
    // listing must be byte-identical before and after the parser rewrite.
    bool dump_cli_args = false;  // --dump-cli-args
    bool no_cite = false;        // --no-cite
    bool quiet = false;          // --quiet (GPNEBConfig::verbose = false)
    bool verbose = true;         // --verbose (default; cancels --quiet)
    // ---- Tracking (MLflow) ----
    std::string mlflow_store;         // --mlflow-store DIR (file store)
    std::string mlflow_tracking_uri;  // --mlflow-tracking-uri http://host:port
    std::string mlflow_experiment;    // --mlflow-experiment NAME
    std::string mlflow_run_name;      // --mlflow-run-name NAME
    std::vector<std::string>
        mlflow_tags;  // --mlflow-tag KEY=VALUE (repeatable)
    double mlflow_timeout_seconds = 10.0;  // --mlflow-timeout-seconds
};

struct NwchemPotentialConfig {
    std::string basis;
    std::string theory;
    std::string scf_type;
    std::string dft_xc;
    double dft_energy_convergence = 0.0;
    int charge = 0;
    int multiplicity = 1;
};

NwchemPotentialConfig makeNwchemPotentialConfig(const CliArgs& cli)
{
    NwchemPotentialConfig config;
    config.basis = cli.nwchem_basis;
    config.theory = cli.nwchem_theory;
    config.scf_type = cli.nwchem_scf_type;
    config.dft_xc = cli.nwchem_dft_xc;
    config.dft_energy_convergence = cli.nwchem_dft_energy_convergence;
    config.charge = cli.nwchem_charge;
    config.multiplicity = cli.nwchem_multiplicity;
    return config;
}

#ifdef GPRN_HAS_RGPOT_NWCHEM
// Mirrors gprd: libnwchemc treats scfType as XC for DFT when it is not
// rhf/uhf/rohf; open shell is multiplicity. Prefer a raw dft inputBlocks
// stanza so XC + iterations 200 + odft actually reach the engine.
void populateNwchemParams(::NWChemParams::Builder params,
                          const NwchemPotentialConfig& config)
{
    std::string theory = config.theory;
    std::string scf_type = config.scf_type;
    std::string xc = config.dft_xc;
    const auto is_dft = [](const std::string& t) {
        return t == "dft" || t == "sodft" || t == "b3lyp" || t == "blyp" ||
               t == "pbe0" || t == "pbe" || t == "hf" || t == "svwn";
    };
    const auto is_hf_scf = [](const std::string& s) {
        return s == "rhf" || s == "uhf" || s == "rohf" || s.empty();
    };
    if (is_dft(theory) && !xc.empty() && is_hf_scf(scf_type)) {
        scf_type = xc;
    } else if (is_dft(theory) && xc.empty() && !is_hf_scf(scf_type)) {
        xc = scf_type;
    } else if (!is_dft(theory) && theory == "scf" && !xc.empty()) {
        theory = "dft";
        if (is_hf_scf(scf_type)) scf_type = xc;
    }

    params.setBasis(config.basis);
    params.setTheory(theory);
    params.setScfType(scf_type);
    params.setCharge(config.charge);
    params.setMultiplicity(config.multiplicity);

    if (theory == "dft" || theory == "sodft" || !xc.empty()) {
        const std::string xc_out =
            !xc.empty()
                ? xc
                : (!is_hf_scf(scf_type) ? scf_type : std::string("b3lyp"));
        std::string block = "dft\n  xc " + xc_out + "\n  iterations 200\n";
        if (config.multiplicity > 1) block += "  odft\n";
        if (config.dft_energy_convergence > 0.0) {
            block += "  convergence energy " +
                     std::to_string(config.dft_energy_convergence) + "\n";
        }
        block += "end\n";
        auto blocks = params.initInputBlocks(1);
        blocks.set(0, block);
    }
}
#endif

// ---- --help: grouped flag listing ------------------------------------
//
// All GP-related options present as ONE coherent "GP model" section:
// every --gp-* flag plus the GP-adjacent knobs that pick the acquisition
// function, the uncertainty/hyperparameter modes, the trust metric, and
// the training-chain seeding policy. Every other flag is grouped per
// docs/cli_reference.md. This table is the source of truth for the generated
// reference; keep descriptions tied to code or to a recorded external source.
struct FlagDoc {
    const char* group;
    const char* spec;
    const char* desc;
};

constexpr FlagDoc kFlagDocs[] = {
    // -- NEB core --------------------------------------------------
    {"NEB core", "--reactant <r.con>",
     "Reactant endpoint geometry (required)."},
    {"NEB core", "--product <p.con>", "Product endpoint geometry (required)."},
    {"NEB core", "--config <run.toml|params.bin>",
     "TOML supplies defaults overridden by explicit CLI options. Binary Cap'n "
     "Proto overrides NEB/MMF controls; run paths and GP selections stay on "
     "the CLI. Requires use_capnp=true."},
    {"NEB core", "--nimages N",
     "Number of intermediate NEB images (excluding endpoints). "
     "Default 8 (builds 10 images: 8 interior + 2 endpoints)."},
    {"NEB core", "--nebmode <mode>",
     "One of standard, oie, aie, gp_aie, gp_oie, gp_local. Default gp_oie. "
     "gp_local relaxes the band on a pair-additive spline baseline of the "
     "whole system plus a Cartesian GP residual over the atoms that carry "
     "the endpoint motion, and measures the worst image each round "
     "(--gp-local-batch sets how many). Unknown values exit with an error."},
    {"NEB core", "--climbing-image <bool>",
     "Enable the climbing-image variant. Default true."},
    {"NEB core", "--climbing-image-converged-only <bool>",
     "Once the climbing image is active, test convergence on its NEB force "
     "alone, as eOn does. False requires the maximum NEB force over the "
     "whole band to meet the tolerance. Default true."},
    {"NEB core", "--ci-activation-tol <eV/A>",
     "Absolute force tolerance that arms CI activation (eOn ci_after). "
     "Default 0.5."},
    {"NEB core", "--ci-activation-factor <f>",
     "Relative force factor that arms CI activation (eOn ci_after_rel). "
     "Default 0.8."},
    {"NEB core", "--converged-force <eV/A>",
     "Force convergence criterion for the whole band. Default 0.05."},
    {"NEB core", "--convergence-force-norm <norm>",
     "Force norm: auto, l2, linf or max_force_on_atom. Default auto keeps "
     "the atomic saddle and Euclidean whole-band criteria."},
    {"NEB core", "--max-iterations N",
     "Maximum outer NEB iterations; 0 builds the initial band without "
     "relaxation and exits 0. Default 200."},
    {"NEB core", "--spring-constant <k_max>",
     "NEB spring constant ceiling. Default 5.0 (eOn)."},
    {"NEB core", "--spring-constant-min <k_min>",
     "Spring constant floor for the variable-spring taper; negative "
     "derives 0.1*k_max. Default -1."},
    {"NEB core", "--neb-max-inner-iter N",
     "Cap on inner GP relaxation steps per outer iteration; nonpositive "
     "uses condition-driven relaxation. Default 0."},
    {"NEB core", "--neb-reparam-period N",
     "Reparameterization period (compatibility knob). Default 0."},
    {"NEB core", "--neb-reparam-tol <tol>",
     "Reparameterization tolerance (compatibility knob). Default -1."},
    {"NEB core", "--neb-eon-inner-mode <bool>",
     "Use the eOn-style inner relaxation loop. Default false."},
    {"NEB core", "--geometric-spring <bool>",
     "Use geometric (arc-length aware) spring forces instead of the "
     "plain NEB spring. Default false."},
    {"NEB core", "--uncertainty-aware-projection <bool>",
     "UA-NEB: remove the tangent component of the band force in the "
     "surrogate's Sigma^-1 force-variance metric instead of the "
     "Euclidean one. Default false."},
    {"NEB core", "--kernel-support-freezes-band <bool>",
     "Stop the whole band when any image is outside kernel support. "
     "Default true. False holds the blocked image and keeps relaxing the "
     "images still inside support; the band still stops when every interior "
     "image is blocked."},
    {"NEB core", "--oie-fixed-point-measured-step <bool>",
     "OIE fixed-point iteration uses the measured step rather than the "
     "predicted one. Default true."},
    {"NEB core", "--oie-fixed-point-reparam <bool>",
     "Reparameterize inside the OIE fixed-point loop. Default true."},
    {"NEB core", "--oie-hook-reparam <bool>",
     "Reparameterize at the OIE hook point. Default true."},
    // -- Path initialization ----------------------------------------
    {"Path initialization", "--idpp <bool>",
     "Seed the initial band with image-dependent pair potential (IDPP) "
     "relaxation. Default false, which leaves the linear interpolation. "
     "With --idpp true and no --sidpp, the sequential variant is used."},
    {"Path initialization", "--sidpp <bool>",
     "Sequential IDPP seeding (eOn default). --sidpp true selects it on "
     "its own; --sidpp false with --idpp true selects classic IDPP."},
    {"Path initialization", "--sidpp-alpha <a>",
     "SIDPP step-size parameter. Default 0.33."},
    {"Path initialization", "--sidpp-geodesic <bool>",
     "Use inverse-distance geodesic interpolation for SIDPP instead of "
     "Cartesian. true selects geodesic SIDPP on its own. Default false."},
    {"Path initialization", "--geodesic-retraction <bool>",
     "With a geodesic path, retract every band step in the image's "
     "internal coordinates (true) or take the Cartesian step (false). "
     "Default false."},
    {"Path initialization", "--neb-hold-refined-spacing <bool>",
     "A refined band attempt holds the chord-leak equidistribution spacing "
     "through spring rest lengths; false relaxes the resampled band under "
     "the plain springs. Default true."},
    {"Path initialization", "--relative-neighborhood-graph <bool>",
     "Build the shared internal-coordinate set from Toussaint RNG "
     "graphs instead of Gabriel graphs. Default false."},
    {"Path initialization", "--gp-geodesic-image-prior <bool>",
     "Add the soft geodesic heat-kernel prior term to image placement. "
     "Default false."},
    {"Path initialization", "--endpoint-assign <bool>",
     "Align the product onto the reactant frame via Kabsch+Hungarian "
     "before interpolation, only when the match preserves atom "
     "identity. Default true."},
    {"Path initialization", "--endpoint-assign-kmax <k>",
     "libira km_factor used only by --midrun-realign. Default 1.8."},
    {"Path initialization", "--midrun-realign <bool>",
     "IRA-align each image onto its predecessor at the reparam cadence; "
     "GP-transparent. Default false."},
    {"Path initialization", "--seed <N>", "RNG seed. Default 42."},
    {"Runtime", "--linalg-threads <N>",
     "Dense linear-algebra threads (Eigen, OpenBLAS, OpenMP). Default 1."},
    {"Runtime", "--linalg-mode <reproducible|library>",
     "Distributed factorization: reproducible runs the tile-ordered kernels "
     "(same bits at every rank and thread count), library calls the "
     "ScaLAPACK/SLATE routines. The HS-SVD kernel eigensolve runs Eigen's "
     "self-adjoint solver on the host in both modes. Library mode uses "
     "cuSOLVER at one rank when a GPU is present, and ScaLAPACK pdsyev from "
     "order 1 across ranks when unconstrained reductions are enabled. "
     "In-process Eigen and BLAS products remain single-threaded in both "
     "modes. Default reproducible."},
    {"Runtime", "--oracle-batch-chunk <K>",
     "Oracle points per batch chunk shared out over the MPI ranks: 0 "
     "evaluates every point a rank owns in one call, K cuts a step into "
     "contiguous chunks of K. Default 0."},
    {"Runtime", "--kernel-threads <N>",
     "Independent kernel-block threads per MPI rank. Requires linalg-threads "
     "1. Default 1."},
    {"Runtime", "--environment-gpu-library <PATH>",
     "stdpar GPU library for environment GP fitting and prediction."},
    {"Runtime", "--training-product-library <PATH|scheme2:ENGINE>",
     "Scheme II product for training matrices: a GPU library path, or "
     "scheme2:fp64 / scheme2:int8 for the CPU engines (options :moduli=N "
     ":bits=B :provider=mkl|onednn|builtin :library=PATH). With --linalg-mode "
     "reproducible the distributed tile factorization and solves take their "
     "products from the CPU engine."},
    // -- L-BFGS inner relaxation --------------------------------------
    {"Trust / certificates", "--ci-index-certificate <bool>",
     "Additional true-PES first-order-saddle certificate on the converged "
     "climbing image. Measure the lowest curvatures and leave a higher-index "
     "stationary point along its offending mode. Default false."},
    {"Trust / certificates", "--force-stop-certificate <bool>",
     "Certify the stopped climbing image: once its true force is under "
     "tolerance, measure one Cartesian stencil, accept a first-order saddle "
     "and leave a higher-order point along its extra negative mode. With "
     "false the search returns at the force stop and the index is a separate "
     "validation. Default false; --oracle-stencil implies true."},
    {"Trust / certificates", "--vibrational-stencil <full|vibrational>",
     "Coordinates a true-oracle Hessian stencil displaces. full (default) "
     "measures every Cartesian coordinate, and the resolution includes the "
     "rigid columns. vibrational displaces only the vibrational directions "
     "and can call a borderline mode resolved where full calls it unresolved. "
     "TOML: [band] vibrational_stencil."},
    {"Trust / certificates", "--band-midpoint-certificate <bool>",
     "Additional path-resolution certificate: relax segment midpoints and "
     "measure suspected ridges above the climbing image. Default false."},
    {"Trust / certificates", "--band-leak-bound <bool>",
     "Require the measured chord-discretization leak to meet the force "
     "tolerance. Default false."},
    {"Trust / certificates", "--irc-certificate <bool>",
     "Walk both ways from the converged saddle and compare the ends with "
     "the reactant and the product. Default on. Off prints "
     "ball=skipped graph=skipped and does not run the walk."},
    {"Trust / certificates", "--irc-saddle-hessian <measured|model>",
     "Saddle step of the IRC certificate. measured (default) builds the "
     "Cartesian central-difference Hessian; on a cell whose search did not "
     "store that stencil it reports the vibrational index, including "
     "first_order. model uses the fitted mean Hessian for the direction, "
     "keeps it only when the true force says it is downhill, and labels "
     "the index as not measured. TOML: [band] irc_saddle_hessian."},
    {"L-BFGS inner relaxation", "--neb-band-engine <kind>",
     "Inner-band stepper: rg-lbfgs (production default), rg-fire "
     "(rgmin FIRE2), rg-saddle "
     "(rgsaddle BandSession on the linked library, ABI minor 71), "
     "rg-saddle-rtr (rgsaddle Riemannian trust region RTR-tCG on the "
     "band, same linked library), rg-saddle-ode12r (rgsaddle ODE12r "
     "adaptive Euler on "
     "the band force, one band evaluation per trial), "
     "rg-saddle-ode12r-exp (ODE12r with the per-image exponential "
     "metric), or internal-lbfgs (parity harness)."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-max-move <A>",
     "Unweighted per-atom Cartesian cap in Angstrom, not a mass-weighted "
     "Matter displacement. Default 0.1."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-memory N",
     "L-BFGS history length. Default 20."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-inverse-curvature <c>",
     "Initial inverse-curvature scale. Default 0.01."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-finite-difference <eps>",
     "Finite-difference step for curvature estimation. Default 1e-6."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-auto-scale <bool>",
     "Auto-scale the initial Hessian approximation. Default true."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-angle-reset <bool>",
     "Reset history on a large angle change between successive "
     "directions. Default true."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-distance-reset <bool>",
     "Reset history on a large step-distance change. Default true."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-history N",
     "Sketched-Hessian history size; 0 uses standard L-BFGS. Default 0."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-seed <N>",
     "RNG seed for the sketched Hessian. Default 1."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-h0-rank N",
     "Sketched H0 rank; 0 uses a scalar H0. Default 0."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-sketch-h0-eps <eps>",
     "Sketched H0 regularization. Default 1e-3."},
    {"L-BFGS inner relaxation", "--neb-lbfgs-newton-agreement <eV/A>",
     "Force residual above which a 1/kappa step undershoots the Newton "
     "step and the configured band trust is kept. Default 2.0."},
    // -- OCINEB / MMF burst -------------------------------------------
    {"OCINEB / MMF burst", "--use-mmf <bool>",
     "Enable the OCINEB dimer-burst controller on the CI image. Default "
     "false."},
    {"OCINEB / MMF burst", "--mmf-handoff-policy <policy>",
     "Dimer handoff: auto, adaptive, or gp-band-fallback. Adaptive follows "
     "the force and posterior certificates; gp-band-fallback also requires "
     "a trap or information exhaustion for the first refinement. Default "
     "auto selects gp-band-fallback for GP bands and adaptive otherwise."},
    {"OCINEB / MMF burst", "--rg-minmode-dimer <bool>",
     "RgMinMode Dimer (Jónsson/Heyden) for the climbing-image burst. "
     "Default false keeps AtomicDimer."},
    {"OCINEB / MMF burst", "--mmf-trigger-force <eV/A>",
     "Force threshold that triggers a burst; 0 disables the trigger. "
     "Default 0."},
    {"OCINEB / MMF burst", "--mmf-trigger-factor <f>",
     "Relative trigger factor (lambda_rel). Default 0.31."},
    {"OCINEB / MMF burst", "--mmf-max-steps N",
     "Max dimer steps per burst; 0 uses condition-driven stopping. "
     "Default 0."},
    {"OCINEB / MMF burst", "--mmf-angle-tol <cos>",
     "Alignment cosine tolerance for the dimer rotation. Default 0.85."},
    {"OCINEB / MMF burst", "--mmf-max-phases N",
     "Max burst phases; 0 uses condition-driven stopping. Default 0."},
    {"OCINEB / MMF burst", "--mmf-max-inner-iter N",
     "Max dimer inner iterations per phase. Default 0."},
    {"OCINEB / MMF burst", "--dimer-kappa-beta LENGTH",
     "Basin constrained dimer switching length; 0 disables, paper uses 5 A"},
    {"OCINEB / MMF burst", "--mmf-max-rot-iter N",
     "Max dimer rotation iterations. Default 10."},
    {"OCINEB / MMF burst", "--mmf-eval-image1 <bool>",
     "Evaluate image 1 during the burst. Default true."},
    {"OCINEB / MMF burst", "--mmf-perturb <A>",
     "Perturbation distance along the dimer mode. Default 0.05."},
    {"OCINEB / MMF burst", "--mmf-keep-improving <bool>",
     "Keep a partial burst result when force still drops instead of "
     "discarding it. Default true."},
    {"OCINEB / MMF burst", "--mmf-imspe-soft-threshold <t>",
     "Soft IMSPE threshold gating the burst. Default 0."},
    // -- Acquisition / OIE ---------------------------------------------
    {"Acquisition / OIE", "--three-phase-picker <bool>",
     "Use the three-phase acquisition picker. Default true."},
    {"Acquisition / OIE", "--no-three-phase-picker",
     "Force --three-phase-picker off without taking a value."},
    {"Acquisition / OIE", "--restricted-variance-acquisition <bool>",
     "Oracle an interior image whose proposed-position energy variance "
     "exceeds the fitted likelihood noise s^2. Default false."},
    {"Acquisition / OIE", "--oie-evals N",
     "Oracle evaluations requested per OIE iteration. Default 1."},
    {"Acquisition / OIE", "--use-psis-laplace <bool>",
     "Use Pareto-smoothed importance sampling for the Laplace "
     "posterior. Default false."},
    {"Acquisition / OIE", "--use-psis-deterministic <bool>",
     "Use deterministic PSIS resampling. Default true."},
    {"Acquisition / OIE", "--use-delta-method <bool>",
     "Use the delta-method correction for the Laplace posterior. "
     "Default false."},
    {"Acquisition / OIE", "--rff-features N",
     "Random Fourier Features count; 0 disables the RFF model; auto "
     "selects the count by held-out validation against the exact GP. "
     "Default 0."},
    {"Acquisition / OIE", "--rff-force-tol-fraction <fraction>",
     "Fraction of the 0.0514221 eV/A force tolerance allowed as "
     "random-feature force error. 0 derives it from the gradient noise "
     "so the error cannot move a converged decision. Default 0."},
    {"GP model", "--gp-local-tier <bool>",
     "Run the per-image local tier under the classic joint profiles: each "
     "interior image predicts from its own model of its k nearest rows, and "
     "the global model is promoted to a prior-mean-aware random-feature "
     "regulariser once every interior image is local, so the exact global "
     "model stops growing with the training set. Default false."},
    // -- GP model (unified: every --gp-* flag plus the GP-adjacent
    //    acquisition / uncertainty / hyperparameter / trust / seeding
    //    knobs, so the GP configuration story reads as one section) ---
    {"GP model", "--acquisition <name>",
     "One of ucb, imspe, ei, max_variance, max_force, thompson, "
     "priorityCascade "
     "(or priority_cascade), tpe, psbax. Default tpe. Unknown values "
     "exit with an error."},
    {"GP model", "--predict-sum <compensated|scheme1|scheme2|kernel_float>",
     "Predict product. compensated sums each TwoProductFMA expansion and "
     "rounds once, and is the default. scheme1 is Ozaki Scheme I, scheme2 is "
     "Ozaki Scheme II, and kernel_float is the Scheme II product formed with "
     "kernel_float vectors."},
    {"GP model", "--gp-variance-convention <latent|predictive>",
     "Reported posterior variance: latent (nugget-free, every backend agrees) "
     "or "
     "predictive (classic get_variance.m, nugget included). Default latent."},
    {"GP model", "--stable-posterior-variance",
     "Use cancellation-free posterior variances and the local spectral floor. "
     "TOML key uncertainty.stable_posterior_variance. Default false."},
    {"GP model", "--uncertainty-mode <mode>",
     "One of map, laplace, laplace-slice (or laplace_slice), eb, svgd, "
     "bma. Default map when unset. Unknown non-null values exit with an "
     "error."},
    {"GP model", "--hyperparameter-mode <mode>",
     "One of map_lbfgs (or lbfgs, bb), scg, inla. Also accepts "
     "rgmin_scg and rgmin:<method>, where method is "
     "one of lbfgs bfgs sr1 sr2 steepest adam bb fire fire2 dogleg or "
     "an NLCG rule. When the flag is omitted, classic profiles default "
     "to scg and every other profile defaults to rgmin:lbfgs."},
    {"GP model", "--rgsaddle-library <TEXT>",
     "Selects the index test on the linked librgsaddle (ABI minor 71). "
     "A non-empty value is the selection and turns the test on. "
     "RgsaddleClient::load checks the ABI stamp of that linked library. "
     "When the selection is set, the converged saddle is tested for "
     "index 1 by a lowest-mode session on the true surface and the "
     "curvature is reported. An omitted flag leaves the test off. "
     "RGSADDLE_LIBRARY fills the same selection when the flag is "
     "omitted."},
    {"GP model", "--index-test <kind>",
     "Lowest-mode kind for the rgsaddle index test: lanczos or dimer. "
     "dimer is RgMinMode Jónsson/Heyden plane rotation. Default "
     "lanczos."},
    {"GP model", "--rgsaddle-refine <bool>",
     "After the band converges, refine its maximum with a partitioned "
     "rational function optimisation on the true surface (rgsaddle "
     "SellaSaddle, order 1). Runs when the index test is selected. "
     "Its oracle cost "
     "is reported apart from the search. Default false."},
    {"GP model", "--sella-min <bool>",
     "After the index test, settle with rgsaddle SellaMin on the true "
     "surface. Runs when the index test is selected. Default false."},
    {"GP model", "--hyperparameter-objective <mode>",
     "One of loo (or loocv, loo_cv), local-loo (or local_loo), nlml. "
     "Default nlml when unset."},
    {"GP model", "--trust-metric <metric>",
     "One of max1dlog (or max_1d_log), rmsd, emd. Default emd (Earth "
     "Mover's Distance, the production certificate)."},
    {"GP model", "--seed-full-chain <bool>",
     "Seed GP training data from the full initial chain rather than "
     "only the endpoints. Default false."},
    {"GP model", "--secant-hessian-method <bfgs|sr1|bofill>",
     "True-gradient secant update for the band relaxation, the climbing "
     "image and a climbing-image dimer. Default bofill. BFGS is "
     "rgmin_bfgs_hessian_update. The library refuses a pair when y.s or "
     "|s^T B s| is at most the absolute 1e-12 floor (code 9, "
     "RGMIN_HESSIAN_CURVATURE_REFUSED), and that refusal does not move "
     "the reference. A repeated relation can still be accepted "
     "when a pair is already stored, the residual is inside the relative "
     "resolution, and y.s is positive, without calling the library. SR1 "
     "is rgmin_sr1_hessian_update and refuses when |d.s| is at most "
     "1e-12 or below 1e-8 |d| |s| (code 9, "
     "RGMIN_HESSIAN_CURVATURE_REFUSED). Bofill is Powell symmetric "
     "Broyden plus the "
     "symmetric rank-one term through rgsaddle_hessian_bofill and uses "
     "the linked librgsaddle. The summary always prints the secant "
     "counters."},
    {"GP model", "--secant-hessian-consistency <bool>",
     "Compare the band GP's Hessian action with the true-force secant and "
     "buy one force probe on mismatch. Default false."},
    {"GP model", "--secant-quadratic-mean <bool>",
     "Use the secant quadratic as the band GP mean, added to a ZBL or Morse "
     "prior when that prior is on. With more than one intermediate image, "
     "gpNEB turns this mean off and prints \"[secant-quadratic] mean disabled "
     "across band images; consistency and curvature seeds remain enabled\"; "
     "consistency checks and curvature seeds stay as requested. One "
     "intermediate image keeps the requested mean. Default false."},
    {"GP model", "--secant-seed-curvature <bool>",
     "Seed the inner-relaxation scale, the climbing direction and dimer or "
     "P-RFO curvature from true-force secants. Saddle seeds reject bfgs, "
     "which retains only positive curvature and can erase the negative mode. "
     "Default false."},
    {"GP model", "--secant-consistency-tolerance <fraction>",
     "Relative directional mismatch threshold. Default 0.25."},
    {"GP model", "--secant-fd-step <angstrom>",
     "One-sided true-force HVP displacement. Default 0.001."},
    {"GP model", "--no-seed-full-chain",
     "Force --seed-full-chain off without taking a value."},
    {"GP model", "--gp-model-profile <profile>",
     "One of chemgp (or chem_gp, CHEMGP), gprd_zbl (or gprd-zbl, "
     "GPRD_ZBL, zbl), or extended (or EXTENDED). Unknown values exit "
     "with an error. Default extended."},
    {"GP model", "--gp-zbl-prior-mean <bool>",
     "Use the switched ZBL residual prior mean. Default false."},
    {"GP model", "--gp-ff-prior-mean <bool>",
     "Use a Morse force-field prior mean for the GP. Default false."},
    {"GP model", "--gp-population-prior <file>",
     "Population prior table of log length scales per element pair."},
    {"GP model", "--gp-reactive-types <bool>",
     "Give atoms whose covalent bond set differs between reactant and "
     "product their own reactive atom type, so reactive pairs learn their "
     "own length scales. Default true."},
    {"GP model", "--gp-learn-noise <bool>",
     "Learn the likelihood noise as a hyperparameter (NLML objective "
     "only). Default false."},
    {"GP model", "--gp-output-scale-floor <bool>",
     "Floor the output standardization scale at the energy the gradient "
     "data imply, so a near-flat energy target does not amplify the "
     "standardized gradients. Raises a collapsing scale only. Default "
     "false."},
    {"GP model", "--gp-no-output-norm <bool>",
     "Disable output (energy/force target) normalization. Default "
     "false."},
    {"GP model", "--gp-rigid-null-deflation <bool>",
     "Deflate per-geometry rigid-motion nullspace modes from the free-system "
     "kernel before factorization. Incompatible with --principled-nugget true "
     "(pass --principled-nugget false) and rejected on ScaLAPACK builds. "
     "Default false."},
    {"GP model", "--gp-virtual-obs <bool>",
     "Enable conditioning-only virtual observations at internal-trust "
     "clip points. Default false."},
    {"GP model", "--gp-virtual-obs-noise <sigma>",
     "Heteroscedastic noise tag for virtual observations. Default 0.04."},
    {"GP model", "--gp-drift-budget <bool>",
     "Anchored cumulative drift budget in the inner loop; false leaves "
     "the kernel-support bound and per-step certifier as the only "
     "inner trust gates. Default true."},
    {"GP model", "--gp-channel-survey <bool>",
     "Post-convergence surrogate-only survey for competing reaction "
     "channels, reported as [channel-survey] lines. Default false."},
    {"GP model", "--gp-geodesic-prior <bool>",
     "Soft geodesic heat prior over the live band; amplitude "
     "evidence-fitted at each refit, zero optimum falls back to the "
     "atomistic kernel exactly. Default false."},
    {"GP model", "--gp-adaptive-prune <bool>",
     "Drop training observations whose exact block downdate moves neither "
     "the band energy nor a Cartesian force by one likelihood sigma. "
     "Default true."},
    {"GP model", "--gp-observation-archive <off|auto|dir>",
     "Persist every oracle evaluation in a readcon-db corpus. auto "
     "derives a directory beside --output. Default auto. Requires a "
     "readcon-db build; without it gprn exits 2 unless this is off."},
    {"GP model", "--gp-init <file>",
     "Load a trained GP from this gp-state.npz before the search. Its "
     "observations are prior data and are not counted as oracle calls."},
    {"GP model", "--restart <dir>",
     "Load gp-state.npz from a previous gprn directory, or the "
     "gp-state.npz beside a previous output file, and continue from "
     "that GP."},
    {"GP model", "--gp-adaptive-prune-growth <n>",
     "Training-set growth between adaptive-prune passes. Default 5."},
    {"GP model", "--gp-variance-spread-factor <x>",
     "Treat the band posterior as resolved only when its worst image is "
     "within x times its typical image, alongside the absolute variance "
     "bar. The absolute bar is fixed while design density is not, so a "
     "longer band starts denser, has smaller variance everywhere, and clears "
     "the same bar without having learned more. Default 0 disables "
     "the test and keeps the absolute bar alone."},
    {"GP model", "--gp-outer-budget-per-image <bool>",
     "Read --max-iterations as a budget per image rather than per run. The "
     "acquisition oracles about one image per outer iteration, so a band of "
     "n images needs n outers to be covered once; read absolutely the same "
     "number gives a longer band less chance per image, and a setting tuned "
     "at one image count is silently wrong at another. Default false, which "
     "keeps the absolute reading every recorded board was run under."},
    {"GP model", "--gp-refit-cadence <n>",
     "Training-set appends between full hyperparameter refits. The refit "
     "is cubic in the kernel order, so raising this trades hyperparameter "
     "freshness for wall time without dropping any observation. Default 5."},
    {"GP model", "--gp-resolution-dedup <bool>",
     "Admit an acquisition as a training row only when it is farther from "
     "every existing row than the model can resolve, "
     "d = l sqrt(noise/signal)/2, where signal is the physical signal "
     "variance. "
     "The dimer path already bounds itself this way. Costs no information: "
     "every acquisition reaches the observation archive before this decision "
     "and per-image models re-select archived rows, so what is bounded is the "
     "active set the factorisation runs on. Default true."},
    {"GP model", "--gp-endpoint-symmetry <bool>",
     "Train on the symmetry image of every oracle row for a degenerate "
     "rearrangement, whose product is the reactant with like atoms "
     "relabelled and rigidly moved. IRA finds the relabelling; the run "
     "refuses to start when it maps either endpoint farther than "
     "--trust-radius from the other, or when the frame has fixed atoms or "
     "a periodic cell (pass --gp-nonperiodic true for a cluster in a .con "
     "box). Only the OIE and AIE modes accept it. The image row "
     "is exact for a potential invariant under relabelling and rigid "
     "(including improper) motion. Default false."},
    {"GP model", "--gp-adaptive-prune-max <n>",
     "Hard ceiling on training observations, enforced at prune points by "
     "dropping least-influential rows until the count is under it. Default "
     "0, which leaves the set unbounded. The publication command passes "
     "128. The kernel order is this count times (1 + 3 natoms). Rows within "
     "one kernel length of the live band are kept."},
    {"GP model", "--gp-chem-hyper <bool>",
     "Chemistry-constrained factorized hyperparameter refits: pairtype "
     "lengthscale ratios from descriptor spreads, global scale + noise "
     "+ prefactor per refit on a few eigendecompositions. Default "
     "false."},
    {"GP model", "--gp-hssvd <bool>",
     "Use the HS-SVD stable-basis solver. Default true."},
    {"GP model", "--gp-nonperiodic <bool>",
     "Use an isolated molecular GP and band independently of the CON vacuum "
     "box. Exclude molecular rigid rotations in dimer searches. Default "
     "false."},
    {"GP model", "--gp-seed-con-forces <bool>",
     "Seed training from a finite energy and a complete force section "
     "already stored in the input CON. Default false: the oracle evaluates "
     "that geometry, which is what a geometry-only CON does."},
    {"GP model", "--molecular-rigid-motion <bool>",
     "Remove whole-molecule translation and rotation from the tangents, "
     "spring lengths, forces and trial steps of an isolated, fully free "
     "molecular band. Default false."},
    {"GP model", "--gp-frozen-activation-distance <angstrom>",
     "Radius around the moving atoms within which frozen atoms enter the "
     "kernel. Zero keeps the loader default of 5 A."},
    {"GP model", "--gp-local-fraction <f>",
     "gp_local: atoms whose endpoint displacement reaches f times the "
     "largest endpoint displacement carry the path motion and form the "
     "local subspace of the Cartesian GP. Default 0.1."},
    {"GP model", "--gp-local-radius <angstrom>",
     "gp_local: moving atoms within this distance of a selected atom join "
     "the polished set. Default 0 (displacement selection only)."},
    {"GP model", "--gp-local-window <N>",
     "gp_local: retained observations in the local model. Default 16."},
    {"GP model", "--gp-local-trust <angstrom>",
     "gp_local: largest polish displacement per image from the stepped "
     "band, adapted by the measured energy error. Default 0.3."},
    {"GP model", "--gp-local-inner-max <N>",
     "gp_local: quasi-Newton iterations per polish. Default 20."},
    {"GP model", "--gp-local-refit-iters <N>",
     "gp_local: marginal-likelihood iterations of the seed fit; 0 keeps the "
     "data-spacing seed. Default 0."},
    {"GP model", "--gp-local-refit-every <N>",
     "gp_local: rebuild the residual model on the refitted baseline, with "
     "the substrate Hessian, every N outer iterations. Default 4."},
    {"GP model", "--gp-local-noise <sigma>",
     "gp_local: standard deviation of the energy and gradient channels of "
     "the local model. Default 1e-3."},
    {"GP model", "--gp-local-pair-cutoff <angstrom>",
     "gp_local: cutoff of the pair-additive spline baseline fitted to every "
     "measured force; the substrate relaxes on its Hessian. 0 disables it. "
     "Default 9.5."},
    {"GP model", "--gp-local-pair-spacing <angstrom>",
     "gp_local: knot spacing of the baseline radial function in Angstrom. "
     "Default 0 derives it from the force tolerance (0.05 at 0.01 eV/A)."},
    {"GP model", "--gp-local-cycles <N>",
     "gp_local: substrate-step and local-polish cycles per outer iteration. "
     "Default 2."},
    {"GP model", "--gp-local-pair-split <angstrom>",
     "gp_local: baseline pairs beyond this distance are summed once per "
     "round and held as a linear model through its band steps; 0 sums every "
     "pair on every step. Default 7."},
    {"GP model", "--gp-local-pair-tail-refresh <angstrom>",
     "gp_local: atom displacement that also resums the baseline tail inside "
     "a round; 0 resums only at round starts. Default 0."},
    {"GP model", "--gp-local-far-trust <angstrom>",
     "gp_local: trust radius of one substrate step in the far subspace. "
     "Default 0.5."},
    {"GP model", "--gp-local-far-refresh <angstrom>",
     "gp_local: image displacement that refreshes its substrate Hessian. "
     "Default 0.05."},
    {"GP model", "--gp-local-initial-sweep <bool>",
     "gp_local: measure every interior image of the seeded band before the "
     "first relaxation. Default true."},
    {"GP model", "--gp-local-inner-tol <factor>",
     "gp_local: surrogate band force at which a relaxation round stops, as a "
     "fraction of the convergence force. Default 0.5."},
    {"GP model", "--gp-local-batch <N>",
     "gp_local: images measured per relaxation round, the worst unmeasured "
     "ones first. Default 1."},
    {"GP model", "--gp-local-batch-growth <N>",
     "gp_local: rounds per extra image in the batch; 0 keeps the batch "
     "fixed. Default 8."},
    {"GP model", "--gp-local-batch-max <N>",
     "gp_local: largest batch. Default 3."},
    {"GP model", "--gp-local-sweep-images <N>",
     "gp_local: bands with at most N interior images measure all of them "
     "each round. Default 0."},
    {"GP model", "--gp-local-jacobi <bool>",
     "gp_local: scale the local block of the band step by the inverse "
     "diagonal of the baseline Hessian. Default false."},
    {"GP model", "--gp-local-grow-radius <angstrom>",
     "gp_local: neighbour radius of the shell that moves with the local "
     "atoms in the local phase; three stalled relaxation rounds widen it by "
     "the same amount, twice at most. 0 keeps the phase set to the local "
     "atoms. Default 3."},
    {"GP model", "--gp-local-safeguard <bool>",
     "gp_local: halve a band step that raises the largest surrogate force "
     "by more than half. Default true."},
    {"GP model", "--gp-local-keep-memory <bool>",
     "gp_local: keep the band quasi-Newton memory across outer iterations "
     "until the models are refitted. Default true."},
    {"GP model", "--gp-local-phase <bool>",
     "gp_local: once the substrate force of a round is under the round "
     "tolerance, hold the far atoms still and finish the local atoms on the "
     "pairs that touch them alone. Default true."},
    {"GP model", "--gp-local-residual <bool>",
     "gp_local: add the local GP residual on top of the pair baseline. "
     "Default true."},
    {"GP model", "--gp-local-sweep <bool>",
     "gp_local: measure every image after each polish instead of the worst "
     "image only. Default false."},
    {"GP model", "--nn-frozen <N>",
     "Keep N frozen atoms nearest to any moving atom in the band, at least "
     "three that do not lie on one line. Zero seeds the count from the "
     "initial activation radius."},
    {"GP model", "--radius-only",
     "Use monotonic radius activation instead of a radius-seeded nearest "
     "neighbour count."},
    {"GP model", "--evict-frozen",
     "Return frozen atoms outside the activation radius to the inactive set. "
     "An explicit positive --nn-frozen takes precedence."},
    {"GP model", "--gp-pair-cutoff <angstrom>",
     "Compact Sexpat pair features with Vesin cutoff lists. Zero keeps "
     "unbounded inverse distances for a molecule and, in a periodic "
     "cell, cuts at half the shortest lattice-row spacing, past which "
     "the minimum image changes. Default 0."},
    {"GP model", "--gp-pair-cutoff-width <angstrom>",
     "C2 switching-shell width. Zero selects min(1 A, cutoff / 5). "
     "Default 0."},
    {"GP model", "--gp-hssvd-objective-contractions <bool>",
     "Use HS-SVD contractions in the hyperparameter objective. Default "
     "true."},
    {"GP model", "--gp-hssvd-dual-chop-tol <tol>",
     "Spectrum-rank truncation tolerance for the dual HS-SVD basis. "
     "Default 1e-6."},
    {"GP model", "--gp-hssvd-dual-randomized-sketch N",
     "Randomized sketch size for the dual eigendecomposition; 0 "
     "disables sketching. Default 0."},
    {"GP model", "--gp-hssvd-dual-lapack-rrr <bool>",
     "Dual eigendecomposition with the arrowhead border and the value-range "
     "cut. The host solver is Eigen's self-adjoint solver; cuSOLVER is used "
     "at one rank when a GPU is present. The flag name is historical. "
     "Default true."},
    {"GP model", "--gp-hssvd-local-active-set-size N",
     "Local active-set size for per-image HS-SVD; 0 uses the default. "
     "Default 0."},
    {"GP model", "--gp-hssvd-local-posterior-active-set-size N",
     "Local posterior active-set size; 0 uses the default. Default 0."},
    {"GP model", "--neb-per-image-min-train N",
     "Minimum training points before a per-image local GP activates. "
     "Default 3."},
    {"GP model", "--neb-per-image-knn N",
     "Neighbor count for per-image local GP conditioning. Default 10."},
    {"GP model", "--gp-map-warm-start <bool>",
     "Transplant the previous MAP fit's curvature record into the next fit "
     "(taken when it describes the new objective); false opens each fit "
     "afresh at the previous optimum. Default false."},
    {"GP model", "--gp-anneal-stage <bool>",
     "Anneal box-ensemble stage before the local hyperparameter fit"},
    {"GP model", "--gp-anneal-budget N",
     "Work units of the stage (0 = what the last local fit spent)"},
    {"GP model", "--gp-anneal-replicas N", "Chains of the anneal stage (4)"},
    {"GP model", "--gp-anneal-every N",
     "Run the stage on every N-th full fit (0 = on the first and on "
     "evidence against the surrogate)"},
    {"Trust / certificates", "--ci-stencil-step ANGSTROM",
     "Central-difference step of the climbing-image index certificate "
     "(0.01, the validation stencil's)"},
    {"GP model", "--gp-variance-subset N",
     "Posterior variances conditioned on the nearest N training "
     "configurations only (0 = the full solve)"},
    {"GP model", "--gp-fps-history N",
     "Rows the hyperparameter optimizer fits on: the farthest-point subset "
     "of N rows plus the latest points when the training set is larger. "
     "0 fits every row. Default 10 (the canonical gprd value)."},
    {"GP model", "--gp-opt-tol <tol>",
     "SCG function and solution tolerance for hyperparameter "
     "optimization. Default 1e-3."},
    {"GP model", "--theta-shift-skip-tol <tol>",
     "Skip a hyperparameter refit when the shift is below this "
     "tolerance. Default 0."},
    {"GP model", "--theta-shift-skip-auto <bool>",
     "Derive the skip tolerance automatically instead of using "
     "--theta-shift-skip-tol. Default false."},
    {"GP model", "--scalefree-trust <bool>",
     "Enable the scale-free trust region (off keeps behavior "
     "image-count invariant). Default false."},
    {"GP model", "--scalefree-tau <tau>",
     "Scale-free trust region tau parameter. Default 0.5."},
    {"GP model", "--ls-prior <bool>",
     "Two-sided chemistry-centered log-Gaussian length-scale prior "
     "(Karvonen). Default true."},
    {"GP model", "--gp-lognormal-magn-prior <bool>",
     "Log-normal prior on the positive signal variance magnSigma2 "
     "(PriorLogNormal) instead of the half-Student-t or half-Cauchy "
     "magnitude prior. Default false."},
    {"GP model", "--gp-ls-seed-chemical-floor <bool>",
     "Floor each pair type's length-scale seed, MAP anchor, and INLA "
     "box at the covalent descriptor scale 1/r_bond. Default false."},
    {"GP model", "--principled-nugget <bool>",
     "Marchildon-Zingg diagonal nugget. Default true."},
    {"GP model", "--gp-subset-failure-escalation <bool>",
     "Refit on every retained row after a hyperparameter fit on the "
     "farthest-point subset fails to converge. false keeps the subset "
     "estimator and escalates only when its objective is not evaluable. "
     "Default true."},
    {"GP model", "--gp-skip-unchanged-subset-fit <bool>",
     "Skip the hyperparameter fit when an append leaves the fit subset and "
     "theta as the last converged fit left them. Default false."},
    {"GP model", "--gp-evidence-refit-trigger <bool>",
     "Refit on the contradiction evidence accumulated by acquired rows "
     "(one nat) instead of on every row whose posterior spread exceeds the "
     "convergence tolerance. Active-posterior refits only. Default false."},
    {"GP model", "--gp-fit-step-stop <bool>",
     "Under the auto stationarity skip, end each hyperparameter fit when "
     "its step falls below the skip test's scale (tolerance times one plus "
     "the parameter norm). false keeps the optimizers' own tolerances. "
     "Default true."},
    {"GP model", "--gp-robust-nu <nu>",
     "Student-t degrees of freedom of the robust row model: each training "
     "configuration is a Gaussian scale mixture fitted by one EM sweep per "
     "full-data rebuild, so a row the model cannot explain (an oracle wall "
     "or hole, a clashing seed) carries the extra noise its own "
     "leave-one-geometry-out misfit prescribes. 0 keeps the Gaussian "
     "likelihood. Default 0."},
    {"GP model", "--gp-initial-log-move <d>",
     "Largest distance, in log-hyperparameter units, the first step of a "
     "cold rgmin MAP fit may move the parameters; 0 leaves the first step "
     "to the solver. Default 1."},
    {"GP model", "--gp-initial-log-move-scope first-step|session",
     "session lowers the opening step of each line search in a cold "
     "session so its first trial moves at most --gp-initial-log-move; "
     "first-step caps the first step of a cold fit only. Default session."},
    {"GP model", "--kappa-max <k>",
     "Condition-number cap for the kernel matrix under --principled-nugget; "
     "0 (or <=1) selects principledKappaMaxDefault. "
     "--principled-nugget false turns the nugget and cap off. Default 0."},
    {"GP model", "--scalapack-block-size N",
     "ScaLAPACK block size; 0 uses the backend default. Default 0."},
    {"GP model", "--scalapack-nprow N",
     "ScaLAPACK process-grid row count; 0 uses the backend default. "
     "Default 0."},
    // -- Trust / certificates ------------------------------------------
    {"Trust / certificates", "--use-adaptive-trust <bool>",
     "Enable the adaptive trust-radius controller. Default false."},
    {"Trust / certificates", "--rho-trust <bool>",
     "Log the rho-trust (CGT agreement) radius alongside the trust "
     "radius. Default false."},
    {"Trust / certificates", "--trust-radius <r>",
     "Fixed trust radius (used unless adaptive trust is enabled). "
     "Default 0.5."},
    {"Trust / certificates", "--trust-adaptive-A <A>",
     "Adaptive trust radius growth factor. Default 1.3."},
    {"Trust / certificates", "--trust-adaptive-floor <f>",
     "Adaptive trust radius floor. Default 0.25."},
    {"Trust / certificates", "--trust-t-min <t>",
     "Minimum trust radius. Default 0.15."},
    {"Trust / certificates", "--trust-delta-explore <d>",
     "Exploration delta for the trust controller. Default 0.35."},
    {"Trust / certificates", "--trust-half-life N",
     "Trust radius decay half-life in appended training rows. Default 50."},
    {"Trust / certificates", "--trust-ratio-at-limit <r>",
     "Trust ratio threshold at the radius limit. Default 0.4."},
    {"Trust / certificates", "--inner-unc-relative <r>",
     "Relative variance halt threshold for inner relaxation. Default 0."},
    {"Trust / certificates", "--unc-convergence <u>",
     "Uncertainty convergence override; negative keeps the engine "
     "default. Default -1."},
    {"Trust / certificates", "--ucb-kappa <k>",
     "UCB acquisition kappa override; negative keeps the engine "
     "default. Default -1."},
    {"Trust / certificates", "--use-triplet <bool>",
     "Triplet-kernel override; unset keeps the engine default."},
    {"Trust / certificates", "--dimer-use-global-gp <bool>",
     "Force the dimer burst to use the global GP instead of a local "
     "one; unset keeps the engine default."},
    {"OCINEB / MMF burst", "--dimer-analytic-curvature <bool>",
     "Use analytic GP curvature independently of the covariance solver; "
     "unset keeps the solver-based default."},
    {"Trust / certificates", "--gp-hutch-probes N",
     "Hutchinson stochastic trace-estimator probe count; negative keeps "
     "the engine default. Default -1."},
    {"Trust / certificates", "--inner-conv-tol <tol>",
     "Inner relaxation convergence tolerance override; negative keeps "
     "the engine default. Default -1."},
    {"Trust / certificates", "--gp-tol-divisor <d>",
     "Divisor applied to the GP convergence tolerance; negative keeps "
     "the engine default. Default -1."},
    {"Trust / certificates", "--num-bigiter-initparam N",
     "Outer-iteration count before reinitializing hyperparameters; "
     "negative keeps the engine default. Default -1."},
    {"Trust / certificates", "--use-prune <bool>",
     "Deprecated and ignored; use --gp-adaptive-prune for a bounded active "
     "set. Emits a warning. Default false."},
    {"Trust / certificates", "--no-prune",
     "Deprecated compatibility spelling; emits a warning and has no effect."},
    {"Trust / certificates", "--variance-accept-tau <tau>",
     "Absolute variance-acceptance threshold. Default 0."},
    {"Trust / certificates", "--variance-accept-tau-relative <tau>",
     "Relative variance-acceptance threshold; negative keeps the "
     "OCINEBConfig default. Default -1."},
    {"Trust / certificates", "--imspe-refit-skip-relative-tol <tol>",
     "Skip an IMSPE-triggered refit below this relative tolerance. "
     "Default 0."},
    // -- Oracle / potential ---------------------------------------------
    {"Oracle / potential", "--list-potentials",
     "List native backends, aliases and build requirements."},
    {"Oracle / potential", "--potential-config <file>",
     "Canonical rgpot PotentialConfig, encoded with Cap'n Proto."},
    {"Oracle / potential", "--potential <name>",
     "One of lj, morse, eam_al, tersoff, cuh2, xtb, gfn2, gfnff, metatomic, "
     "nwchem, "
     "cpmd, cp2k, lammps, skala, uma, mopac, depending on build options. "
     "Default lj."},
    {"Oracle / potential", "--lammps-params <file>",
     "Parameters file for --potential lammps. pair_style, pair_coeff and "
     "type lines name the LAMMPS interaction. Required for lammps."},
    {"Oracle / potential", "--model <path.pt2>",
     "Model path; required for metatomic (.pt) and uma/omol (AOTI .pt2 "
     "UmaPot). "
     "UMA/OMol use an exported AOTI package, not a metatomic TorchScript .pt."},
    {"Oracle / potential", "--device <dev>",
     "Metatomic or UMA execution device, cpu or cuda. Default cpu."},
    {"Oracle / potential", "--task-name <name>",
     "UMA task head. Default omol."},
    {"Oracle / potential", "--oracle-path engine|direct",
     "Reach the potential through its rgpot engine plugin (engine) or the "
     "backend compiled into this binary (direct). Default: the engine for "
     "potentials with a generic engine (UMA, CPMD, CP2K, LAMMPS), direct "
     "for the rest."},
    {"Oracle / potential", "--potential-library PATH",
     "Engine library to load instead of the potential name's default "
     "(engine path)."},
    {"Oracle / potential", "--potential-params FILE",
     "Parameters message handed unread to the engine library, which then "
     "needs no table entry: any rgpot engine plugin loads from "
     "--potential-library and this file. Selects the engine path. TOML: "
     "[oracle.plugin] library_path and params_path."},
    {"Oracle / potential", "--engine-dir DIR",
     "Directory holding the engine libraries (engine path); else "
     "$RGPOT_ENGINE_PATH, the install prefix's lib next to the executable, "
     "the build tree's rgpot subproject, then the loader's search path."},
    {"Oracle / potential", "--uma-charge N", "UMA total charge. Default 0."},
    {"Oracle / potential", "--uma-spin N",
     "UMA spin multiplicity (fairchem atoms.info[\"spin\"]). Default 1."},
    {"Oracle / potential", "--metatomic-rotations N",
     "SO(3) rotational averaging count for metatomic predictions. "
     "Default 0."},
    {"Oracle / potential", "--cpmd-scf-max-iter N",
     "SCF steps one CPMD force call may spend; a call that reaches it "
     "fails and the search rejects the geometry. Default 400."},
    {"Oracle / potential", "--cpmd-scf-convergence TOL",
     "CPMD CONVERGENCE ORBITALS criterion. Default 1e-5."},
    {"Oracle / potential", "--cp2k-max-scf N",
     "Inner SCF steps per OT cycle of one CP2K force call, inside 10 outer "
     "cycles; a call that ends unconverged fails and the search rejects "
     "the geometry. Default 30."},
    {"Oracle / potential", "--cp2k-eps-scf TOL",
     "CP2K EPS_SCF criterion of the default cp2k deck. Default 1e-9."},
    {"Oracle / potential", "--metatomic-lebedev N",
     "Opt-in Lebedev-Laikov node set for SO(3) averaging: 0 (off), "
     "6, 14, or 26. Default 0, which leaves the rotation-count path "
     "unchanged."},
    {"Oracle / potential", "--oracle-ira-align <bool>",
     "Rigid IRA alignment of each geometry onto the reactant "
     "immediately before the oracle energy evaluation. Default false, "
     "so a rotated geometry is evaluated unchanged."},
    {"Oracle / potential", "--metatomic-so3-probe <bool>",
     "Probe SO(3) sensitivity instead of applying the averaging policy. "
     "Default false."},
    {"Oracle / potential", "--metatomic-deterministic <bool>",
     "Force deterministic torch execution. Default false."},
    {"Oracle / potential", "--metatomic-so3-policy <policy>",
     "One of raw, adaptive, always. Default adaptive. Invalid values "
     "exit with an error."},
    {"Oracle / potential", "--metatomic-uncertainty <eV>",
     "Per-atom energy-uncertainty threshold requested from the model's "
     "own uncertainty head, when available. Default 1."},
    {"Oracle / potential", "--max-wall-seconds S",
     "Absolute wall-clock budget shared by the search, every oracle call, "
     "refinement and certificate. On expiry the best measured state is "
     "returned with stop reason wall-clock limit. 0 disables. Default 0."},
    {"Trust / certificates", "--band-refinements N",
     "Certificate-driven band refinement passes; a converged band failing the "
     "CI-adjacent MEP certificate is retried at double the image count. 0 "
     "disables. Default 0."},
    {"Trust / certificates", "--band-certificate-force-scale F",
     "Additional perpendicular true-force threshold (eV/A) at the CI "
     "neighbours. Non-positive disables this requirement. Default 0."},
    {"Trust / certificates", "--first-attempt-wall-seconds S",
     "Wall budget for the coarsest refinement attempt so a grinding band "
     "yields to refinement. 0 uses --max-wall-seconds unchanged. Default 0."},
    {"NEB core", "--saddle-polish-force F",
     "After convergence, Newton-polish the climbing image on the surrogate "
     "(true-force verified, one oracle call per step) until its max true "
     "force in the allowed coordinate subspace is <= F eV/A. Fixed atoms "
     "stay fixed; rigid motions are removed only when they are system "
     "symmetries. The energy "
     "uncertainty left at force F is F^2/(2 lambda); pick F from the barrier "
     "resolution wanted "
     "(F = sqrt(2 lambda w)). 0 disables. Default 0."},
    {"NEB core", "--saddle-polish-max-steps N",
     "Accepted Newton steps the polish may take. Default 8."},
    {"GP model", "--gp-manifold-chart <bool>",
     "Attach a molecular internal-coordinate chart to the classic global "
     "covariance. "
     "Default false preserves the Cartesian pair kernel and its chemical "
     "length scales."},
    {"GP model", "--gp-environment-types <file>",
     "Fixed atom environment types: one index, atomic number, and type per "
     "row. "
     "Preserves atomic numbers and selects the Cartesian pair kernel."},
    {"GP model", "--gp-active-posterior <bool>",
     "Fit active corrections to the retained full GP when minimum-mode "
     "predictions remain trusted. Default false."},
    {"GP model", "--gp-environment-residuals <bool>",
     "Enable active corrections and compare pair, SOAP and pair+SOAP using "
     "conditional NLML and whole-geometry LOO. Uses rgdesc (or featomic). "
     "Default false."},
    {"GP model", "--gp-metric-kernel <off|soap|ace|morse>",
     "Enable active corrections and add the Matern pullback kernel of the "
     "named descriptor chart, whose gradient covariance is the ridge "
     "pullback metric, alone and on top of the selected correction. "
     "Selected by conditional NLML and whole-geometry LOO. Uses rgdesc. "
     "Default off."},
    {"GP model", "--gp-metric-kernel-only <bool>",
     "Use the pullback-metric kernel alone as the active correction "
     "whenever it conditions, without the evidence comparison. "
     "Default false."},
    {"GP model", "--gp-atomic-environments <bool>",
     "Fit a variational GP using representative atomic SOAP environments. "
     "Retains every measured energy and moving-atom force. Default false."},
    {"GP model", "--gp-prior-mean-statistic <mean|max>",
     "Statistic of the residual training energies the GP reverts to away "
     "from its data. mean lets a surrogate relaxation find lower energy along "
     "every coordinate the rows never varied; max makes such extrapolation "
     "uphill so the band relaxes where the data supports it. Default mean."},
    {"GP model", "--gp-additive-pair-residuals <bool>",
     "Compare an additive two-body correction (one squared exponential per "
     "pair type on the inverse distance, summed over pairs) alone and on top "
     "of the pair correction in every active refit. One measured row then "
     "moves every pair of its type. Default false."},
    {"Oracle / potential", "--nwchem-basis <name>",
     "NWChem Gaussian basis (default sto-3g). Needs -Duse_rgpot_nwchem=true "
     "and NWCHEMC_LIBRARY / RGPOT_NWCHEMC_ENGINE at runtime."},
    {"Oracle / potential", "--nwchem-theory <name>",
     "NWChem theory: scf|dft|b3lyp|blyp|pbe0|pbe|... Default scf. DFT "
     "paths emit a dft input block with iterations 200."},
    {"Oracle / potential", "--nwchem-scf-type <name>",
     "HF: rhf|uhf|rohf. DFT: pass the XC name here (e.g. b3lyp), not uhf; "
     "open shell is --nwchem-multiplicity. Default rhf."},
    {"Oracle / potential", "--nwchem-dft-xc <name>",
     "DFT XC (e.g. b3lyp). Promoted into scf-type when scf-type is still "
     "rhf|uhf|rohf; with theory scf, theory is promoted to dft."},
    {"Oracle / potential", "--nwchem-dft-energy-convergence <tol>",
     "Optional DFT energy convergence in Hartree; 0 keeps the NWChem "
     "default. Default 0."},
    {"Oracle / potential", "--potential mopac",
     "OpenMOPAC via rgpot::MOPACPot (dlopen libmopacc.so). Needs "
     "-Duse_rgpot_mopac=true and MOPACC_LIBRARY / RGPOT_MOPACC_ENGINE."},
    {"Oracle / potential", "--mopac-charge N",
     "Net charge for --potential mopac. Default 0."},
    {"Oracle / potential", "--mopac-spin N",
     "OpenMOPAC spin excitations (not multiplicity). Default 0."},
    {"Oracle / potential", "--mopac-model N",
     "OpenMOPAC model index. Default 4 (AM1)."},
    {"Oracle / potential", "--nwchem-charge N",
     "Total molecular charge. Default 0."},
    {"Oracle / potential", "--nwchem-multiplicity N",
     "Spin multiplicity 2S+1 (default 1; use 2 for doublets). Open shell "
     "is mult, not scf-type uhf; mult>1 adds odft to the dft block."},
    // -- Output / report --------------------------------------------
    {"Output / report", "--output <path.h5>",
     "HDF5 output path. Default gpr_neb_out.h5. Holds the per-outer GP "
     "trace (schema gprn-gp-trace/2) unless --gp-trace false, or the whole "
     "band with --full-h5 true; with neither no file is written. The band "
     "itself is in --write-con and its corpus."},
    {"Output / report", "--gp-trace <bool>",
     "Record the per-outer GP trace of what the loop already holds (band "
     "energies, measured mask, NEB force norms, acquisition variance, "
     "hyperparameters, oracle calls) into --output. Costs no posterior "
     "evaluation. Default true."},
    {"Output / report", "--full-h5 <bool>",
     "Write the whole band to --output in the shared NEB band layout: "
     "/path, /metadata (atomic numbers, cell), 2-D /training, /summary and "
     "/trace, with schema attribute neb-band/1. Default false."},
    {"Output / report", "--con-output <neb.con>", "Same file as --write-con."},
    {"Output / report", "--write-con <neb.con>",
     "Write a multi-frame readcon spec-v3 file with per-image energy "
     "and neb_band/neb_bead metadata. The first frame also carries the run "
     "summary under neb_summary (barriers, oracle calls, convergence)."},
    {"Output / report", "--oracle-stencil <measurements.json>",
     "Measure a full Cartesian validation stencil on MPI ranks at the final "
     "saddle and retain energies and gradients."},
    {"Output / report", "--oracle-stencil-step <Angstrom>",
     "Central-difference displacement for the validation stencil. Default "
     "0.01."},
    {"Output / report", "--trace-band-history <bool>",
     "Add to the GP trace a global posterior snapshot per outer iteration "
     "(mean, gradient and joint variance of the global GP at every image, "
     "/trace/<outer>/global_gp), and with --trace-con the spec-v3 trace "
     "file. Costs one posterior evaluation of the band per outer "
     "iteration. Default false."},
    {"Output / report", "--no-trace-band-history",
     "Force --trace-band-history off without taking a value."},
    {"Output / report", "--trace-con <neb_trace.con>",
     "Trace output path when --trace-band-history is set."},
    {"Output / report", "--gp-report-level N",
     "GP fit reporting verbosity: 0 quiet, 1 warnings, 2 fit summaries, "
     "3 deep internals. Default 0."},
    {"Output / report", "--profile-predict-mean <bool>",
     "Time-split the mean prediction path. Default false."},
    {"Output / report", "--profile-energy-split <bool>",
     "Time-split the energy prediction path. Default false."},
    {"Output / report", "--profile-gradient-split <bool>",
     "Time-split the gradient prediction path. Default false."},
    {"Output / report", "--mlflow-store <dir>",
     "Write the run to an MLflow file store (mlruns) directly from this "
     "process."},
    {"Output / report", "--mlflow-tracking-uri <uri>",
     "Stream the run to a running MLflow tracking server "
     "(for example http://localhost:5000)."},
    {"Output / report", "--mlflow-experiment <name>",
     "MLflow experiment name."},
    {"Output / report", "--mlflow-run-name <name>", "MLflow run name."},
    {"Output / report", "--mlflow-tag <key=value>",
     "MLflow run tag; repeatable."},
    {"Output / report", "--mlflow-timeout-seconds <s>",
     "Timeout per MLflow REST request. Default 10."},
    // -- Diagnostics ---------------------------------------------------
    {"Diagnostics", "--verbose",
     "Verbose run logging (GPNEBConfig::verbose = true). Default on. "
     "Cancels a preceding --quiet."},
    {"Diagnostics", "--quiet",
     "Suppress verbose run logging (GPNEBConfig::verbose = false). "
     "Default off. Cancels a preceding --verbose; last flag wins."},
    {"Diagnostics", "--dump-cli-args",
     "Print every CliArgs field as a sorted key=value line, then exit "
     "0."},
    {"Diagnostics", "--no-cite",
     "Suppress end-of-run citation banner on standard error. Default off. "
     "GPRIDGE_NO_CITE=1 also suppresses it."},
};

void printGroupedHelp(const char* progname)
{
    std::cout << colorizer.heading("gprn -- GP-accelerated NEB chain driver")
              << "\n\n";
    std::cout << "Usage: " << progname
              << " --reactant <r.con> --product <p.con> [options]\n";

    std::size_t width = 0;
    for (const auto& e: kFlagDocs)
        width = std::max(width, std::strlen(e.spec));

    // One heading per group, in the order groups first appear, so a row
    // listed away from the rest of its group still prints under it.
    std::vector<const char*> groups;
    for (const auto& e: kFlagDocs) {
        const bool seen = std::any_of(
            groups.begin(), groups.end(),
            [&](const char* g) { return std::strcmp(g, e.group) == 0; });
        if (!seen) groups.push_back(e.group);
    }
    for (const char* group: groups) {
        std::cout << "\n" << colorizer.heading(group) << "\n";
        for (const auto& e: kFlagDocs) {
            if (std::strcmp(e.group, group) != 0) continue;
            std::cout << "  " << std::left << std::setw(static_cast<int>(width))
                      << e.spec << "  " << e.desc << "\n";
        }
    }
    std::cout << "\n--help, -h" << std::string(width - 8, ' ')
              << "  Show this help message and exit.\n";
}

gpr::neb::MmfHandoffPolicy parseMmfHandoffPolicy(std::string_view value)
{
    using gpr::neb::MmfHandoffPolicy;
    if (value == "auto") return MmfHandoffPolicy::Auto;
    if (value == "adaptive") return MmfHandoffPolicy::ClassicalAdaptive;
    if (value == "gp-band-fallback") return MmfHandoffPolicy::GpBandFallback;
    rejectFlagValue("--mmf-handoff-policy", std::string(value));
}

const char* mmfHandoffPolicyName(gpr::neb::MmfHandoffPolicy policy)
{
    using gpr::neb::MmfHandoffPolicy;
    switch (policy) {
        case MmfHandoffPolicy::Auto:
            return "auto";
        case MmfHandoffPolicy::ClassicalAdaptive:
            return "adaptive";
        case MmfHandoffPolicy::GpBandFallback:
            return "gp-band-fallback";
    }
    return "invalid";
}

// ---- parseCli ----------------------------------------------------------
//
// Declarative argum::Parser registration, mirroring the style used by
// eOn's client/CommandLine.cpp: one Option per flag, a small lambda
// handler, real validation stays in the strict enum parsers below.
// Every value-taking boolean flag accepts the same true/false vocabulary and
// rejects all other values. The --no-* negation flags are separate
// zero-argument Options that force false.
#ifdef USE_CAPNP
template <class Enum>
std::string configEnumName(Enum value)
{
    std::string result(magic_enum::enum_name(value));
    if (result.empty())
        throw std::invalid_argument("Invalid configuration enum");
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return result;
}

// TOML values populate the CLI baseline. Argum handlers only overwrite fields
// for options present on argv, so flag order does not change precedence.
void applyConfigFileToCliArgs(const gpr::io::UnifiedConfigMessage& msg,
                              CliArgs& a, std::deque<std::string>& strings)
{
    auto params = msg.reader();
    if (params.hasPotentialConfig()) {
        capnp::MallocMessageBuilder oracle;
        oracle.setRoot(params.getPotentialConfig());
        const auto words = capnp::messageToFlatArray(oracle);
        const auto bytes = words.asBytes();
        a.potential_parameters.assign(bytes.begin(), bytes.end());
    }

    gpr::neb::GPNEBConfig neb_cfg;
    gpr::io::applyNebConfigFromCapnp(params, neb_cfg,
                                     /*validate_rigid_deflation=*/false);
    gpr::neb::OCINEBConfig oci_cfg;
    gpr::io::applyOciConfigFromCapnp(params, oci_cfg);
    gpr::io::MetatomicConfigFields meta_cfg;
    gpr::io::applyMetatomicConfigFromCapnp(params, meta_cfg);
    gpr::io::NebDriverConfig driver_cfg;
    gpr::io::applyDriverConfigFromCapnp(params, driver_cfg);

    const auto store = [&](const std::string& value) {
        strings.push_back(value);
        return strings.back().c_str();
    };
    if (!driver_cfg.reactant.empty())
        a.reactant_file = store(driver_cfg.reactant);
    if (!driver_cfg.product.empty()) a.product_file = store(driver_cfg.product);
    if (!meta_cfg.model_path.empty()) a.model_path = store(meta_cfg.model_path);
    a.output = store(driver_cfg.output);
    if (!driver_cfg.con_output.empty())
        a.con_output = store(driver_cfg.con_output);
    if (!driver_cfg.trace_con_output.empty())
        a.trace_con_output = store(driver_cfg.trace_con_output);
    a.gp_initialization = gpr::io::readGpInitializationOverrides(params);

    a.potential = driver_cfg.potential;
    {
        auto oracle = gpr::io::readOracleSelection(params);
        if (!oracle.library_path.empty())
            a.potential_library = oracle.library_path;
        a.potential_params = oracle.params_path;
        a.potential_payload = std::move(oracle.opaque_payload);
        a.plugin_name = oracle.plugin_name;
    }
    a.device = meta_cfg.device;
    a.n_images = driver_cfg.n_images;
    a.seed = driver_cfg.seed;
    a.endpoint_assign = driver_cfg.endpoint_assign;
    a.endpoint_assign_kmax = driver_cfg.endpoint_assign_kmax;
    a.midrun_realign = driver_cfg.midrun_realign;
    a.use_prune = driver_cfg.use_prune;
    a.trace_band_history = driver_cfg.trace_band_history;

    a.metatomic_rotations = meta_cfg.n_symmetry_rotations;
    a.metatomic_so3_probe = meta_cfg.so3_probe_scatter;
    a.metatomic_so3_policy = meta_cfg.so3_policy;
    a.metatomic_uncertainty = meta_cfg.uncertainty_threshold;
    a.irc_saddle_hessian = driver_cfg.irc_saddle_hessian;
    if (!driver_cfg.gp_init.empty()) a.gp_init = driver_cfg.gp_init;
    a.vibrational_stencil = driver_cfg.vibrational_stencil;

    // ---- NEB driver knobs (GPNEBConfig) ----------------------------------
    a.nebmode = configEnumName(neb_cfg.mode);
    a.climbing_image = neb_cfg.climbing_image;
    a.climbing_image_converged_only = neb_cfg.climbing_image_converged_only;
    a.ci_activation_tol = neb_cfg.ci_activation_tol;
    a.ci_activation_factor = neb_cfg.ci_activation_factor;
    a.converged_force = neb_cfg.conv_tol;
    a.convergence_force_norm =
        gpr::forceNormName(neb_cfg.convergence_force_norm);
    a.max_iterations = neb_cfg.max_outer_iter;
    a.spring_constant = neb_cfg.spring_constant;
    a.spring_constant_min = neb_cfg.spring_constant_min;
    a.neb_max_inner_iter = neb_cfg.max_inner_iter_gp;
    a.lbfgs_max_move = neb_cfg.lbfgs_max_move;
    a.lbfgs_memory = neb_cfg.lbfgs_memory;
    a.lbfgs_inverse_curvature = neb_cfg.lbfgs_inverse_curvature;
    a.lbfgs_finite_difference = neb_cfg.lbfgs_finite_difference;
    a.lbfgs_auto_scale = neb_cfg.lbfgs_auto_scale;
    a.lbfgs_angle_reset = neb_cfg.lbfgs_angle_reset;
    a.lbfgs_distance_reset = neb_cfg.lbfgs_distance_reset;
    a.lbfgs_sketch_history = neb_cfg.lbfgs_sketch_history;
    a.lbfgs_sketch_seed = neb_cfg.lbfgs_sketch_seed;
    a.lbfgs_sketch_h0_rank = neb_cfg.lbfgs_sketch_h0_rank;
    a.lbfgs_sketch_h0_eps = neb_cfg.lbfgs_sketch_h0_eps;
    a.lbfgs_newton_agreement = neb_cfg.lbfgs_newton_agreement;
    a.reparam_period = neb_cfg.reparam_period;
    a.reparam_tol = neb_cfg.reparam_tol;
    a.eon_inner_mode = neb_cfg.eon_inner_mode;
    a.use_idpp = neb_cfg.use_idpp;
    a.use_sidpp = neb_cfg.use_sidpp;
    a.sidpp_alpha = neb_cfg.sidpp_alpha;
    a.sidpp_geodesic = neb_cfg.sidpp_geodesic;
    a.use_geodesic_image_prior = neb_cfg.use_geodesic_image_prior;
    a.use_geometric_spring = neb_cfg.use_geometric_spring;
    a.acquisition = neb_cfg.acquisition;
    a.use_three_phase_picker = neb_cfg.use_three_phase_picker;
    a.seed_full_chain = neb_cfg.seed_full_chain;
    a.evals_per_iter = neb_cfg.evals_per_iter;
    a.uncertainty_mode = store(configEnumName(neb_cfg.uncertainty_mode));
    a.use_psis_laplace = neb_cfg.use_psis_laplace;
    a.use_psis_deterministic = neb_cfg.use_psis_deterministic;
    a.use_delta_method = neb_cfg.use_delta_method;
    a.rff_features = neb_cfg.rff_features;
    a.rff_force_tol_fraction = neb_cfg.rff_force_tol_fraction;
    a.stable_posterior_variance = neb_cfg.stable_posterior_variance;
    a.use_hssvd_solver = neb_cfg.use_hssvd_solver;
    a.use_hssvd_objective_contractions =
        neb_cfg.use_hssvd_objective_contractions;
    a.hssvd_dual_chop_tol = neb_cfg.hssvd_dual_chop_tol;
    a.hssvd_dual_randomized_sketch = neb_cfg.hssvd_dual_randomized_sketch;
    a.hssvd_dual_lapack_rrr = neb_cfg.hssvd_dual_lapack_rrr;
    a.hssvd_local_active_set_size = neb_cfg.hssvd_local_active_set_size;
    a.hssvd_local_posterior_active_set_size =
        neb_cfg.hssvd_local_posterior_active_set_size;
    a.per_image_min_train = neb_cfg.per_image_min_train;
    a.per_image_knn = neb_cfg.per_image_knn;
    a.disable_output_norm = neb_cfg.disable_output_normalization;
    a.output_scale_floor = neb_cfg.output_scale_floor;
    a.profile_predict_mean = params.getGpr().getProfilePredictMean();
    a.profile_energy_split = params.getGpr().getProfileEnergySplit();
    a.profile_gradient_split = params.getGpr().getProfileGradientSplit();
    a.use_zbl_prior_mean = neb_cfg.use_zbl_prior_mean;
    a.use_rigid_null_deflation = neb_cfg.use_rigid_null_deflation;
    a.scalapack_block_size = neb_cfg.scalapack_block_size;
    a.scalapack_nprow = neb_cfg.scalapack_nprow;
    a.linalg_mode = neb_cfg.linalg_mode;
    if (driver_cfg.linalg_threads > 0)
        a.linalg_threads = driver_cfg.linalg_threads;
    if (!driver_cfg.training_product_library.empty())
        a.training_product_library = driver_cfg.training_product_library;
    a.theta_shift_skip_tol = neb_cfg.theta_shift_skip_tol;
    a.theta_shift_skip_auto = neb_cfg.theta_shift_skip_auto;
    const auto optimizer = params.getOptimizer();
    if (optimizer.getWorkflowModeExplicit() ||
        optimizer.getWorkflowMode() !=
            gpr::schema::HyperparameterWorkflowMode::INLA) {
        a.hyperparameter_mode =
            store(configEnumName(neb_cfg.hyperparameter_mode));
    }
    if (optimizer.getObjectiveExplicit() ||
        optimizer.getObjective() !=
            gpr::schema::HyperparameterObjective::NLML) {
        a.hyperparameter_objective =
            store(configEnumName(neb_cfg.hyperparameter_objective));
    }
    a.trust_metric = configEnumName(neb_cfg.trust_metric);
    a.use_adaptive_trust = neb_cfg.use_adaptive_trust;
    a.trust_radius = neb_cfg.trust_radius;
    a.trust_adaptive_A = neb_cfg.trust_adaptive_A;
    a.trust_adaptive_floor = neb_cfg.trust_adaptive_floor;
    a.trust_t_min = neb_cfg.trust_t_min;
    a.inner_unc_relative = neb_cfg.inner_unc_relative;
    a.trust_delta_explore = neb_cfg.trust_delta_explore;
    a.trust_half_life = neb_cfg.trust_half_life;
    a.trust_ratio_at_limit = neb_cfg.trust_ratio_at_limit;
    a.scalefree_trust = neb_cfg.scalefree_trust;
    a.scalefree_tau = neb_cfg.scalefree_tau;
    a.ls_prior = neb_cfg.use_ls_prior;
    a.principled_nugget = neb_cfg.principled_nugget;
    a.subset_failure_escalation = neb_cfg.subset_failure_escalation;
    a.gp_initial_log_move = neb_cfg.rgmin_initial_log_move;
    a.gp_initial_log_move_session =
        neb_cfg.rgmin_initial_log_move_whole_session;
    a.gp_map_warm_start = neb_cfg.rgmin_warm_start;
    a.skip_unchanged_subset_fit = neb_cfg.skip_unchanged_subset_fit;
    a.evidence_refit_trigger = neb_cfg.evidence_refit_trigger;
    a.kappa_max = neb_cfg.kappa_max;
    a.imspe_refit_skip_relative_tol = neb_cfg.imspe_refit_skip_relative_tol;

    // ---- OCINEB / MMF (OCINEBConfig) -------------------------------------
    a.use_mmf = oci_cfg.use_mmf;
    a.rg_minmode_dimer = oci_cfg.rg_minmode_dimer;
    a.mmf_trigger_force = oci_cfg.trigger_force;
    a.mmf_trigger_factor = oci_cfg.trigger_factor;
    a.mmf_max_steps = oci_cfg.max_steps;
    a.mmf_angle_tol = oci_cfg.alignment_cos_tol;
    a.mmf_max_phases = oci_cfg.dimer_max_phases;
    a.mmf_max_inner_iter = oci_cfg.dimer_max_inner_iter;
    a.mmf_max_rot_iter = oci_cfg.dimer_max_rot_iter;
    a.mmf_eval_image1 = oci_cfg.dimer_eval_image1;
    a.mmf_perturb = oci_cfg.perturb_along_tangent;
    a.mmf_keep_improving = oci_cfg.keep_force_improving_burst;
    a.mmf_imspe_soft_threshold = oci_cfg.dimer_imspe_soft_threshold;
    if (oci_cfg.dimer_variance_tau_abs > 0.0)
        a.variance_accept_tau = oci_cfg.dimer_variance_tau_abs;
    // A negative or NaN sentinel preserves the controller default.
    if (oci_cfg.dimer_variance_tau_rel >= 0.0)
        a.variance_accept_tau_relative = oci_cfg.dimer_variance_tau_rel;
}
#endif

CliArgs parseCli(int argc, char** argv)
{
    using Argum::Option;
    using Argum::Parser;

    CliArgs a;
    // Backing storage for CliArgs's raw `const char*` fields. A deque
    // never invalidates existing element addresses on further
    // insertion (unlike vector, which can move/reallocate), so pointers
    // handed out mid-parse stay valid for the life of the process --
    // required because the compiled-in GprnCliTest calls parseCli()
    // more than once per process.
    static std::deque<std::string> str_storage;

#ifdef USE_CAPNP
    std::string config_path;
    bool has_config = false;
    bool help_requested = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        if (argument == "--") break;
        if (argument == "--help" || argument == "-h") help_requested = true;
        if (argument == "--config" && i + 1 < argc) {
            config_path = argv[++i];
            has_config = true;
        } else if (argument.starts_with("--config=")) {
            config_path = argument.substr(std::string_view("--config=").size());
            has_config = true;
        }
    }
    if (has_config && !help_requested) {
        a.config_is_toml = gpr::io::isTomlConfigPath(config_path);
        {
            try {
                gpr::io::UnifiedConfigMessage message(config_path);
                if (a.config_is_toml) {
                    applyConfigFileToCliArgs(message, a, str_storage);
                } else if (message.reader().hasPotentialConfig()) {
                    capnp::MallocMessageBuilder oracle;
                    oracle.setRoot(message.reader().getPotentialConfig());
                    const auto words = capnp::messageToFlatArray(oracle);
                    const auto bytes = words.asBytes();
                    a.potential_parameters.assign(bytes.begin(), bytes.end());
                }
            } catch (const std::exception& error) {
                std::cerr << "--config " << config_path << ": " << error.what()
                          << "\n";
                std::exit(1);
            }
        }
    }
#endif

    auto bopt = [](std::string_view name, std::string_view v) {
        if (v == "true" || v == "1" || v == "yes" || v == "on") return true;
        if (v == "false" || v == "0" || v == "no" || v == "off") return false;
        throw std::invalid_argument(std::string(name) +
                                    " expects true or false, got '" +
                                    std::string(v) + "'");
    };
    auto toStr = [](std::string_view v) { return std::string(v); };

    Parser parser;

    auto boolOpt = [&](const char* name, bool& field) {
        parser.add(Option(name).argName("BOOL").handler(
            [&field, bopt, name](std::string_view v) {
                field = bopt(name, v);
            }));
    };
    auto triOpt = [&](const char* name, int& field) {
        parser.add(Option(name).argName("BOOL").handler(
            [&field, bopt, name](std::string_view v) {
                field = bopt(name, v) ? 1 : 0;
            }));
    };
    auto intOpt = [&](const char* name, int& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                field = gpr::cli::requireCliInt(name, v);
            }));
    };
    auto longOpt = [&](const char* name, long& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                field = gpr::cli::requireCliLong(name, v);
            }));
    };
    auto u64Opt = [&](const char* name, uint64_t& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                field = gpr::cli::requireCliUint64(name, v);
            }));
    };
    auto uintOpt = [&](const char* name, unsigned int& field) {
        parser.add(Option(name).argName("N").handler(
            [&field, name](std::string_view v) {
                field = gpr::cli::requireCliUnsigned(name, v);
            }));
    };
    auto doubleOpt = [&](const char* name, double& field) {
        parser.add(Option(name).argName("VALUE").handler(
            [&field, name](std::string_view v) {
                field = gpr::cli::requireCliDouble(name, v);
            }));
    };
    auto strOpt = [&](const char* name, std::string& field) {
        parser.add(Option(name).argName("VALUE").handler(
            [&field, toStr](std::string_view v) { field = toStr(v); }));
    };
    auto cstrOpt = [&](const char* name, const char*& field) {
        parser.add(
            Option(name).argName("VALUE").handler([&field](std::string_view v) {
                str_storage.emplace_back(v);
                field = str_storage.back().c_str();
            }));
    };
    auto flagFalse = [&](const char* name, bool& field) {
        parser.add(Option(name).handler([&field] { field = false; }));
    };

    parser.add(Option("--help", "-h").handler([&] {
        printGroupedHelp(argc > 0 ? argv[0] : "gprn");
        std::exit(0);
    }));
    parser.add(Option("--predict-sum")
                   .argName("compensated|scheme1|scheme2|kernel_float")
                   .handler([](std::string_view value) {
                       const std::string text(value);
                       if (!gpr::linalg::selectPredictProduct(text.c_str())) {
                           std::cerr << "unknown --predict-sum " << text
                                     << "\n";
                           std::exit(2);
                       }
                   }));
    parser.add(Option("--quiet").handler([&] {
        a.quiet = true;
        a.verbose = false;
    }));
    parser.add(Option("--verbose").handler([&] {
        a.verbose = true;
        a.quiet = false;
    }));
    parser.add(
        Option("--dump-cli-args").handler([&] { a.dump_cli_args = true; }));
    parser.add(Option("--no-cite").handler([&] { a.no_cite = true; }));

    // -- NEB core --
    cstrOpt("--gp-environment-types", a.gp_environment_types);
    cstrOpt("--gp-population-prior", a.gp_population_prior);
    cstrOpt("--reactant", a.reactant_file);
    cstrOpt("--product", a.product_file);
    cstrOpt("--config", a.config_file);
    intOpt("--nimages", a.n_images);
    strOpt("--nebmode", a.nebmode);
    boolOpt("--climbing-image", a.climbing_image);
    boolOpt("--ci-index-certificate", a.ci_index_certificate);
    boolOpt("--force-stop-certificate", a.force_stop_certificate);
    boolOpt("--band-midpoint-certificate", a.band_midpoint_certificate);
    boolOpt("--neb-hold-refined-spacing", a.hold_refined_spacing);
    boolOpt("--band-leak-bound", a.band_leak_bound);
    boolOpt("--irc-certificate", a.irc_certificate);
    parser.add(Option("--irc-saddle-hessian")
                   .argName("measured|model")
                   .handler([&](std::string_view value) {
                       const std::string text(value);
                       if (text != "measured" && text != "model")
                           throw std::invalid_argument(
                               "--irc-saddle-hessian requires measured or "
                               "model, got " +
                               text);
                       a.irc_saddle_hessian = text;
                   }));
    parser.add(Option("--vibrational-stencil")
                   .argName("full|vibrational")
                   .handler([&](std::string_view value) {
                       gpr::optim::VibrationalStencil mode;
                       if (!gpr::optim::parseVibrationalStencil(value, mode))
                           throw std::invalid_argument(
                               "--vibrational-stencil requires full or "
                               "vibrational, got " +
                               std::string(value));
                       a.vibrational_stencil =
                           gpr::optim::vibrationalStencilName(mode);
                   }));
    boolOpt("--gp-reactive-types", a.gp_reactive_types);
    boolOpt("--climbing-image-converged-only", a.climbing_image_converged_only);
    boolOpt("--kernel-support-freezes-band", a.kernel_support_freezes_band);
    doubleOpt("--ci-activation-tol", a.ci_activation_tol);
    doubleOpt("--ci-activation-factor", a.ci_activation_factor);
    doubleOpt("--converged-force", a.converged_force);
    parser.add(Option("--convergence-force-norm")
                   .argName("auto|l2|linf|max_force_on_atom")
                   .handler([&](std::string_view value) {
                       a.convergence_force_norm =
                           gpr::forceNormName(gpr::parseForceNorm(value));
                   }));
    intOpt("--max-iterations", a.max_iterations);
    intOpt("--linalg-threads", a.linalg_threads);
    parser.add(Option("--linalg-mode")
                   .argName("NAME")
                   .handler([&a, toStr](std::string_view v) {
                       const auto mode =
                           gpr::linalg::parseDistributedFactorization(v);
                       if (!mode)
                           throw std::invalid_argument(
                               "--linalg-mode requires reproducible or "
                               "library, got " +
                               toStr(v));
                       a.linalg_mode = *mode;
                   }));
    longOpt("--oracle-batch-chunk", a.oracle_batch_chunk);
    intOpt("--kernel-threads", a.kernel_threads);
    strOpt("--environment-gpu-library", a.environment_gpu_library);
    strOpt("--training-product-library", a.training_product_library);
    doubleOpt("--spring-constant", a.spring_constant);
    doubleOpt("--spring-constant-min", a.spring_constant_min);
    intOpt("--neb-max-inner-iter", a.neb_max_inner_iter);
    intOpt("--neb-reparam-period", a.reparam_period);
    doubleOpt("--neb-reparam-tol", a.reparam_tol);
    boolOpt("--neb-eon-inner-mode", a.eon_inner_mode);
    boolOpt("--geometric-spring", a.use_geometric_spring);
    boolOpt("--uncertainty-aware-projection", a.uncertainty_aware_projection);
    boolOpt("--oie-fixed-point-measured-step", a.oie_fixed_point_measured_step);
    boolOpt("--oie-fixed-point-reparam", a.oie_fixed_point_reparam);
    boolOpt("--oie-hook-reparam", a.oie_hook_reparam);

    // -- Path initialization --
    boolOpt("--idpp", a.use_idpp);
    parser.add(Option("--sidpp").argName("BOOL").handler(
        [&a, bopt](std::string_view v) {
            a.use_sidpp = bopt("--sidpp", v);
            a.sidpp_requested = a.use_sidpp;
        }));
    doubleOpt("--sidpp-alpha", a.sidpp_alpha);
    boolOpt("--sidpp-geodesic", a.sidpp_geodesic);
    boolOpt("--geodesic-retraction", a.geodesic_retraction);
    boolOpt("--relative-neighborhood-graph", a.use_relative_neighborhood_graph);
    boolOpt("--gp-geodesic-image-prior", a.use_geodesic_image_prior);
    boolOpt("--endpoint-assign", a.endpoint_assign);
    doubleOpt("--endpoint-assign-kmax", a.endpoint_assign_kmax);
    boolOpt("--midrun-realign", a.midrun_realign);
    uintOpt("--seed", a.seed);

    // -- L-BFGS inner relaxation --
    strOpt("--neb-band-engine", a.band_engine);
    doubleOpt("--neb-lbfgs-max-move", a.lbfgs_max_move);
    intOpt("--neb-lbfgs-memory", a.lbfgs_memory);
    doubleOpt("--gp-local-fraction", a.gp_local_fraction);
    doubleOpt("--gp-local-radius", a.gp_local_radius);
    intOpt("--gp-local-window", a.gp_local_window);
    doubleOpt("--gp-local-trust", a.gp_local_trust);
    intOpt("--gp-local-inner-max", a.gp_local_inner_max);
    intOpt("--gp-local-refit-iters", a.gp_local_refit_iters);
    boolOpt("--gp-local-sweep", a.gp_local_sweep);
    intOpt("--gp-local-refit-every", a.gp_local_refit_every);
    doubleOpt("--gp-local-noise", a.gp_local_noise);
    doubleOpt("--gp-local-pair-cutoff", a.gp_local_pair_cutoff);
    doubleOpt("--gp-local-pair-spacing", a.gp_local_pair_spacing);
    intOpt("--gp-local-cycles", a.gp_local_cycles);
    doubleOpt("--gp-local-pair-split", a.gp_local_pair_split);
    doubleOpt("--gp-local-pair-tail-refresh", a.gp_local_pair_tail_refresh);
    doubleOpt("--gp-local-far-trust", a.gp_local_far_trust);
    boolOpt("--gp-local-residual", a.gp_local_residual);
    boolOpt("--gp-local-keep-memory", a.gp_local_keep_memory);
    boolOpt("--gp-local-phase", a.gp_local_phase);
    boolOpt("--gp-local-safeguard", a.gp_local_safeguard);
    doubleOpt("--gp-local-grow-radius", a.gp_local_grow_radius);
    boolOpt("--gp-local-jacobi", a.gp_local_jacobi);
    intOpt("--gp-local-batch", a.gp_local_batch);
    intOpt("--gp-local-batch-growth", a.gp_local_batch_growth);
    intOpt("--gp-local-batch-max", a.gp_local_batch_max);
    intOpt("--gp-local-sweep-images", a.gp_local_sweep_images);
    boolOpt("--gp-local-initial-sweep", a.gp_local_initial_sweep);
    doubleOpt("--gp-local-inner-tol", a.gp_local_inner_tol);
    doubleOpt("--gp-local-far-refresh", a.gp_local_far_refresh);
    doubleOpt("--neb-lbfgs-inverse-curvature", a.lbfgs_inverse_curvature);
    doubleOpt("--neb-lbfgs-finite-difference", a.lbfgs_finite_difference);
    boolOpt("--neb-lbfgs-auto-scale", a.lbfgs_auto_scale);
    boolOpt("--neb-lbfgs-angle-reset", a.lbfgs_angle_reset);
    boolOpt("--neb-lbfgs-distance-reset", a.lbfgs_distance_reset);
    intOpt("--neb-lbfgs-sketch-history", a.lbfgs_sketch_history);
    u64Opt("--neb-lbfgs-sketch-seed", a.lbfgs_sketch_seed);
    intOpt("--neb-lbfgs-sketch-h0-rank", a.lbfgs_sketch_h0_rank);
    doubleOpt("--neb-lbfgs-sketch-h0-eps", a.lbfgs_sketch_h0_eps);
    doubleOpt("--neb-lbfgs-newton-agreement", a.lbfgs_newton_agreement);

    // -- OCINEB / MMF burst --
    boolOpt("--use-mmf", a.use_mmf);
    parser.add(Option("--mmf-handoff-policy")
                   .argName("POLICY")
                   .handler([&a](std::string_view value) {
                       a.mmf_handoff_policy = parseMmfHandoffPolicy(value);
                   }));
    boolOpt("--rg-minmode-dimer", a.rg_minmode_dimer);
    doubleOpt("--mmf-trigger-force", a.mmf_trigger_force);
    doubleOpt("--mmf-trigger-factor", a.mmf_trigger_factor);
    longOpt("--mmf-max-steps", a.mmf_max_steps);
    doubleOpt("--mmf-angle-tol", a.mmf_angle_tol);
    intOpt("--mmf-max-phases", a.mmf_max_phases);
    intOpt("--mmf-max-inner-iter", a.mmf_max_inner_iter);
    doubleOpt("--dimer-kappa-beta", a.dimer_kappa_beta);
    intOpt("--mmf-max-rot-iter", a.mmf_max_rot_iter);
    boolOpt("--mmf-eval-image1", a.mmf_eval_image1);
    doubleOpt("--mmf-perturb", a.mmf_perturb);
    boolOpt("--mmf-keep-improving", a.mmf_keep_improving);
    doubleOpt("--mmf-imspe-soft-threshold", a.mmf_imspe_soft_threshold);

    // -- Acquisition / OIE (--acquisition itself lives in "GP model") --
    boolOpt("--three-phase-picker", a.use_three_phase_picker);
    flagFalse("--no-three-phase-picker", a.use_three_phase_picker);
    intOpt("--oie-evals", a.evals_per_iter);
    boolOpt("--use-psis-laplace", a.use_psis_laplace);
    boolOpt("--use-psis-deterministic", a.use_psis_deterministic);
    boolOpt("--use-delta-method", a.use_delta_method);
    parser.add(Option("--rff-features")
                   .argName("N")
                   .handler([&a](std::string_view value) {
                       if (value == "auto") {
                           a.rff_features = -1;
                           return;
                       }
                       const std::string text(value);
                       std::size_t pos = 0;
                       int parsed = 0;
                       try {
                           parsed = std::stoi(text, &pos);
                       } catch (const std::exception&) {
                           throw std::invalid_argument(
                               "--rff-features requires a non-negative "
                               "integer or auto, got " +
                               text);
                       }
                       if (pos != text.size() || parsed < 0) {
                           throw std::invalid_argument(
                               "--rff-features requires a non-negative "
                               "integer or auto, got " +
                               text);
                       }
                       a.rff_features = parsed;
                   }));
    parser.add(Option("--rff-force-tol-fraction")
                   .argName("FRACTION")
                   .handler([&a](std::string_view value) {
                       const std::string text(value);
                       std::size_t pos = 0;
                       double parsed = 0.0;
                       try {
                           parsed = std::stod(text, &pos);
                       } catch (const std::exception&) {
                           throw std::invalid_argument(
                               "--rff-force-tol-fraction requires a number "
                               "in [0, 1), got " +
                               text);
                       }
                       if (pos != text.size()) {
                           throw std::invalid_argument(
                               "--rff-force-tol-fraction requires a number "
                               "in [0, 1), got " +
                               text);
                       }
                       a.rff_force_tol_fraction = parsed;
                   }));
    boolOpt("--gp-local-tier", a.gp_local_tier);

    // -- GP model (unified section; see printGroupedHelp) --
    parser.add(Option("--acquisition")
                   .argName("VALUE")
                   .handler([&a, toStr](std::string_view v) {
                       a.acquisition = parseAcquisitionType(toStr(v));
                   }));
    cstrOpt("--uncertainty-mode", a.uncertainty_mode);
    strOpt("--gp-variance-convention", a.variance_convention);
    parser.add(Option("--stable-posterior-variance").handler([&a]() {
        a.stable_posterior_variance = true;
    }));
    cstrOpt("--hyperparameter-mode", a.hyperparameter_mode);
    cstrOpt("--rgsaddle-library", a.rgsaddle_library);
    cstrOpt("--index-test", a.index_test);
    boolOpt("--rgsaddle-refine", a.rgsaddle_refine);
    boolOpt("--sella-min", a.sella_min);
    cstrOpt("--hyperparameter-objective", a.hyperparameter_objective);
    strOpt("--trust-metric", a.trust_metric);
    boolOpt("--seed-full-chain", a.seed_full_chain);
    flagFalse("--no-seed-full-chain", a.seed_full_chain);
    strOpt("--secant-hessian-method", a.secant_hessian_method);
    boolOpt("--secant-hessian-consistency", a.secant_hessian_consistency);
    boolOpt("--secant-quadratic-mean", a.secant_quadratic_mean);
    boolOpt("--secant-seed-curvature", a.secant_seed_curvature);
    doubleOpt("--secant-consistency-tolerance", a.secant_consistency_tolerance);
    doubleOpt("--secant-fd-step", a.secant_fd_step);
    strOpt("--gp-model-profile", a.model_profile);
    boolOpt("--gp-nonperiodic", a.gp_nonperiodic);
    boolOpt("--gp-seed-con-forces", a.gp_seed_con_forces);
    boolOpt("--molecular-rigid-motion", a.remove_molecular_rigid_motion);
    doubleOpt("--gp-frozen-activation-distance",
              a.gp_frozen_activation_distance);
    parser.add(Option("--nn-frozen")
                   .argName("N")
                   .handler([&a](std::string_view value) {
                       std::size_t consumed = 0;
                       a.nn_frozen = std::stoi(std::string(value), &consumed);
                       if (a.nn_frozen < 0 || consumed != value.size())
                           throw std::invalid_argument(
                               "--nn-frozen must be nonnegative");
                   }));
    flagFalse("--radius-only", a.nn_auto);
    parser.add(
        Option("--evict-frozen").handler([&a]() { a.evict_frozen = true; }));
    boolOpt("--gp-active-posterior", a.gp_active_posterior);
    boolOpt("--gp-environment-residuals", a.gp_environment_residuals);
    strOpt("--gp-metric-kernel", a.gp_metric_kernel);
    boolOpt("--gp-metric-kernel-only", a.gp_metric_kernel_only);
    boolOpt("--gp-atomic-environments", a.gp_atomic_environments);
    boolOpt("--gp-additive-pair-residuals", a.gp_additive_pair_residuals);
    strOpt("--gp-prior-mean-statistic", a.gp_prior_mean_statistic);
    doubleOpt("--gp-pair-cutoff", a.gp_pair_cutoff);
    doubleOpt("--gp-pair-cutoff-width", a.gp_pair_cutoff_width);
    boolOpt("--gp-zbl-prior-mean", a.use_zbl_prior_mean);
    boolOpt("--gp-rigid-null-deflation", a.use_rigid_null_deflation);
    boolOpt("--gp-ff-prior-mean", a.use_ff_prior_mean);
    boolOpt("--gp-learn-noise", a.gp_learn_noise);
    doubleOpt("--gp-robust-nu", a.gp_robust_nu);
    boolOpt("--gp-fit-step-stop", a.gp_fit_step_stop);
    boolOpt("--gp-no-output-norm", a.disable_output_norm);
    boolOpt("--gp-output-scale-floor", a.output_scale_floor);
    boolOpt("--gp-virtual-obs", a.gp_virtual_obs);
    doubleOpt("--gp-virtual-obs-noise", a.gp_virtual_obs_noise);
    boolOpt("--gp-drift-budget", a.gp_drift_budget);
    boolOpt("--gp-channel-survey", a.gp_channel_survey);
    boolOpt("--gp-geodesic-prior", a.gp_geodesic_prior);
    boolOpt("--gp-chem-hyper", a.gp_chem_hyper);
    boolOpt("--gp-adaptive-prune", a.gp_adaptive_prune);
    strOpt("--gp-observation-archive", a.gp_observation_archive);
    strOpt("--gp-init", a.gp_init);
    strOpt("--restart", a.restart);
    intOpt("--gp-adaptive-prune-growth", a.gp_adaptive_prune_growth);
    intOpt("--gp-adaptive-prune-max", a.gp_adaptive_prune_max);
    boolOpt("--gp-resolution-dedup", a.gp_resolution_dedup);
    boolOpt("--gp-endpoint-symmetry", a.gp_endpoint_symmetry);
    intOpt("--gp-refit-cadence", a.gp_refit_cadence);
    boolOpt("--gp-outer-budget-per-image", a.gp_outer_budget_per_image);
    doubleOpt("--gp-variance-spread-factor", a.gp_variance_spread_factor);
    boolOpt("--gp-hssvd", a.use_hssvd_solver);
    boolOpt("--gp-hssvd-objective-contractions",
            a.use_hssvd_objective_contractions);
    doubleOpt("--gp-hssvd-dual-chop-tol", a.hssvd_dual_chop_tol);
    intOpt("--gp-hssvd-dual-randomized-sketch", a.hssvd_dual_randomized_sketch);
    boolOpt("--gp-hssvd-dual-lapack-rrr", a.hssvd_dual_lapack_rrr);
    intOpt("--gp-hssvd-local-active-set-size", a.hssvd_local_active_set_size);
    intOpt("--gp-hssvd-local-posterior-active-set-size",
           a.hssvd_local_posterior_active_set_size);
    intOpt("--neb-per-image-min-train", a.per_image_min_train);
    intOpt("--neb-per-image-knn", a.per_image_knn);
    intOpt("--gp-fps-history", a.gp_fps_history);
    boolOpt("--gp-map-warm-start", a.gp_map_warm_start);
    boolOpt("--gp-anneal-stage", a.gp_anneal_stage);
    intOpt("--gp-anneal-budget", a.gp_anneal_budget);
    intOpt("--gp-anneal-replicas", a.gp_anneal_replicas);
    intOpt("--gp-anneal-every", a.gp_anneal_every);
    intOpt("--gp-variance-subset", a.gp_variance_subset);
    doubleOpt("--ci-stencil-step", a.ci_stencil_step);
    parser.add(Option("--gp-opt-tol")
                   .argName("VALUE")
                   .handler([&](std::string_view value) {
                       a.gp_opt_tol =
                           gpr::cli::requireCliDouble("--gp-opt-tol", value);
#ifdef USE_CAPNP
                       a.gp_initialization.tolerance_func = a.gp_opt_tol;
                       a.gp_initialization.tolerance_sol = a.gp_opt_tol;
#endif
                   }));
    doubleOpt("--theta-shift-skip-tol", a.theta_shift_skip_tol);
    boolOpt("--theta-shift-skip-auto", a.theta_shift_skip_auto);
    boolOpt("--scalefree-trust", a.scalefree_trust);
    doubleOpt("--scalefree-tau", a.scalefree_tau);
    boolOpt("--ls-prior", a.ls_prior);
    boolOpt("--gp-lognormal-magn-prior", a.lognormal_magn_prior);
    boolOpt("--gp-ls-seed-chemical-floor", a.ls_seed_chemical_floor);
    boolOpt("--principled-nugget", a.principled_nugget);
    boolOpt("--gp-subset-failure-escalation", a.subset_failure_escalation);
    boolOpt("--gp-skip-unchanged-subset-fit", a.skip_unchanged_subset_fit);
    boolOpt("--gp-evidence-refit-trigger", a.evidence_refit_trigger);
    doubleOpt("--kappa-max", a.kappa_max);
    doubleOpt("--gp-initial-log-move", a.gp_initial_log_move);
    parser.add(Option("--gp-initial-log-move-scope")
                   .argName("SCOPE")
                   .handler([&a](std::string_view v) {
                       if (v == "first-step")
                           a.gp_initial_log_move_session = false;
                       else if (v == "session")
                           a.gp_initial_log_move_session = true;
                       else
                           throw std::invalid_argument(
                               "--gp-initial-log-move-scope requires "
                               "first-step or session");
                   }));
    intOpt("--scalapack-block-size", a.scalapack_block_size);
    intOpt("--scalapack-nprow", a.scalapack_nprow);

    // -- Trust / certificates --
    boolOpt("--use-adaptive-trust", a.use_adaptive_trust);
    boolOpt("--rho-trust", a.rho_trust);
    doubleOpt("--trust-radius", a.trust_radius);
    doubleOpt("--trust-adaptive-A", a.trust_adaptive_A);
    doubleOpt("--trust-adaptive-floor", a.trust_adaptive_floor);
    doubleOpt("--trust-t-min", a.trust_t_min);
    doubleOpt("--inner-unc-relative", a.inner_unc_relative);
    doubleOpt("--unc-convergence", a.unc_convergence);
    boolOpt("--restricted-variance-acquisition",
            a.restricted_variance_acquisition);
    doubleOpt("--ucb-kappa", a.ucb_kappa);
    triOpt("--use-triplet", a.use_triplet);
    triOpt("--dimer-use-global-gp", a.dimer_use_global_gp);
    triOpt("--dimer-analytic-curvature", a.dimer_analytic_curvature);
    intOpt("--gp-hutch-probes", a.hutch_num_probes);
    doubleOpt("--inner-conv-tol", a.inner_conv_tol);
    doubleOpt("--gp-tol-divisor", a.gp_tol_divisor);
    intOpt("--num-bigiter-initparam", a.num_bigiter_initparam);
    doubleOpt("--trust-delta-explore", a.trust_delta_explore);
    intOpt("--trust-half-life", a.trust_half_life);
    doubleOpt("--trust-ratio-at-limit", a.trust_ratio_at_limit);
    parser.add(
        Option("--use-prune")
            .argName("BOOL")
            .handler(
                [&a, bopt](std::string_view value) {
                    (void)bopt("--use-prune", value);
                    a.use_prune = false;
                    std::cerr
                        << "warning: --use-prune is deprecated and ignored; "
                           "use --gp-adaptive-prune for bounded active sets\n";
                }));
    parser.add(Option("--no-prune").handler([&a] {
        a.use_prune = false;
        std::cerr << "warning: --no-prune is deprecated and ignored\n";
    }));
    doubleOpt("--variance-accept-tau", a.variance_accept_tau);
    doubleOpt("--variance-accept-tau-relative", a.variance_accept_tau_relative);
    doubleOpt("--imspe-refit-skip-relative-tol",
              a.imspe_refit_skip_relative_tol);

    // -- Oracle / potential --
    gpr::cli::addPotentialOptions(parser, a, [](std::string_view value) {
        str_storage.emplace_back(value);
        return str_storage.back().c_str();
    });
    parser.add(Option("--metatomic-rotations")
                   .argName("N")
                   .handler([&a](std::string_view value) {
                       a.metatomic_rotations =
                           Argum::parseIntegral<long>(value);
                       if (a.metatomic_rotations < 0)
                           throw std::invalid_argument(
                               "--metatomic-rotations must be nonnegative");
                       a.potential_overrides.insert("n_symmetry_rotations");
                   }));
    parser.add(
        Option("--metatomic-lebedev")
            .argName("N")
            .handler([&a](std::string_view v) {
                a.metatomic_lebedev =
                    gpr::cli::requireCliInt("--metatomic-lebedev", v);
                if (a.metatomic_lebedev != 0 && a.metatomic_lebedev != 6 &&
                    a.metatomic_lebedev != 14 && a.metatomic_lebedev != 26) {
                    std::cerr << "invalid --metatomic-lebedev: " << v
                              << " (expected 0, 6, 14, or 26)\n";
                    std::exit(1);
                }
            }));
    boolOpt("--oracle-ira-align", a.oracle_ira_align);
    parser.add(Option("--metatomic-so3-probe")
                   .argName("BOOL")
                   .handler([&a, bopt](std::string_view value) {
                       a.metatomic_so3_probe =
                           bopt("--metatomic-so3-probe", value);
                       a.potential_overrides.insert("so3_probe_scatter");
                   }));
    parser.add(Option("--metatomic-deterministic")
                   .argName("BOOL")
                   .handler([&a, bopt](std::string_view value) {
                       a.metatomic_deterministic =
                           bopt("--metatomic-deterministic", value);
                       a.potential_overrides.insert("torch_determinism");
                   }));
    parser.add(Option("--metatomic-so3-policy")
                   .argName("VALUE")
                   .handler([&a](std::string_view v) {
                       a.metatomic_so3_policy = parseMetatomicSO3Policy(v);
                   }));
    doubleOpt("--max-wall-seconds", a.max_wall_seconds);
    intOpt("--band-refinements", a.band_refinements);
    doubleOpt("--band-certificate-force-scale", a.band_certificate_force_scale);
    doubleOpt("--first-attempt-wall-seconds", a.first_attempt_wall_seconds);
    boolOpt("--gp-manifold-chart", a.gp_manifold_chart);
    doubleOpt("--saddle-polish-force", a.saddle_polish_force);
    intOpt("--saddle-polish-max-steps", a.saddle_polish_max_steps);
    parser.add(Option("--metatomic-uncertainty")
                   .argName("RMS")
                   .handler([&a](std::string_view value) {
                       a.metatomic_uncertainty =
                           Argum::parseFloatingPoint<double>(value);
                       a.potential_overrides.insert("uncertainty_threshold");
                   }));
    strOpt("--nwchem-basis", a.nwchem_basis);
    strOpt("--nwchem-theory", a.nwchem_theory);
    strOpt("--nwchem-scf-type", a.nwchem_scf_type);
    strOpt("--nwchem-dft-xc", a.nwchem_dft_xc);
    doubleOpt("--nwchem-dft-energy-convergence",
              a.nwchem_dft_energy_convergence);
    intOpt("--nwchem-charge", a.nwchem_charge);
    intOpt("--nwchem-multiplicity", a.nwchem_multiplicity);

    // -- Output / report --
    cstrOpt("--output", a.output);
    strOpt("--mlflow-store", a.mlflow_store);
    strOpt("--mlflow-tracking-uri", a.mlflow_tracking_uri);
    strOpt("--mlflow-experiment", a.mlflow_experiment);
    strOpt("--mlflow-run-name", a.mlflow_run_name);
    parser.add(Option("--mlflow-tag")
                   .argName("KEY=VALUE")
                   .handler([&](std::string_view v) {
                       a.mlflow_tags.emplace_back(v);
                   }));
    doubleOpt("--mlflow-timeout-seconds", a.mlflow_timeout_seconds);
    cstrOpt("--write-con", a.con_output);
    cstrOpt("--con-output", a.con_output);
    cstrOpt("--oracle-stencil", a.oracle_stencil_output);
    doubleOpt("--oracle-stencil-step", a.oracle_stencil_step);
    boolOpt("--trace-band-history", a.trace_band_history);
    flagFalse("--no-trace-band-history", a.trace_band_history);
    boolOpt("--gp-trace", a.gp_trace);
    boolOpt("--full-h5", a.full_h5);
    cstrOpt("--trace-con", a.trace_con_output);
    intOpt("--gp-report-level", a.gp_report_level);
    boolOpt("--profile-predict-mean", a.profile_predict_mean);
    boolOpt("--profile-energy-split", a.profile_energy_split);
    boolOpt("--profile-gradient-split", a.profile_gradient_split);

    try {
        parser.parse(argc, argv);
    } catch (const Argum::ParsingException& ex) {
        std::cerr << colorizer.error(ex.message()) << '\n';
        std::exit(1);
    }
    // Each seeding flag selects its initializer on its own. The band
    // builder gates every IDPP variant on use_idpp and reads use_sidpp
    // and sidpp_geodesic as the variant, so a request for SIDPP or for the
    // geodesic SIDPP turns the gate on. Without this, --sidpp-geodesic true
    // alone left the band at the linear interpolation.
    if (a.sidpp_geodesic) {
        a.use_sidpp = true;
        a.use_idpp = true;
    } else if (a.sidpp_requested) {
        a.use_idpp = true;
    }

#ifndef USE_CAPNP
    if (a.config_file != nullptr) {
        std::cerr << "--config requires a build with use_capnp=true\n";
        std::exit(1);
    }
#endif

    if (!(a.oracle_stencil_step > 0.0) ||
        !std::isfinite(a.oracle_stencil_step)) {
        std::cerr << "--oracle-stencil-step must be finite and positive\n";
        std::exit(1);
    }
    if (!std::isfinite(a.max_wall_seconds) || a.max_wall_seconds < 0.0) {
        std::cerr << "--max-wall-seconds must be finite and nonnegative\n";
        std::exit(1);
    }
    if (a.max_iterations < 0) {
        std::cerr << "--max-iterations must be nonnegative\n";
        std::exit(1);
    }
    gpr::neb::GPNEBConfig::requireLbfgsNewtonAgreement(
        a.lbfgs_newton_agreement);
    gpr::detail::validateRigidNullDeflationConfiguration(
        a.use_rigid_null_deflation, a.principled_nugget);
    if (!a.dump_cli_args && (!a.reactant_file || !a.product_file)) {
        std::cerr
            << "Usage: gprn --reactant <r.con> --product <p.con> "
               "[--nimages N] --potential <name> [--model path.pt2] "
               "[--nebmode standard|aie|oie|gp_aie|gp_oie|gp_local] "
               "[--converged-force eV/A] "
               "[--max-iterations N] [--neb-max-inner-iter N] "
               "[--oie-fixed-point-measured-step true|false] "
               "[--oie-fixed-point-reparam true|false] "
               "[--oie-hook-reparam true|false] "
               "[--output gpr_neb_out.h5] [--write-con neb.con] "
               "[--acquisition priorityCascade|tpe|psbax|ucb|imspe|ei|"
               "max_variance|max_force|thompson] [--trace-band-history true] "
               "[--trace-con neb_trace.con] "
               "[--scalefree-trust true|false] [--scalefree-tau <double>] "
               "[--ls-prior true|false] "
               "[--gp-lognormal-magn-prior true|false] "
               "[--principled-nugget true|false] "
               "[--gp-subset-failure-escalation true|false] "
               "[--gp-skip-unchanged-subset-fit true|false] "
               "[--gp-evidence-refit-trigger true|false] "
               "[--kappa-max <double>] [--gp-initial-log-move <double>] "
               "[--gp-initial-log-move-scope first-step|session] "
               "[--nwchem-basis <basis>] [--nwchem-theory scf|dft|b3lyp|...] "
               "[--nwchem-scf-type <rhf|uhf|rohf|xc>] "
               "[--nwchem-dft-xc <xc>] "
               "[--nwchem-dft-energy-convergence <hartree>] "
               "[--nwchem-charge <integer>] "
               "[--nwchem-multiplicity <2S+1>] "
               "[--config run.toml|params.bin]\n";
        std::exit(1);
    }
    return a;
}

// Prints every CliArgs field as a sorted "key=value" line, then the
// caller exits. Equivalence harness for the argum CLI port: this
// listing is captured before and after the parser rewrite, and the two
// captures must be byte-identical for the same argv.
std::vector<std::string> cliArgLines(const CliArgs& a)
{
    auto cstr = [](const char* s) {
        return s ? std::string(s) : std::string();
    };
    auto bstr = [](bool b) { return std::string(b ? "true" : "false"); };
    auto dstr = [](double v) {
        std::ostringstream oss;
        oss << std::setprecision(17) << v;
        return oss.str();
    };

    std::vector<std::string> lines;
    lines.reserve(160);
    auto add = [&](const std::string& key, const std::string& value) {
        lines.push_back(key + "=" + value);
    };

    add("gp_environment_types", cstr(a.gp_environment_types));
    add("gp_population_prior", cstr(a.gp_population_prior));
    add("gp_nonperiodic", bstr(a.gp_nonperiodic));
    add("molecular_rigid_motion", bstr(a.remove_molecular_rigid_motion));
    add("gp_frozen_activation_distance", dstr(a.gp_frozen_activation_distance));
    add("nn_frozen", std::to_string(a.nn_frozen));
    add("nn_auto", bstr(a.nn_auto));
    add("evict_frozen", bstr(a.evict_frozen));
    add("gp_manifold_chart", bstr(a.gp_manifold_chart));
    add("reactant_file", cstr(a.reactant_file));
    add("product_file", cstr(a.product_file));
    add("config_file", cstr(a.config_file));
    add("n_images", std::to_string(a.n_images));
    add("potential", a.potential);
    add("model_path", cstr(a.model_path));
    add("potential_config", a.potential_config);
    add("nebmode", a.nebmode);
    add("climbing_image", bstr(a.climbing_image));
    add("climbing_image_converged_only", bstr(a.climbing_image_converged_only));
    add("kernel_support_freezes_band", bstr(a.kernel_support_freezes_band));
    add("ci_activation_tol", dstr(a.ci_activation_tol));
    add("ci_activation_factor", dstr(a.ci_activation_factor));
    add("converged_force", dstr(a.converged_force));
    add("convergence_force_norm", a.convergence_force_norm);
    add("max_iterations", std::to_string(a.max_iterations));
    add("spring_constant", dstr(a.spring_constant));
    add("spring_constant_min", dstr(a.spring_constant_min));
    add("neb_max_inner_iter", std::to_string(a.neb_max_inner_iter));
    add("oie_fixed_point_measured_step", bstr(a.oie_fixed_point_measured_step));
    add("oie_fixed_point_reparam", bstr(a.oie_fixed_point_reparam));
    add("oie_hook_reparam", bstr(a.oie_hook_reparam));
    add("lbfgs_max_move", dstr(a.lbfgs_max_move));
    add("lbfgs_memory", std::to_string(a.lbfgs_memory));
    add("band_engine", a.band_engine);
    add("lbfgs_inverse_curvature", dstr(a.lbfgs_inverse_curvature));
    add("lbfgs_finite_difference", dstr(a.lbfgs_finite_difference));
    add("lbfgs_auto_scale", bstr(a.lbfgs_auto_scale));
    add("lbfgs_angle_reset", bstr(a.lbfgs_angle_reset));
    add("lbfgs_distance_reset", bstr(a.lbfgs_distance_reset));
    add("lbfgs_sketch_history", std::to_string(a.lbfgs_sketch_history));
    add("lbfgs_sketch_seed", std::to_string(a.lbfgs_sketch_seed));
    add("lbfgs_sketch_h0_rank", std::to_string(a.lbfgs_sketch_h0_rank));
    add("lbfgs_sketch_h0_eps", dstr(a.lbfgs_sketch_h0_eps));
    add("lbfgs_newton_agreement", dstr(a.lbfgs_newton_agreement));
    add("reparam_period", std::to_string(a.reparam_period));
    add("reparam_tol", dstr(a.reparam_tol));
    add("eon_inner_mode", bstr(a.eon_inner_mode));
    add("use_mmf", bstr(a.use_mmf));
    add("mmf_handoff_policy", mmfHandoffPolicyName(a.mmf_handoff_policy));
    add("rg_minmode_dimer", bstr(a.rg_minmode_dimer));
    add("mmf_trigger_force", dstr(a.mmf_trigger_force));
    add("mmf_trigger_factor", dstr(a.mmf_trigger_factor));
    add("mmf_max_steps", std::to_string(a.mmf_max_steps));
    add("mmf_angle_tol", dstr(a.mmf_angle_tol));
    add("mmf_max_phases", std::to_string(a.mmf_max_phases));
    add("mmf_max_inner_iter", std::to_string(a.mmf_max_inner_iter));
    add("dimer_kappa_beta", std::to_string(a.dimer_kappa_beta));
    add("mmf_max_rot_iter", std::to_string(a.mmf_max_rot_iter));
    add("mmf_eval_image1", bstr(a.mmf_eval_image1));
    add("mmf_perturb", dstr(a.mmf_perturb));
    add("mmf_keep_improving", bstr(a.mmf_keep_improving));
    add("endpoint_assign", bstr(a.endpoint_assign));
    add("endpoint_assign_kmax", dstr(a.endpoint_assign_kmax));
    add("midrun_realign", bstr(a.midrun_realign));
    add("use_idpp", bstr(a.use_idpp));
    add("use_sidpp", bstr(a.use_sidpp));
    add("sidpp_alpha", dstr(a.sidpp_alpha));
    add("sidpp_geodesic", bstr(a.sidpp_geodesic));
    add("geodesic_retraction", bstr(a.geodesic_retraction));
    add("use_relative_neighborhood_graph",
        bstr(a.use_relative_neighborhood_graph));
    add("use_geodesic_image_prior", bstr(a.use_geodesic_image_prior));
    add("use_geometric_spring", bstr(a.use_geometric_spring));
    add("uncertainty_aware_projection", bstr(a.uncertainty_aware_projection));
    add("acquisition", std::string(magic_enum::enum_name(a.acquisition)));
    add("use_three_phase_picker", bstr(a.use_three_phase_picker));
    add("seed_full_chain", bstr(a.seed_full_chain));
    add("secant_hessian_method", a.secant_hessian_method);
    add("secant_hessian_consistency", bstr(a.secant_hessian_consistency));
    add("secant_quadratic_mean", bstr(a.secant_quadratic_mean));
    add("secant_seed_curvature", bstr(a.secant_seed_curvature));
    add("secant_consistency_tolerance", dstr(a.secant_consistency_tolerance));
    add("secant_fd_step", dstr(a.secant_fd_step));
    add("evals_per_iter", std::to_string(a.evals_per_iter));
    add("seed", std::to_string(a.seed));
    add("linalg_threads", std::to_string(a.linalg_threads));
    add("linalg_mode",
        gpr::linalg::distributedFactorizationName(a.linalg_mode));
    add("kernel_threads", std::to_string(a.kernel_threads));
    add("environment_gpu_library", a.environment_gpu_library);
    add("training_product_library", a.training_product_library);
    add("output", cstr(a.output));
    add("con_output", cstr(a.con_output));
    add("oracle_stencil_output", cstr(a.oracle_stencil_output));
    add("oracle_stencil_step", dstr(a.oracle_stencil_step));
    add("trace_band_history", bstr(a.trace_band_history));
    add("trace_con_output", cstr(a.trace_con_output));
    add("full_h5", bstr(a.full_h5));
    add("gp_trace", bstr(a.gp_trace));
    add("oracle_path", a.oracle_path);
    add("potential_library", a.potential_library);
    add("potential_params", a.potential_params);
    add("engine_dir", a.engine_dir);
    add("device", a.device);
    add("task_name", a.task_name);
    add("uma_charge", std::to_string(a.uma_charge));
    add("uma_spin", std::to_string(a.uma_spin));
    add("lammps_params", a.lammps_params);
    add("cpmd_scf_max_iter", std::to_string(a.cpmd_scf_max_iter));
    add("cpmd_scf_convergence", std::to_string(a.cpmd_scf_convergence));
    add("cp2k_max_scf", std::to_string(a.cp2k_max_scf));
    add("cp2k_eps_scf", std::to_string(a.cp2k_eps_scf));
    add("metatomic_rotations", std::to_string(a.metatomic_rotations));
    add("metatomic_lebedev", std::to_string(a.metatomic_lebedev));
    add("oracle_ira_align", bstr(a.oracle_ira_align));
    add("metatomic_so3_probe", bstr(a.metatomic_so3_probe));
    add("metatomic_deterministic", bstr(a.metatomic_deterministic));
    add("metatomic_so3_policy",
        std::string(magic_enum::enum_name(a.metatomic_so3_policy)));
    add("max_wall_seconds", dstr(a.max_wall_seconds));
    add("band_refinements", std::to_string(a.band_refinements));
    add("band_certificate_force_scale", dstr(a.band_certificate_force_scale));
    add("band_midpoint_certificate", bstr(a.band_midpoint_certificate));
    add("ci_index_certificate", bstr(a.ci_index_certificate));
    add("force_stop_certificate",
        bstr(a.force_stop_certificate || a.oracle_stencil_output != nullptr));
    add("band_leak_bound", bstr(a.band_leak_bound));
    add("irc_certificate", bstr(a.irc_certificate));
    add("irc_saddle_hessian", a.irc_saddle_hessian);
    add("vibrational_stencil", a.vibrational_stencil);
    add("first_attempt_wall_seconds", dstr(a.first_attempt_wall_seconds));
    add("metatomic_uncertainty", dstr(a.metatomic_uncertainty));
    add("uncertainty_mode", cstr(a.uncertainty_mode));
    add("variance_convention", a.variance_convention);
    add("stable_posterior_variance", bstr(a.stable_posterior_variance));
    add("hyperparameter_mode", cstr(a.hyperparameter_mode));
    add("rgsaddle_library", cstr(a.rgsaddle_library));
    add("index_test", cstr(a.index_test));
    add("sella_min", bstr(a.sella_min));
    add("hyperparameter_objective", cstr(a.hyperparameter_objective));
    add("use_psis_laplace", bstr(a.use_psis_laplace));
    add("use_psis_deterministic", bstr(a.use_psis_deterministic));
    add("use_delta_method", bstr(a.use_delta_method));
    add("rff_features", a.rff_features == -1 ? std::string("auto")
                                             : std::to_string(a.rff_features));
    add("rff_force_tol_fraction", dstr(a.rff_force_tol_fraction));
    add("gp_local_tier", bstr(a.gp_local_tier));
    add("use_hssvd_solver", bstr(a.use_hssvd_solver));
    add("use_hssvd_objective_contractions",
        bstr(a.use_hssvd_objective_contractions));
    add("hssvd_dual_chop_tol", dstr(a.hssvd_dual_chop_tol));
    add("hssvd_dual_randomized_sketch",
        std::to_string(a.hssvd_dual_randomized_sketch));
    add("hssvd_dual_lapack_rrr", bstr(a.hssvd_dual_lapack_rrr));
    add("hssvd_local_active_set_size",
        std::to_string(a.hssvd_local_active_set_size));
    add("hssvd_local_posterior_active_set_size",
        std::to_string(a.hssvd_local_posterior_active_set_size));
    add("per_image_min_train", std::to_string(a.per_image_min_train));
    add("per_image_knn", std::to_string(a.per_image_knn));
    add("disable_output_norm", bstr(a.disable_output_norm));
    add("output_scale_floor", bstr(a.output_scale_floor));
    add("use_zbl_prior_mean", bstr(a.use_zbl_prior_mean));
    add("use_rigid_null_deflation", bstr(a.use_rigid_null_deflation));
    add("use_ff_prior_mean", bstr(a.use_ff_prior_mean));
    add("gp_learn_noise", bstr(a.gp_learn_noise));
    add("gp_robust_nu", dstr(a.gp_robust_nu));
    add("gp_fit_step_stop", bstr(a.gp_fit_step_stop));
    add("gp_virtual_obs", bstr(a.gp_virtual_obs));
    add("gp_virtual_obs_noise", dstr(a.gp_virtual_obs_noise));
    add("model_profile", a.model_profile);
    add("gp_active_posterior", bstr(a.gp_active_posterior));
    add("gp_environment_residuals", bstr(a.gp_environment_residuals));
    add("gp_metric_kernel", a.gp_metric_kernel);
    add("gp_metric_kernel_only", bstr(a.gp_metric_kernel_only));
    add("gp_atomic_environments", bstr(a.gp_atomic_environments));
    add("gp_additive_pair_residuals", bstr(a.gp_additive_pair_residuals));
    add("gp_prior_mean_statistic", a.gp_prior_mean_statistic);
    add("gp_pair_cutoff", dstr(a.gp_pair_cutoff));
    add("gp_pair_cutoff_width", dstr(a.gp_pair_cutoff_width));
    add("scalapack_block_size", std::to_string(a.scalapack_block_size));
    add("scalapack_nprow", std::to_string(a.scalapack_nprow));
    add("profile_predict_mean", bstr(a.profile_predict_mean));
    add("profile_energy_split", bstr(a.profile_energy_split));
    add("profile_gradient_split", bstr(a.profile_gradient_split));
    add("theta_shift_skip_tol", dstr(a.theta_shift_skip_tol));
    add("theta_shift_skip_auto", bstr(a.theta_shift_skip_auto));
    add("gp_fps_history", std::to_string(a.gp_fps_history));
    add("gp_map_warm_start", bstr(a.gp_map_warm_start));
    add("gp_anneal_stage", bstr(a.gp_anneal_stage));
    add("gp_anneal_budget", std::to_string(a.gp_anneal_budget));
    add("gp_anneal_replicas", std::to_string(a.gp_anneal_replicas));
    add("gp_anneal_every", std::to_string(a.gp_anneal_every));
    add("gp_variance_subset", std::to_string(a.gp_variance_subset));
    add("gp_opt_tol", dstr(a.gp_opt_tol));
    add("gp_report_level", std::to_string(a.gp_report_level));
    add("trust_metric", a.trust_metric);
    add("use_adaptive_trust", bstr(a.use_adaptive_trust));
    add("rho_trust", bstr(a.rho_trust));
    add("trust_radius", dstr(a.trust_radius));
    add("trust_adaptive_A", dstr(a.trust_adaptive_A));
    add("trust_adaptive_floor", dstr(a.trust_adaptive_floor));
    add("trust_t_min", dstr(a.trust_t_min));
    add("inner_unc_relative", dstr(a.inner_unc_relative));
    add("unc_convergence", dstr(a.unc_convergence));
    add("restricted_variance_acquisition",
        bstr(a.restricted_variance_acquisition));
    add("ucb_kappa", dstr(a.ucb_kappa));
    add("use_triplet", std::to_string(a.use_triplet));
    add("dimer_use_global_gp", std::to_string(a.dimer_use_global_gp));
    add("hutch_num_probes", std::to_string(a.hutch_num_probes));
    add("inner_conv_tol", dstr(a.inner_conv_tol));
    add("gp_tol_divisor", dstr(a.gp_tol_divisor));
    add("num_bigiter_initparam", std::to_string(a.num_bigiter_initparam));
    add("trust_delta_explore", dstr(a.trust_delta_explore));
    add("trust_half_life", std::to_string(a.trust_half_life));
    add("trust_ratio_at_limit", dstr(a.trust_ratio_at_limit));
    add("use_prune", bstr(a.use_prune));
    add("variance_accept_tau", dstr(a.variance_accept_tau));
    add("variance_accept_tau_relative", dstr(a.variance_accept_tau_relative));
    add("mmf_imspe_soft_threshold", dstr(a.mmf_imspe_soft_threshold));
    add("imspe_refit_skip_relative_tol", dstr(a.imspe_refit_skip_relative_tol));
    add("scalefree_trust", bstr(a.scalefree_trust));
    add("scalefree_tau", dstr(a.scalefree_tau));
    add("ls_prior", bstr(a.ls_prior));
    add("lognormal_magn_prior", bstr(a.lognormal_magn_prior));
    add("gp_ls_seed_chemical_floor", bstr(a.ls_seed_chemical_floor));
    add("principled_nugget", bstr(a.principled_nugget));
    add("gp_subset_failure_escalation", bstr(a.subset_failure_escalation));
    add("gp_skip_unchanged_subset_fit", bstr(a.skip_unchanged_subset_fit));
    add("gp_evidence_refit_trigger", bstr(a.evidence_refit_trigger));
    add("kappa_max", dstr(a.kappa_max));
    add("gp_initial_log_move", dstr(a.gp_initial_log_move));
    add("gp_initial_log_move_scope",
        a.gp_initial_log_move_session ? "session" : "first-step");
    add("nwchem_basis", a.nwchem_basis);
    add("nwchem_theory", a.nwchem_theory);
    add("nwchem_scf_type", a.nwchem_scf_type);
    add("nwchem_dft_xc", a.nwchem_dft_xc);
    add("nwchem_dft_energy_convergence", dstr(a.nwchem_dft_energy_convergence));
    add("nwchem_charge", std::to_string(a.nwchem_charge));
    add("nwchem_multiplicity", std::to_string(a.nwchem_multiplicity));
    add("dump_cli_args", bstr(a.dump_cli_args));
    add("no_cite", bstr(a.no_cite));
    add("quiet", bstr(a.quiet));
    add("verbose", bstr(a.verbose));
    add("mlflow_store", a.mlflow_store);
    add("mlflow_tracking_uri", a.mlflow_tracking_uri);
    add("mlflow_experiment", a.mlflow_experiment);
    add("mlflow_run_name", a.mlflow_run_name);

    std::sort(lines.begin(), lines.end());
    return lines;
}

void dumpCliArgs(const CliArgs& a)
{
    for (const auto& line: cliArgLines(a))
        std::cout << line << "\n";
    for (const auto& line: gpr::abi::reportLines())
        std::cout << line << "\n";
    std::cout << gpr::startup::annealLine(a.gp_anneal_stage) << "\n";
    std::cout << gpr::startup::linalgLine(
                     gpr::linalg::distributedFactorizationName(a.linalg_mode),
                     a.linalg_threads)
              << "\n";
}

/// Start the tracking run on the writer rank: every CLI value is a
/// parameter, the identity is written next to the output so a later stage
/// (validation) can attach its own metrics to the same run.
std::unique_ptr<gpr::track::MlflowRun> startTrackingRun(const CliArgs& cli,
                                                        int rank)
{
    if (rank != 0) return nullptr;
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
    options.tags["binary"] = "gprn";
    auto run = gpr::track::MlflowRun::start(options);
    if (!run) return nullptr;
    for (const auto& line: cliArgLines(cli)) {
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        run->logParam(line.substr(0, eq), line.substr(eq + 1));
    }
    run->flush();
    const std::filesystem::path output = cli.output ? cli.output : "";
    const std::filesystem::path identity =
        (output.has_parent_path() ? output.parent_path()
                                  : std::filesystem::path(".")) /
        "mlflow.run.json";
    std::ofstream(identity) << run->identityJson() << "\n";
    gpr::track::setActiveRun(run.get());
    return run;
}

// ---- .con loader -----------------------------------------------------

struct LoadedFrame {
    Eigen::VectorXd positions;        // flat 3*N
    std::vector<int> atomic_numbers;  // length N
    std::vector<char> moving_atoms;   // length N, true for non-fixed atoms
    std::vector<uint64_t> atom_ids;   // readcon spec-v3 column 5: the
                                      // original atom index of each
                                      // slot; follows the atom through
                                      // every permutation we apply
    bool any_fixed = false;           // frame carries fixed atoms
    std::array<double, 9> box{};      // row-major 3x3
    bool has_cell = false;            // CON declared a MIC lattice
    // Present only when the file has a finite energy and a force on every
    // atom. A geometry-only endpoint leaves this empty and the search buys
    // the evaluation.
    double energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd forces;
    bool has_energy_forces = false;
    // False after a rotation or re-pairing: the stored forces no longer
    // belong to the coordinates the band will use.
    bool forces_follow_positions = true;
};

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

    [[nodiscard]] const char* get() const
    {
        return text.empty() ? nullptr : text.c_str();
    }
};

std::string formatLatticeNumber(double value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument(
            "lattice_vectors value is not a finite decimal");
    char buf[64];
    const auto written = std::to_chars(buf, buf + sizeof buf, value,
                                       std::chars_format::general, 17);
    if (written.ec != std::errc{})
        throw std::invalid_argument(
            "lattice_vectors value is not a finite decimal");
    return std::string(buf, written.ptr);
}

// Leading comma and a lattice_vectors member, or empty when the key is
// absent. Band and trace writers splice this into metadata they already
// emit, and only when the reactant template carries the key.
std::string latticeVectorsJsonMember(const char* metadata_json)
{
    std::array<double, 9> lattice{};
    if (!gpr::io::readConLatticeVectors(metadata_json, lattice)) return {};
    std::string out = ", \"lattice_vectors\": [";
    for (int row = 0; row < 3; ++row) {
        if (row > 0) out += ',';
        out += '[';
        for (int col = 0; col < 3; ++col) {
            if (col > 0) out += ',';
            out += formatLatticeNumber(
                lattice[static_cast<std::size_t>(3 * row + col)]);
        }
        out += ']';
    }
    out += ']';
    return out;
}

LoadedFrame loadCon(const char* path)
{
    ::gpr::readcon_abi::requireCompatibleLibrary();
    readcon::RKRConFrame* frame = readcon::rkr_read_first_frame(path);
    if (!frame) {
        std::cerr << "could not read .con: " << path << "\n";
        std::exit(1);
    }
    readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
    if (!cf) {
        readcon::free_rkr_frame(frame);
        std::cerr << "could not parse frame: " << path << "\n";
        std::exit(1);
    }

    gpr::AtomsConfiguration atoms_config;
    gpr::Coord R_init;
    gpr::InputParameters
        params;  // defaulted; only the geometry path
                 // touches it via loadAtomsConfigurationFromFrame.
    const FrameMetadata metadata(params, frame);
    gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms_config, R_init, params);

    LoadedFrame out;
    const Eigen::Index n_cols = R_init.cols();
    const Eigen::Index n_atoms = n_cols / 3;
    out.positions.resize(n_cols);
    for (Eigen::Index k = 0; k < n_cols; ++k)
        out.positions[k] = R_init(0, k);

    out.atomic_numbers.resize(static_cast<size_t>(n_atoms));
    for (Eigen::Index i = 0; i < n_atoms; ++i)
        out.atomic_numbers[static_cast<size_t>(i)] =
            static_cast<int>(atoms_config.atomicNrs(0, i));

    const auto stored = gpr::io::frameEnergyForces(frame, *cf);
    if (stored.complete) {
        out.energy = stored.energy;
        out.forces = Eigen::Map<const Eigen::VectorXd>(
            stored.forces.data(),
            static_cast<Eigen::Index>(stored.forces.size()));
        out.has_energy_forces = true;
    }

    out.atom_ids.resize(static_cast<size_t>(n_atoms));
    out.moving_atoms.resize(static_cast<size_t>(n_atoms), 1);
    for (Eigen::Index i = 0; i < n_atoms; ++i) {
        const auto& atom = cf->atoms[static_cast<size_t>(i)];
        out.atom_ids[static_cast<size_t>(i)] = atom.atom_id;
        if (atom.is_fixed) {
            out.any_fixed = true;
            out.moving_atoms[static_cast<size_t>(i)] = 0;
        }
    }

    // A finite lattice_vectors basis in the metadata is the cell the
    // oracle was given (readcon CON-cell.1). Lengths and angles are the
    // fallback: exactly-90-degree cells keep the bit-exact diagonal box,
    // and anything else expands to the lower-triangular triclinic 3x3.
    // Fall back to the 25 A^3 box (Hermes ZBL eOn gh-188 workaround)
    // when the .con omits the cell.
    bool got_cell =
        (cf->cell[0] > 0.0) && (cf->cell[1] > 0.0) && (cf->cell[2] > 0.0);
    const bool orthogonal = (cf->angles[0] == 90.0) &&
                            (cf->angles[1] == 90.0) && (cf->angles[2] == 90.0);
    std::array<double, 9> lattice{};
    if (gpr::io::readConLatticeVectors(metadata.get(), lattice)) {
        out.box = lattice;
        got_cell = gpr::geometry::cellIsMicLattice(out.box);
    } else if (got_cell && !orthogonal) {
        out.box = gpr::io::cellMatrixFromLengthsAndAngles(
            {cf->cell[0], cf->cell[1], cf->cell[2]},
            {cf->angles[0], cf->angles[1], cf->angles[2]});
    } else {
        for (int d = 0; d < 3; ++d) {
            out.box[3 * d + d] = got_cell ? cf->cell[d] : 25.0;
        }
    }
    // 25 A cubic vacuum (Baker endpoints, omitted-cell fallback) is
    // the oracle box, not a MIC lattice. A stored basis uses the same
    // rule on the matrix itself.
    out.has_cell = got_cell && gpr::geometry::cellIsMicLattice(out.box);

    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);
    return out;
}

// Total wall-clock seconds spent inside the true-potential oracle
// (pot.force), summed across every GP-NEB outer pick and CI-dimer burst.
// Compared against the end-to-end Elapsed time, this splits the run into
// oracle vs GP/host work so the actual wall bottleneck is measured, not
// assumed. Printed at the end of a writer-rank-0 run.
// Only the gprn driver reads this, and that driver is compiled only with
// readcon; without the guard the definition is dead in every other build.
double g_oracle_seconds = 0.0;

gpr::neb::NEBMode parseNebMode(const std::string& s)
{
    if (s == "standard") return gpr::neb::NEBMode::Standard;
    if (s == "oie") return gpr::neb::NEBMode::OIE;
    if (s == "aie") return gpr::neb::NEBMode::AIE;
    if (s == "gp_aie") return gpr::neb::NEBMode::GP_AIE;
    if (s == "gp_oie") return gpr::neb::NEBMode::GP_OIE;
    if (s == "gp_local") return gpr::neb::NEBMode::GP_LOCAL;
    rejectFlagValue("--nebmode", s);
}

// Mirror of main.cpp's --uncertainty-mode dispatch (lines 387-441).
// Returns the resolved enum so the caller can wire it onto the
// GPNEBConfig + the GP. nullptr -> MAP (legacy default).
gpr::UncertaintyMode parseUncertaintyMode(const char* s)
{
    if (s == nullptr) return gpr::UncertaintyMode::MAP;
    if (std::strcmp(s, "map") == 0) return gpr::UncertaintyMode::MAP;
    if (std::strcmp(s, "laplace") == 0) return gpr::UncertaintyMode::LAPLACE;
    if (std::strcmp(s, "laplace-slice") == 0 ||
        std::strcmp(s, "laplace_slice") == 0)
        return gpr::UncertaintyMode::LAPLACE_SLICE;
    if (std::strcmp(s, "eb") == 0) return gpr::UncertaintyMode::EB;
    if (std::strcmp(s, "svgd") == 0) return gpr::UncertaintyMode::SVGD;
    if (std::strcmp(s, "bma") == 0) return gpr::UncertaintyMode::BMA;
    rejectFlagValue("--uncertainty-mode", s);
}

gpr::HyperparameterOptimizationMode parseHyperparameterMode(const char* s)
{
    if (s == nullptr) return gpr::HyperparameterOptimizationMode::INLA;
    if (std::strcmp(s, "map_lbfgs") == 0 || std::strcmp(s, "lbfgs") == 0 ||
        std::strcmp(s, "bb") == 0) {
        return gpr::HyperparameterOptimizationMode::MAP_LBFGS;
    }
    if (std::strcmp(s, "scg") == 0) {
        return gpr::HyperparameterOptimizationMode::SCG;
    }
    if (std::strcmp(s, "rgmin_scg") == 0) {
        return gpr::HyperparameterOptimizationMode::RGMIN_SCG;
    }
    // rgmin:<method> selects the solver axis; the method itself is
    // applied by the caller through setRgminMethod.
    if (std::strncmp(s, "rgmin:", 6) == 0) {
        return gpr::HyperparameterOptimizationMode::RGMIN_OPT;
    }
    if (std::strcmp(s, "inla") == 0) {
        return gpr::HyperparameterOptimizationMode::INLA;
    }
    rejectFlagValue("--hyperparameter-mode", s);
}

gpr::HyperparameterObjectiveMode parseHyperparameterObjectiveMode(const char* s)
{
    if (s == nullptr) return gpr::HyperparameterObjectiveMode::NLML;
    if (std::strcmp(s, "loo") == 0 || std::strcmp(s, "loocv") == 0 ||
        std::strcmp(s, "loo_cv") == 0) {
        return gpr::HyperparameterObjectiveMode::LOO;
    }
    if (std::strcmp(s, "local-loo") == 0 || std::strcmp(s, "local_loo") == 0) {
        return gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    }
    if (std::strcmp(s, "nlml") == 0) {
        return gpr::HyperparameterObjectiveMode::NLML;
    }
    rejectFlagValue("--hyperparameter-objective", s);
}

DistanceMetricType parseTrustMetric(const std::string& s)
{
    if (s == "max1dlog" || s == "max_1d_log") {
        return DistanceMetricType::MAX_1D_LOG;
    }
    if (s == "rmsd") return DistanceMetricType::RMSD;
    if (s == "emd") return DistanceMetricType::EMD;
    rejectFlagValue("--trust-metric", s);
}

gpr::GPModelProfile parseModelProfile(const std::string& s)
{
    if (s == "chemgp" || s == "chem_gp" || s == "CHEMGP") {
        return gpr::GPModelProfile::CHEMGP;
    }
    if (s == "gprd_zbl" || s == "gprd-zbl" || s == "GPRD_ZBL" || s == "zbl") {
        return gpr::GPModelProfile::GPRD_ZBL;
    }
    if (s == "extended" || s == "EXTENDED")
        return gpr::GPModelProfile::EXTENDED;
    rejectFlagValue("--gp-model-profile", s);
}

// Build the gp_setup callback that GPNEB will invoke once on entry to
// the GP-OIE branch. Reloads the reactant .con frame to populate
// (parameters, atoms_config) -- the same pair gprd builds via
// loadAtomsConfigurationFromFrame + the canonical GP-default block.
// Defaults mirror main.cpp lines 487-549.
std::function<void(gpr::InputParameters&, gpr::AtomsConfiguration&)>
makeGpSetup(
    const char* reactant_path, const char* environment_types_path,
    bool use_prune, int scalapack_block_size, int scalapack_nprow,
    bool profile_predict_mean, bool profile_energy_split,
    bool profile_gradient_split, double gp_opt_tol = 1e-3,
    int gp_report_level = 0, const char* product_path = nullptr,
    bool reactive_types = false, bool gp_nonperiodic = false,
    std::function<void(gpr::InputParameters&)> configure_parameters = {},
    double frozen_activation_distance = 0.0, int nn_frozen = 0,
    bool nn_auto = true, bool evict_frozen = false,
    bool use_rigid_null_deflation = false)
{
    return [reactant_path, environment_types_path, use_prune,
            scalapack_block_size, scalapack_nprow, profile_predict_mean,
            profile_energy_split, profile_gradient_split, gp_opt_tol,
            gp_report_level, product_path, reactive_types, gp_nonperiodic,
            configure_parameters = std::move(configure_parameters),
            frozen_activation_distance, nn_frozen, nn_auto, evict_frozen,
            use_rigid_null_deflation](gpr::InputParameters& params,
                                      gpr::AtomsConfiguration& atoms) {
        ::gpr::readcon_abi::requireCompatibleLibrary();
        readcon::RKRConFrame* frame =
            readcon::rkr_read_first_frame(reactant_path);
        if (!frame) {
            std::cerr << "gp_setup: could not read .con: " << reactant_path
                      << "\n";
            std::exit(1);
        }
        readcon::CFrame* cf = readcon::rkr_frame_to_c_frame(frame);
        if (!cf) {
            readcon::free_rkr_frame(frame);
            std::cerr << "gp_setup: could not parse frame from: "
                      << reactant_path << "\n";
            std::exit(1);
        }
        readcon::RKRConFrame* product_frame = nullptr;
        readcon::CFrame* product_cf = nullptr;
        if (reactive_types && product_path) {
            product_frame = readcon::rkr_read_first_frame(product_path);
            if (product_frame)
                product_cf = readcon::rkr_frame_to_c_frame(product_frame);
            if (!product_cf)
                std::cerr << "gp_setup: could not read product .con for "
                             "reactive atom types: "
                          << product_path << "\n";
        }
        gpr::Coord R_init;
        std::vector<int> reactive_atoms;
        params.gp_nonperiodic.value = gp_nonperiodic ? 1 : 0;
        // The loader activates the frozen atoms, so the radius is set first.
        if (frozen_activation_distance > 0.0)
            params.actdist_fro.value = frozen_activation_distance;
        params.nn_frozen.value = nn_frozen;
        params.nn_auto.value = nn_auto;
        params.evict_frozen.value = evict_frozen;
        const FrameMetadata metadata(params, frame);
        gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms, R_init, params,
                                                 product_cf, &reactive_atoms);
        if (product_cf) {
            std::cout << "GP atom types: " << reactive_atoms.size()
                      << " reactive atom(s)";
            for (int a: reactive_atoms)
                std::cout << " " << a;
            std::cout << "; pair types=" << atoms.n_pt << "\n";
        }
        if (product_cf) readcon::free_c_frame(product_cf);
        if (product_frame) readcon::free_rkr_frame(product_frame);
        readcon::free_c_frame(cf);
        readcon::free_rkr_frame(frame);

        if (environment_types_path) {
            gpr::io::loadEnvironmentAtomTypes(environment_types_path, atoms,
                                              params);
            std::cout << "GP environment pair types: " << atoms.n_pt
                      << " tied to " << atoms.n_base_pt << " base pair types\n";
        }

        gpr::CanonicalDimerDefaultOptions dimer_defaults;
        dimer_defaults.report_level = gp_report_level;
        dimer_defaults.use_prune = use_prune;
        dimer_defaults.actdist_fro = params.actdist_fro.value;
        dimer_defaults.nn_frozen = nn_frozen;
        dimer_defaults.nn_auto = nn_auto;
        dimer_defaults.evict_frozen = evict_frozen;
        gpr::applyCanonicalReadconDimerDefaults(params, dimer_defaults);

        // Canonical GP defaults. These are the same hyperparameter
        // priors / SCG settings the dimer uses; the gprn binary
        // re-uses them so the layered chain has the same numerical
        // baseline as gprd.
        //
        // Likelihood noise is fixed (LikGaussian::combineParameters is empty,
        // so SCG never optimizes sigma2). The historical gprd dimer value
        // 1e-5 collapses posterior max_var to ~1e-7 once NEB training grows
        // past ~50 rows under deterministic PET-MAD (force_noise=0), trapping
        // GP-OIE in posterior_unresolved thrash on Baker cells (campaign
        // 1517: 22/24 SIGTERM with plateaued max_oracle_F). Floor at 1e-4
        // (RMS ~0.01 eV/Angstrom) so the noise scale matches the force-pass
        // resolution band without loosening the 0.05 contract criterion.
        params.gp_sigma2.value = 1e-4;
        // Principled nugget (was 0.0 + data-dependent rescue ladder, which let
        // cond(K) float to wherever the minimal PD shift landed -> max|alpha|
        // swinging 1e5-1e8). A fixed relative nugget (outputs are standardized
        // to unit signal variance, so this is ~eps*signal) bounds cond ~ 1/eps
        // deterministically. Testing eps=1e-4 (cond ~1e4). See
        // project_kernel_conditioning_diagnosis.
        params.jitter_sigma2.value = 1e-4;
        // Keep the LikGaussian diagonal in the same physical units as
        // gp_sigma2 (no-output-norm classic path: y_scale=1).
        params.sigma2.value = 1e-4;
        params.magnSigma2.value = 0.0;
        params.constSigma2.value = 0.0;
        params.prior_mu.value = 0;
        params.prior_nu.value = 20;
        params.prior_s2.value = 1;
        params.optimization_alg.value = "SCG_opt";
        params.max_iter.value = 400;
        params.tolerance_func.value = gp_opt_tol;
        params.tolerance_sol.value = gp_opt_tol;
        params.lambda_limit.value = 1e16;
        params.lambda.value = 100.0;
        params.curvature_mode.value = "exact";
        params.check_derivative.value = "false";
        params.scalapack_block_size.value = scalapack_block_size;
        params.scalapack_nprow.value = scalapack_nprow;
        params.profile_predict_mean.value = profile_predict_mean;
        params.profile_energy_split.value = profile_energy_split;
        params.profile_gradient_split.value = profile_gradient_split;
        params.use_rigid_null_deflation.value = use_rigid_null_deflation;
        if (configure_parameters) configure_parameters(params);
    };
}

// ---- Run summary and HDF5 writers ---------------------------------------

// The scalars of a finished run, in the order and under the names the
// /summary group and the neb_summary frame metadata use.
std::vector<std::pair<std::string, double>> bandSummaryScalars(
    const gpr::neb::GPNEBResult& result,
    const gpr::neb::OCINEBOracleCallSummary& oracle_summary)
{
    return {
        {"barrier_eV", result.barrier_energy},
        {"barrier_reverse_eV", result.reverse_barrier_energy},
        {"n_outer_iter", static_cast<double>(oracle_summary.outer_iterations)},
        {"oracle_calls", static_cast<double>(oracle_summary.total)},
        {"oracle_calls_to_convergence",
         static_cast<double>(oracle_summary.to_convergence)},
        {"oracle_calls_endpoints",
         static_cast<double>(oracle_summary.endpoints)},
        {"oracle_calls_initial", static_cast<double>(oracle_summary.initial)},
        {"oracle_calls_outer", static_cast<double>(oracle_summary.outer)},
        {"oracle_calls_validation",
         static_cast<double>(oracle_summary.validation)},
        {"gp_hyperparameter_refits",
         static_cast<double>(oracle_summary.hyperparameter_refits)},
        {"gp_fixed_theta_refreshes",
         static_cast<double>(oracle_summary.fixed_theta_refreshes)},
        {"converged", result.converged ? 1.0 : 0.0},
        {"convergence_status",
         static_cast<double>(static_cast<int>(result.convergence_status))},
        {"max_energy_image", static_cast<double>(result.max_energy_image)},
    };
}

const char* convergenceStatusName(gpr::neb::GPNEBConvergenceStatus status)
{
    switch (status) {
        case gpr::neb::GPNEBConvergenceStatus::ForceTolerance:
            return "force_tolerance";
        case gpr::neb::GPNEBConvergenceStatus::ModelNoiseFloor:
            return "model_noise_floor";
        case gpr::neb::GPNEBConvergenceStatus::NotConverged:
            break;
    }
    return "not_converged";
}

// The run summary as one JSON object, written into the first band frame's
// metadata (key neb_summary) so readcon readers of the .con and its corpus
// see it. Integer counts are written as integers; a non-finite barrier is
// null.
std::string bandSummaryJson(
    const gpr::neb::GPNEBResult& result,
    const gpr::neb::OCINEBOracleCallSummary& oracle_summary)
{
    std::ostringstream json;
    json << "{\"schema\": \"gprn-neb-summary/1\"";
    for (const auto& [name, value]:
         bandSummaryScalars(result, oracle_summary)) {
        json << ", \"" << name << "\": ";
        if (name == "converged") {
            json << (value != 0.0 ? "true" : "false");
        } else if (!std::isfinite(value)) {
            json << "null";
        } else if (name.rfind("barrier", 0) == 0) {
            char number[32];
            std::snprintf(number, sizeof number, "%.17g", value);
            json << number;
        } else {
            json << static_cast<long long>(value);
        }
    }
    json << ", \"convergence_status_name\": \""
         << convergenceStatusName(result.convergence_status)
         << "\", \"units\": {\"energy\": \"eV\"}}";
    return json.str();
}

#ifdef WITH_HDF5
void dumpBandTrace(gpr::io::H5Dumper& dump, const gpr::neb::GPNEBResult& result)
{
    // The band state mixes measured and surrogate rows. A separate global
    // posterior snapshot carries its own exact geometries, means and variances.
    if (!result.band_trace.empty()) {
        const double n_trace = static_cast<double>(result.band_trace.size());
        dump.dump("/trace/n_records", &n_trace, 1);
        for (const auto& rec: result.band_trace) {
            const std::string base = "/trace/" + std::to_string(rec.outer);
            const double outer_d = static_cast<double>(rec.outer);
            dump.dump(base + "/outer", &outer_d, 1);
            if (rec.oracle_calls >= 0) {
                const double calls = static_cast<double>(rec.oracle_calls);
                dump.dump(base + "/oracle_calls", &calls, 1);
            }
            if (!rec.energies.empty())
                dump.dump(base + "/energies", rec.energies.data(),
                          rec.energies.size());
            if (!rec.posterior_energy_variance.empty())
                dump.dump(base + "/posterior_energy_variance",
                          rec.posterior_energy_variance.data(),
                          rec.posterior_energy_variance.size());
            if (!rec.neb_force_norm.empty())
                dump.dump(base + "/neb_force_norm", rec.neb_force_norm.data(),
                          rec.neb_force_norm.size());
            if (!rec.measured.empty())
                dump.dump(base + "/measured", rec.measured.data(),
                          rec.measured.size());
            const auto& mean = rec.global_posterior_mean;
            const auto& variance = rec.global_posterior_variance;
            if (mean.R.rows() > 0) {
                const double images = mean.R.rows();
                const double dof = mean.R.cols();
                dump.dump(base + "/global_gp/n_images", &images, 1);
                dump.dump(base + "/global_gp/dof", &dof, 1);
                const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                    Eigen::RowMajor>
                    positions = mean.R,
                    gradients = mean.G;
                dump.dump(base + "/global_gp/positions", positions.data(),
                          positions.size());
                dump.dump(base + "/global_gp/energies", mean.E.data(),
                          mean.E.size());
                dump.dump(base + "/global_gp/gradients", gradients.data(),
                          gradients.size());
                std::vector<double> energy_variance(mean.R.rows());
                Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
                    gradient_variance(mean.R.rows(), mean.R.cols());
                for (Eigen::Index i = 0; i < mean.R.rows(); ++i) {
                    const auto joint =
                        gpr::neb::detail::jointObservationVariance(variance, i);
                    energy_variance[i] = joint.energy;
                    gradient_variance.row(i) = joint.gradient.transpose();
                }
                dump.dump(base + "/global_gp/energy_variance",
                          energy_variance.data(), energy_variance.size());
                dump.dump(base + "/global_gp/gradient_variance",
                          gradient_variance.data(), gradient_variance.size());
            }
            dump.dump(base + "/magn_sigma2", &rec.magn_sigma2, 1);
            dump.dump(base + "/sigma2_noise", &rec.sigma2_noise, 1);
            if (!rec.length_scales.empty())
                dump.dump(base + "/length_scales", rec.length_scales.data(),
                          rec.length_scales.size());
        }
    }
}

// Every atom of the reactant CON, so band and training rows that carry only
// the moving atoms can be written as whole structures.
struct FullAtomLayout {
    std::vector<int> atomic_numbers;  // every atom, file order
    Eigen::VectorXd positions;        // reactant coordinates, every atom
    std::vector<int> moving_index;    // file index of each band atom; empty
                                      // when every atom is a band atom
    std::array<double, 9> box{};      // row-major lattice vectors
    bool has_cell = false;            // the CON declared a periodic cell
};

// Place band coordinates (moving atoms only, or every atom) into a
// whole-structure vector. Fixed atoms take \p fill (reactant coordinates
// for positions, zeros for gradients).
Eigen::VectorXd expandToAllAtoms(const FullAtomLayout& layout,
                                 const Eigen::VectorXd& band,
                                 const Eigen::VectorXd& fill)
{
    const auto n_all = static_cast<Eigen::Index>(layout.atomic_numbers.size());
    if (band.size() == 3 * n_all || layout.moving_index.empty()) return band;
    Eigen::VectorXd out = fill;
    for (std::size_t k = 0; k < layout.moving_index.size(); ++k)
        out.segment<3>(3 * layout.moving_index[k]) =
            band.segment<3>(3 * static_cast<Eigen::Index>(k));
    return out;
}

// Cumulative image distance and the force on the improved tangent
// (Henkelman and Jonsson 2000), zero at the endpoints, for /path.
void bandPathCoordinates(const Eigen::MatrixXd& images,
                         const Eigen::MatrixXd& forces,
                         const Eigen::VectorXd& energies,
                         Eigen::VectorXd& rxn_coord, Eigen::VectorXd& f_para)
{
    const Eigen::Index n = images.rows();
    rxn_coord = Eigen::VectorXd::Zero(n);
    f_para = Eigen::VectorXd::Zero(n);
    for (Eigen::Index i = 1; i < n; ++i)
        rxn_coord(i) =
            rxn_coord(i - 1) + (images.row(i) - images.row(i - 1)).norm();
    if (forces.rows() != n) return;
    for (Eigen::Index i = 1; i + 1 < n; ++i) {
        const Eigen::VectorXd plus =
            (images.row(i + 1) - images.row(i)).transpose();
        const Eigen::VectorXd minus =
            (images.row(i) - images.row(i - 1)).transpose();
        const double e_prev = energies(i - 1), e = energies(i),
                     e_next = energies(i + 1);
        Eigen::VectorXd tau;
        if (e_next > e && e > e_prev) {
            tau = plus;
        } else if (e_next < e && e < e_prev) {
            tau = minus;
        } else {
            const double up = std::abs(e_next - e), down = std::abs(e - e_prev);
            const double hi = std::max(up, down), lo = std::min(up, down);
            tau = e_next > e_prev ? Eigen::VectorXd(plus * hi + minus * lo)
                                  : Eigen::VectorXd(plus * lo + minus * hi);
        }
        const double norm = tau.norm();
        if (norm > 0.0) f_para(i) = forces.row(i).transpose().dot(tau) / norm;
    }
}

// band.h5 unless --gp-trace false: the GP state that is not a set of
// frames. The band, its summary and the observations are in the readcon
// files.
void writeGpTraceH5(const std::string& path,
                    const gpr::neb::GPNEBResult& result)
{
    gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
    // /2: the global_gp group of each record is optional (present with
    // --trace-band-history), and each record carries oracle_calls.
    dump.rootAttribute("schema", "gprn-gp-trace/2");
    dumpBandTrace(dump, result);
}

// --full-h5: the whole band in the shared NEB band layout (schema
// neb-band/1): /path as ChemGP wrote it, /metadata with atomic numbers and
// cell, 2-D /training, /summary and /trace. Rows are whole structures.
void writeFullBandH5(const std::string& path,
                     const gpr::neb::GPNEBResult& result,
                     const gpr::neb::OCINEBOracleCallSummary& oracle_summary,
                     const gpr::Observation* training,
                     const FullAtomLayout& layout)
{
    gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
    dump.rootAttribute("schema", "neb-band/1");
    const auto n_all = static_cast<Eigen::Index>(layout.atomic_numbers.size());
    const Eigen::VectorXd zeros = Eigen::VectorXd::Zero(3 * n_all);
    using RowMatrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    if (result.path) {
        const int n = result.path->numImages();
        RowMatrix images(n, 3 * n_all), gradients(n, 3 * n_all);
        Eigen::VectorXd energies(n);
        bool all_gradients = true;
        for (int i = 0; i < n; ++i) {
            const auto& im = result.path->image(i);
            images.row(i) =
                expandToAllAtoms(layout, im.positions, layout.positions)
                    .transpose();
            energies(i) = im.energy;
            if (im.gradient.size() == im.positions.size())
                gradients.row(i) =
                    expandToAllAtoms(layout, im.gradient, zeros).transpose();
            else
                all_gradients = false;
        }
        Eigen::VectorXd rxn_coord, f_para;
        const Eigen::MatrixXd forces =
            all_gradients ? Eigen::MatrixXd(-gradients) : Eigen::MatrixXd();
        bandPathCoordinates(images, forces, energies, rxn_coord, f_para);
        dump.dump2d("/path/images", images.data(), n, 3 * n_all);
        dump.dump("/path/energies", energies.data(), n);
        if (all_gradients)
            dump.dump2d("/path/gradients", gradients.data(), n, 3 * n_all);
        dump.dump("/path/f_para", f_para.data(), n);
        dump.dump("/path/rxn_coord", rxn_coord.data(), n);
    }

    std::vector<std::int32_t> numbers(layout.atomic_numbers.begin(),
                                      layout.atomic_numbers.end());
    dump.dumpInt32("/metadata/atomic_numbers", numbers.data(), numbers.size());
    if (layout.has_cell)
        dump.dump("/metadata/cell", layout.box.data(), layout.box.size());
    const std::int32_t converged = result.converged ? 1 : 0;
    const std::int32_t oracle_calls = oracle_summary.total;
    const std::int32_t max_image = result.max_energy_image;
    dump.dumpInt32("/metadata/converged", &converged, 1);
    dump.dumpInt32("/metadata/oracle_calls", &oracle_calls, 1);
    dump.dumpInt32("/metadata/max_energy_image", &max_image, 1);

    if (training && training->R.rows() > 0 && training->R.cols() > 0 &&
        training->G.rows() == training->R.rows() &&
        training->G.cols() == training->R.cols()) {
        const Eigen::Index rows = training->R.rows();
        RowMatrix R(rows, 3 * n_all), G(rows, 3 * n_all);
        Eigen::VectorXd E(rows);
        for (Eigen::Index i = 0; i < rows; ++i) {
            R.row(i) = expandToAllAtoms(layout, training->R.row(i).transpose(),
                                        layout.positions)
                           .transpose();
            G.row(i) =
                expandToAllAtoms(layout, training->G.row(i).transpose(), zeros)
                    .transpose();
            E(i) = (training->E.rows() == 1 && training->E.cols() > i)
                       ? training->E(0, i)
                       : (training->E.rows() > i && training->E.cols() > 0
                              ? training->E(i, 0)
                              : std::numeric_limits<double>::quiet_NaN());
        }
        dump.dump2d("/training/positions", R.data(), rows, 3 * n_all);
        dump.dump2d("/training/gradients", G.data(), rows, 3 * n_all);
        dump.dump("/training/energies", E.data(), rows);
    }

    for (const auto& [name, value]: bandSummaryScalars(result, oracle_summary))
        dump.dump("/summary/" + name, &value, 1);
    dumpBandTrace(dump, result);
}
#endif

// IUPAC symbols indexed by atomic number (Z = 1..103); index 0 unused.
constexpr const char* kElementSymbols[] = {
    "X",  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na",
    "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",
    "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag",
    "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr",
    "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
    "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu", "Am",
    "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"};

// Scatter a packed band vector onto the reactant frame. moving_index is
// the file index of each packed coordinate. A vector that already holds
// one coordinate per template atom is copied as-is. fill supplies atoms
// the band does not carry (reactant coordinates, or null for zeros).
bool expandBandVector(std::size_t n_atoms, const std::vector<int>& moving_index,
                      const double* values, Eigen::Index n_values,
                      const double* fill, std::vector<double>& out)
{
    if (n_values < 0) {
        out.clear();
        return false;
    }
    const auto full = static_cast<Eigen::Index>(3 * n_atoms);
    out.assign(3 * n_atoms, 0.0);
    if (fill != nullptr) {
        for (std::size_t k = 0; k < out.size(); ++k)
            out[k] = fill[k];
    }
    if (n_values == full) {
        if (n_values > 0 && values == nullptr) {
            out.clear();
            return false;
        }
        for (Eigen::Index k = 0; k < n_values; ++k)
            out[static_cast<std::size_t>(k)] = values[k];
        return true;
    }
    if (!moving_index.empty() &&
        n_values == static_cast<Eigen::Index>(3 * moving_index.size())) {
        if (values == nullptr) {
            out.clear();
            return false;
        }
        for (std::size_t k = 0; k < moving_index.size(); ++k) {
            const int index = moving_index[k];
            if (index < 0 || static_cast<std::size_t>(index) >= n_atoms) {
                out.clear();
                return false;
            }
            const std::size_t dst = 3 * static_cast<std::size_t>(index);
            const std::size_t src = 3 * k;
            out[dst] = values[src];
            out[dst + 1] = values[src + 1];
            out[dst + 2] = values[src + 2];
        }
        return true;
    }
    out.clear();
    return false;
}

// Forces (minus the flat gradient) onto the template atom count. A
// moving-only gradient is written on moving_index and every other atom
// gets a zero force. The CON forces section holds forces, as the observation
// archive does.
bool placeImageForces(const Eigen::VectorXd& gradient,
                      const readcon::CFrame& tmpl,
                      const std::vector<int>& moving_index,
                      std::vector<double>& out)
{
    if (!expandBandVector(tmpl.num_atoms, moving_index, gradient.data(),
                          gradient.size(), nullptr, out)) {
        out.clear();
        return false;
    }
    for (double& component: out)
        component = -component;
    return gradient.allFinite();
}

#ifdef USE_READCON_DB
// The .con stays the file the campaign reads. The corpus is the same
// frames, queryable by composition, beside that file.
std::unique_ptr<readcon_db::Corpus> openTraceCorpus(const char* con_path)
{
    try {
        const auto dir = std::filesystem::path(con_path).string() + ".corpus";
        std::filesystem::create_directories(dir);
        return std::make_unique<readcon_db::Corpus>(dir.c_str());
    } catch (const std::exception& error) {
        std::cerr << "trace corpus skipped: " << error.what() << "\n";
        return nullptr;
    }
}

void appendTraceFrame(readcon_db::Corpus* corpus, std::uint64_t traj,
                      readcon::RKRConFrame* frame, const char* source)
{
    if (!corpus || !frame) return;
    // Serialize the frame via libreadcon_core and ingest the UTF-8 CON text
    // directly into libreadcon_db (C ABI 1.4) so the corpus records the
    // logical `source` label ("band" / "band-trace") without any temporary
    // staging file or cross-cdylib frame-handle cast.
    const readcon::RKRConFrame* frames[] = {frame};
    char* con_text = nullptr;
    std::uintptr_t con_len = 0;
    int st = RKRDB_ERR;
    if (readcon::rkr_write_frames_to_string(frames, 1, &con_text, &con_len) ==
            readcon::RKR_STATUS_SUCCESS &&
        con_text != nullptr) {
        std::uint32_t count = 0;
        st = rkrdb_extend_trajectory_str(corpus->id(), traj, con_text, source,
                                         &count);
    }
    readcon::rkr_free_string(con_text);
    if (st != RKRDB_OK) std::cerr << "trace corpus extend skipped\n";
}
#endif

// Multi-frame readcon spec-v3 path writer: one frame per image, cell +
// per-atom metadata cloned from the reactant .con, per-frame JSON
// metadata line carrying energy / neb_band / neb_bead so downstream
// readcon consumers (the bench aggregation, chemparseplot) recover the
// band profile without touching the HDF5.
void writePathCon(const char* path, const gpr::neb::GPNEBResult& result,
                  const char* reactant_path,
                  const std::vector<std::vector<uint64_t>>& image_ids,
                  const std::vector<int>& moving_index,
                  const std::string& summary_json = {})
{
    if (!result.path || path == nullptr) return;

    readcon::RKRConFrame* tmpl_frame =
        readcon::rkr_read_first_frame(reactant_path);
    if (!tmpl_frame) {
        std::cerr << "write-con: could not re-read " << reactant_path << "\n";
        return;
    }
    readcon::CFrame* tmpl = readcon::rkr_frame_to_c_frame(tmpl_frame);
    if (!tmpl) {
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "write-con: could not parse " << reactant_path << "\n";
        return;
    }

    readcon::RKRConFrameWriter* writer =
        readcon::create_writer_from_path_c(path);
    if (!writer) {
        readcon::free_c_frame(tmpl);
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "write-con: could not open " << path << "\n";
        return;
    }
#ifdef USE_READCON_DB
    auto corpus = openTraceCorpus(path);
#endif

    const double cell[3] = {tmpl->cell[0], tmpl->cell[1], tmpl->cell[2]};
    const double angles[3] = {tmpl->angles[0], tmpl->angles[1],
                              tmpl->angles[2]};
    char* raw_meta = readcon::rkr_frame_metadata_json(tmpl_frame);
    const std::string tmpl_meta =
        raw_meta == nullptr ? std::string() : std::string(raw_meta);
    readcon::rkr_free_string(raw_meta);
    const std::string lattice_member = latticeVectorsJsonMember(
        tmpl_meta.empty() ? nullptr : tmpl_meta.c_str());
    const int n_images = result.path->numImages();
    const auto n_atoms = tmpl->num_atoms;
    std::vector<double> reactant_xyz(3 * n_atoms);
    for (std::size_t a = 0; a < n_atoms; ++a) {
        reactant_xyz[3 * a + 0] = tmpl->atoms[a].x;
        reactant_xyz[3 * a + 1] = tmpl->atoms[a].y;
        reactant_xyz[3 * a + 2] = tmpl->atoms[a].z;
    }

    bool ok = true;
    for (int i = 0; i < n_images && ok; ++i) {
        const auto& im = result.path->image(i);
        std::vector<double> expanded;
        if (!expandBandVector(n_atoms, moving_index, im.positions.data(),
                              im.positions.size(), reactant_xyz.data(),
                              expanded)) {
            std::cerr << "write-con: image " << i << " has "
                      << im.positions.size() / 3 << " atoms, template has "
                      << n_atoms << "\n";
            ok = false;
            break;
        }
        const double* placed = expanded.data();
        // The writer regenerates the JSON line from builder metadata and
        // emits the spec-v3 units object itself; the header-line argument
        // is ignored, so the energy goes in through the metadata call.
        std::vector<double> forces;
        const bool have_forces =
            placeImageForces(im.gradient, *tmpl, moving_index, forces);
        const double fmax =
            have_forces ? gpr::io::maxAtomicForce(forces.data(), n_atoms)
                        : std::numeric_limits<double>::quiet_NaN();
        const char* role = "intermediate";
        if (i == 0)
            role = "reactant";
        else if (i + 1 == n_images)
            role = "product";
        else if (im.is_climbing)
            role = "climbing";
        char head[256];
        std::snprintf(head, sizeof head,
                      "{\"energy\": %.17g, \"neb_band\": 0, \"neb_bead\": %d, "
                      "\"role\": \"%s\"",
                      im.energy, i, role);
        // The run summary rides on the first frame, so readers of the .con
        // and of its corpus see it without the HDF5 file.
        const std::string meta_text =
            std::string(head) +
            (i == 0 && !summary_json.empty()
                 ? ", \"neb_summary\": " + summary_json
                 : std::string()) +
            lattice_member + "}";
        const char* meta = meta_text.c_str();
        readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
            cell, angles, "Generated by gprn", meta, "", "");
        if (!builder) {
            ok = false;
            break;
        }
        (void)readcon::rkr_frame_builder_set_metadata_json(builder, meta);
        (void)readcon::rkr_frame_builder_set_energy(builder, im.energy);
        (void)readcon::rkr_frame_builder_set_neb_band(builder, 0);
        (void)readcon::rkr_frame_builder_set_neb_bead(
            builder, static_cast<std::uint64_t>(i));
        (void)readcon::rkr_frame_builder_set_string_metadata(builder, "role",
                                                             role);
        if (have_forces && std::isfinite(fmax))
            (void)readcon::rkr_frame_builder_set_scalar_metadata(builder,
                                                                 "fmax", fmax);
        // Tracked spec-v3 atom ids: image_ids carries the original
        // per-atom identity through the endpoint assignment and any
        // mid-run realignment, so the written file restores the
        // user's original ordering/identity exactly. Falls back to
        // the template's ids when no tracked row exists.
        const std::vector<uint64_t>* ids_row =
            (static_cast<int>(image_ids.size()) == n_images &&
             image_ids[static_cast<size_t>(i)].size() == n_atoms)
                ? &image_ids[static_cast<size_t>(i)]
                : nullptr;
        for (std::size_t a = 0; a < n_atoms && ok; ++a) {
            const auto& atom = tmpl->atoms[a];
            const auto z = atom.atomic_number;
            const char* symbol =
                (z >= 1 && z <= 103) ? kElementSymbols[z] : "X";
            const uint64_t atom_id = ids_row ? (*ids_row)[a] : atom.atom_id;
            const double* force = have_forces ? forces.data() + 3 * a : nullptr;
            if (gpr::io::addAtomWithOptionalForce(
                    builder, symbol, placed[3 * a], placed[3 * a + 1],
                    placed[3 * a + 2], atom.is_fixed, atom_id, atom.mass,
                    force) != 0) {
                ok = false;
            }
        }
        if (!ok) {
            readcon::free_rkr_frame_builder(builder);
            break;
        }
        readcon::RKRConFrame* frame =
            readcon::rkr_frame_builder_build(&builder);
        if (!frame) {
            ok = false;
            break;
        }
        const readcon::RKRConFrame* frames[] = {frame};
        if (readcon::rkr_writer_extend(writer, frames, 1) != 0) ok = false;
#ifdef USE_READCON_DB
        appendTraceFrame(corpus.get(), 1, frame, "band");
#endif
        readcon::free_rkr_frame(frame);
    }
#ifdef USE_READCON_DB
    if (ok && corpus && !summary_json.empty()) {
        if (rkrdb_set_trajectory_metadata(corpus->id(), 1,
                                          summary_json.c_str()) != RKRDB_OK) {
            std::cerr << "trace corpus trajectory metadata skipped\n";
        }
    }
#endif
    if (!ok) std::cerr << "write-con: failed writing " << path << "\n";

    readcon::free_rkr_writer(writer);
    readcon::free_c_frame(tmpl);
    readcon::free_rkr_frame(tmpl_frame);
}

// Multi-frame spec-v3 writer for the per-outer band history. Emits one frame
// per (outer, image) carrying a JSON header with the outer index, the band
// position (neb_bead), the predicted energy, the per-image posterior ENERGY
// variance, and the NEB force norm, so the variance-collapse diagnosis can be
// reconstructed and visualized from the con trace alone. Requires the run to
// have recorded geometries (config.record_band_trace_geometry).
void writeTraceCon(const char* path, const gpr::neb::GPNEBResult& result,
                   const char* reactant_path,
                   const std::vector<int>& moving_index)
{
    if (path == nullptr || result.band_trace.empty()) return;

    readcon::RKRConFrame* tmpl_frame =
        readcon::rkr_read_first_frame(reactant_path);
    if (!tmpl_frame) {
        std::cerr << "trace-con: could not re-read " << reactant_path << "\n";
        return;
    }
    readcon::CFrame* tmpl = readcon::rkr_frame_to_c_frame(tmpl_frame);
    if (!tmpl) {
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "trace-con: could not parse " << reactant_path << "\n";
        return;
    }
    readcon::RKRConFrameWriter* writer =
        readcon::create_writer_from_path_c(path);
    if (!writer) {
        readcon::free_c_frame(tmpl);
        readcon::free_rkr_frame(tmpl_frame);
        std::cerr << "trace-con: could not open " << path << "\n";
        return;
    }
#ifdef USE_READCON_DB
    auto corpus = openTraceCorpus(path);
#endif

    const double cell[3] = {tmpl->cell[0], tmpl->cell[1], tmpl->cell[2]};
    const double angles[3] = {tmpl->angles[0], tmpl->angles[1],
                              tmpl->angles[2]};
    char* raw_meta = readcon::rkr_frame_metadata_json(tmpl_frame);
    const std::string tmpl_meta =
        raw_meta == nullptr ? std::string() : std::string(raw_meta);
    readcon::rkr_free_string(raw_meta);
    const std::string lattice_member = latticeVectorsJsonMember(
        tmpl_meta.empty() ? nullptr : tmpl_meta.c_str());
    const auto n_atoms = tmpl->num_atoms;
    std::vector<double> reactant_xyz(3 * n_atoms);
    for (std::size_t a = 0; a < n_atoms; ++a) {
        reactant_xyz[3 * a + 0] = tmpl->atoms[a].x;
        reactant_xyz[3 * a + 1] = tmpl->atoms[a].y;
        reactant_xyz[3 * a + 2] = tmpl->atoms[a].z;
    }

    bool ok = true;
    for (const auto& rec: result.band_trace) {
        const int n_images = static_cast<int>(rec.positions.size());
        for (int i = 0; i < n_images && ok; ++i) {
            const auto& pos = rec.positions[static_cast<size_t>(i)];
            std::vector<double> placed;
            if (!expandBandVector(n_atoms, moving_index, pos.data(),
                                  static_cast<Eigen::Index>(pos.size()),
                                  reactant_xyz.data(), placed)) {
                std::cerr << "trace-con: image " << i << " has "
                          << pos.size() / 3 << " atoms, template has "
                          << n_atoms << "\n";
                ok = false;
                break;
            }
            const double energy = i < static_cast<int>(rec.energies.size())
                                      ? rec.energies[i]
                                      : 0.0;
            const double var =
                i < static_cast<int>(rec.posterior_energy_variance.size())
                    ? rec.posterior_energy_variance[i]
                    : 0.0;
            const double fnorm = i < static_cast<int>(rec.neb_force_norm.size())
                                     ? rec.neb_force_norm[i]
                                     : 0.0;
            Eigen::VectorXd gradient;
            if (i < static_cast<int>(rec.gradients.size())) {
                const auto& stored = rec.gradients[static_cast<std::size_t>(i)];
                gradient = Eigen::Map<const Eigen::VectorXd>(
                    stored.data(), static_cast<Eigen::Index>(stored.size()));
            }
            std::vector<double> forces;
            const bool have_forces =
                placeImageForces(gradient, *tmpl, moving_index, forces);
            const double fmax =
                have_forces ? gpr::io::maxAtomicForce(forces.data(), n_atoms)
                            : std::numeric_limits<double>::quiet_NaN();
            char head[320];
            std::snprintf(head, sizeof head,
                          "{\"energy\": %.17g, "
                          "\"neb_band\": %d, \"neb_bead\": %d, "
                          "\"role\": \"trace\", "
                          "\"posterior_energy_variance\": %.17g, "
                          "\"neb_force_norm\": %.17g",
                          energy, rec.outer, i, var, fnorm);
            const std::string meta = std::string(head) + lattice_member + "}";
            readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
                cell, angles, "Generated by gprn (band trace)", meta.c_str(),
                "", "");
            if (!builder) {
                ok = false;
                break;
            }
            (void)readcon::rkr_frame_builder_set_metadata_json(builder,
                                                               meta.c_str());
            (void)readcon::rkr_frame_builder_set_energy(builder, energy);
            (void)readcon::rkr_frame_builder_set_neb_band(
                builder, static_cast<std::uint64_t>(rec.outer));
            (void)readcon::rkr_frame_builder_set_neb_bead(
                builder, static_cast<std::uint64_t>(i));
            (void)readcon::rkr_frame_builder_set_string_metadata(
                builder, "role", "trace");
            if (have_forces && std::isfinite(fmax))
                (void)readcon::rkr_frame_builder_set_scalar_metadata(
                    builder, "fmax", fmax);
            for (std::size_t a = 0; a < n_atoms && ok; ++a) {
                const auto& atom = tmpl->atoms[a];
                const auto z = atom.atomic_number;
                const char* symbol =
                    (z >= 1 && z <= 103) ? kElementSymbols[z] : "X";
                const double* force =
                    have_forces ? forces.data() + 3 * a : nullptr;
                if (gpr::io::addAtomWithOptionalForce(
                        builder, symbol, placed[3 * a], placed[3 * a + 1],
                        placed[3 * a + 2], atom.is_fixed, atom.atom_id,
                        atom.mass, force) != 0) {
                    ok = false;
                }
            }
            if (!ok) {
                readcon::free_rkr_frame_builder(builder);
                break;
            }
            readcon::RKRConFrame* frame =
                readcon::rkr_frame_builder_build(&builder);
            if (!frame) {
                ok = false;
                break;
            }
            const readcon::RKRConFrame* frames[] = {frame};
            if (readcon::rkr_writer_extend(writer, frames, 1) != 0) ok = false;
#ifdef USE_READCON_DB
            appendTraceFrame(corpus.get(), 1, frame, "band-trace");
#endif
            readcon::free_rkr_frame(frame);
        }
    }
    if (!ok) std::cerr << "trace-con: failed writing " << path << "\n";

    readcon::free_rkr_writer(writer);
    readcon::free_c_frame(tmpl);
    readcon::free_rkr_frame(tmpl_frame);
}

}  // namespace

// ---- main -----------------------------------------------------------

// Called only from the readcon branch of main, so it shares that guard.
// Copy the parsed command line onto the NEB configuration. This is the bulk
// of main(): 127 lines of field-for-field assignment, sentinel-guarded
// overrides and the moving-atom union of the two endpoints.
void applyCliToNebConfig(const CliArgs& cli, const LoadedFrame& reactant,
                         const LoadedFrame& product,
                         gpr::neb::GPNEBConfig& config)
{
    config.max_outer_iter = cli.max_iterations;
    config.outer_budget_per_image = cli.gp_outer_budget_per_image;
    config.variance_spread_factor = cli.gp_variance_spread_factor;
    config.band_refinement_max = cli.band_refinements;
    config.band_certificate_force_scale = cli.band_certificate_force_scale;
    config.first_attempt_wall_seconds = cli.first_attempt_wall_seconds;
    config.attach_manifold_chart = cli.gp_manifold_chart;
    config.spring_constant = cli.spring_constant;
    config.spring_constant_min = cli.spring_constant_min;
    config.max_inner_iter_gp = cli.neb_max_inner_iter;
    config.oie_fixed_point_measured_step = cli.oie_fixed_point_measured_step;
    config.oie_fixed_point_reparam = cli.oie_fixed_point_reparam;
    config.oie_hook_reparam = cli.oie_hook_reparam;
    config.lbfgs_max_move = cli.lbfgs_max_move;
    config.ci_index_certificate = cli.ci_index_certificate;
    // Asking for the stencil file is asking for the certificate.
    config.force_stop_certificate =
        cli.force_stop_certificate || cli.oracle_stencil_output != nullptr;
    {
        gpr::optim::VibrationalStencil mode =
            gpr::optim::VibrationalStencil::Full;
        if (!gpr::optim::parseVibrationalStencil(cli.vibrational_stencil, mode))
            throw std::invalid_argument(
                "--vibrational-stencil requires full or vibrational");
        config.vibrational_stencil = mode;
    }
    config.band_midpoint_certificate = cli.band_midpoint_certificate;
    config.hold_refined_spacing = cli.hold_refined_spacing;
    config.band_leak_bound = cli.band_leak_bound;
    config.lbfgs_memory = cli.lbfgs_memory;
    config.gp_local_fraction = cli.gp_local_fraction;
    config.gp_local_radius = cli.gp_local_radius;
    config.gp_local_window = cli.gp_local_window;
    config.gp_local_trust = cli.gp_local_trust;
    config.gp_local_inner_max = cli.gp_local_inner_max;
    config.gp_local_refit_iters = cli.gp_local_refit_iters;
    config.gp_local_sweep = cli.gp_local_sweep;
    config.gp_local_refit_every = cli.gp_local_refit_every;
    config.gp_local_noise = cli.gp_local_noise;
    config.gp_local_pair_cutoff = cli.gp_local_pair_cutoff;
    config.gp_local_pair_spacing = cli.gp_local_pair_spacing;
    config.gp_local_cycles = cli.gp_local_cycles;
    config.gp_local_pair_split = cli.gp_local_pair_split;
    config.gp_local_pair_tail_refresh = cli.gp_local_pair_tail_refresh;
    config.gp_local_far_trust = cli.gp_local_far_trust;
    config.gp_local_residual = cli.gp_local_residual;
    config.gp_local_keep_memory = cli.gp_local_keep_memory;
    config.gp_local_phase = cli.gp_local_phase;
    config.gp_local_safeguard = cli.gp_local_safeguard;
    config.gp_local_grow_radius = cli.gp_local_grow_radius;
    config.gp_local_jacobi = cli.gp_local_jacobi;
    config.gp_local_batch = cli.gp_local_batch;
    config.gp_local_batch_growth = cli.gp_local_batch_growth;
    config.gp_local_batch_max = cli.gp_local_batch_max;
    config.gp_local_sweep_images = cli.gp_local_sweep_images;
    config.gp_local_initial_sweep = cli.gp_local_initial_sweep;
    config.gp_local_inner_tol_factor = cli.gp_local_inner_tol;
    config.gp_local_far_refresh = cli.gp_local_far_refresh;
    if (!gpr::neb::GPNEBConfig::parseBandEngineKind(cli.band_engine,
                                                    config.band_engine)) {
        std::cerr
            << "unknown --neb-band-engine: " << cli.band_engine
            << R"( (internal-lbfgs|rg-lbfgs|rg-fire|rg-saddle|rg-saddle-rtr|rg-saddle-ode12r|rg-saddle-ode12r-exp))"
            << '\n';
        std::exit(1);
    }
    config.lbfgs_inverse_curvature = cli.lbfgs_inverse_curvature;
    config.lbfgs_finite_difference = cli.lbfgs_finite_difference;
    config.lbfgs_auto_scale = cli.lbfgs_auto_scale;
    config.lbfgs_angle_reset = cli.lbfgs_angle_reset;
    config.lbfgs_distance_reset = cli.lbfgs_distance_reset;
    config.lbfgs_sketch_history = cli.lbfgs_sketch_history;
    config.lbfgs_sketch_seed = cli.lbfgs_sketch_seed;
    config.lbfgs_sketch_h0_rank = cli.lbfgs_sketch_h0_rank;
    config.lbfgs_sketch_h0_eps = cli.lbfgs_sketch_h0_eps;
    config.lbfgs_newton_agreement = cli.lbfgs_newton_agreement;
    config.reparam_period = cli.reparam_period;
    config.reparam_tol = cli.reparam_tol;
    config.eon_inner_mode = cli.eon_inner_mode;
    config.climbing_image = cli.climbing_image;
    config.climbing_image_converged_only = cli.climbing_image_converged_only;
    config.kernel_support_freezes_band = cli.kernel_support_freezes_band;
    config.ci_activation_tol = cli.ci_activation_tol;
    config.ci_activation_factor = cli.ci_activation_factor;
    config.use_idpp = cli.use_idpp;
    config.use_sidpp = cli.use_sidpp;
    config.sidpp_alpha = cli.sidpp_alpha;
    config.sidpp_geodesic = cli.sidpp_geodesic;
    config.geodesic_retraction = cli.geodesic_retraction;
    config.use_relative_neighborhood_graph =
        cli.use_relative_neighborhood_graph;
    config.use_geodesic_image_prior = cli.use_geodesic_image_prior;
    config.use_geometric_spring = cli.use_geometric_spring;
    config.uncertainty_aware_projection = cli.uncertainty_aware_projection;
    config.acquisition = cli.acquisition;
    config.use_three_phase_picker = cli.use_three_phase_picker;
    config.imspe_refit_skip_relative_tol = cli.imspe_refit_skip_relative_tol;
    config.seed_full_chain = cli.seed_full_chain;
    if (cli.secant_hessian_method == "bfgs")
        config.secant_hessian.method = gpr::optim::SecantHessianMethod::BFGS;
    else if (cli.secant_hessian_method == "sr1")
        config.secant_hessian.method = gpr::optim::SecantHessianMethod::SR1;
    else if (cli.secant_hessian_method == "bofill")
        config.secant_hessian.method = gpr::optim::SecantHessianMethod::Bofill;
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
    config.secant_hessian.consistency_check = cli.secant_hessian_consistency;
    config.secant_hessian.quadratic_prior_mean = cli.secant_quadratic_mean;
    config.secant_hessian.seed_curvature = cli.secant_seed_curvature;
    config.secant_hessian.consistency_relative_tolerance =
        cli.secant_consistency_tolerance;
    config.secant_hessian.finite_difference_step = cli.secant_fd_step;
    config.evals_per_iter = cli.evals_per_iter;
    config.record_band_trace = cli.gp_trace || cli.trace_band_history;
    config.record_band_trace_snapshot = cli.trace_band_history;
    config.record_band_trace_geometry =
        cli.trace_band_history && cli.trace_con_output != nullptr;
    config.seed = cli.seed;
    config.n_atoms = static_cast<int>(reactant.atomic_numbers.size());
    config.atomic_numbers = reactant.atomic_numbers;
    if (reactant.has_cell && !cli.gp_nonperiodic) {
        config.cell = gpr::geometry::micLattice(reactant.box);
    } else {
        config.cell.fill(0.0);
    }
    config.remove_molecular_rigid_motion =
        cli.remove_molecular_rigid_motion && config.n_atoms >= 2 &&
        !reactant.any_fixed && !product.any_fixed &&
        !gpr::geometry::cellIsMicLattice(config.cell.data());
    config.moving_atoms.assign(reactant.moving_atoms.size(), 1);
    for (std::size_t i = 0; i < config.moving_atoms.size(); ++i) {
        const bool reactant_moves =
            i < reactant.moving_atoms.size() && reactant.moving_atoms[i];
        const bool product_moves =
            i < product.moving_atoms.size() && product.moving_atoms[i];
        config.moving_atoms[i] = (reactant_moves || product_moves) ? 1 : 0;
    }

    // Layered-chain knobs (mirror gprd's main.cpp block at lines
    // 387-441). All forwarded onto the freshly built GP inside
    // gpr::neb::gpNEB's GP-OIE branch via applyConfigToGP.
    config.uncertainty_mode = parseUncertaintyMode(cli.uncertainty_mode);
    if (cli.variance_convention == "latent") {
        config.variance_convention =
            gpr::GaussianProcessRegression::VarianceConvention::Latent;
    } else if (cli.variance_convention == "predictive") {
        config.variance_convention =
            gpr::GaussianProcessRegression::VarianceConvention::Predictive;
    } else {
        rejectFlagValue("--gp-variance-convention", cli.variance_convention);
    }
    // Sentinel-guarded overrides: each flag defaults to "keep the
    // GPNEBConfig engine default" so the CLI surface is complete
    // without duplicating the defaults here.
    if (cli.unc_convergence >= 0.0)
        config.unc_convergence = cli.unc_convergence;
    config.restricted_variance_acquisition =
        cli.restricted_variance_acquisition;
    if (cli.ucb_kappa >= 0.0) config.ucb_kappa = cli.ucb_kappa;
    if (cli.use_triplet >= 0) config.use_triplet = cli.use_triplet != 0;
    if (cli.dimer_use_global_gp >= 0)
        config.dimer_use_global_gp = cli.dimer_use_global_gp != 0;
    if (cli.dimer_analytic_curvature >= 0)
        config.dimer_analytic_curvature = cli.dimer_analytic_curvature != 0;
    if (cli.hutch_num_probes >= 0)
        config.hutch_num_probes = cli.hutch_num_probes;
    if (cli.inner_conv_tol >= 0.0) config.inner_conv_tol = cli.inner_conv_tol;
    if (cli.gp_tol_divisor >= 0.0) config.gp_tol_divisor = cli.gp_tol_divisor;
    if (cli.num_bigiter_initparam >= 0)
        config.num_bigiter_initparam = cli.num_bigiter_initparam;
    config.use_psis_laplace = cli.use_psis_laplace;
    config.use_psis_deterministic = cli.use_psis_deterministic;
    config.use_delta_method = cli.use_delta_method;
    config.rff_features = cli.rff_features;
    if (config.rff_features < -1) {
        std::cerr << "--rff-features must be a non-negative integer or auto\n";
        std::exit(1);
    }
    config.rff_force_tol_fraction = cli.rff_force_tol_fraction;
    if (!std::isfinite(config.rff_force_tol_fraction) ||
        config.rff_force_tol_fraction < 0.0 ||
        config.rff_force_tol_fraction >= 1.0) {
        std::cerr << "--rff-force-tol-fraction must be in [0, 1)\n";
        std::exit(1);
    }
    config.local_tier_classic = cli.gp_local_tier;
    config.use_hssvd_solver = cli.use_hssvd_solver;
    config.use_hssvd_objective_contractions =
        cli.use_hssvd_objective_contractions;
    config.hssvd_dual_chop_tol = cli.hssvd_dual_chop_tol;
    config.hssvd_dual_randomized_sketch = cli.hssvd_dual_randomized_sketch;
    config.hssvd_dual_lapack_rrr = cli.hssvd_dual_lapack_rrr;
    config.hssvd_local_active_set_size = cli.hssvd_local_active_set_size;
    config.hssvd_local_posterior_active_set_size =
        cli.hssvd_local_posterior_active_set_size;
    config.per_image_min_train = cli.per_image_min_train;
    config.per_image_knn = cli.per_image_knn;
    config.disable_output_normalization = cli.disable_output_norm;
    config.output_scale_floor = cli.output_scale_floor;
    config.use_zbl_prior_mean = cli.use_zbl_prior_mean;
    config.use_rigid_null_deflation = cli.use_rigid_null_deflation;
    config.use_ff_prior_mean = cli.use_ff_prior_mean;
    config.stable_posterior_variance = cli.stable_posterior_variance;
    config.learn_likelihood_noise = cli.gp_learn_noise;
    config.robust_nu = cli.gp_robust_nu;
    config.fit_step_stop = cli.gp_fit_step_stop;
    config.use_virtual_observations = cli.gp_virtual_obs;
    config.virtual_obs_noise = cli.gp_virtual_obs_noise;
    config.use_drift_budget = cli.gp_drift_budget;
    config.channel_survey = cli.gp_channel_survey;
    config.use_geodesic_prior = cli.gp_geodesic_prior;
    config.use_chem_factorized_hyper = cli.gp_chem_hyper;
    config.use_adaptive_prune = cli.gp_adaptive_prune;
    config.adaptive_prune_growth = cli.gp_adaptive_prune_growth;
    config.adaptive_prune_max_observations = cli.gp_adaptive_prune_max;
    config.use_resolution_dedup = cli.gp_resolution_dedup;
    config.refit_training_revisions = cli.gp_refit_cadence;
    config.model_profile = parseModelProfile(cli.model_profile);
    config.active_posterior_refits = cli.gp_active_posterior ||
                                     cli.gp_environment_residuals ||
                                     cli.gp_metric_kernel != "off";
    config.environment_residuals = cli.gp_environment_residuals;
    if (cli.gp_metric_kernel != "off" && cli.gp_metric_kernel != "soap" &&
        cli.gp_metric_kernel != "ace" && cli.gp_metric_kernel != "morse") {
        throw std::invalid_argument(
            "--gp-metric-kernel must be off, soap, ace or morse");
    }
    config.metric_kernel = cli.gp_metric_kernel;
    config.metric_kernel_only = cli.gp_metric_kernel_only;
    config.atomic_environments = cli.gp_atomic_environments;
    config.additive_pair_residuals = cli.gp_additive_pair_residuals;
    if (cli.gp_prior_mean_statistic == "max") {
        config.prior_mean_statistic = gpr::PriorMeanStatistic::Maximum;
    } else if (cli.gp_prior_mean_statistic != "mean") {
        throw std::invalid_argument(
            "--gp-prior-mean-statistic expects mean or max");
    }
    const gpr::PairCutoff validate_cutoff(cli.gp_pair_cutoff,
                                          cli.gp_pair_cutoff_width);
    config.pair_cutoff = cli.gp_pair_cutoff;
    config.pair_cutoff_width = cli.gp_pair_cutoff_width;
    config.scalapack_block_size = cli.scalapack_block_size;
    config.linalg_mode = cli.linalg_mode;
    config.scalapack_nprow = cli.scalapack_nprow;
    config.theta_shift_skip_tol = cli.theta_shift_skip_tol;
    config.theta_shift_skip_auto = cli.theta_shift_skip_auto;
    config.gp_fps_history = cli.gp_fps_history;
    config.gp_anneal_stage = cli.gp_anneal_stage;
    config.gp_anneal_budget = cli.gp_anneal_budget;
    config.gp_anneal_replicas = cli.gp_anneal_replicas;
    config.gp_anneal_every = cli.gp_anneal_every;
    config.gp_variance_subset = cli.gp_variance_subset;
    config.ci_stencil_step = cli.ci_stencil_step;
    // A requested certificate makes this band the final stage. Without a
    // request nothing is measured at the force stop, so no hand-off exists.
    config.saddle_stage_follows = false;
    // Classic profiles default to SCG while retaining an explicit solver
    // choice for their joint NLML objective. Every other profile, with the
    // flag omitted, uses rgmin L-BFGS. INLA's exact Hessian does not return
    // inside the campaign wall on the larger cells.
    bool hyperparameter_mode_chosen = false;
    if (cli.hyperparameter_mode == nullptr &&
        !gpr::usesClassicJointEnergyForcePrior(config.model_profile)) {
        config.hyperparameter_mode =
            gpr::HyperparameterOptimizationMode::RGMIN_OPT;
        config.rgmin_method = RGMIN_LBFGS;
        config.rgmin_method_set = true;
        hyperparameter_mode_chosen = true;
    }
    if (!hyperparameter_mode_chosen) {
        // Classic profiles keep SCG when the flag is omitted. A named
        // mode is parsed from the flag. parseHyperparameterMode(nullptr)
        // still returns INLA, and this branch does not call it.
        if (cli.hyperparameter_mode == nullptr) {
            config.hyperparameter_mode =
                gpr::HyperparameterOptimizationMode::SCG;
        } else {
            config.hyperparameter_mode =
                parseHyperparameterMode(cli.hyperparameter_mode);
        }
    }
    if (cli.hyperparameter_mode != nullptr &&
        std::strncmp(cli.hyperparameter_mode, "rgmin:", 6) == 0) {
        rgmin_method_t m{};
        if (!funcmin::RgminOpt::methodFromName(cli.hyperparameter_mode + 6,
                                               m)) {
            throw std::runtime_error(
                std::string("unknown rgmin method in --hyperparameter-mode: ") +
                (cli.hyperparameter_mode + 6));
        }
        config.rgmin_method = m;
        config.rgmin_method_set = true;
    }
    config.hyperparameter_objective =
        parseHyperparameterObjectiveMode(cli.hyperparameter_objective);
    config.hyperparameter_objective_explicit =
        cli.hyperparameter_objective != nullptr;
    config.trust_metric = parseTrustMetric(cli.trust_metric);
    config.use_adaptive_trust = cli.use_adaptive_trust;
    config.rho_trust = cli.rho_trust;
    config.trust_radius = cli.trust_radius;
    config.trust_adaptive_A = cli.trust_adaptive_A;
    config.trust_adaptive_floor = cli.trust_adaptive_floor;
    config.trust_t_min = cli.trust_t_min;
    config.inner_unc_relative = cli.inner_unc_relative;
    config.trust_delta_explore = cli.trust_delta_explore;
    config.trust_half_life = cli.trust_half_life;
    config.trust_ratio_at_limit = cli.trust_ratio_at_limit;
    config.scalefree_trust = cli.scalefree_trust;
    config.scalefree_tau = cli.scalefree_tau;
    config.use_ls_prior = cli.ls_prior;
    config.use_lognormal_magn_prior = cli.lognormal_magn_prior;
    if (cli.gp_population_prior != nullptr && *cli.gp_population_prior != 0)
        config.gp_population_prior = cli.gp_population_prior;
    config.ls_seed_chemical_floor = cli.ls_seed_chemical_floor;
    if (cli.rgsaddle_library != nullptr) {
        config.rgsaddle_library = cli.rgsaddle_library;
    } else if (const char* env = std::getenv("RGSADDLE_LIBRARY");
               env != nullptr && *env != 0) {
        // A non-empty RGSADDLE_LIBRARY is the index-test selection when
        // the flag is omitted. The linked library runs the test.
        config.rgsaddle_library = env;
    }
    // Bofill reads this before its first call. The update is the linked
    // rgsaddle_hessian_bofill.
    gpr::optim::setBofillRgsaddleLibrary(config.rgsaddle_library.c_str());
    config.rgsaddle_refine = cli.rgsaddle_refine;
    config.principled_nugget = cli.principled_nugget;
    config.subset_failure_escalation = cli.subset_failure_escalation;
    config.skip_unchanged_subset_fit = cli.skip_unchanged_subset_fit;
    config.evidence_refit_trigger = cli.evidence_refit_trigger;
    config.kappa_max = cli.kappa_max;
    config.rgmin_initial_log_move = cli.gp_initial_log_move;
    config.rgmin_initial_log_move_whole_session =
        cli.gp_initial_log_move_session;
    config.rgmin_warm_start = cli.gp_map_warm_start;
}

namespace {

/// True-surface adapter for a lowest-mode session.
///
/// activeGpRgsaddleSurface answers from the surrogate, which is the
/// wrong reference for an index test: the question is whether the
/// geometry is a first-order saddle of the potential, not of the model
/// fitted to it. This one answers from the oracle.
/// Rotation budget for the index test, and the tolerance that ends it.
/// The library default of 16 rotations did not converge the lowest mode
/// at a known index-1 saddle, and an unconverged rotation reports the
/// seed's curvature rather than the geometry's. Lanczos uses this
/// budget. rgsaddle dimer (Jónsson/Heyden) uses rgsaddle's default 16.
constexpr int kIndexTestRotations = 400;
constexpr int kIndexTestDimerRotations = 16;
/// P-RFO refinement budget after the band has converged.
constexpr int kRefineMaxSteps = 200;
constexpr double kIndexTestRotationTol = 1e-5;

struct OracleSurfaceUser {
    const gpr::neb::NEBOracle* oracle = nullptr;
    std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit;
    bool wall_stopped = false;
    long calls = 0;
};

rgsaddle_status_t oracleRgsaddleSurface(void* user,
                                        gpr_rgsaddle_surface_request_t* req)
{
    if (user == nullptr || req == nullptr || req->positions == nullptr ||
        req->energies == nullptr || req->gradients == nullptr ||
        req->n_images <= 0 || req->n_atoms <= 0) {
        return RGSADDLE_NULL_SESSION;
    }
    if (req->version.major != GPR_RGSADDLE_ABI_MAJOR)
        return RGSADDLE_NULL_SESSION;
    auto* ctx = static_cast<OracleSurfaceUser*>(user);
    if (ctx->oracle == nullptr || !*ctx->oracle) return RGSADDLE_NULL_SESSION;
    if (ctx->wall_clock_limit && ctx->wall_clock_limit->reached()) {
        ctx->wall_stopped = true;
        return RGSADDLE_NULL_SESSION;
    }
    const long n_atoms = static_cast<long>(req->n_atoms);
    const long dof = 3 * n_atoms;
    for (long im = 0; im < static_cast<long>(req->n_images); ++im) {
        Eigen::VectorXd x(dof);
        std::memcpy(x.data(), req->positions + im * dof,
                    static_cast<std::size_t>(dof) * sizeof(double));
        std::pair<double, Eigen::VectorXd> sample;
        try {
            sample = (*ctx->oracle)(x);
        } catch (const gpr::WallClockLimitReached&) {
            ctx->wall_stopped = true;
            return RGSADDLE_NULL_SESSION;
        }
        const auto& [energy, gradient] = sample;
        if (gradient.size() != dof) return RGSADDLE_NULL_SESSION;
        req->energies[im] = energy;
        std::memcpy(req->gradients + im * dof, gradient.data(),
                    static_cast<std::size_t>(dof) * sizeof(double));
        ++ctx->calls;
    }
    return RGSADDLE_OK;
}

}  // namespace

void configureFrozenBandContacts(gpr::neb::GPNEBConfig& config,
                                 const Eigen::VectorXd& full_reactant_positions,
                                 const std::vector<int>& full_atomic_numbers,
                                 const std::vector<int>& moving_file_index)
{
    // An empty index map denotes an unpacked frame with every atom moving.
    config.frozen_positions.resize(0);
    config.frozen_atomic_numbers.clear();
    if (!moving_file_index.empty() &&
        moving_file_index.size() < full_atomic_numbers.size()) {
        std::vector<char> moves(full_atomic_numbers.size(), 0);
        for (int index: moving_file_index)
            moves[static_cast<std::size_t>(index)] = 1;
        const std::size_t n_frozen =
            full_atomic_numbers.size() - moving_file_index.size();
        config.frozen_positions.resize(3 * static_cast<Eigen::Index>(n_frozen));
        Eigen::Index k = 0;
        for (std::size_t i = 0; i < full_atomic_numbers.size(); ++i) {
            if (moves[i]) continue;
            config.frozen_positions.segment<3>(k) =
                full_reactant_positions.segment<3>(
                    3 * static_cast<Eigen::Index>(i));
            config.frozen_atomic_numbers.push_back(full_atomic_numbers[i]);
            k += 3;
        }
    }
}

static int runGprn(int argc, char** argv)
{
    // Parallelism policy (Baker 16 layer isolation, 2026-06-26):
    //
    //   * OMP on OUR disjoint-write loops (Distance rows, Sexpat blocks) is
    //     deterministic: each thread owns distinct outputs; OMP count did NOT
    //     flip the 0.99 vs 0.17 basin (A=OMP4/BLAS1 wrong, B=OMP1/BLAS4 good
    //     -- BLAS alone decided). Keep OMP_NUM_THREADS as a performance knob.
    //   * OpenBLAS/MKL GEMM association trees ARE parameterized by the BLAS
    //     thread count (chunk partition = f(T)); that is a structural input,
    //     not a race. We do NOT solve that by nuking all parallelism.
    //   * Default BLAS to 1 thread so the host GP path uses the serial
    //     left-fold association (reproducible, matches MPI-across-ranks
    //     scaling). An explicit OPENBLAS_NUM_THREADS / MKL_NUM_THREADS in
    //     the environment still wins for throughput experiments. Correctness
    //     under T>1 is the algorithm's job (conditioning, geodesic SIDPP,
    //     trust region) -- see scripts/derive_blas_thread_reduction_tree.py
    //     and the partition-invariant binned-sum identity there. MPI supplies
    //     the real multi-core scaling across ranks / images / systems.
    setenv("OPENBLAS_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("MKL_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("OMP_NUM_THREADS", "1", /*overwrite=*/0);
    setenv("RAYON_NUM_THREADS", "1", /*overwrite=*/0);

    gpr::MpiLifetime mpi_lifetime(argc, argv);
    pot::resetOracleEvaluations();

    auto cli = parseCli(argc, argv);
    gpr::linalg::configureStablePosteriorVariance(
        cli.stable_posterior_variance);
    gpr::linalg::configureDistributedFactorization(cli.linalg_mode);
    gpr::linalg::configureLinalgThreads(cli.linalg_threads);
    gpr::linalg::configureTileThreads(cli.linalg_threads);
    if (cli.kernel_threads > 1 && cli.linalg_threads > 1)
        throw std::invalid_argument(
            "parallel kernel blocks require --linalg-threads 1");
    gpr::linalg::configureKernelThreads(cli.kernel_threads);
    gpr::linalg::configureEnvironmentGpu(cli.environment_gpu_library);
    gpr::linalg::configureTrainingProductLibrary(cli.training_product_library);
    // The host eigensolver is Eigen's self-adjoint solver. This oracle still
    // clears the historical dual-RRR flag.
    if (cli.potential == "nwchem") {
        cli.hssvd_dual_lapack_rrr = false;
    }

    if (cli.dump_cli_args) {
        dumpCliArgs(cli);
        mpi_lifetime.finalize();
        return 0;
    }

    gpr::abi::requireAllOrExit();
    {
        int abi_rank = 0;
#ifdef GPR_LINALG_SCALAPACK
        int abi_mpi_up = 0;
        MPI_Initialized(&abi_mpi_up);
        if (abi_mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &abi_rank);
#endif
        if (abi_rank == 0)
            for (const auto& line: gpr::abi::reportLines())
                std::cout << line << "\n";
    }

    auto reactant = loadCon(cli.reactant_file);
    auto product = loadCon(cli.product_file);
    if (cli.gp_nonperiodic) {
        reactant.has_cell = false;
        product.has_cell = false;
    }
    if (reactant.positions.size() != product.positions.size()) {
        std::cerr << "reactant and product have different atom counts ("
                  << reactant.positions.size() / 3 << " vs "
                  << product.positions.size() / 3 << ")\n";
        return 1;
    }

    int log_rank = 0;
#ifdef GPR_LINALG_SCALAPACK
    {
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &log_rank);
    }
#endif
    auto tracking_run = startTrackingRun(cli, log_rank);

    // Endpoint pre-assignment (default ON): an IRA shape match maps the
    // product onto the reactant frame (permutation + rotation +
    // translation) before any interpolation, so a product .con with a
    // different atom ordering or a rotated / translated frame still
    // yields a physical initial chain. Consistently ordered endpoints
    // produce the identity assignment and pass through bit-equal. This is
    // the eOn-reference behaviour and the validated baker baseline; a bare
    // identity-correspondence Kabsch rotation over-rotates distinct
    // reaction endpoints, while skipping the alignment leaves genuinely
    // mis-framed endpoints (03_h2co, HCN) to interpolate through a
    // collision -- so the IRA match (with its permutation) is applied as
    // given.
    if (cli.endpoint_assign && log_rank == 0) {
        // Endpoint correspondence by minimum total displacement, computed
        // consistently: a Kabsch rotation anchored to the IDENTITY pairing
        // fixes a mis-framed endpoint, then a type-constrained Hungarian
        // assignment in that fixed frame minimises the total atom-atom
        // distance. Decoupling the rotation from the permutation keeps a
        // reaction's equivalent atoms in their authoritative input order
        // (the failure mode of a free-rotation RMSD/Hausdorff search, which
        // shuffles them into a lower-score but chemically wrong reordering).
        const auto assign =
            reactant.has_cell
                ? aux::alignProductPeriodicMinImage(
                      reactant.positions, product.positions,
                      reactant.atomic_numbers, product.atomic_numbers,
                      reactant.box)
                : aux::alignProductToReactantMinDist(
                      reactant.positions, product.positions,
                      reactant.atomic_numbers, product.atomic_numbers);
        bool perm_identity = assign.applied;
        for (size_t i = 0; perm_identity && i < assign.permutation.size(); ++i)
            if (assign.permutation[i] != static_cast<int>(i))
                perm_identity = false;

        if (!assign.applied) {
            std::cerr << "endpoint-assign: assignment failed (error="
                      << assign.error
                      << "); continuing with the endpoints as given\n";
        } else if (assign.identity) {
            std::cout << "Endpoint assignment: identity (endpoints "
                         "consistently ordered; no-op)\n";
        } else if (reactant.any_fixed || product.any_fixed) {
            // A rigid rotation or re-pairing would move atoms the .con
            // declared immobile. A periodic cell still unwraps each atom
            // onto the reactant minimum image, which leaves a fixed atom
            // that differs by a lattice vector on its site.
            if (reactant.has_cell) {
                product.positions = aux::unwrapEndpointsMinimumImage(
                    reactant.positions, product.positions, reactant.box);
                std::cout << "Endpoint assignment: periodic cell with fixed "
                             "atoms; unwrapped onto the minimum image without "
                             "reordering\n";
            } else {
                std::cerr
                    << "endpoint-assign: frame has fixed atoms; keeping the "
                       "endpoints as given to leave them immobile\n";
            }
        } else if (perm_identity) {
            // Identity correspondence with a non-trivial rigid frame: apply
            // the Kabsch rotation + translation; atom identity is preserved.
            // A periodic cell only translates each atom onto the reactant
            // minimum image. Those forces still belong to the atoms, so a
            // CON force seed stays attached. A Kabsch rotation moves each
            // atom off the frame its force was stored in.
            product.positions = assign.aligned;
            if (!reactant.has_cell) product.forces_follow_positions = false;
            if (reactant.has_cell) {
                std::cout << "Endpoint assignment: product unwrapped onto the "
                             "reactant minimum image (identity atom "
                             "correspondence, Hausdorff distance "
                          << assign.hausdorff << " A)\n";
            } else {
                std::cout
                    << "Endpoint assignment: product rigidly aligned onto "
                       "the reactant frame (identity atom correspondence, "
                       "Hausdorff distance "
                    << assign.hausdorff << " A";
                if (assign.bond_graph_kept_identity)
                    std::cout << "; min-distance re-pairing rejected: "
                              << assign.bond_changes_assigned
                              << " bond changes against "
                              << assign.bond_changes_identity
                              << " for the input ordering";
                std::cout << ")\n";
            }
        } else {
            // Genuine re-pairing: the minimum-total-distance assignment moved
            // atoms onto different partners (a scrambled input ordering).
            product.positions = assign.aligned;
            product.forces_follow_positions = false;
            product.atomic_numbers = reactant.atomic_numbers;
            std::vector<uint64_t> permuted_ids(product.atom_ids.size());
            for (size_t i = 0; i < assign.permutation.size(); ++i)
                permuted_ids[i] =
                    product
                        .atom_ids[static_cast<size_t>(assign.permutation[i])];
            product.atom_ids = std::move(permuted_ids);
            std::vector<char> permuted_moving(product.moving_atoms.size());
            for (size_t i = 0; i < assign.permutation.size(); ++i)
                permuted_moving[i] = product.moving_atoms[static_cast<size_t>(
                    assign.permutation[i])];
            product.moving_atoms = std::move(permuted_moving);
            int n_permuted = 0;
            for (size_t i = 0; i < assign.permutation.size(); ++i)
                if (assign.permutation[i] != static_cast<int>(i)) ++n_permuted;
            std::cout << "Endpoint assignment: minimum-total-distance "
                         "re-pairing ("
                      << n_permuted << "/" << assign.permutation.size()
                      << " atoms re-indexed, Hausdorff distance "
                      << assign.hausdorff << " A, bond changes "
                      << assign.bond_changes_assigned << " against "
                      << assign.bond_changes_identity
                      << " for the input ordering)\n";
        }
    }
    gpr::neb::detail::broadcastEndpointAssignmentState(
        product.positions, product.atomic_numbers, product.atom_ids,
        product.moving_atoms);

    // The kernel's row is the moving atoms only. Atoms the .con marks
    // fixed stay in the frozen lists (and the oracle still evaluates
    // them); they are not coordinates of the band.
    const Eigen::VectorXd full_reactant_positions = reactant.positions;
    const std::vector<int> full_atomic_numbers = reactant.atomic_numbers;
    std::vector<int> moving_file_index;
    moving_file_index.reserve(reactant.moving_atoms.size());
    for (std::size_t i = 0; i < reactant.moving_atoms.size(); ++i) {
        const bool reactant_moves = reactant.moving_atoms[i] != 0;
        const bool product_moves =
            i < product.moving_atoms.size() && product.moving_atoms[i] != 0;
        if (reactant_moves || product_moves)
            moving_file_index.push_back(static_cast<int>(i));
    }
    if (!moving_file_index.empty() &&
        moving_file_index.size() < reactant.moving_atoms.size()) {
        auto pack_positions = [&](const Eigen::VectorXd& full) {
            Eigen::VectorXd packed(
                static_cast<Eigen::Index>(3 * moving_file_index.size()));
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                packed.segment<3>(3 * static_cast<Eigen::Index>(k)) =
                    full.segment<3>(3 * moving_file_index[k]);
            }
            return packed;
        };
        auto pack_frame = [&](LoadedFrame& frame) {
            std::vector<int> numbers;
            std::vector<uint64_t> ids;
            numbers.reserve(moving_file_index.size());
            ids.reserve(moving_file_index.size());
            for (int index: moving_file_index) {
                numbers.push_back(
                    frame.atomic_numbers[static_cast<std::size_t>(index)]);
                ids.push_back(frame.atom_ids[static_cast<std::size_t>(index)]);
            }
            if (frame.has_energy_forces)
                frame.forces = pack_positions(frame.forces);
            frame.positions = pack_positions(frame.positions);
            frame.atomic_numbers = std::move(numbers);
            frame.atom_ids = std::move(ids);
            frame.moving_atoms.assign(moving_file_index.size(), 1);
            frame.any_fixed = false;
        };
        pack_frame(reactant);
        pack_frame(product);
        if (log_rank == 0) {
            std::cout << "Band coordinates: " << moving_file_index.size()
                      << " moving atoms, "
                      << full_atomic_numbers.size() - moving_file_index.size()
                      << " listed as frozen\n";
        }
    } else {
        moving_file_index.clear();
    }

    auto native_request = gpr::cli::potentialRequest(cli);
    bool potential_available = pot::rgpotBackendAvailable(cli.potential);
    const bool oracle_plugin =
        !cli.potential_params.empty() || !cli.potential_payload.empty();
    const pot::OraclePathChoice oracle_choice =
        pot::selectOraclePath(cli.oracle_path, cli.potential, oracle_plugin);
    if (log_rank == 0) {
        std::cout << pot::formatOraclePath(oracle_choice, cli.potential)
                  << "\n";
    }
    pot::recordOraclePath(oracle_choice);
    if (oracle_choice.engine) {
        potential_available =
            oracle_plugin || pot::engineRegistryKnows(cli.potential);
    }
    if (!potential_available) {
        std::cerr << "Potential unavailable: " << cli.potential << "\n"
                  << pot::formatPotentialCatalog();
        std::exit(1);
    }

    int oracle_calls = 0;
    const std::string potential_name = cli.potential;
    const std::string model_path = native_request.model_path;
    const std::string device = native_request.device;
    const std::string task_name = cli.task_name;
    const int uma_charge = cli.uma_charge;
    const int uma_spin = cli.uma_spin;
    const int mopac_charge = cli.mopac_charge;
    const int mopac_spin = cli.mopac_spin;
    const int mopac_model = cli.mopac_model;
    long metatomic_rotations = cli.metatomic_rotations;
    double metatomic_uncertainty = cli.metatomic_uncertainty;
    bool metatomic_so3_probe = cli.metatomic_so3_probe;
    bool metatomic_deterministic = cli.metatomic_deterministic;
    bool metatomic_random_rotation = false;
#ifdef RGPOT_HAS_METATOMIC
    if (cli.potential == "metatomic" && !native_request.config.empty()) {
        const auto settings = pot::makeRgpotMetatomicConfig(native_request);
        if (!cli.potential_overrides.contains("n_symmetry_rotations"))
            metatomic_rotations = settings.n_symmetry_rotations;
        if (!cli.potential_overrides.contains("so3_probe_scatter"))
            metatomic_so3_probe = settings.so3_probe_scatter;
        if (!cli.potential_overrides.contains("uncertainty_threshold"))
            metatomic_uncertainty = settings.uncertainty_threshold;
        if (!cli.potential_overrides.contains("torch_determinism"))
            metatomic_deterministic = settings.torch_determinism ==
                                      rgpot::TorchDeterminismPolicy::Strict;
        metatomic_random_rotation = settings.random_rotation;
    }
#endif
    const MetatomicSO3Policy metatomic_so3_policy = cli.metatomic_so3_policy;
    const NwchemPotentialConfig nwchem_config = makeNwchemPotentialConfig(cli);
    const bool oracle_engine = oracle_choice.engine;
    pot::EngineRequest engine_request;
    engine_request.potential = cli.potential;
    engine_request.model_path = native_request.model_path;
    engine_request.potential_config = native_request.config;
    engine_request.device = native_request.device;
    engine_request.task_name = native_request.task_name;
    engine_request.charge = native_request.charge;
    engine_request.spin = native_request.spin;
    engine_request.library = cli.potential_library;
    engine_request.engine_dir = cli.engine_dir;
    engine_request.params_path = cli.potential_params;
    engine_request.params_payload = cli.potential_payload;
    engine_request.plugin_name = cli.plugin_name;
    engine_request.cpmd_scf_max_iter = cli.cpmd_scf_max_iter;
    engine_request.cpmd_scf_convergence = cli.cpmd_scf_convergence;
    engine_request.cp2k_max_scf = cli.cp2k_max_scf;
    engine_request.cp2k_eps_scf = cli.cp2k_eps_scf;
    engine_request.lammps_params_path = cli.lammps_params;
    // The report prints once per run however many handles the factory opens.
    auto engine_reported = std::make_shared<std::atomic<bool>>(false);
    // Only the reporting rank states the model digest. Its worker thread
    // reads the file while this rank prepares the band and loads the
    // engine, so the digest costs no wall time the search waits on.
    std::shared_future<std::string> model_digest;
    if (oracle_engine && log_rank == 0)
        model_digest = pot::startModelDigest(engine_request.model_path);
    const gpr::neb::NEBMode neb_mode = parseNebMode(cli.nebmode);
    const bool metatomic_so3_geometry_sensitive =
        gpr::neb::AdaptiveSo3Policy::endpointPathHasNearLinearBondedTriplet(
            reactant.positions, product.positions, reactant.atomic_numbers);
    const bool atomic_neb_convergence =
        !cli.use_mmf && (neb_mode == gpr::neb::NEBMode::GP_OIE ||
                         neb_mode == gpr::neb::NEBMode::GP_AIE);
    const ConvergenceNormType adaptive_so3_force_norm =
        gpr::parseForceNorm(cli.convergence_force_norm)
            .value_or(atomic_neb_convergence
                          ? ConvergenceNormType::MAX_FORCE_ON_ATOM
                          : ConvergenceNormType::L2_NORM);
    auto adaptive_so3_session =
        std::make_shared<gpr::neb::AdaptiveSo3SessionPolicy>(
            metatomic_so3_geometry_sensitive, cli.converged_force,
            reactant.positions.size(), adaptive_so3_force_norm);
    const bool adaptive_so3_transition_enabled =
        potential_name == "metatomic" && metatomic_rotations > 0 &&
        metatomic_so3_policy == MetatomicSO3Policy::Adaptive &&
        !metatomic_so3_probe;
    auto base_potential_factory = [native_request, potential_name, model_path,
                                   device, task_name, uma_charge, uma_spin,
                                   mopac_charge, mopac_spin, mopac_model,
                                   metatomic_rotations, metatomic_so3_policy,
                                   metatomic_so3_probe, metatomic_uncertainty,
                                   metatomic_deterministic,
                                   metatomic_random_rotation,
                                   adaptive_so3_session,
                                   adaptive_so3_transition_enabled,
                                   nwchem_config, oracle_engine, engine_request,
                                   engine_reported, model_digest, log_rank,
                                   oracle_threads = cli.linalg_threads] {
        ::gpr::rgpot_abi::requireCompatibleLibrary();
        if (oracle_engine) {
            // One handle per factory call: the engine ABI makes no
            // thread-safety statement, so each rank and thread opens its own.
            if (potential_name == "metatomic" &&
                (metatomic_rotations > 0 || metatomic_so3_probe ||
                 metatomic_uncertainty > 0.0 || metatomic_deterministic ||
                 metatomic_random_rotation)) {
                std::cerr << "oracle path engine: metatomic rotation "
                             "averaging, probes, uncertainty and the "
                             "determinism policy need --oracle-path direct\n";
                std::exit(1);
            }
            pot::configureRgpotRuntime(native_request);
            std::string engine_error;
            pot::EngineBinding binding;
            std::shared_ptr<pot::EnginePotential> engine = pot::openEngine(
                engine_request, engine_error, &binding, oracle_threads);
            if (!engine) {
                std::cerr << "oracle path engine: " << engine_error << "\n";
                std::exit(1);
            }
            if (log_rank == 0 && !engine_reported->exchange(true)) {
                const pot::EngineReport report =
                    model_digest.valid() ? pot::reportEngine(*engine, binding,
                                                             model_digest.get())
                                         : pot::reportEngine(*engine, binding);
                std::cout << pot::formatEngineReport(report) << "\n";
                pot::recordEngineProvenance(report);
            }
            return pot::EnginePotential::wrap(std::move(engine));
        }
#ifdef RGPOT_HAS_METATOMIC
        if (potential_name == "metatomic") {
            pot::configureRgpotRuntime(native_request);
            rgpot::MetatomicConfig raw_cfg =
                pot::makeRgpotMetatomicConfig(native_request);
            if (native_request.config.empty() ||
                native_request.overrides.contains("uncertainty_threshold"))
                raw_cfg.uncertainty_threshold = metatomic_uncertainty;
            if (native_request.config.empty() ||
                native_request.overrides.contains("torch_determinism"))
                raw_cfg.torch_determinism =
                    metatomic_deterministic
                        ? rgpot::TorchDeterminismPolicy::Strict
                        : rgpot::TorchDeterminismPolicy::Fast;

            rgpot::MetatomicConfig averaged_cfg = raw_cfg;
            raw_cfg.n_symmetry_rotations = 0;
            raw_cfg.random_rotation =
                metatomic_rotations == 0 && metatomic_random_rotation;
            raw_cfg.so3_probe_scatter = false;
            averaged_cfg.n_symmetry_rotations = metatomic_rotations;
            averaged_cfg.random_rotation = metatomic_rotations > 0;
            averaged_cfg.so3_probe_scatter = false;
            averaged_cfg.uncertainty_threshold = -1.0;

            rgpot::MetatomicConfig probe_cfg = averaged_cfg;
            probe_cfg.so3_probe_scatter = true;

            const auto make_metatomic = [](const rgpot::MetatomicConfig& cfg) {
                std::shared_ptr<rgpot::PotentialBase> backend =
                    pot::makeRgpotMetatomicPotential(cfg);
                return std::make_shared<pot::PotentialWrapper>(
                    pot::PotentialWrapper::from_rgpot(std::move(backend)));
            };

            return pot::PotentialWrapper::from_force_with_uncertainty(
                [raw_cfg, averaged_cfg, probe_cfg, make_metatomic,
                 metatomic_rotations, metatomic_so3_policy, metatomic_so3_probe,
                 adaptive_so3_session, adaptive_so3_transition_enabled,
                 raw_potential = std::shared_ptr<pot::PotentialWrapper>{},
                 probe_potential = std::shared_ptr<pot::PotentialWrapper>{},
                 averaged_potential = std::shared_ptr<pot::PotentialWrapper>{}](
                    long N, const double* R, const int* atomicNrs, double* F,
                    double* U, double* energy_noise_rms,
                    double* force_noise_rms, const double* box) mutable {
                    if (energy_noise_rms) *energy_noise_rms = 0.0;
                    if (force_noise_rms) *force_noise_rms = 0.0;
                    // Do NOT floor force_noise_rms for deterministic PET-MAD.
                    // Likelihood regularization is already carried by
                    // gp_sigma2=1e-4 in setModelProfile(GPRD_ZBL). Flooring
                    // the oracle report to 0.01 made joint force certificates
                    // resolve early (joint_ready=1 at max_gp_F~7) and stopped
                    // current_chain acquisition; classic force_noise=0 keeps
                    // joint_ready=0 until F is actually small.
                    const bool rotations_available = metatomic_rotations > 0;
                    const auto adaptive_mode =
                        adaptive_so3_session->evaluationMode();
                    const bool use_probe =
                        rotations_available &&
                        ((metatomic_so3_policy == MetatomicSO3Policy::Always &&
                          metatomic_so3_probe) ||
                         (metatomic_so3_policy ==
                              MetatomicSO3Policy::Adaptive &&
                          adaptive_mode == gpr::neb::AdaptiveSo3EvaluationMode::
                                               ScatterProbe));
                    const bool use_average =
                        rotations_available &&
                        ((metatomic_so3_policy == MetatomicSO3Policy::Always &&
                          !metatomic_so3_probe) ||
                         (metatomic_so3_policy ==
                              MetatomicSO3Policy::Adaptive &&
                          adaptive_mode ==
                              gpr::neb::AdaptiveSo3EvaluationMode::Averaged));
                    auto ensure_so3_potential =
                        [&](const rgpot::MetatomicConfig& cfg,
                            std::shared_ptr<pot::PotentialWrapper>& cached) {
                            if (cached) return;
                            auto geometry = pot::PotentialWrapper::
                                routeEnergyUncertaintyToForceChannel(
                                    *make_metatomic(cfg));
                            if (raw_cfg.uncertainty_threshold > 0.0) {
                                if (!raw_potential) {
                                    raw_potential = make_metatomic(raw_cfg);
                                }
                                geometry = pot::PotentialWrapper::
                                    composeGeometryAndEnergyUncertainty(
                                        std::move(geometry), *raw_potential);
                            }
                            cached = std::make_shared<pot::PotentialWrapper>(
                                std::move(geometry));
                        };
                    if (use_probe) {
                        ensure_so3_potential(probe_cfg, probe_potential);
                        double local_force_noise = 0.0;
                        double* force_noise_out = force_noise_rms
                                                      ? force_noise_rms
                                                      : &local_force_noise;
                        probe_potential->forceWithUncertainty(
                            N, R, atomicNrs, F, U, energy_noise_rms,
                            force_noise_out, box);
                        if (adaptive_so3_transition_enabled) {
                            adaptive_so3_session->observeForceComponentRms(
                                *force_noise_out);
                        }
                        return;
                    }
                    if (use_average) {
                        ensure_so3_potential(averaged_cfg, averaged_potential);
                        averaged_potential->forceWithUncertainty(
                            N, R, atomicNrs, F, U, energy_noise_rms,
                            force_noise_rms, box);
                        return;
                    }
                    if (!raw_potential) {
                        raw_potential = make_metatomic(raw_cfg);
                    }
                    raw_potential->forceWithUncertainty(N, R, atomicNrs, F, U,
                                                        energy_noise_rms,
                                                        force_noise_rms, box);
                });
        }
#endif
        auto selected = native_request;
#ifdef GPRN_HAS_RGPOT_NWCHEM
        if (potential_name == "nwchem" && selected.config.empty()) {
            ::capnp::MallocMessageBuilder message;
            populateNwchemParams(
                message.initRoot<::PotentialConfig>().initNwchem(),
                nwchem_config);
            const auto words = capnp::messageToFlatArray(message);
            const auto bytes = words.asBytes();
            selected.config.assign(bytes.begin(), bytes.end());
        }
#endif
#if defined(RGPOT_HAS_METATOMIC) || defined(RGPOT_HAS_UMA)
        if (potential_name == "uma" || potential_name == "omol")
            pot::configureRgpotRuntime(native_request);
#endif
        std::shared_ptr<rgpot::PotentialBase> backend =
            pot::makeRgpotPotential(selected);
        return pot::PotentialWrapper::from_rgpot(std::move(backend));
    };

    // Both switches default off. The unwrapped factory keeps the batch
    // surface and the metatomic rotation-count path bit-for-bit.
    bool oracle_ira_align = cli.oracle_ira_align;
    if (oracle_ira_align && (reactant.any_fixed || product.any_fixed)) {
        std::cerr << "oracle-ira-align: frame has fixed atoms; rigid "
                     "alignment skipped\n";
        oracle_ira_align = false;
    }
    const int metatomic_lebedev = cli.metatomic_lebedev;
    const double oracle_align_kmax = cli.endpoint_assign_kmax;
    const Eigen::VectorXd oracle_align_reference = reactant.positions;
    const std::vector<int> oracle_align_types = reactant.atomic_numbers;
    auto potential_factory = [base_potential_factory, oracle_ira_align,
                              metatomic_lebedev, oracle_align_kmax,
                              oracle_align_reference, oracle_align_types] {
        pot::PotentialWrapper inner = base_potential_factory();
        if (!oracle_ira_align && metatomic_lebedev == 0) return inner;
        return pot::PotentialWrapper::from_force_with_uncertainty(
            [inner = std::move(inner), oracle_ira_align, metatomic_lebedev,
             oracle_align_kmax, oracle_align_reference, oracle_align_types](
                long N, const double* R, const int* atomicNrs, double* F,
                double* U, double* energy_noise_rms, double* force_noise_rms,
                const double* box) mutable {
                Eigen::Map<const Eigen::VectorXd> given(R, 3 * N);
                aux::OracleOrientation oriented = aux::orientGeometryForOracle(
                    given, oracle_align_reference, oracle_align_types,
                    oracle_ira_align, oracle_align_kmax);
                const double* eval =
                    oriented.passthrough ? R : oriented.positions.data();
                auto evaluate = [&](const double* pos, double* forces,
                                    double* energy, double* energy_noise,
                                    double* force_noise) {
                    inner.forceWithUncertainty(N, pos, atomicNrs, forces,
                                               energy, energy_noise,
                                               force_noise, box);
                };
                if (metatomic_lebedev == 0) {
                    evaluate(eval, F, U, energy_noise_rms, force_noise_rms);
                } else {
                    aux::averageOverLebedev(N, eval, metatomic_lebedev,
                                            evaluate, U, F, energy_noise_rms,
                                            force_noise_rms);
                }
                if (!oriented.passthrough) {
                    aux::pullForcesToCallerFrame(F, N, oriented.rotation);
                }
            });
    };

    // Reactant and product share the same atomic-number list (NEB
    // assumption); the oracle bakes that in.
    double oracle_energy_noise_rms = 0.0;
    double oracle_force_noise_rms = 0.0;
    bool oracle_noise_updates_enabled = true;
    const auto t_start = std::chrono::steady_clock::now();
    const std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit =
        cli.max_wall_seconds > 0.0
            ? std::make_shared<gpr::WallClockLimit>(cli.max_wall_seconds)
            : nullptr;
    std::shared_ptr<gpr::neb::detail::LazyPotentialOracleState> oracle_state;
    auto make_oracle = [&] {
        return gpr::neb::makeLazyPotentialOracle(
            potential_factory, full_atomic_numbers, reactant.box, oracle_calls,
            &g_oracle_seconds, &oracle_energy_noise_rms,
            &oracle_noise_updates_enabled, &oracle_force_noise_rms,
            &oracle_state, wall_clock_limit);
    };
    auto oracle = make_oracle();
    if (!moving_file_index.empty()) {
        const auto full_oracle = oracle;
        oracle = [full_oracle, full_reactant_positions,
                  moving_file_index](const Eigen::VectorXd& moving)
            -> std::pair<double, Eigen::VectorXd> {
            Eigen::VectorXd full = full_reactant_positions;
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                full.segment<3>(3 * moving_file_index[k]) =
                    moving.segment<3>(3 * static_cast<Eigen::Index>(k));
            }
            const auto evaluated = full_oracle(full);
            Eigen::VectorXd gradient(moving.size());
            for (std::size_t k = 0; k < moving_file_index.size(); ++k) {
                gradient.segment<3>(3 * static_cast<Eigen::Index>(k)) =
                    evaluated.second.segment<3>(3 * moving_file_index[k]);
            }
            return {evaluated.first, gradient};
        };
    }
    const bool band_is_packed = !moving_file_index.empty();

    gpr::neb::GPNEBConfig config;
    config.wall_clock_limit = wall_clock_limit;
    // Whole-band evaluations batch through the shared potential when
    // it has a batch surface (a UMA band package runs one graph call
    // per chunk); otherwise the batch oracle loops internally.
    config.batch_oracle = gpr::neb::makeLazyPotentialBatchOracle(oracle_state);
    if (band_is_packed) {
        config.batch_oracle =
            [oracle](const std::vector<Eigen::VectorXd>& positions) {
                std::vector<std::pair<double, Eigen::VectorXd>> out;
                out.reserve(positions.size());
                for (const Eigen::VectorXd& row: positions)
                    out.push_back(oracle(row));
                return out;
            };
    }
    config.verbose = cli.verbose && !cli.quiet;
    config.mode = neb_mode;
    config.conv_tol = cli.converged_force;
    config.convergence_force_norm =
        gpr::parseForceNorm(cli.convergence_force_norm);
    config.oracle_energy_noise_rms = &oracle_energy_noise_rms;
    config.oracle_force_noise_rms = &oracle_force_noise_rms;
    config.oracle_noise_rms = &oracle_energy_noise_rms;
    config.oracle_noise_updates_enabled = &oracle_noise_updates_enabled;
    config.oracle_noise_sync =
        gpr::neb::makeLazyPotentialNoiseSync(oracle_state);
    // The per-point context hook is installed only while adaptive SO(3)
    // averaging reads it; an installed hook keeps every oracle step on
    // the per-point path, so a run that never reads the context batches.
    if (metatomic_rotations > 0 &&
        metatomic_so3_policy == MetatomicSO3Policy::Adaptive) {
        config.oracle_evaluation_context =
            [adaptive_so3_session](
                const gpr::neb::NEBOracleEvaluationContext& context) {
                adaptive_so3_session->setEvaluationContext(context);
            };
    }
    config.oracle_batch_chunk = cli.oracle_batch_chunk;
    config.oracle_optimization_outcome =
        [adaptive_so3_session](
            const gpr::neb::NEBOracleOptimizationOutcome& outcome) {
            adaptive_so3_session->observeOptimizationOutcome(outcome);
        };
    auto oracle_surface_transition_path =
        std::make_shared<OracleSurfaceTransitionPath>();
    config.oracle_session_path_checkpoint =
        [oracle_surface_transition_path](
            const gpr::neb::NEBOracleSessionCheckpoint& checkpoint) {
            (void)oracle_surface_transition_path->observe(checkpoint);
        };
    if (adaptive_so3_transition_enabled) {
        config.oracle_session_restart_requested = [adaptive_so3_session] {
            return adaptive_so3_session->restartRequested();
        };
    }
    applyCliToNebConfig(cli, reactant, product, config);
    configureFrozenBandContacts(config, full_reactant_positions,
                                full_atomic_numbers, moving_file_index);

    // Binary config override: the NebParams
    // block (driver knobs, L-BFGS, trust, reparam), the GP-conditioning
    // blocks (HsSvd, length-scale prior), and the NebMmf block (applied
    // below, after the OCINEB CLI wiring) are authoritative -- covered
    // fields overwrite CLI flags. Run-setup paths (endpoints, potential,
    // model, device, nimages) and the GP profile/uncertainty selections
    // stay on the CLI. Guarded by USE_CAPNP; without the capnp build the
    // flag reports that the build does not support config files.
#ifdef USE_CAPNP
    if (cli.config_file != nullptr && !cli.config_is_toml) {
        gpr::io::loadNebConfigFromCapnp(cli.config_file, config);
    }
#else
    if (cli.config_file != nullptr) {
        std::cerr << "--config requires a build with use_capnp=true\n";
        std::exit(1);
    }
#endif

    // Build the GP-setup callback only when a GP-OIE spelling is requested.
    // Standard / AIE / OIE legacy branches don't touch the GP and
    // shouldn't pay the .con re-load cost.
    if (config.mode == gpr::neb::NEBMode::GP_AIE ||
        config.mode == gpr::neb::NEBMode::GP_OIE) {
        std::function<void(gpr::InputParameters&)> configure_parameters;
#ifdef USE_CAPNP
        configure_parameters = [overrides = cli.gp_initialization](
                                   auto& params) { overrides.apply(params); };
#endif
        config.gp_setup = makeGpSetup(
            cli.reactant_file, cli.gp_environment_types, cli.use_prune,
            cli.scalapack_block_size, cli.scalapack_nprow,
            cli.profile_predict_mean, cli.profile_energy_split,
            cli.profile_gradient_split, cli.gp_opt_tol, cli.gp_report_level,
            cli.product_file, cli.gp_reactive_types, cli.gp_nonperiodic,
            std::move(configure_parameters), cli.gp_frozen_activation_distance,
            cli.nn_frozen, cli.nn_auto, cli.evict_frozen,
            cli.use_rigid_null_deflation);
    }

    // Per-image atom-id tracking (readcon spec-v3 column 5). Every
    // image starts in reactant slot order (the interpolation runs
    // between the assigned endpoints); the product row carries its own
    // ids as permuted by the endpoint assignment. Mid-run realignment
    // permutes rows alongside the atoms it moves.
    auto image_ids = std::make_shared<std::vector<std::vector<uint64_t>>>();
    auto ensure_image_ids = [image_ids, &reactant, &product](int n) {
        if (static_cast<int>(image_ids->size()) == n) return;
        image_ids->assign(static_cast<size_t>(n), reactant.atom_ids);
        if (n > 0) image_ids->back() = product.atom_ids;
    };

    // Mid-run chain re-alignment (--midrun-realign, default off):
    // IRA-align each interior image onto its predecessor from the
    // per-outer-iteration hook GPNEB exposes (the same extension point
    // the OCINEB MMF controller chains onto). The identity gate inside
    // IRAAlign makes a drift-free sweep a bit-equal no-op, and the
    // operation is GP-transparent by construction: see
    // gpr/auxiliary/ChainRealign.h for the invariance argument.
    bool midrun_realign = cli.midrun_realign;
    if (midrun_realign && (reactant.any_fixed || product.any_fixed)) {
        if (log_rank == 0)
            std::cerr << "midrun-realign: frame has fixed atoms; rigid "
                         "re-alignment would move them, disabled\n";
        midrun_realign = false;
    }
    if (midrun_realign && reactant.has_cell) {
        if (log_rank == 0)
            std::cerr << "midrun-realign: periodic cell; rigid re-alignment "
                         "is not a symmetry, disabled\n";
        midrun_realign = false;
    }
    if (midrun_realign) {
        const double kmax = cli.endpoint_assign_kmax;
        const std::vector<int> atom_z = reactant.atomic_numbers;
        config.outer_iter_hook =
            [ensure_image_ids, image_ids, atom_z, kmax, log_rank](
                gpr::neb::NEBPath& path, int /*ci_image_idx*/, int outer_iter,
                gpr::neb::ActiveLearningSession& /*sess*/, bool& /*converged*/,
                bool /*trap_detected*/) {
                ensure_image_ids(path.numImages());
                const auto stats = aux::realignChainToPredecessors(
                    path, atom_z, image_ids.get(), kmax);
                if (log_rank == 0 &&
                    (stats.images_realigned > 0 || stats.images_failed > 0))
                    std::cout << "Mid-run realign (outer " << outer_iter
                              << "): " << stats.images_realigned
                              << " images re-aligned, " << stats.images_failed
                              << " failed\n";
            };
    }

    if (cli.gp_endpoint_symmetry) {
        if (config.mode != gpr::neb::NEBMode::GP_OIE &&
            config.mode != gpr::neb::NEBMode::GP_AIE) {
            std::cerr << "--gp-endpoint-symmetry needs the OIE or AIE mode\n";
            return 2;
        }
        if (reactant.any_fixed || product.any_fixed || reactant.has_cell) {
            std::cerr << "--gp-endpoint-symmetry needs an isolated molecule "
                         "with every atom moving (a .con box is a periodic "
                         "cell unless --gp-nonperiodic true)\n";
            return 2;
        }
        // IRA matches the reactant onto the product: product slot a holds
        // the image of reactant atom permutation[a].
        const auto match = aux::alignProductToReactant(
            product.positions, reactant.positions, product.atomic_numbers,
            reactant.atomic_numbers, cli.endpoint_assign_kmax);
        if (!match.available || !match.applied) {
            std::cerr << "--gp-endpoint-symmetry: IRA "
                      << (match.available ? "found no match" : "is not built")
                      << " (error " << match.error << ")\n";
            return 2;
        }
        try {
            const auto symmetry = gpr::neb::requireEndpointSymmetry(
                match.permutation, reactant.positions, product.positions,
                reactant.atomic_numbers, cli.trust_radius);
            int exchanged = 0;
            for (std::size_t a = 0; a < symmetry.permutation.size(); ++a)
                exchanged += symmetry.permutation[a] != static_cast<int>(a);
            if (log_rank == 0)
                std::cout << "Endpoint symmetry: " << exchanged << "/"
                          << symmetry.permutation.size()
                          << " atoms exchanged, det "
                          << symmetry.orthogonal.determinant() << ", residuals "
                          << symmetry.forward_residual << " A and "
                          << symmetry.reverse_residual << " A\n";
        } catch (const std::invalid_argument& error) {
            std::cerr << "--gp-endpoint-symmetry: " << error.what() << "\n";
            return 2;
        }
        config.symmetry_permutation = match.permutation;
    }

    // Every rank loads its potential here, all at once. Built on first use,
    // a rank that owns no endpoint loads it in the next oracle step while
    // the ranks that do wait for it in that step's collective.
    if (oracle_state) oracle_state->wrapped();

    // OCINEB controller: NEB + optional dimer refinement on the
    // climbing image, sharing a single ActiveLearningSession so the
    // dimer phase warm-starts on the NEB's accumulated training_obs.
    auto make_session = [&config] {
        auto session = std::make_unique<gpr::neb::ActiveLearningSession>();
        session->gp_setup = config.gp_setup;
        return session;
    };
    auto session_owner = make_session();
    std::string archive_dir;
#ifndef USE_READCON_DB
    // Without readcon-db there is no archive, so a pruned row is gone
    // rather than re-selectable and --gp-observation-archive is a
    // no-op. Silently accepting it lets a campaign report an archived,
    // non-destructively pruned search that it did not run.
    if (cli.gp_observation_archive != "off") {
        std::cerr << "--gp-observation-archive requested but this build "
                     "has no readcon-db: the archive would be a no-op and "
                     "adaptive pruning would be destructive. Rebuild with "
                     "-Duse_readcon_db=enabled, or pass "
                     "--gp-observation-archive off to accept that.\n";
        return 2;
    }
    if (cli.gp_adaptive_prune) {
        std::cerr << "--gp-adaptive-prune requested without readcon-db: "
                     "pruned rows cannot be re-selected in this build.\n";
        return 2;
    }
#endif
#ifdef USE_READCON_DB
    // Every sampled configuration outlives the active training sets:
    // the archive records each oracle acquisition so pruning stays
    // non-destructive and image models can re-select archived rows.
    std::unique_ptr<gpr::neb::ObservationArchive> observation_archive;
    if (cli.gp_observation_archive != "off") {
        archive_dir = cli.gp_observation_archive;
        if (archive_dir == "auto") {
            const std::string out = cli.output ? cli.output : "";
            const auto slash = out.find_last_of('/');
            archive_dir = (slash == std::string::npos ? std::string(".")
                                                      : out.substr(0, slash)) +
                          "/obs-archive";
        }
        // A mismatched library is an error, not a disabled archive.
        ::gpr::readcon_db_abi::requireCompatibleLibrary();
        try {
            observation_archive =
                std::make_unique<gpr::neb::ObservationArchive>(
                    archive_dir, reactant.atomic_numbers, reactant.box,
                    session_owner->gp.mpiContext());
            session_owner->setObservationArchive(observation_archive.get());
        } catch (const std::exception& e) {
            std::cerr << "observation archive disabled: " << e.what()
                      << std::endl;
        }
    }
#endif

    gpr::neb::OCINEBConfig oci_config;
    oci_config.use_mmf = cli.use_mmf;
    oci_config.handoff_policy = cli.mmf_handoff_policy;
    oci_config.rg_minmode_dimer = cli.rg_minmode_dimer;
    oci_config.trigger_force = cli.mmf_trigger_force;
    oci_config.trigger_factor = cli.mmf_trigger_factor;
    oci_config.max_steps = cli.mmf_max_steps;
    oci_config.alignment_cos_tol = cli.mmf_angle_tol;
    // Surrogate-appropriate MMF alignment. The OCI-NEB alignment criterion
    // (|v_min . tau| >= cos_tol; paper value 0.85-0.9) is tuned for the TRUE
    // PES, where the band tangent tau is reliable. On the GP surrogate the band
    // tangent is GP-derived and can oscillate, so requiring the dimer min-mode
    // to stay tightly aligned with it rejects valid negative-curvature saddle
    // modes and strands the CI at an off-path saddle: the larger Baker systems
    // (06/09/10/12/13/17/18) plateau at ~2x conv_tol on a wrong, higher saddle
    // at 0.85, but converge to the correct PET-MAD saddle at 0.3 (06 -> 2.266
    // matching classical OCINEB; 01-05 barriers unchanged). The GP min-mode
    // (reliable) is the signal; loosen the tangent-alignment gate for surrogate
    // modes. True-PES OCINEB (--nebmode standard) keeps the paper value; an
    // explicit --mmf-angle-tol always wins.
    if (config.mode != gpr::neb::NEBMode::Standard &&
        cli.mmf_angle_tol == 0.85) {
        oci_config.alignment_cos_tol = 0.3;
    }
    oci_config.force_tolerance = config.conv_tol;
    oci_config.dimer_max_phases = cli.mmf_max_phases;
    oci_config.dimer_max_inner_iter = cli.mmf_max_inner_iter;
    oci_config.dimer_kappa_beta = cli.dimer_kappa_beta;
    oci_config.dimer_max_rot_iter = cli.mmf_max_rot_iter;
    oci_config.dimer_eval_image1 = cli.mmf_eval_image1;
    oci_config.perturb_along_tangent = cli.mmf_perturb;
    oci_config.keep_force_improving_burst = cli.mmf_keep_improving;
    // Dimer posterior-variance gate. The OCINEBConfig default leaves
    // the gate disabled; CLI flags opt into absolute or relative
    // thresholds. An absolute tau > 0 takes precedence, and a relative
    // tau is applied only when the sentinel (< 0) is overridden.
    if (cli.variance_accept_tau > 0.0)
        oci_config.dimer_variance_tau_abs = cli.variance_accept_tau;
    if (cli.variance_accept_tau_relative >= 0.0)
        oci_config.dimer_variance_tau_rel = cli.variance_accept_tau_relative;
    oci_config.dimer_imspe_soft_threshold = cli.mmf_imspe_soft_threshold;

#ifdef USE_CAPNP
    // The binary config's NebMmf block is authoritative over the CLI wiring
    // above, mirroring loadNebConfigFromCapnp's precedence for NEB knobs.
    if (cli.config_file != nullptr && !cli.config_is_toml) {
        gpr::io::loadOciMmfConfigFromCapnp(cli.config_file, oci_config);
    }
#endif

    // Same-surface wall retries are Bayesian continuations: controller state
    // is rebuilt while the session retains every oracle row. An adaptive
    // oracle-surface transition follows a different invariant in the catch
    // below: observations are discarded, and the initialized path geometry
    // seeds the replacement surface without carrying raw-surface basin state.
    if (cli.max_wall_seconds > 0.0) {
        config.attempt_wall_seconds = cli.max_wall_seconds;
    }
    std::string seed_file;
    std::string seed_hash;
    int prior_observations = 0;
    bool seeded = false;
    try {
        std::string from_init;
        std::string from_restart;
        if (!cli.gp_init.empty())
            from_init = gpr::io::resolveGpStatePath(cli.gp_init, false);
        if (!cli.restart.empty())
            from_restart = gpr::io::resolveGpStatePath(cli.restart, true);
        if (!from_init.empty() && !from_restart.empty() &&
            std::filesystem::canonical(from_init) !=
                std::filesystem::canonical(from_restart)) {
            std::cerr << "--gp-init and --restart name different GP files\n";
            return 2;
        }
        seed_file = !from_init.empty() ? from_init : from_restart;
        if (!seed_file.empty()) {
            const auto state = gpr::io::loadTrainedGpState(seed_file);
            prior_observations = gpr::io::seedSession(
                *session_owner, state, true, reactant.positions.size());
            seed_hash = gpr::sha256File(seed_file);
            seeded = true;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }

    auto seed_con_endpoint = [&](const LoadedFrame& frame,
                                 const Eigen::VectorXd& positions) {
        if (!cli.gp_seed_con_forces) return;
        if (!frame.has_energy_forces || !frame.forces_follow_positions) return;
        if (frame.forces.size() != positions.size() ||
            !frame.forces.allFinite() || !positions.allFinite() ||
            !std::isfinite(frame.energy))
            return;
        // CON stores forces. appendObservation takes the gradient.
        session_owner->appendObservation(
            positions, frame.energy,
            gpr::io::energyGradientFromConForces(frame.forces));
    };
    seed_con_endpoint(reactant, reactant.positions);
    // The band stores a periodic product on the reactant minimum image,
    // including the orthorhombic half-cell tie. Seed that image. The file
    // coordinate is a lattice translate, and a Cartesian match misses it,
    // so both endpoints are purchased again. Assignment already unwraps
    // when it is on; this call is then idempotent, and it covers
    // --endpoint-assign false.
    Eigen::VectorXd product_seed = product.positions;
    if (reactant.has_cell && product.forces_follow_positions &&
        product.positions.size() == reactant.positions.size())
        product_seed = aux::unwrapEndpointsMinimumImage(
            reactant.positions, product.positions, reactant.box);
    seed_con_endpoint(product, product_seed);

    int oracle_session_transition_calls = 0;
    auto run_oci_session = [&]() -> gpr::neb::OCINEBResult {
        for (;;) {
            try {
                // Certificate-driven band refinement lives in the library so
                // the gprn CLI and the Python bindings share it. Config carries
                // band_refinement_max / band_certificate_force_scale /
                // first_attempt_wall_seconds, set from the CLI below.
                return gpr::neb::runOCINEBRefined(
                    oracle, reactant.positions, product.positions, cli.n_images,
                    config, oci_config, *session_owner);
            } catch (const gpr::neb::OracleSessionRestartRequested&) {
                if (!adaptive_so3_transition_enabled) throw;

                oracle_session_transition_calls = oracle_calls;
                const double trigger_force_noise =
                    adaptive_so3_session->triggerForceNoise();
                const auto* transition_checkpoint =
                    oracle_surface_transition_path->checkpoint();
                const bool path_checkpoint_installed =
                    transition_checkpoint &&
                    installOracleSessionPathCheckpoint(config,
                                                       *transition_checkpoint);
                adaptive_so3_session->beginAveragedSession();
                oracle_energy_noise_rms = 0.0;
                oracle_force_noise_rms = 0.0;
                oracle_noise_updates_enabled = true;
                oracle = make_oracle();
                session_owner = make_session();
#ifdef USE_READCON_DB
                if (observation_archive) {
                    // The previous surface's rows stay in the ledger and
                    // must not train the replacement session.
                    session_owner->setObservationArchive(
                        observation_archive.get(), /*adopt_existing=*/false);
                }
#endif
                const int bootstrap_oracle_calls =
                    path_checkpoint_installed
                        ? gpr::neb::detail::
                              bootstrapOracleSessionFromCheckpoint(
                                  *transition_checkpoint, oracle,
                                  config.oracle_evaluation_context,
                                  *session_owner,
                                  gpr::neb::detail::
                                      OracleSessionBootstrapScope::FullPath)
                        : 0;
                if (log_rank == 0) {
                    std::cout
                        << "[gprn] adaptive SO3 selected one averaged oracle "
                        << "surface: force_noise=" << trigger_force_noise
                        << " exceeded force_tolerance=" << cli.converged_force
                        << "; restarted with a clean GP session"
                        << (path_checkpoint_installed
                                ? " from the initialized path checkpoint"
                                : " from the endpoint interpolation")
                        << " (prior_oracle_calls="
                        << oracle_session_transition_calls
                        << ", transition_bootstrap_oracle_calls="
                        << bootstrap_oracle_calls << ")\n";
                }
            }
        }
    };
    gpr::neb::OCINEBOracleCallLedger oracle_call_ledger;
    auto oci = run_oci_session();
    oracle_call_ledger.record(oci);
    // gpNEB and runOCINEBRefined already applied the shared index gate.
    // A wall that is still open retries an unconverged band, including an
    // index refusal, inside the same cap.
    bool index_gate_evaluated = false;
    bool index_gate_passed = false;
    bool index_blocks_claim = false;
    int index_gate_calls = 0;
    int index_gate_negative = 0;
    int index_gate_unresolved = 0;
    double index_gate_resolution = 0.0;
    if (cli.max_wall_seconds > 0.0 && cli.max_iterations > 0) {
        int restart_attempt = 0;
        // A band that stopped on a climbing image whose measured index
        // certificate refuted it has not found the saddle. While the wall
        // remains, restart; the measured rows stay in the session.
        const auto settled = [](const gpr::neb::OCINEBResult& r) {
            return gpr::neb::ocinebReportsConverged(r);
        };
        while (!settled(oci)) {
            const double elapsed_now =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              t_start)
                    .count();
            if (elapsed_now >= cli.max_wall_seconds) break;
            ++restart_attempt;
            std::cout << "[gprn] restart " << restart_attempt
                      << ": unconverged with wall remaining (elapsed="
                      << elapsed_now << "s of " << cli.max_wall_seconds << "s)"
                      << std::endl;
            config.acquisition_seed_offset =
                restart_attempt * (config.max_outer_iter + 1);
            config.attempt_wall_seconds = cli.max_wall_seconds - elapsed_now;
            oci = run_oci_session();
            oracle_call_ledger.record(oci);
        }
    }
    index_gate_evaluated = oci.neb_result.index_checked;
    index_gate_calls = oci.neb_result.index_gate_true_calls;
    index_gate_negative = oci.neb_result.index_negative;
    index_gate_unresolved = oci.neb_result.index_unresolved;
    index_gate_resolution = oci.neb_result.index_resolution;
    index_blocks_claim = oci.neb_result.index_refused;
    index_gate_passed =
        index_gate_evaluated && !index_blocks_claim &&
        (oci.dimer_ran ? oci.dimer_converged : oci.neb_result.converged);
    // Recorded after the gate's own pass/fail, so that line stays the
    // vibrational verdict. A refuted CI certificate still withdraws the
    // converged flags before polish, the exit status, and the written path.
    const bool index_certificate_refuted =
        gpr::neb::ciIndexCertificateRefuted(oci);
    if (index_certificate_refuted) {
        oci.neb_result.converged = false;
        oci.neb_result.convergence_status =
            gpr::neb::GPNEBConvergenceStatus::NotConverged;
        oci.dimer_converged = false;
    }
    auto& result = oci.neb_result;
    const bool wall_clock_stopped =
        result.stop_reason == gpr::neb::GPNEBStopReason::WallClockLimit;
    if (wall_clock_stopped && log_rank == 0)
        std::cout << "wall-clock limit reached\n";
    if (cli.gp_endpoint_symmetry && log_rank == 0)
        std::cout << "Endpoint symmetry rows: "
                  << session_owner->symmetryRowsAdmitted() << " admitted, "
                  << session_owner->symmetryRowsRejected() << " refused, "
                  << session_owner->training_obs.R.rows() << " training rows\n";

    int writer_rank = 0;
    bool mpi_active = false;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    mpi_active = (mpi_up != 0);
    if (mpi_active) MPI_Comm_rank(MPI_COMM_WORLD, &writer_rank);
#endif

    // Algorithmic cost-to-convergence: endpoints + initial design +
    // outer-iter acquisitions + dimer bursts. Excludes the post-
    // convergence PES validation pass, which only exists so the
    // reported barrier matches a classical-NEB number on the same
    // fixture (GP-predicted barriers drift by O(GP fit error)).
    //
    // parallelEvaluate shards the PES across ranks. The ledger stores
    // the global batch sizes; the provider counter is rank-local until
    // this reduction.
    // Saddle polish: the climbing image is converged to the band tolerance
    // only; refine it to the requested force on the surrogate with true-
    // force verification. Runs on the converged geometry, spends one oracle
    // call per accepted step, and rewrites the reported saddle.
    if (oci.band_certificate_evaluated) {
        std::cout << "Band discretization certificate: "
                  << (oci.band_certificate_holds ? "holds" : "FAILS")
                  << " leak=" << oci.band_certificate_leak
                  << " residual=" << oci.band_certificate_residual
                  << " tol=" << config.conv_tol << " eV/A"
                  << (config.band_leak_bound ? " (leak bound on)" : "") << "\n";
    }
    if (oci.band_midpoint_evaluated) {
        std::cout << "Band midpoint certificate: "
                  << (oci.band_midpoint_holds ? "holds" : "FAILS")
                  << " max(E_mid - E_ci)=" << oci.band_midpoint_excess
                  << " eV segment=" << oci.band_midpoint_segment << "\n";
    }
    if (oci.ci_index_evaluated) {
        std::cout << "Climbing-image index certificate: "
                  << (oci.ci_index_certified
                          ? "index-1"
                          : (oci.ci_index_verified ? "NOT index-1"
                                                   : "unverified"))
                  << " c1=" << oci.ci_index_curvature1
                  << " c2=" << oci.ci_index_curvature2
                  << " eV/A^2 residuals=" << oci.ci_index_residual1 << ","
                  << oci.ci_index_residual2
                  << " eV/A attempts=" << oci.ci_index_attempts
                  << " calls=" << oci.ci_index_oracle_calls << "\n";
    }
    oracle_call_ledger.recordCertificate(oci.ci_index_oracle_calls);
    gpr::neb::SaddlePolishResult polish;
    if (cli.saddle_polish_force > 0.0 && oci.neb_result.path &&
        oci.neb_result.converged && !oci.dimer_ran &&
        oci.neb_result.max_energy_image > 0 &&
        oci.neb_result.max_energy_image <
            oci.neb_result.path->numImages() - 1) {
        auto& ci = oci.neb_result.path->image(oci.neb_result.max_energy_image);
        if (ci.evaluated && ci.gradient.size() == ci.positions.size()) {
            polish = gpr::neb::polishSaddleOnSurrogate(
                oracle, *session_owner, ci.positions, ci.energy, ci.gradient,
                cli.saddle_polish_force, cli.saddle_polish_max_steps,
                cli.lbfgs_max_move,
                cli.lbfgs_sketch_h0_eps > 0.0 ? cli.lbfgs_sketch_h0_eps : 1e-3);
            if (polish.steps > 0) {
                ci.positions = polish.positions;
                ci.energy = polish.energy;
                ci.gradient = polish.gradient;
                ci.evaluated = true;
                const double e_reactant = oci.neb_result.path->image(0).energy;
                const double e_product =
                    oci.neb_result.path
                        ->image(oci.neb_result.path->numImages() - 1)
                        .energy;
                oci.neb_result.barrier_energy = polish.energy - e_reactant;
                oci.neb_result.reverse_barrier_energy =
                    polish.energy - e_product;
                oci.barrier_energy = oci.neb_result.barrier_energy;
                oci.ci_final_position = polish.positions;
            }
            std::cout << "Saddle polish: steps=" << polish.steps
                      << " calls=" << polish.oracle_calls << " max_atom |F| "
                      << polish.initial_max_atom_force << " -> "
                      << polish.final_max_atom_force << " eV/A"
                      << " quadratic_correction=" << polish.quadratic_correction
                      << " eV converged=" << (polish.converged ? "yes" : "no")
                      << "\n";
            oracle_call_ledger.recordPolish(polish.oracle_calls);
        }
    }
    // Polish rewrites the reported geometry. The same gate has to hold
    // there, or the run would claim a saddle it did not measure.
    if (config.force_stop_certificate && polish.steps > 0 &&
        oci.neb_result.path &&
        (oci.dimer_ran ? oci.dimer_converged : oci.neb_result.converged)) {
        const int image = oci.neb_result.max_energy_image;
        auto& path = *oci.neb_result.path;
        if (image > 0 && image < path.numImages() - 1 && session_owner) {
            const auto decision = gpr::neb::decideVibrationalIndex(
                path.image(image).positions, path.image(image).gradient,
                &session_owner->atoms_config, &session_owner->gp,
                path.image(image).posterior_variance,
                10.0 * std::max(session_owner->gp.getSigma2(), 1e-12),
                cli.lbfgs_max_move > 0.0 ? cli.lbfgs_max_move
                                         : cli.oracle_stencil_step,
                cli.oracle_stencil_step, &oracle, &config.batch_oracle,
                config.oracle_batch_chunk, config.vibrational_stencil);
            gpr::neb::applyVibrationalIndexDecision(oci.neb_result, decision,
                                                    /*outer_budget=*/0);
            oracle_call_ledger.recordCertificate(decision.true_calls);
            index_gate_evaluated = true;
            index_gate_calls += decision.true_calls;
            index_gate_negative = decision.negative;
            index_gate_unresolved = decision.unresolved;
            index_gate_resolution = decision.resolution;
            if (oci.neb_result.index_refused || !decision.accept) {
                index_gate_passed = false;
                index_blocks_claim = true;
                oci.dimer_converged = false;
            }
        }
    }
    const double elapsed_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t_start)
                                 .count();
    const double search_oracle_seconds = g_oracle_seconds;
    const bool force_stop_stencil = result.force_stop_certificate_calls > 0 &&
                                    result.force_stop_positions.cols() > 0;
    // A measured force-stop stencil is written even when --oracle-stencil
    // was omitted, beside the HDF5 output. An explicit path is kept, and
    // only an explicit path asks for a stencil that was not already measured.
    std::string stencil_path_storage;
    const char* stencil_path = cli.oracle_stencil_output;
    if ((stencil_path == nullptr || stencil_path[0] == '\0') &&
        force_stop_stencil) {
        stencil_path_storage = gpr::neb::oracleStencilDestination(
            "", cli.output != nullptr ? cli.output : "");
        stencil_path = stencil_path_storage.c_str();
    }
    bool oracle_stencil_ok = stencil_path == nullptr;
    if (stencil_path != nullptr && force_stop_stencil) {
        gpr::neb::CartesianOracleStencil stencil;
        stencil.positions = result.force_stop_positions;
        stencil.directions = result.force_stop_directions;
        stencil.displacement = result.force_stop_displacement;
        stencil.wall_seconds = result.force_stop_wall_s;
        stencil.center_reused = result.force_stop_center_reused;
        stencil.observations.gradient = result.force_stop_gradients;
        stencil.observations.energy.assign(
            result.force_stop_energies.data(),
            result.force_stop_energies.data() +
                result.force_stop_energies.size());
        stencil.observations.valid.assign(
            static_cast<std::size_t>(stencil.positions.cols()), 1);
        int written = 1;
        if (writer_rank == 0) {
            // oracle_calls in the file is the central stencil. Refinement
            // probes are schema 2 and stay in the validation total.
            const int central_calls =
                static_cast<int>(stencil.positions.cols()) -
                (stencil.center_reused ? 1 : 0);
            try {
                gpr::neb::CartesianStencilRefinement refinement;
                const gpr::neb::CartesianStencilRefinement* recorded = nullptr;
                if (result.force_stop_refinement_recorded &&
                    result.force_stop_refinement_positions.rows() > 0 &&
                    result.force_stop_refinement_positions.rows() ==
                        result.force_stop_refinement_gradients.rows()) {
                    refinement.positions =
                        result.force_stop_refinement_positions;
                    refinement.gradients =
                        result.force_stop_refinement_gradients;
                    refinement.negative_upper =
                        result.force_stop_negative_upper;
                    refinement.positive_lower =
                        result.force_stop_positive_lower;
                    refinement.negative_pair_upper =
                        result.force_stop_negative_pair_upper;
                    refinement.first_order = result.force_stop_certified;
                    refinement.higher_order =
                        result.force_stop_refinement_higher_order;
                    recorded = &refinement;
                }
                gpr::neb::writeCartesianOracleStencil(
                    stencil_path, stencil, reactant.atomic_numbers,
                    reactant.box, central_calls, recorded);
            } catch (const std::exception& error) {
                std::cerr << error.what() << '\n';
                written = 0;
            }
            std::cout << "Cartesian validation stencil: calls=" << central_calls
                      << " wall_s=" << stencil.wall_seconds
                      << " complete=" << stencil.complete() << '\n';
        }
#ifdef GPR_LINALG_SCALAPACK
        if (mpi_active) MPI_Bcast(&written, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
        // A higher-order stencil still fails the run. An unresolved
        // stencil is written and does not, once the file is complete:
        // the index gate above is what certifies that search.
        oracle_stencil_ok =
            written && stencil.complete() &&
            (result.force_stop_certified || result.force_stop_inconclusive);
    } else if (cli.oracle_stencil_output && result.path &&
               (oci.dimer_ran ? oci.dimer_converged : result.converged) &&
               result.max_energy_image > 0 &&
               result.max_energy_image < result.path->numImages() &&
               !force_stop_stencil) {
        const int calls_before = gpr::neb::reduceOracleProviderCalls(
            static_cast<int>(pot::oracleEvaluations()));
        const Eigen::VectorXd& saddle_positions =
            result.path->image(result.max_energy_image).positions;
        const auto stencil = gpr::neb::evaluateCartesianOracleStencil(
            saddle_positions, cli.oracle_stencil_step,
            gpr::neb::oracleStencilDirections(
                saddle_positions,
                session_owner ? &session_owner->atoms_config : nullptr,
                config.vibrational_stencil),
            oracle, &config.batch_oracle, config.oracle_batch_chunk);
        const int validation_calls =
            gpr::neb::reduceOracleProviderCalls(
                static_cast<int>(pot::oracleEvaluations())) -
            calls_before;
        oracle_call_ledger.recordValidation(validation_calls);
        int written = 1;
        if (writer_rank == 0) {
            try {
                gpr::neb::writeCartesianOracleStencil(
                    cli.oracle_stencil_output, stencil, reactant.atomic_numbers,
                    reactant.box, validation_calls);
            } catch (const std::exception& error) {
                std::cerr << error.what() << '\n';
                written = 0;
            }
            std::cout << "Cartesian validation stencil: calls="
                      << validation_calls << " wall_s=" << stencil.wall_seconds
                      << " complete=" << stencil.complete() << '\n';
        }
#ifdef GPR_LINALG_SCALAPACK
        if (mpi_active) MPI_Bcast(&written, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
        oracle_stencil_ok = written && stencil.complete();
    }
    const auto oracle_summary =
        oracle_call_ledger.reconcile(gpr::neb::reduceOracleProviderCalls(
            static_cast<int>(pot::oracleEvaluations())));
    const int oracle_to_conv = oracle_summary.to_convergence;
    const int total_oracle = oracle_summary.total;
    // A run is only converged if the transition state it REPORTS was
    // evaluated on the true PES. Without this a band can stop on a
    // climbing image whose energy is the surrogate's guess, and the
    // barrier printed below is then a GP number wearing a converged
    // label. A dimer-refined run passes by construction, since
    // applyDimerSaddleSummary refuses an unevaluated saddle.
    //
    // The per-image evaluated flag is bookkeeping the surrogate
    // controller keeps; a band with no surrogate never sets it because
    // it has no reason to distinguish, every image having come from the
    // oracle. Reading the flag alone therefore calls a classical run
    // unconverged for want of a record it never needed to write.
    const bool surrogate_in_play = neb_mode != gpr::neb::NEBMode::Standard;
    const bool saddle_oracled =
        result.path != nullptr && result.max_energy_image > 0 &&
        result.max_energy_image < result.path->numImages() &&
        (!surrogate_in_play ||
         result.path->image(result.max_energy_image).evaluated);
    const bool overall_converged = gpr::neb::ocinebReportsConverged(oci) &&
                                   saddle_oracled && !index_blocks_claim &&
                                   !index_certificate_refuted;
    const bool setup_only = cli.max_iterations == 0 && result.path != nullptr &&
                            !wall_clock_stopped;
    const bool neb_model_noise_converged =
        !oci.dimer_ran && result.converged &&
        result.convergence_status ==
            gpr::neb::GPNEBConvergenceStatus::ModelNoiseFloor;

    if (writer_rank == 0) {
        std::cout << "Elapsed time: " << elapsed_s << "s\n";
        std::cout << "Geometry-rebuild time: " << gpr::g_geom_build_seconds
                  << "s ("
                  << (elapsed_s > 0.0
                          ? 100.0 * gpr::g_geom_build_seconds / elapsed_s
                          : 0.0)
                  << "% of wall)\n";
        std::cout << "Oracle time: " << search_oracle_seconds << "s ("
                  << (elapsed_s > 0.0
                          ? 100.0 * search_oracle_seconds / elapsed_s
                          : 0.0)
                  << "% of wall, " << oracle_to_conv
                  << " calls); GP/host time: "
                  << (elapsed_s - search_oracle_seconds) << "s\n";
        // Where the host time went, from the model's phase timers: the
        // hyperparameter objective (one covariance assembly and factor
        // per evaluation), the factorizations of the conditioned model,
        // the mean and variance predictions, and the residual model.
        const auto phase_totals = gpr::PhaseTimers::runTotals();
        std::cout << "communication_seconds="
                  << phase_totals.communication_seconds << "\n";
        std::cout << "GP kernel times: factor "
                  << gpr::linalg::teamFactorWallSeconds() << "s, solve "
                  << gpr::linalg::teamSolveWallSeconds() << "s, eigenpairs "
                  << phase_totals.eigensolve_seconds << "s\n";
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
                  << phase_totals.subset_seconds << "s\n";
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
        std::cout << "GP work sizes: objective rows "
                  << phase_totals.objective_rows << " across "
                  << phase_totals.objective_channels
                  << " target channels; factor rows "
                  << phase_totals.factorization_rows << "; gradients "
                  << phase_totals.gradient_count << "; geometry builds "
                  << phase_totals.geometry_builds << "\n";
        std::cout << "Band phase times: inner "
                  << phase_totals.band_inner_seconds << "s, refit "
                  << phase_totals.band_refit_seconds << "s, path "
                  << phase_totals.band_path_seconds << "s, predict "
                  << phase_totals.band_predict_seconds << "s across "
                  << phase_totals.band_predict_count << " image predictions"
                  << ", certificate " << phase_totals.band_certificate_seconds
                  << "s, drift " << phase_totals.band_drift_seconds << "s\n";
        std::cout << "Hyperparameter fits: " << gpr::PhaseTimers::fit_count
                  << " (" << gpr::PhaseTimers::fit_evaluations
                  << " objective evaluations); ending within the step "
                     "tolerance of their start: "
                  << gpr::PhaseTimers::unmoved_fit_count << " ("
                  << gpr::PhaseTimers::unmoved_fit_evaluations
                  << " evaluations)\n";
        std::cout << "Hyperparameter fit retries: "
                  << gpr::PhaseTimers::fit_restarts << "\n";
        std::cout << "Conditioning: max cond(K)=" << gpr::g_max_cond_k
                  << ", max|alpha|=" << gpr::g_max_abs_alpha << "\n";
        std::cout << "Outer relaxation iterations: "
                  << oracle_summary.outer_iterations << " across "
                  << oracle_summary.attempts << " attempt(s)\n";
        std::cout << "Oracle calls (to convergence): " << oracle_to_conv
                  << "  (endpoints=" << oracle_summary.endpoints
                  << ", initial=" << oracle_summary.initial
                  << ", outer=" << oracle_summary.outer
                  << ", dimer=" << oracle_summary.dimer
                  << ", certificate=" << oracle_summary.certificate
                  << ", transition=" << oracle_summary.transition << ")\n";
        std::cout << "Oracle calls (with validation): " << total_oracle
                  << "  (validation=" << oracle_summary.validation << ")\n";
        std::cout << "GP hyperparameter refits: "
                  << oracle_summary.hyperparameter_refits
                  << "  (fixed-theta posterior refreshes="
                  << oracle_summary.fixed_theta_refreshes << ")\n";
        // Back-compat one-liner for downstream parsers.
        std::cout << "Oracle calls: " << total_oracle << "  (neb="
                  << oracle_summary.endpoints + oracle_summary.initial +
                         oracle_summary.outer + oracle_summary.validation
                  << ", dimer=" << oracle_summary.dimer
                  << ", certificate=" << oracle_summary.certificate
                  << ", transition=" << oracle_summary.transition << ")\n";
        std::cout << "Seeded: " << (seeded ? "yes" : "no") << "\n";
        if (seeded) {
            std::cout << "Seed file: " << seed_file << "\n";
            std::cout << "Seed sha256: " << seed_hash << "\n";
        }
        std::cout << "Prior observations: " << prior_observations << "\n";
        gpr::optim::writeSecantCurvatureCounts(
            std::cout, session_owner ? session_owner->secantCounts()
                                     : gpr::optim::SecantCurvatureCounts{});
        // Both stages, both directions. Dimer refinement moves the saddle
        // and overwrites the band's pair, so the band's own is reported
        // from the copy taken before that. Each stage's forward minus
        // reverse is E_product - E_reactant, which the endpoints fix, so
        // the two spans agree even when the saddles differ.
        if (std::isfinite(result.ci_barrier_energy)) {
            std::cout << "NEB-CI barrier (eV): " << result.ci_barrier_energy
                      << "  (forward: E_saddle - E_reactant)\n";
            std::cout << "NEB-CI reverse barrier (eV): "
                      << result.ci_reverse_barrier_energy
                      << "  (E_saddle - E_product)\n";
            std::cout << "Dimer-refined barrier (eV): " << result.barrier_energy
                      << "  (forward: E_saddle - E_reactant)\n";
            std::cout << "Dimer-refined reverse barrier (eV): "
                      << result.reverse_barrier_energy
                      << "  (E_saddle - E_product)\n";
        }
        const bool barrier_unevaluated = setup_only && !saddle_oracled;
        std::cout << "Barrier energy (eV): " << oci.barrier_energy
                  << (barrier_unevaluated
                          ? "  (setup only; saddle image not evaluated)"
                          : "  (forward: E_saddle - E_reactant)")
                  << "\n";
        std::cout << "Reverse barrier (eV): " << result.reverse_barrier_energy
                  << (barrier_unevaluated
                          ? "  (setup only; saddle image not evaluated)"
                          : "  (E_saddle - E_product)")
                  << "\n";
        std::cout << "Max-energy image index: " << result.max_energy_image
                  << "\n";
        // The stopping point is that the FINAL TS estimate is oracled: the
        // reported barrier is only a true-PES number if the image it comes
        // from was evaluated. A dimer-refined run satisfies this by
        // construction (applyDimerSaddleSummary refuses an unevaluated
        // saddle); a band that ended on its climbing image does not
        // necessarily. ci_energy_cert does not answer this on its own
        // because it also demands a strict local maximum, so it reads 0 on
        // cells whose saddle IS evaluated.
        std::cout << "Saddle oracled: " << (saddle_oracled ? "yes" : "no")
                  << "  (final TS estimate evaluated on the true PES)\n";

        // Index test. A converged search reports a stationary point;
        // whether that point is a first-order saddle is a separate
        // question, and the answer is the sign of the lowest
        // curvature. The session runs on the oracle, and its cost is
        // reported apart from the search: rolling it into the oracle
        // count would charge the search for a measurement made after
        // it finished.
        if (!config.rgsaddle_library.empty() && !setup_only) {
            gpr::neb::RgsaddleClient rgsaddle;
            if (!rgsaddle.load()) {
                std::cout << "Index test: rgsaddle ABI stamp rejected ("
                          << rgsaddle.lastMessage() << ")\n";
            } else if (result.path == nullptr || result.max_energy_image <= 0 ||
                       result.max_energy_image >=
                           result.path->numImages() - 1) {
                std::cout << "Index test: no interior maximum to test\n";
            } else {
                const int k = result.max_energy_image;
                const Eigen::VectorXd& x = result.path->image(k).positions;
                // The discrete tangent seeds the mode: at a saddle of
                // the path it is the direction the barrier runs along.
                Eigen::VectorXd mode = result.path->image(k + 1).positions -
                                       result.path->image(k - 1).positions;
                const double mode_norm = mode.norm();
                const int64_t n_atoms = static_cast<int64_t>(x.size() / 3);
                gpr::neb::RgMinMode minmode;
                OracleSurfaceUser surface_user;
                surface_user.oracle = &oracle;
                surface_user.wall_clock_limit = wall_clock_limit;
                gpr_rgsaddle_report_t report{};
                const auto index_kind =
                    gpr::neb::RgMinMode::indexTestKind(cli.index_test);
                const int index_rotations =
                    index_kind == gpr::neb::RgMinMode::Kind::Dimer
                        ? kIndexTestDimerRotations
                        : kIndexTestRotations;
                if (!(mode_norm > 0.0) || !std::isfinite(mode_norm)) {
                    std::cout << "Index test: tangent undefined\n";
                } else if ((mode /= mode_norm).size() == 0 ||
                           !minmode.bind(rgsaddle, n_atoms, x.data(),
                                         mode.data(), cli.converged_force,
                                         index_kind, 2, index_rotations,
                                         kIndexTestRotationTol)) {
                    std::cout << "Index test: lowest-mode session refused\n";
                } else if (!minmode.step(&oracleRgsaddleSurface, &surface_user,
                                         report)) {
                    if (surface_user.wall_stopped)
                        std::cout << "wall-clock limit reached\n";
                    else
                        std::cout << "Index test: lowest-mode step failed\n";
                } else {
                    // One step is the whole test: the session rotates
                    // at the current geometry and then translates, so a
                    // second step reports the curvature of a different
                    // point rather than a better estimate of this one.
                    std::cout << "Index test kind: "
                              << (index_kind == gpr::neb::RgMinMode::Kind::Dimer
                                      ? "dimer"
                                      : "lanczos")
                              << "\n";
                    std::cout
                        << "Saddle curvature (eV/AA^2): " << report.curvature
                        << "  (rotations " << report.rotations << " of "
                        << index_rotations << ")\n";
                    // The verdict is withheld rather than guessed when
                    // the rotation used its whole budget: a curvature
                    // read from an unconverged rotation carries the
                    // seed's sign, not the geometry's. Compare against
                    // the selected budget so rgsaddle dimer unresolved at
                    // 16 and Lanczos unresolved at 400.
                    if (report.rotations >= index_rotations) {
                        std::cout << "Index-1: unresolved  (rotation did "
                                     "not converge within its budget)\n";
                    } else {
                        std::cout << "Index-1: "
                                  << (report.curvature < 0.0 ? "yes" : "no")
                                  << "  (lowest mode "
                                  << (report.curvature < 0.0 ? "negative"
                                                             : "non-negative")
                                  << " on the true surface)\n";
                    }
                    std::cout
                        << "Index test oracle calls: " << surface_user.calls
                        << "  (not counted in the search)\n";

                    // Partitioned rational function optimisation from
                    // the same geometry, on the same surface. The band
                    // stops at its own force criterion; P-RFO follows
                    // the mode the index test just certified and can
                    // tighten a saddle the band left loose.
                    //
                    // Unit masses: this is a saddle search in the
                    // Cartesian metric the band and dimer already use,
                    // not a mass-weighted rate calculation, and the
                    // library carries no mass table to make it one.
                    if (config.rgsaddle_refine) {
                        gpr::neb::RgSellaSaddle prfo;
                        const std::vector<double> masses(
                            static_cast<std::size_t>(n_atoms), 1.0);
                        OracleSurfaceUser refine_user;
                        refine_user.oracle = &oracle;
                        refine_user.wall_clock_limit = wall_clock_limit;
                        gpr_rgsaddle_report_t prfo_report{};
                        if (!prfo.bind(rgsaddle, n_atoms, x.data(),
                                       masses.data(), cli.converged_force)) {
                            std::cout << "P-RFO refine: session refused\n";
                        } else {
                            int taken = 0;
                            for (; taken < kRefineMaxSteps; ++taken) {
                                if (!prfo.step(&oracleRgsaddleSurface,
                                               &refine_user, prfo_report)) {
                                    break;
                                }
                                if (prfo_report.max_force <=
                                    cli.converged_force) {
                                    break;
                                }
                            }
                            Eigen::VectorXd refined(x.size());
                            const bool have_pos = prfo.position(refined.data());
                            std::cout << "P-RFO refined max force: "
                                      << prfo_report.max_force << "\n";
                            std::cout << "P-RFO steps: " << taken << " of "
                                      << kRefineMaxSteps << "\n";
                            if (have_pos && refined.allFinite()) {
                                std::cout << "P-RFO displacement (AA): "
                                          << (refined - x).norm() << "\n";
                            }
                            std::cout
                                << "P-RFO oracle calls: " << refine_user.calls
                                << "  (not counted in the search)\n";
                            if (refine_user.wall_stopped)
                                std::cout << "wall-clock limit reached\n";
                        }
                    }
                    if (cli.sella_min) {
                        gpr::neb::RgSellaMin settle;
                        const std::vector<double> masses(
                            static_cast<std::size_t>(n_atoms), 1.0);
                        OracleSurfaceUser min_user;
                        min_user.oracle = &oracle;
                        min_user.wall_clock_limit = wall_clock_limit;
                        gpr_rgsaddle_report_t min_report{};
                        if (!settle.bind(rgsaddle, n_atoms, x.data(),
                                         masses.data(), cli.converged_force)) {
                            std::cout << "SellaMin: session refused\n";
                        } else {
                            int taken = 0;
                            for (; taken < kRefineMaxSteps; ++taken) {
                                if (!settle.step(&oracleRgsaddleSurface,
                                                 &min_user, min_report)) {
                                    break;
                                }
                                if (min_report.max_force <=
                                    cli.converged_force) {
                                    break;
                                }
                            }
                            std::cout << "SellaMin max force: "
                                      << min_report.max_force << "\n";
                            std::cout << "SellaMin steps: " << taken << " of "
                                      << kRefineMaxSteps << "\n";
                            std::cout
                                << "SellaMin oracle calls: " << min_user.calls
                                << "  (not counted in the search)\n";
                            if (min_user.wall_stopped)
                                std::cout << "wall-clock limit reached\n";
                        }
                    }
                }
            }
        }
        if (index_gate_evaluated) {
            std::cout << "Vibrational index gate: negative="
                      << index_gate_negative
                      << " unresolved=" << index_gate_unresolved
                      << " resolution=" << index_gate_resolution
                      << " force_calls=" << index_gate_calls
                      << " pass=" << (index_gate_passed ? "yes" : "no") << "\n";
        }
        if (setup_only) {
            std::cout
                << "setup only (max-iterations 0): band built, not relaxed\n";
        } else {
            std::cout << "Converged: "
                      << (overall_converged
                              ? (neb_model_noise_converged
                                     ? "yes (model-noise floor)"
                                     : "yes")
                              : (index_blocks_claim || index_certificate_refuted
                                     ? "no (index)"
                                 : wall_clock_stopped ? "no (wall-clock limit)"
                                                      : "no"))
                      << (oci.dimer_ran ? "  (dimer-refined)" : "") << "\n";
        }
        if (std::isfinite(result.returned_true_force)) {
            std::cout << "True force (eV/A): " << result.returned_true_force
                      << "\n";
        }
        // The selected force criterion and explicitly requested certificates
        // determine the verdict. Path diagnostics do not alter CI-only
        // stopping.
        const bool discretization_required =
            cli.band_leak_bound || config.band_certificate_force_scale > 0.0;
        const bool discretization_ok = !discretization_required ||
                                       !oci.band_certificate_evaluated ||
                                       oci.band_certificate_holds;
        std::cout << "Search time: " << elapsed_s << "s\n" << std::flush;
        gpr::optim::EndpointConnectivityReport endpoint_report;
        double irc_seconds = 0.0;
        if (!cli.irc_certificate || wall_clock_stopped || setup_only ||
            !overall_converged) {
            // The walk starts from a converged saddle. An unconverged band
            // has no saddle to certify, and the measured Hessian the walk
            // opens with costs 6N oracle calls.
            if (cli.irc_certificate && !wall_clock_stopped && !setup_only) {
                std::cout << "IRC certificate skipped: the search did not "
                             "converge\n";
            }
            endpoint_report.skipped = true;
            std::cout << gpr::optim::formatEndpointConnectivity(endpoint_report)
                      << "\n";
            std::cout << "IRC time: 0s\n" << std::flush;
        } else {
            const auto irc_start = std::chrono::steady_clock::now();
            std::function<bool()> irc_budget;
            const std::function<bool()>* irc_stop = nullptr;
            if (wall_clock_limit) {
                // Search, post-search certificates, and their oracle calls
                // share the one absolute CLI deadline.
                irc_budget = [wall_clock_limit]() {
                    return wall_clock_limit->reached();
                };
                irc_stop = &irc_budget;
            }
            if (result.path && result.max_energy_image > 0 &&
                result.max_energy_image < result.path->numImages()) {
                const Eigen::VectorXd& saddle =
                    result.path->image(result.max_energy_image).positions;
                const Eigen::VectorXd& end_reactant =
                    result.path->image(0).positions;
                const Eigen::VectorXd& end_product =
                    result.path->image(result.path->numImages() - 1).positions;
                const std::vector<int>& numbers =
                    saddle.size() == 3 * static_cast<Eigen::Index>(
                                             reactant.atomic_numbers.size())
                        ? reactant.atomic_numbers
                        : config.atomic_numbers;
                if (saddle.allFinite() &&
                    end_reactant.size() == saddle.size() &&
                    end_product.size() == saddle.size() &&
                    static_cast<Eigen::Index>(numbers.size()) * 3 ==
                        saddle.size()) {
                    // Rows the search already evaluated. The certificate asks
                    // for the saddle stencil again, and for the deposited
                    // endpoints. Same bits, so the stored oracle answer is the
                    // value a new call would return.
                    std::vector<gpr::optim::KnownOracleRow> known_rows;
                    const auto remember = [&](const Eigen::VectorXd& position,
                                              double energy,
                                              const Eigen::VectorXd& gradient) {
                        if (position.size() != saddle.size() ||
                            gradient.size() != saddle.size() ||
                            !position.allFinite() || !gradient.allFinite() ||
                            !std::isfinite(energy))
                            return;
                        // An unset stencil slot is stored as energy 0 and
                        // a zero gradient. Skipping it recomputes the row.
                        if (energy == 0.0 && (gradient.array() == 0.0).all())
                            return;
                        gpr::optim::KnownOracleRow row;
                        row.position = position;
                        row.energy = energy;
                        row.gradient = gradient;
                        known_rows.push_back(std::move(row));
                    };
                    if (result.force_stop_positions.rows() == saddle.size() &&
                        result.force_stop_gradients.rows() ==
                            result.force_stop_positions.cols() &&
                        result.force_stop_gradients.cols() == saddle.size() &&
                        result.force_stop_energies.size() ==
                            result.force_stop_positions.cols()) {
                        for (Eigen::Index col = 0;
                             col < result.force_stop_positions.cols(); ++col) {
                            remember(result.force_stop_positions.col(col),
                                     result.force_stop_energies(col),
                                     result.force_stop_gradients.row(col)
                                         .transpose());
                        }
                    }
                    for (int image = 0; image < result.path->numImages();
                         ++image) {
                        const auto& bead = result.path->image(image);
                        if (!bead.evaluated) continue;
                        remember(bead.positions, bead.energy, bead.gradient);
                    }
                    // The search may already have accepted a model Hessian in
                    // place of a measured stencil. The certificate uses it for
                    // the initial direction only when the true force agrees
                    // the direction is imaginary; the minima and the bond
                    // graph are still read from the true surface. A complete
                    // measured stencil is already the answer, so the model is
                    // not built.
                    Eigen::MatrixXd model_hessian;
                    const Eigen::MatrixXd* model_hessian_ptr = nullptr;
                    const double hessian_step =
                        gpr::optim::defaultStencilStep();
                    const auto row_held = [&](const Eigen::VectorXd& position) {
                        for (const gpr::optim::KnownOracleRow& row:
                             known_rows) {
                            if (wall_clock_limit && wall_clock_limit->reached())
                                return false;
                            if (row.position.size() != position.size())
                                continue;
                            if (std::memcmp(
                                    row.position.data(), position.data(),
                                    sizeof(double) * static_cast<std::size_t>(
                                                         position.size())) == 0)
                                return true;
                        }
                        return false;
                    };
                    const Eigen::MatrixXd* held_directions =
                        result.force_stop_directions.rows() == saddle.size()
                            ? &result.force_stop_directions
                            : nullptr;
                    const Eigen::MatrixXd saddle_points =
                        gpr::optim::centralDifferencePoints(
                            saddle, hessian_step,
                            gpr::optim::ircStencilDirections(
                                saddle,
                                gpr::optim::massesFromAtomicNumbers(numbers),
                                held_directions, config.vibrational_stencil));
                    bool stencil_held = saddle_points.cols() > 0;
                    for (Eigen::Index j = 0;
                         j < saddle_points.cols() && stencil_held; ++j)
                        stencil_held = row_held(saddle_points.col(j));
                    const bool model_saddle = cli.irc_saddle_hessian == "model";
                    if (model_saddle && !stencil_held && session_owner &&
                        !(wall_clock_limit && wall_clock_limit->reached())) {
                        try {
                            auto apply = session_owner->gp.prepareMeanHessian(
                                saddle.transpose());
                            if (apply) {
                                model_hessian.resize(saddle.size(),
                                                     saddle.size());
                                Eigen::VectorXd column;
                                bool ok = true;
                                for (Eigen::Index j = 0; j < saddle.size();
                                     ++j) {
                                    if ((wall_clock_limit &&
                                         wall_clock_limit->reached()) ||
                                        !apply(Eigen::VectorXd::Unit(
                                                   saddle.size(), j),
                                               column) ||
                                        column.size() != saddle.size() ||
                                        !column.allFinite()) {
                                        ok = false;
                                        break;
                                    }
                                    model_hessian.col(j) = column;
                                }
                                if (ok) model_hessian_ptr = &model_hessian;
                            }
                        } catch (const std::exception&) {
                            model_hessian_ptr = nullptr;
                        }
                    }
                    gpr::optim::RelaxedEndpointCache endpoint_cache;
                    endpoint_report = gpr::optim::reportEndpointConnectivity(
                        saddle, gpr::optim::massesFromAtomicNumbers(numbers),
                        config.conv_tol, end_reactant, end_product, numbers,
                        [&](const Eigen::VectorXd& position) {
                            return oracle(position);
                        },
                        &endpoint_cache, gpr::optim::defaultStencilStep(),
                        irc_stop, &known_rows, model_hessian_ptr,
                        held_directions, config.vibrational_stencil);
                    std::cout << gpr::optim::formatEndpointConnectivity(
                                     endpoint_report)
                              << "\n";
                    if (endpoint_report.unresolved && wall_clock_limit &&
                        wall_clock_limit->reached())
                        std::cout << "wall-clock limit reached\n";
                    if (endpoint_report.measured_index) {
                        std::cout
                            << "[irc] measured saddle hessian: negative="
                            << endpoint_report.index_negative << " unresolved="
                            << endpoint_report.index_unresolved
                            << " calls=" << endpoint_report.index_calls
                            << " first_order="
                            << (endpoint_report.index_first_order ? 1 : 0)
                            << " higher_order="
                            << (endpoint_report.index_higher_order ? 1 : 0)
                            << "\n";
                        std::cout
                            << "Vibrational index gate: negative="
                            << endpoint_report.index_negative << " unresolved="
                            << endpoint_report.index_unresolved
                            << " resolution="
                            << endpoint_report.index_resolution
                            << " force_calls=" << endpoint_report.index_calls
                            << " pass="
                            << (endpoint_report.index_first_order ? "yes"
                                                                  : "no")
                            << "\n";
                    }
                    if (endpoint_report.reported && writer_rank == 0) {
                        const std::string irc_dir = archive_dir.empty()
                                                        ? std::string(".")
                                                        : archive_dir;
                        const std::string irc_path =
                            irc_dir + "/irc_certificate.txt";
                        if (!gpr::optim::writeIrcCertificate(
                                irc_path, endpoint_report, numbers)) {
                            std::cout
                                << "IRC certificate record failed: " << irc_path
                                << "\n";
                        } else {
                            std::cout << "IRC certificate record: " << irc_path
                                      << "\n";
                        }
                    }
                }
            }
            irc_seconds = std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - irc_start)
                              .count();
            std::cout << "IRC time: " << irc_seconds << "s\n" << std::flush;
        }
        // A walk that did not converge does not withdraw a saddle the
        // force and index certificates already accepted. A finished walk
        // that is not one of the relaxed endpoints does. A skipped
        // certificate does not either. Neither does an inapplicable
        // test: identical bond graphs leave the balls to decide, and
        // endpoints the labelled distance cannot separate leave the
        // graph to decide. When neither test applies, the saddle stays.
        const bool endpoint_test_applies =
            endpoint_report.graph_applicable || endpoint_report.ball_applicable;
        const bool endpoints_reject =
            !endpoint_report.skipped && endpoint_report.reported &&
            !endpoint_report.unresolved && !endpoint_report.ambiguous &&
            endpoint_test_applies && !endpoint_report.connected;
        const bool otherwise_certified =
            overall_converged && discretization_ok && !endpoints_reject &&
            (!config.band_midpoint_certificate ||
             (oci.band_midpoint_evaluated && oci.band_midpoint_holds)) &&
            (!config.ci_index_certificate || !config.climbing_image ||
             (oci.ci_index_evaluated && oci.ci_index_verified &&
              oci.ci_index_certified));
        const bool stencil_measured = result.force_stop_certificate_calls > 0 &&
                                      result.force_stop_positions.cols() > 0;
        const auto certificate = gpr::neb::saddleCertificateReport(
            otherwise_certified, stencil_measured, result.force_stop_certified,
            result.force_stop_inconclusive);
        const bool certified = certificate.certified;
        if (tracking_run) {
            // The oracle-call breakdown the summary prints, as metrics the
            // campaign compares across cells: search calls by phase, the
            // validation pass apart, wall time, and the verdicts.
            const double wall = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - t_start)
                                    .count();
            auto& t = *tracking_run;
            t.logMetric("search.oracle_total", oracle_summary.total);
            t.logMetric("search.oracle_to_convergence",
                        oracle_summary.to_convergence);
            t.logMetric("search.oracle_endpoints", oracle_summary.endpoints);
            t.logMetric("search.oracle_initial", oracle_summary.initial);
            t.logMetric("search.oracle_outer", oracle_summary.outer);
            t.logMetric("search.oracle_dimer", oracle_summary.dimer);
            t.logMetric("search.oracle_certificate",
                        oracle_summary.certificate);
            t.logMetric("search.oracle_transition", oracle_summary.transition);
            t.logMetric("search.oracle_validation", oracle_summary.validation);
            t.logMetric("search.hyperparameter_refits",
                        oracle_summary.hyperparameter_refits);
            t.logMetric("search.fixed_theta_refreshes",
                        oracle_summary.fixed_theta_refreshes);
            t.logMetric("search.outer_iterations",
                        oracle_summary.outer_iterations);
            t.logMetric("search.attempts", oracle_summary.attempts);
            t.logMetric("search.wall_seconds", wall);
            t.logMetric("search.converged", overall_converged ? 1.0 : 0.0);
            t.logMetric("search.certified", certified ? 1.0 : 0.0);
            t.logMetric("search.dimer_ran", oci.dimer_ran ? 1.0 : 0.0);
            t.logMetric("search.dimer_converged",
                        oci.dimer_converged ? 1.0 : 0.0);
            t.logMetric("search.barrier_ev", oci.barrier_energy);
            t.logMetric("search.reverse_barrier_ev",
                        result.reverse_barrier_energy);
            t.logMetric("search.max_energy_image", result.max_energy_image);
            t.logMetric("search.ci_index_curvature1", oci.ci_index_curvature1);
            t.logMetric("search.ci_index_curvature2", oci.ci_index_curvature2);
            t.logMetric("search.ci_index_certified",
                        oci.ci_index_certified ? 1.0 : 0.0);
            t.logMetric("search.ci_index_oracle_calls",
                        oci.ci_index_oracle_calls);
            t.setTag("search.converged", overall_converged ? "yes" : "no");
            t.setTag("search.certified", certificate.label);
            t.flush();
        }
        std::cout << "Certified: " << certificate.label;
        if (setup_only) {
            std::cout << "  (setup only; band not relaxed)";
        } else if (!certified &&
                   std::strcmp(certificate.label, "unresolved") != 0) {
            std::cout << "  (";
            if (!overall_converged)
                std::cout << "not converged";
            else if (!discretization_ok)
                std::cout << "band under-resolved at the ridge";
            else if (endpoints_reject)
                std::cout
                    << "endpoint walks are not the reactant and the product";
            else if (oci.band_midpoint_evaluated && !oci.band_midpoint_holds)
                std::cout << "a segment midpoint tops the climbing image";
            else
                std::cout << "climbing image not index-1";
            std::cout << ")";
        }
        std::cout << "\n";
    }

    bool gp_state_write_failed = false;
    if (writer_rank == 0 && session_owner && session_owner->initialised) {
        try {
            const std::string dir =
                gpr::io::outputDirectory(cli.output ? cli.output : "");
            gpr::io::saveTrainedGpState(
                dir + "/gp-state.npz", session_owner->gp,
                session_owner->training_obs, session_owner->atoms_config);
            std::ofstream provenance(dir + "/seed-provenance.txt");
            provenance << "seeded: " << (seeded ? "yes" : "no") << "\n";
            if (seeded) {
                provenance << "seed_file: " << seed_file << "\n";
                provenance << "seed_sha256: " << seed_hash << "\n";
            }
            provenance << "prior_observations: " << prior_observations << "\n";
        } catch (const std::exception& error) {
            gp_state_write_failed = true;
            std::cerr << "could not write gp-state.npz: " << error.what()
                      << '\n';
        }
    }

    // Hand-off for a single-ended search seeded from this band: the final
    // training set (the rows the influence prune kept) as a sub-archive,
    // and the fitted kernel, so the dimer starts from the band's model
    // instead of re-ingesting every archived oracle call and refitting
    // from the profile seed.
#ifdef USE_READCON_DB
    if (writer_rank == 0 && result.force_stop_hand_off && !archive_dir.empty())
        gpr::neb::writeForceStopHandoff(archive_dir, result);
    if (writer_rank == 0 && observation_archive && session_owner &&
        !archive_dir.empty()) {
        try {
            const std::string training_dir = archive_dir + "/training";
            std::filesystem::remove_all(training_dir);
            gpr::neb::ObservationArchive training_archive(
                training_dir, reactant.atomic_numbers, reactant.box);
            const gpr::Observation& obs = session_owner->training_obs;
            std::size_t written = 0;
            for (Eigen::Index i = 0; i < obs.R.rows(); ++i) {
                const Eigen::VectorXd pos = obs.R.row(i).transpose();
                const Eigen::VectorXd grad = obs.G.row(i).transpose();
                const double energy =
                    obs.E.cols() > i && obs.E.rows() > 0
                        ? obs.E(0, i)
                        : (obs.E.rows() > i ? obs.E(i, 0) : 0.0);
                if (training_archive.append(pos, energy, grad)) ++written;
            }
            std::ofstream kernel(archive_dir + "/kernel.txt");
            gpr::io::writeSeedKernel(kernel, session_owner->gp,
                                     session_owner->atoms_config);
            std::cout << "Training set written to: " << training_dir << " ("
                      << written << " of " << obs.R.rows()
                      << " rows), kernel to " << archive_dir << "/kernel.txt\n";
        } catch (const std::exception& e) {
            std::cerr << "training hand-off skipped: " << e.what() << "\n";
        }
    }
#endif /* USE_READCON_DB */

    // HDF5 single-writer: only rank 0 performs the filesystem side effect.
    // Other MPI ranks wait below before finalizing MPI.
#ifdef WITH_HDF5
    if (writer_rank == 0) {
        if (cli.full_h5) {
            FullAtomLayout layout;
            layout.atomic_numbers = full_atomic_numbers;
            layout.positions = full_reactant_positions;
            layout.moving_index = moving_file_index;
            layout.box = reactant.box;
            layout.has_cell = reactant.has_cell;
            writeFullBandH5(
                cli.output, result, oracle_summary,
                session_owner ? &session_owner->training_obs : nullptr, layout);
            std::cout << "Band written to: " << cli.output
                      << " (full, neb-band/1)\n";
        } else if (!result.band_trace.empty()) {
            writeGpTraceH5(cli.output, result);
            std::cout << "GP trace written to: " << cli.output << " ("
                      << result.band_trace.size() << " outer records)\n";
        } else {
            // Nothing to write: the band is in the readcon output.
            std::cout << "No HDF5 output: --gp-trace true writes the GP trace "
                         "to "
                      << cli.output << ", --full-h5 true the whole band\n";
        }
    }
#else
    (void)cli.output;
    if (writer_rank == 0) std::cout << "(WITH_HDF5 not set; no .h5 output)\n";
#endif
    if (writer_rank == 0 && cli.con_output != nullptr) {
        if (result.path) ensure_image_ids(result.path->numImages());
        writePathCon(cli.con_output, result, cli.reactant_file, *image_ids,
                     moving_file_index,
                     bandSummaryJson(result, oracle_summary));
        std::cout << "Con path written to: " << cli.con_output << "\n";
    }
    if (writer_rank == 0 && cli.trace_con_output != nullptr) {
        writeTraceCon(cli.trace_con_output, result, cli.reactant_file,
                      moving_file_index);
        std::cout << "Band-trace con written to: " << cli.trace_con_output
                  << " (" << result.band_trace.size() << " outer records)\n";
    }
#ifdef GPR_LINALG_SCALAPACK
    // Every rank retains its process group until the output writer finishes.
    if (mpi_active) MPI_Barrier(MPI_COMM_WORLD);
#endif

    (void)oracle_calls;

    if (tracking_run) {
        if (cli.output) tracking_run->logArtifact(cli.output);
        tracking_run->finish(gpr::track::MlflowRun::Status::Finished);
        gpr::track::setActiveRun(nullptr);
    }
    if (writer_rank == 0) {
        if (!setup_only && config.climbing_image) {
            gpr::cite::please_cite(gpr::cite::CiteKey::CiNeb);
        }
        if (!setup_only && config.use_adaptive_prune) {
            gpr::cite::please_cite(gpr::cite::CiteKey::GprPruning);
        }
        gpr::cite::emit_citations(std::cerr, {}, cli.no_cite);
    }
    // The search and its communicators leave scope before MpiLifetime
    // finalizes the owned world. Normal process shutdown also releases
    // oracle resources and flushes profiler buffers registered at exit.
    const int status =
        (overall_converged || setup_only) && oracle_stencil_ok ? 0 : 2;
    if (gp_state_write_failed && status == 0) return 1;
    return status;
}

int main(int argc, char** argv)
{
    // An exception that escapes the driver ends the run with its message
    // and exit status 1, not std::terminate's abort and core dump.
    try {
        return runGprn(argc, argv);
    } catch (const std::exception& error) {
        return gpr::reportFatal("gprn", error.what());
    } catch (...) {
        return gpr::reportFatal("gprn", "unknown exception");
    }
}
