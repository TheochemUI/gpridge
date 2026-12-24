// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// gprn :: GP-accelerated NEB chain driver. Sibling to gprd (the dimer
// driver in drivers/gprd). Reads two .con frames (reactant + product) via
// readcon-core, builds an N-image linear interpolation between them
// (or IDPP if requested), and runs gpr::neb::gpNEB to relax the chain
// against a wrapped potential. Writes the converged path to an HDF5
// file via H5Dumper using the same /<group>/<idx>/{positions,
// energy, gradient} layout gprd uses, so the orchestrator's
// parse_gprd_log.py reads both fixtures uniformly.
//
// main_neb.cpp is the entry point; the option parser, the problem setup,
// the band writers and the run itself live in drivers/gprn/*.cpp. They are
// compiled once: the gprn executable and tests/gpr/GprnCliTest.cpp link the
// same objects.

#ifndef GPRIDGE_DRIVERS_GPRN_GPRN_H
#define GPRIDGE_DRIVERS_GPRN_GPRN_H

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

#include "drivers/gprn/Main.h"
#include "gpr/CitationsRegistry.hpp"
#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ChainRealign.h"
#include "gpr/auxiliary/IRAAlign.h"
#include "gpr/auxiliary/LebedevLaikov.h"
#include "gpr/auxiliary/MinImage.h"
#include "gpr/auxiliary/MlflowFileStore.h"
#include "gpr/auxiliary/PairCutoff.h"
#include "gpr/cli/ResolvedParams.h"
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

namespace gprn::driver {

using Argum::BasicColorizer;
using Argum::ColorScheme;

using gpr::neb::MetatomicSO3Policy;

class OracleSurfaceTransitionPath;
struct CliArgs;
struct NwchemPotentialConfig;
struct LoadedFrame;
struct FrameMetadata;
struct FullAtomLayout;

[[noreturn]] void rejectFlagValue(const char* flag, const std::string& value);

gpr::neb::AcquisitionType parseAcquisitionType(const std::string& s);

MetatomicSO3Policy parseMetatomicSO3Policy(std::string_view value);

bool validOracleSessionPathCheckpoint(
    const gpr::neb::NEBOracleSessionCheckpoint& checkpoint);

bool installOracleSessionPathCheckpoint(
    gpr::neb::GPNEBConfig& config,
    const gpr::neb::NEBOracleSessionCheckpoint& checkpoint);

NwchemPotentialConfig makeNwchemPotentialConfig(const CliArgs& cli);

#ifdef GPRN_HAS_RGPOT_NWCHEM
void populateNwchemParams(::NWChemParams::Builder params,
                          const NwchemPotentialConfig& config);

#endif

void printGroupedHelp(const char* progname);

gpr::neb::MmfHandoffPolicy parseMmfHandoffPolicy(std::string_view value);

const char* mmfHandoffPolicyName(gpr::neb::MmfHandoffPolicy policy);

#ifdef USE_CAPNP
void applyConfigFileToCliArgs(const gpr::io::UnifiedConfigMessage& msg,
                              CliArgs& a, std::deque<std::string>& strings);

#endif

CliArgs parseCli(int argc, char** argv);

std::vector<std::string> cliArgLines(const CliArgs& a);

/// Flags whose handlers ran during the most recent parseCli.
void resetCliFlagTouches();
void noteCliFlag(const char* name);
bool cliFlagTouched(const std::string& flag);

/// Every dumped field with the stage that set it.
std::vector<gpr::cli::ResolvedField> resolvedCliFields(const CliArgs& cli,
                                                       bool from_params);

/// Replace argc/argv with the command stored by --params. The storage
/// must outlive the parse. A mixed command exits.
bool adoptResolvedParams(int& argc, char**& argv,
                         std::vector<std::string>& storage,
                         std::vector<char*>& pointers);

/// Write the resolved record beside --output.
void writeResolvedRun(const CliArgs& cli, int argc, char** argv,
                      bool from_params, const std::string& oracle_calls);

void dumpCliArgs(const CliArgs& a);

std::unique_ptr<gpr::track::MlflowRun> startTrackingRun(const CliArgs& cli,
                                                        int rank);

std::string formatLatticeNumber(double value);

std::string latticeVectorsJsonMember(const char* metadata_json);

LoadedFrame loadCon(const char* path);

gpr::neb::NEBMode parseNebMode(const std::string& s);

gpr::UncertaintyMode parseUncertaintyMode(const char* s);

gpr::HyperparameterOptimizationMode parseHyperparameterMode(const char* s);

gpr::HyperparameterObjectiveMode parseHyperparameterObjectiveMode(
    const char* s);

DistanceMetricType parseTrustMetric(const std::string& s);

gpr::GPModelProfile parseModelProfile(const std::string& s);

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
    bool use_rigid_null_deflation = false);

std::vector<std::pair<std::string, double>> bandSummaryScalars(
    const gpr::neb::GPNEBResult& result,
    const gpr::neb::OCINEBOracleCallSummary& oracle_summary);

const char* convergenceStatusName(gpr::neb::GPNEBConvergenceStatus status);

std::string bandSummaryJson(
    const gpr::neb::GPNEBResult& result,
    const gpr::neb::OCINEBOracleCallSummary& oracle_summary);

#ifdef WITH_HDF5
void dumpBandTrace(gpr::io::H5Dumper& dump,
                   const gpr::neb::GPNEBResult& result);

Eigen::VectorXd expandToAllAtoms(const FullAtomLayout& layout,
                                 const Eigen::VectorXd& band,
                                 const Eigen::VectorXd& fill);

void bandPathCoordinates(const Eigen::MatrixXd& images,
                         const Eigen::MatrixXd& forces,
                         const Eigen::VectorXd& energies,
                         Eigen::VectorXd& rxn_coord, Eigen::VectorXd& f_para);

void writeGpTraceH5(const std::string& path,
                    const gpr::neb::GPNEBResult& result);

void writeFullBandH5(const std::string& path,
                     const gpr::neb::GPNEBResult& result,
                     const gpr::neb::OCINEBOracleCallSummary& oracle_summary,
                     const gpr::Observation* training,
                     const FullAtomLayout& layout);

#endif

bool expandBandVector(std::size_t n_atoms, const std::vector<int>& moving_index,
                      const double* values, Eigen::Index n_values,
                      const double* fill, std::vector<double>& out);

bool placeImageForces(const Eigen::VectorXd& gradient,
                      const readcon::CFrame& tmpl,
                      const std::vector<int>& moving_index,
                      std::vector<double>& out);

#ifdef USE_READCON_DB
std::unique_ptr<readcon_db::Corpus> openTraceCorpus(const char* con_path);

void appendTraceFrame(readcon_db::Corpus* corpus, std::uint64_t traj,
                      readcon::RKRConFrame* frame, const char* source);

#endif

void writePathCon(const char* path, const gpr::neb::GPNEBResult& result,
                  const char* reactant_path,
                  const std::vector<std::vector<uint64_t>>& image_ids,
                  const std::vector<int>& moving_index,
                  const std::string& summary_json = {});

void writeTraceCon(const char* path, const gpr::neb::GPNEBResult& result,
                   const char* reactant_path,
                   const std::vector<int>& moving_index);

void applyCliToNebConfig(const CliArgs& cli, const LoadedFrame& reactant,
                         const LoadedFrame& product,
                         gpr::neb::GPNEBConfig& config);

void configureFrozenBandContacts(gpr::neb::GPNEBConfig& config,
                                 const Eigen::VectorXd& full_reactant_positions,
                                 const std::vector<int>& full_atomic_numbers,
                                 const std::vector<int>& moving_file_index);

int runGprn(int argc, char** argv);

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
    std::string gp_prior_mean_potential;    // --gp-prior-mean-potential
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

#endif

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

#ifdef WITH_HDF5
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

#endif

extern double g_oracle_seconds;

}  // namespace gprn::driver

#endif  // GPRIDGE_DRIVERS_GPRN_GPRN_H
