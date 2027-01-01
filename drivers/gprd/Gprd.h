// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// gprd :: GP-accelerated atomic dimer driver. main.cpp is the entry point;
// the option parser, the problem setup, the search stages and the report
// live in drivers/gprd/*.cpp. They are compiled once: the gprd executable
// and tests/gpr/GprdCliTest.cpp link the same objects.

#ifndef GPRIDGE_DRIVERS_GPRD_GPRD_H
#define GPRIDGE_DRIVERS_GPRD_GPRD_H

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
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include "data_types/EigenHelpers.h"
#include "drivers/gprd/Main.h"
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
#include "gpr/cli/ResolvedParams.h"
#include "managers/io/ReadconAbi.h"
#include "readcon-core.h"

namespace gprd::driver {

using Argum::BasicColorizer;
using Argum::ColorScheme;

struct FrameMetadata;
struct DimerSeedReport;
struct CliArgs;
struct NwchemNormalizedRecipe;
struct MeasuredStencil;
struct StencilVerdict;
struct WeakPairProbe;
struct SurrogateIndexProbe;

bool shouldReportProcessStatus();

#ifndef USE_CAPNP
[[maybe_unused]] bool hasBinaryConfigExtension(const char* path);

#endif

[[maybe_unused]] const char* nullableCStr(const std::string& value) noexcept;

double parseCliDouble(std::string_view value);

int parseCliInt(std::string_view value);

bool parseCliBool(std::string_view flag, std::string_view value);

void sliceFullAtomSeedToMovingColumns(gpr::Observation& observations,
                                      const gpr::AtomsConfiguration& atoms,
                                      Eigen::Index moving_cols);

#ifdef GPRD_HAS_RGPOT_CUH2
void setUpProblemCuH2(atmd::AtomicDimer& atomic_dimer,
                      bool gp_nonperiodic = false,
                      int max_outer_iterations = -1);

#endif

void setUpProblemFromCon(
    const char* con_file, const char* config_file, const char* orient_file,
    atmd::AtomicDimer& atomic_dimer, gpr::InputParameters& parameters,
    std::vector<int>* z_out = nullptr, std::array<double, 9>* box_out = nullptr,
    const char* seed_archive_dir = nullptr,
    const char* environment_types_path = nullptr, bool check_gradient = false,
    bool gp_nonperiodic = false, const char* curvature_mode = nullptr,
    int report_level_override = -1, bool seed_con_forces = false,
    const char* gp_state_path = nullptr, int max_outer_iterations = -1,
    bool otgpd_preset = false);

CliArgs parseCli(int argc, char** argv);

/// @brief Set the command-line options of the OTGPD preset.
///
/// Selects the gprd_zbl model, a dense factorization without nugget or
/// extra prior, no observation cap and no index recovery. Throws
/// std::invalid_argument for an explicit flag that contradicts the preset.
void applyOtgpdCliDefaults(CliArgs& cli);

/// @brief Write the dimer and GP settings of the OTGPD preset.
///
/// Call after gpr::applyGprdDimerDefaults. The report level and the
/// frozen-atom radius keep the values in @p parameters. With
/// @c otgpd_preset true, setUpProblemFromCon derives the degrees of freedom
/// of the Student-t prior from the geometry and selects the OTGPD search.
void applyOtgpdParameters(gpr::InputParameters& parameters);

/// @brief Map a `rgmin:<method>` spelling onto a solver that gprd admits.
///
/// funcmin::RgminOpt::methodFromName parses `name`, so rgmin aliases work,
/// case is ignored, and hyphens, spaces and `_` match each other. gprd
/// admits the same methods except RGMIN_PSO.
///
/// @param name Method name without the prefix. Need not be NUL-terminated.
/// @param out Receives the method on success. Unchanged on failure.
/// @return True for an admitted method. False for an unknown name, a name
/// with an embedded NUL, or a method that gprd does not admit.
bool rgminMethodFromArg(std::string_view name, rgmin_method_t& out);

void applyHyperparameterMode(const CliArgs& cli, atmd::AtomicDimer& dimer);

gpr::HyperparameterObjectiveMode parseHyperparameterObjectiveMode(
    const std::string& objective);

gpr::GPModelProfile parseModelProfile(const std::string& profile);

void applyGpCliOptions(const CliArgs& cli, atmd::AtomicDimer& dimer);

bool applySeedKernel(const char* seed_archive_dir, atmd::AtomicDimer& dimer,
                     bool require_identity = false,
                     bool preserve_source_noise = false);

gpr::optim::SecantHessianConfig secantConfigFromCli(const CliArgs& cli);

void applyDimerCliOptions(const CliArgs& cli, atmd::AtomicDimer& dimer);

#ifdef USE_READCON_DB
void attachDimerTraceCorpus(const CliArgs& cli, atmd::AtomicDimer& dimer);

#endif

bool isNwchemDftTheory(const std::string& theory);

bool isNwchemHfScfType(const std::string& scf_type);

NwchemNormalizedRecipe normalizeNwchemRecipe(const CliArgs& cli);

void applyNwchemSafeGpDefaults(CliArgs& cli);

int fitSeededObservations(atmd::AtomicDimer& dimer,
                          const std::string& report_path, bool warm_start,
                          bool full_data);

MeasuredStencil& lastMeasuredStencil();

long certificateCalls(const Eigen::VectorXd& reported_midpoint);

long reportDimerSearch(atmd::AtomicDimer& atomic_dimer, bool index_certified);

WeakPairProbe probeWeakPair(const CliArgs& cli, atmd::AtomicDimer& dimer,
                            const std::array<double, 9>& cell,
                            pot::PotentialWrapper& potential,
                            const Eigen::VectorXd& weak_direction);

bool publishDimerOracleStencil(const CliArgs& cli,
                               const gpr::neb::CartesianOracleStencil& stencil,
                               const std::vector<int>& numbers,
                               const std::array<double, 9>& cell, int calls,
                               const StencilVerdict* verdict);

bool fullRawRefinementCandidate(const atmd::AtomicDimer& dimer,
                                const gpr::Observation& raw);

void bofillUpdate(Eigen::MatrixXd& matrix, const Eigen::VectorXd& s,
                  const Eigen::VectorXd& y);

SurrogateIndexProbe probeSurrogateIndex(const CliArgs& cli,
                                        atmd::AtomicDimer& dimer,
                                        const std::array<double, 9>& cell,
                                        pot::PotentialWrapper& potential);

bool measureDimerOracleStencil(const CliArgs& cli,
                               const atmd::AtomicDimer& dimer,
                               const std::array<double, 9>& cell,
                               pot::PotentialWrapper& potential,
                               StencilVerdict* verdict = nullptr,
                               const gpr::Observation* raw_candidate = nullptr,
                               bool publish = true);

long executeDimerSearch(atmd::AtomicDimer& atomic_dimer,
                        pot::PotentialWrapper& potential, CliArgs& cli,
                        std::array<double, 9>& validation_cell,
                        bool& oracle_stencil_ok);

int runGprd(int argc, char** argv);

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

// ---------------------------------------------------------------------------
// CLI parsing
// ---------------------------------------------------------------------------

struct CliArgs {
    std::set<std::string> supplied_fields;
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
    std::string preset;       // --preset otgpd; empty selects no preset
    std::string gp_environment_types;
    bool gp_active_posterior = false;
    bool gp_environment_residuals = false;
    std::string gp_environment_residual_descriptor = "soap";
    std::string gp_metric_kernel = "off";
    bool gp_metric_kernel_only = false;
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
    bool dimer_index_recovery_provided = false;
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
    long oracle_batch_chunk = 0;    // --oracle-batch-chunk K
    int kernel_threads = 1;         // --kernel-threads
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
    bool use_hssvd_provided = false;
    bool principled_nugget = true;  // --principled-nugget: shared NEB default
    bool principled_nugget_provided = false;
    bool ls_prior_provided = false;
    bool subset_failure_escalation_provided = false;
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
    std::string gp_prior_mean_potential;    // --gp-prior-mean-potential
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
    bool model_profile_provided = false;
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
    bool gp_max_observations_provided = false;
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
    bool use_sella_internal = false;  // --use-sella-internal [true|false]
    bool use_sella_internal_set = false;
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

/// The last complete Cartesian stencil of the run: the moving coordinates
/// it was centred on and the evaluations it cost.
struct MeasuredStencil {
    Eigen::VectorXd centre;
    long calls = 0;
};

/// Outcome of the complete stencil at a converged midpoint, decided as the
/// independent validation decides it. The directions, the Hessian, the mode
/// basis and the refinement rows are in the coordinates of the search, those
/// of the moving atoms. The stencil and the refinement points hold every atom.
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

extern DimerSeedReport dimer_seed;
extern bool gp_state_write_failed;

}  // namespace gprd::driver

#endif  // GPRIDGE_DRIVERS_GPRD_GPRD_H
