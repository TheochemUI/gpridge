// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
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
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(RGPOT_HAS_NWCHEM_FRONTEND) && \
    __has_include("rgpot/NWChemPot/NWChemPot.hpp") && \
    __has_include("rgpot/rpc/Potentials.capnp.h")
#define GPRN_HAS_RGPOT_NWCHEM 1
#endif

#ifdef GPRN_HAS_RGPOT_NWCHEM
#include <capnp/message.h>
#endif

#include "gpr/Enums.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/ChainRealign.h"
#include "gpr/auxiliary/IRAAlign.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/LazyPotentialOracle.h"
#include "gpr/neb/NEBPath.h"
#include "gpr/neb/OCINEBController.h"
#include "gpr/neb/OieOracleConsensus.h"
#include "gpr/neb/Session.h"
#include "gpr/potentials/PotentialWrapper.h"
#include "managers/io/H5Dump.h"
#ifdef USE_CAPNP
#include "managers/io/CapnProtoManager.h"
#endif
#include "managers/io/ReadConLoader.h"  // brings in structures/Structures.h
#include "rgpot/CuH2/CuH2Pot.hpp"
#include "rgpot/LennardJones/LJPot.hpp"

#ifdef GPRN_HAS_RGPOT_NWCHEM
#include "rgpot/NWChemPot/NWChemPot.hpp"
#endif

#ifdef RGPOT_HAS_XTB
#include "rgpot/XTBPot/XTBPot.hpp"
#endif

#ifdef RGPOT_HAS_METATOMIC
#include <ATen/Parallel.h>

#include "rgpot/MetatomicPot/MetatomicPot.hpp"
#endif

#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#endif

#ifdef USE_READCON
#include "readcon-core.h"
#endif

#include "thirdparty/argum.h"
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

enum class MetatomicSO3Policy {
    Raw,
    Adaptive,
    Always,
};

MetatomicSO3Policy parseMetatomicSO3Policy(const char* value)
{
    if (std::strcmp(value, "raw") == 0) return MetatomicSO3Policy::Raw;
    if (std::strcmp(value, "adaptive") == 0)
        return MetatomicSO3Policy::Adaptive;
    if (std::strcmp(value, "always") == 0) return MetatomicSO3Policy::Always;
    std::cerr << "invalid --metatomic-so3-policy: " << value
              << " (expected raw|adaptive|always)\n";
    std::exit(1);
}

bool validOracleSessionPathCheckpoint(
    const gpr::neb::NEBOracleSessionCheckpoint& checkpoint)
{
    return checkpoint.positions.rows() >= 2 &&
           checkpoint.positions.cols() > 0 &&
           checkpoint.positions.allFinite();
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

#ifdef RGPOT_HAS_METATOMIC
void configureMetatomicTorchThreads()
{
    // Force libtorch single-threaded regardless of OMP_NUM_THREADS;
    // multi-threaded torch CPU is non-deterministic for index_add_-
    // shaped reductions inside PET-MAD's message-passing layers and
    // breaks the dimer / NEB trajectory reproducibility. See
    // main.cpp::configureMetatomicTorchThreads for the full rationale.
    // OMP_NUM_THREADS still threads Eigen / OpenBLAS / Distance.cpp.
    static std::once_flag configured;
    std::call_once(configured, [] {
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
    });
}
#endif

struct CliArgs {
    const char* reactant_file = nullptr;  // --reactant r.con
    const char* product_file = nullptr;   // --product p.con
    // Unified-schema (params.capnp) binary config. When set, its NebParams +
    // GP-conditioning blocks override the NEB knobs after CLI parsing (capnp
    // is authoritative for the NEB config; path/potential flags still apply).
    const char* config_file = nullptr;  // --config params.bin
    int n_images = 8;                   // --nimages
    std::string potential = "lj";       // --potential
    const char* model_path = nullptr;   // --model
    std::string nebmode = "gp_oie";     // --nebmode standard|aie|oie|gp_oie
    bool climbing_image = true;         // --climbing-image
    bool climbing_image_converged_only =
        true;                        // --climbing-image-converged-only
    double ci_activation_tol = 0.5;  // --ci-activation-tol (eOn ci_after = 0.5)
    double ci_activation_factor =
        0.8;  // --ci-activation-factor (eOn ci_after_rel = 0.8)
    double converged_force = 0.05;      // --converged-force eV/A
    int max_iterations = 200;           // --max-iterations
    double spring_constant = 0.1;       // --spring-constant (k_max). The
                                        // eOn energy-weighted taper still
                                        // applies (kSpring varies k between
                                        // 0.1*k_max and k_max by image
                                        // energy); only the magnitude is
                                        // softened. eOn's k_max=9.72 works on
                                        // the true PES but on the GP surface
                                        // it overshoots a mispredicted image
                                        // into an unphysical geometry (oracle
                                        // force ~9000 eV/A), so the band
                                        // diverges. 0.1 is the validated
                                        // GP-OIE value.
                                        // eOn nebmmf energy-weighted ew_ksp_max
    double spring_constant_min = -1.0;  // --spring-constant-min
                                        // (k_min for variable spring;
                                        //  < 0 = derive 0.1 * k_max -> 0.972,
                                        //  matching eOn ew_ksp_min)
    int neb_max_inner_iter = 0;  // --neb-max-inner-iter; nonpositive uses
                                 // condition-driven GP relaxation
    bool oie_fixed_point_measured_step =
        true;  // --oie-fixed-point-measured-step true|false
    bool oie_fixed_point_reparam =
        true;  // --oie-fixed-point-reparam true|false
    bool oie_hook_reparam = true;  // --oie-hook-reparam true|false
    double lbfgs_max_move = 0.1;  // --neb-lbfgs-max-move (eOn nebmmf parity)
    int lbfgs_memory = 20;        // --neb-lbfgs-memory
    double lbfgs_inverse_curvature = 0.01;  // --neb-lbfgs-inverse-curvature
    double lbfgs_finite_difference = 1e-6;  // --neb-lbfgs-finite-difference
    bool lbfgs_auto_scale = true;           // --neb-lbfgs-auto-scale
    bool lbfgs_angle_reset = true;          // --neb-lbfgs-angle-reset
    bool lbfgs_distance_reset = true;       // --neb-lbfgs-distance-reset
    int lbfgs_sketch_history =
        0;  // --neb-lbfgs-sketch-history (0 = std L-BFGS)
    uint64_t lbfgs_sketch_seed = 1;  // --neb-lbfgs-sketch-seed
    int lbfgs_sketch_h0_rank = 0;  // --neb-lbfgs-sketch-h0-rank (0 = scalar H0)
    double lbfgs_sketch_h0_eps = 1e-3;  // --neb-lbfgs-sketch-h0-eps
    int reparam_period = 0;             // --neb-reparam-period (compat)
    double reparam_tol = -1.0;          // --neb-reparam-tol (compat)
    bool eon_inner_mode = false;        // --neb-eon-inner-mode
    // OCINEB: interleaved NEB + MMF dimer bursts on the CI image.
    // Faithful port of the eOn OCINEBController; every state knob
    // present in eOn is exposed.
    bool use_mmf = false;               // --use-mmf
    double mmf_trigger_force = 0.0;     // --mmf-trigger-force (0 = off)
    double mmf_trigger_factor = 0.31;   // --mmf-trigger-factor (lambda_rel)
    long mmf_max_steps = 0;             // --mmf-max-steps (0 = condition)
    double mmf_angle_tol = 0.85;        // --mmf-angle-tol
    int mmf_max_phases = 0;             // --mmf-max-phases (0 = condition)
    int mmf_max_inner_iter = 0;         // --mmf-max-inner-iter (dimer inner)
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
    bool use_sidpp = true;        // --sidpp (sequential IDPP; eOn default)
    double sidpp_alpha = 0.33;    // --sidpp-alpha
    bool sidpp_geodesic = false;  // --sidpp-geodesic (inverse-
                                  // distance interp, Zhu-
                                  // Thompson-Martinez 2019)
    bool use_geodesic_image_prior =
        false;  // --gp-geodesic-image-prior
    bool use_geometric_spring = false;  // --geometric-spring
    gpr::neb::AcquisitionType acquisition =
        gpr::neb::AcquisitionType::TPE;              // --acquisition
    bool use_three_phase_picker = true;              // --no-three-phase-picker
    bool seed_full_chain = false;                    // --seed-full-chain
    int evals_per_iter = 1;                          // --oie-evals
    unsigned int seed = 42;                          // --seed
    const char* output = "gpr_neb_out.h5";           // --output
    const char* con_output = nullptr;  // --write-con neb.con (multi-
                                       // frame readcon spec-v2 path
                                       // with per-image energy +
                                       // neb_band/neb_bead metadata)
    // --trace-band-history: record a per-outer band trace (energies, per-image
    // posterior energy variance, hyperparameters) into the h5 /trace group and,
    // when --write-con is also given, into the con-v2 trace file. Off by
    // default (Trace.bandHistory = false in the unified schema).
    bool trace_band_history = false;         // --trace-band-history
    const char* trace_con_output = nullptr;  // --trace-con neb_trace.con
    std::string device = "cpu";              // --device cpu|cuda  (metatomic)
    long metatomic_rotations = 0;  // --metatomic-rotations N (SO(3) averaging)
    bool metatomic_so3_probe = false;  // --metatomic-so3-probe true|false
    bool metatomic_deterministic = false;  // --metatomic-deterministic bool
    MetatomicSO3Policy metatomic_so3_policy =
        MetatomicSO3Policy::Adaptive;     // --metatomic-so3-policy
    // --max-wall-seconds S: independent-restart budget. A run that ends
    // unconverged with wall remaining restarts the whole search (fresh
    // session, fresh GP, shifted acquisition seeds) until the budget is
    // spent or an attempt converges. 0 disables (single attempt).
    double max_wall_seconds = 0.0;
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
    const char* uncertainty_mode = nullptr;     // --uncertainty-mode
    const char* hyperparameter_mode = nullptr;  // --hyperparameter-mode
    const char* hyperparameter_objective =
        nullptr;                         // --hyperparameter-objective
    bool use_psis_laplace = false;       // --use-psis-laplace
    bool use_psis_deterministic = true;  // --use-psis-deterministic
    bool use_delta_method = false;       // --use-delta-method
    int rff_features = 0;                // --rff-features
    bool use_hssvd_solver = true;        // --gp-hssvd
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
    bool disable_output_norm = false;     // --gp-no-output-norm
    bool use_zbl_prior_mean = false;      // --gp-zbl-prior-mean
    bool gp_learn_noise = false;          // --gp-learn-noise (NLML only)
    bool gp_virtual_obs = false;          // --gp-virtual-obs
    double gp_virtual_obs_noise = 0.04;   // --gp-virtual-obs-noise
    // --gp-model-profile chemgp|gprd_zbl|extended
    std::string model_profile = "extended";
    int scalapack_block_size = 0;         // --scalapack-block-size
    int scalapack_nprow = 0;              // --scalapack-nprow
    bool profile_predict_mean = false;    // --profile-predict-mean
    bool profile_energy_split = false;    // --profile-energy-split
    bool profile_gradient_split = false;  // --profile-gradient-split
    double theta_shift_skip_tol = 0.0;    // --theta-shift-skip-tol
    bool theta_shift_skip_auto = false;   // --theta-shift-skip-auto
    int gp_warm_start_max_iter = 3;       // --gp-warm-start-max-iter
    double gp_opt_tol = 1e-3;             // --gp-opt-tol (SCG func+sol)
    int gp_report_level = 0;              // --gp-report-level (0 quiet,
                                          // 1 warnings, 2 fit summaries,
                                          // 3 deep internals)
    std::string trust_metric = "emd";     // --trust-metric
    // Published fixed-EMD certificate by default: the adaptive trust
    // machinery strangled the inner relaxation to 1-2 GP steps per
    // round (112 vs 29 oracle calls on the Baker 01_hcn probe at the
    // same barrier). The library default agrees; this CLI default is
    // the one that reaches the config.
    bool use_adaptive_trust = false;     // --use-adaptive-trust
    bool rho_trust = false;              // --rho-trust (CGT agreement radius)
    double trust_radius = 0.5;           // --trust-radius
    double trust_adaptive_A = 1.3;       // --trust-adaptive-A
    double trust_adaptive_floor = 0.25;  // --trust-adaptive-floor
    double trust_t_min = 0.15;           // --trust-t-min
    // Off by default: the relative variance halt broke 112 of 136
    // inner relaxations on the hardest Baker cell, which converges
    // (245 calls, dimer-refined) without it; the trust certificate
    // and the absolute variance gate carry the extrapolation guard.
    double inner_unc_relative = 0.0;    // --inner-unc-relative
    double unc_convergence = -1.0;      // --unc-convergence (<0 keeps
                                        // the engine default)
    double ucb_kappa = -1.0;            // --ucb-kappa (<0 default)
    int use_triplet = -1;               // --use-triplet (-1 default)
    int dimer_use_global_gp = -1;       // --dimer-use-global-gp
    int hutch_num_probes = -1;          // --gp-hutch-probes (<0 default)
    double inner_conv_tol = -1.0;       // --inner-conv-tol (<0 default)
    double gp_tol_divisor = -1.0;       // --gp-tol-divisor (<0 default)
    int num_bigiter_initparam = -1;     // --num-bigiter-initparam
    double trust_delta_explore = 0.35;  // --trust-delta-explore
    int trust_half_life = 50;           // --trust-half-life
    double trust_ratio_at_limit = 0.4;  // --trust-ratio-at-limit
    bool use_prune = false;             // --use-prune (opt-in)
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
    double scalefree_tau = 0.5;     // --scalefree-tau
    bool ls_prior = true;           // --ls-prior (default on; Karvonen)
    bool principled_nugget = true;  // --principled-nugget (Marchildon)
    double kappa_max = 0.0;         // --kappa-max
    std::string nwchem_basis = "sto-3g";  // --nwchem-basis
    std::string nwchem_theory = "scf";    // --nwchem-theory
    std::string nwchem_scf_type = "rhf";  // --nwchem-scf-type
    std::string nwchem_dft_xc;             // --nwchem-dft-xc
    double nwchem_dft_energy_convergence =
        0.0;                   // --nwchem-dft-energy-convergence
    int nwchem_charge = 0;     // --nwchem-charge
    int nwchem_multiplicity = 1;  // --nwchem-multiplicity
    // --dump-cli-args: print every CliArgs field as a sorted key=value
    // listing, then exit 0. Parity harness for the argum CLI port: the
    // listing must be byte-identical before and after the parser rewrite.
    bool dump_cli_args = false;  // --dump-cli-args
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
void populateNwchemParams(::NWChemParams::Builder params,
                          const NwchemPotentialConfig& config)
{
    params.setBasis(config.basis);
    params.setTheory(config.theory);
    params.setScfType(config.scf_type);
    params.setCharge(config.charge);
    params.setMultiplicity(config.multiplicity);
    if (config.dft_xc.empty() && config.dft_energy_convergence <= 0.0) return;

    auto stanzas = params.initInputStanzas(1);
    auto stanza = stanzas[0];
    stanza.setKind(::NWChemInputStanza::Kind::DFT);
    auto dft = stanza.initDft();
    if (!config.dft_xc.empty()) dft.setXc(config.dft_xc);
    if (config.dft_energy_convergence > 0.0) {
        dft.setEnergyConv(config.dft_energy_convergence);
    }
}
#endif

CliArgs parseCli(int argc, char** argv)
{
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        auto next = [&](const char* k) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << k << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        auto bopt = [&](const char* v) {
            return std::strcmp(v, "true") == 0 || std::strcmp(v, "1") == 0 ||
                   std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
        };
        if (std::strcmp(argv[i], "--reactant") == 0)
            a.reactant_file = next("--reactant");
        else if (std::strcmp(argv[i], "--product") == 0)
            a.product_file = next("--product");
        else if (std::strcmp(argv[i], "--config") == 0)
            a.config_file = next("--config");
        else if (std::strcmp(argv[i], "--nimages") == 0)
            a.n_images = std::atoi(next("--nimages"));
        else if (std::strcmp(argv[i], "--potential") == 0)
            a.potential = next("--potential");
        else if (std::strcmp(argv[i], "--model") == 0)
            a.model_path = next("--model");
        else if (std::strcmp(argv[i], "--nebmode") == 0)
            a.nebmode = next("--nebmode");
        else if (std::strcmp(argv[i], "--climbing-image") == 0)
            a.climbing_image = bopt(next("--climbing-image"));
        else if (std::strcmp(argv[i], "--climbing-image-converged-only") == 0)
            a.climbing_image_converged_only =
                bopt(next("--climbing-image-converged-only"));
        else if (std::strcmp(argv[i], "--ci-activation-tol") == 0)
            a.ci_activation_tol = std::atof(next("--ci-activation-tol"));
        else if (std::strcmp(argv[i], "--ci-activation-factor") == 0)
            a.ci_activation_factor = std::atof(next("--ci-activation-factor"));
        else if (std::strcmp(argv[i], "--converged-force") == 0)
            a.converged_force = std::atof(next("--converged-force"));
        else if (std::strcmp(argv[i], "--max-iterations") == 0)
            a.max_iterations = std::atoi(next("--max-iterations"));
        else if (std::strcmp(argv[i], "--spring-constant") == 0)
            a.spring_constant = std::atof(next("--spring-constant"));
        else if (std::strcmp(argv[i], "--spring-constant-min") == 0)
            a.spring_constant_min = std::atof(next("--spring-constant-min"));
        else if (std::strcmp(argv[i], "--neb-max-inner-iter") == 0)
            a.neb_max_inner_iter = std::atoi(next("--neb-max-inner-iter"));
        else if (std::strcmp(argv[i],
                             "--oie-fixed-point-measured-step") == 0)
            a.oie_fixed_point_measured_step =
                bopt(next("--oie-fixed-point-measured-step"));
        else if (std::strcmp(argv[i], "--oie-fixed-point-reparam") == 0)
            a.oie_fixed_point_reparam = bopt(next("--oie-fixed-point-reparam"));
        else if (std::strcmp(argv[i], "--oie-hook-reparam") == 0)
            a.oie_hook_reparam = bopt(next("--oie-hook-reparam"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-max-move") == 0)
            a.lbfgs_max_move = std::atof(next("--neb-lbfgs-max-move"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-memory") == 0)
            a.lbfgs_memory = std::atoi(next("--neb-lbfgs-memory"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-inverse-curvature") == 0)
            a.lbfgs_inverse_curvature =
                std::atof(next("--neb-lbfgs-inverse-curvature"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-finite-difference") == 0)
            a.lbfgs_finite_difference =
                std::atof(next("--neb-lbfgs-finite-difference"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-auto-scale") == 0)
            a.lbfgs_auto_scale = bopt(next("--neb-lbfgs-auto-scale"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-angle-reset") == 0)
            a.lbfgs_angle_reset = bopt(next("--neb-lbfgs-angle-reset"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-distance-reset") == 0)
            a.lbfgs_distance_reset =
                bopt(next("--neb-lbfgs-distance-reset"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-sketch-history") == 0)
            a.lbfgs_sketch_history =
                std::atoi(next("--neb-lbfgs-sketch-history"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-sketch-seed") == 0)
            a.lbfgs_sketch_seed = static_cast<uint64_t>(
                std::atoll(next("--neb-lbfgs-sketch-seed")));
        else if (std::strcmp(argv[i], "--neb-lbfgs-sketch-h0-rank") == 0)
            a.lbfgs_sketch_h0_rank =
                std::atoi(next("--neb-lbfgs-sketch-h0-rank"));
        else if (std::strcmp(argv[i], "--neb-lbfgs-sketch-h0-eps") == 0)
            a.lbfgs_sketch_h0_eps =
                std::atof(next("--neb-lbfgs-sketch-h0-eps"));
        else if (std::strcmp(argv[i], "--neb-reparam-period") == 0)
            a.reparam_period = std::atoi(next("--neb-reparam-period"));
        else if (std::strcmp(argv[i], "--neb-reparam-tol") == 0)
            a.reparam_tol = std::atof(next("--neb-reparam-tol"));
        else if (std::strcmp(argv[i], "--neb-eon-inner-mode") == 0)
            a.eon_inner_mode = bopt(next("--neb-eon-inner-mode"));
        else if (std::strcmp(argv[i], "--use-mmf") == 0)
            a.use_mmf = bopt(next("--use-mmf"));
        else if (std::strcmp(argv[i], "--mmf-trigger-force") == 0)
            a.mmf_trigger_force = std::atof(next("--mmf-trigger-force"));
        else if (std::strcmp(argv[i], "--mmf-trigger-factor") == 0)
            a.mmf_trigger_factor = std::atof(next("--mmf-trigger-factor"));
        else if (std::strcmp(argv[i], "--mmf-max-steps") == 0)
            a.mmf_max_steps = std::atol(next("--mmf-max-steps"));
        else if (std::strcmp(argv[i], "--mmf-angle-tol") == 0)
            a.mmf_angle_tol = std::atof(next("--mmf-angle-tol"));
        else if (std::strcmp(argv[i], "--mmf-max-phases") == 0)
            a.mmf_max_phases = std::atoi(next("--mmf-max-phases"));
        else if (std::strcmp(argv[i], "--mmf-max-inner-iter") == 0)
            a.mmf_max_inner_iter = std::atoi(next("--mmf-max-inner-iter"));
        else if (std::strcmp(argv[i], "--mmf-max-rot-iter") == 0)
            a.mmf_max_rot_iter = std::atoi(next("--mmf-max-rot-iter"));
        else if (std::strcmp(argv[i], "--mmf-eval-image1") == 0)
            a.mmf_eval_image1 = bopt(next("--mmf-eval-image1"));
        else if (std::strcmp(argv[i], "--mmf-perturb") == 0)
            a.mmf_perturb = std::atof(next("--mmf-perturb"));
        else if (std::strcmp(argv[i], "--mmf-keep-improving") == 0)
            a.mmf_keep_improving = bopt(next("--mmf-keep-improving"));
        else if (std::strcmp(argv[i], "--endpoint-assign") == 0)
            a.endpoint_assign = bopt(next("--endpoint-assign"));
        else if (std::strcmp(argv[i], "--endpoint-assign-kmax") == 0)
            a.endpoint_assign_kmax = std::atof(next("--endpoint-assign-kmax"));
        else if (std::strcmp(argv[i], "--midrun-realign") == 0)
            a.midrun_realign = bopt(next("--midrun-realign"));
        else if (std::strcmp(argv[i], "--idpp") == 0)
            a.use_idpp = bopt(next("--idpp"));
        else if (std::strcmp(argv[i], "--sidpp") == 0)
            a.use_sidpp = bopt(next("--sidpp"));
        else if (std::strcmp(argv[i], "--sidpp-alpha") == 0)
            a.sidpp_alpha = std::atof(next("--sidpp-alpha"));
        else if (std::strcmp(argv[i], "--sidpp-geodesic") == 0)
            a.sidpp_geodesic = bopt(next("--sidpp-geodesic"));
        else if (std::strcmp(argv[i], "--gp-geodesic-image-prior") == 0)
            a.use_geodesic_image_prior =
                bopt(next("--gp-geodesic-image-prior"));
        else if (std::strcmp(argv[i], "--geometric-spring") == 0)
            a.use_geometric_spring = bopt(next("--geometric-spring"));
        else if (std::strcmp(argv[i], "--acquisition") == 0) {
            const char* v = next("--acquisition");
            if (std::strcmp(v, "ucb") == 0)
                a.acquisition = gpr::neb::AcquisitionType::UCB;
            else if (std::strcmp(v, "imspe") == 0)
                a.acquisition = gpr::neb::AcquisitionType::IMSPE;
            else if (std::strcmp(v, "ei") == 0)
                a.acquisition = gpr::neb::AcquisitionType::ExpectedImprovement;
            else if (std::strcmp(v, "max_variance") == 0)
                a.acquisition = gpr::neb::AcquisitionType::MaxVariance;
            else if (std::strcmp(v, "thompson") == 0)
                a.acquisition = gpr::neb::AcquisitionType::ThompsonSampling;
            else if (std::strcmp(v, "priorityCascade") == 0 ||
                     std::strcmp(v, "priority_cascade") == 0)
                a.acquisition = gpr::neb::AcquisitionType::PriorityCascade;
            else if (std::strcmp(v, "tpe") == 0)
                a.acquisition = gpr::neb::AcquisitionType::TPE;
            else if (std::strcmp(v, "psbax") == 0)
                a.acquisition = gpr::neb::AcquisitionType::PSBAX;
            else {
                std::cerr << "unknown --acquisition value: " << v << "\n";
                std::exit(1);
            }
        } else if (std::strcmp(argv[i], "--no-three-phase-picker") == 0)
            a.use_three_phase_picker = false;
        else if (std::strcmp(argv[i], "--three-phase-picker") == 0)
            a.use_three_phase_picker = bopt(next("--three-phase-picker"));
        else if (std::strcmp(argv[i], "--seed-full-chain") == 0)
            a.seed_full_chain = bopt(next("--seed-full-chain"));
        else if (std::strcmp(argv[i], "--no-seed-full-chain") == 0)
            a.seed_full_chain = false;
        else if (std::strcmp(argv[i], "--oie-evals") == 0)
            a.evals_per_iter = std::atoi(next("--oie-evals"));
        else if (std::strcmp(argv[i], "--seed") == 0)
            a.seed = static_cast<unsigned int>(std::atoi(next("--seed")));
        else if (std::strcmp(argv[i], "--output") == 0)
            a.output = next("--output");
        else if (std::strcmp(argv[i], "--write-con") == 0)
            a.con_output = next("--write-con");
        else if (std::strcmp(argv[i], "--trace-band-history") == 0)
            a.trace_band_history = bopt(next("--trace-band-history"));
        else if (std::strcmp(argv[i], "--no-trace-band-history") == 0)
            a.trace_band_history = false;
        else if (std::strcmp(argv[i], "--trace-con") == 0)
            a.trace_con_output = next("--trace-con");
        else if (std::strcmp(argv[i], "--device") == 0)
            a.device = next("--device");
        else if (std::strcmp(argv[i], "--metatomic-rotations") == 0)
            a.metatomic_rotations = std::atol(next("--metatomic-rotations"));
        else if (std::strcmp(argv[i], "--metatomic-so3-probe") == 0)
            a.metatomic_so3_probe = bopt(next("--metatomic-so3-probe"));
        else if (std::strcmp(argv[i], "--metatomic-deterministic") == 0)
            a.metatomic_deterministic =
                bopt(next("--metatomic-deterministic"));
        else if (std::strcmp(argv[i], "--metatomic-so3-policy") == 0)
            a.metatomic_so3_policy =
                parseMetatomicSO3Policy(next("--metatomic-so3-policy"));
        else if (std::strcmp(argv[i], "--max-wall-seconds") == 0)
            a.max_wall_seconds = std::atof(next("--max-wall-seconds"));
        else if (std::strcmp(argv[i], "--metatomic-uncertainty") == 0)
            a.metatomic_uncertainty =
                std::atof(next("--metatomic-uncertainty"));
        // --- Mirror of gprd CLI flags (see main.cpp parseCli) ----------
        else if (std::strcmp(argv[i], "--uncertainty-mode") == 0)
            a.uncertainty_mode = next("--uncertainty-mode");
        else if (std::strcmp(argv[i], "--hyperparameter-mode") == 0)
            a.hyperparameter_mode = next("--hyperparameter-mode");
        else if (std::strcmp(argv[i], "--hyperparameter-objective") == 0)
            a.hyperparameter_objective = next("--hyperparameter-objective");
        else if (std::strcmp(argv[i], "--use-psis-laplace") == 0)
            a.use_psis_laplace = bopt(next("--use-psis-laplace"));
        else if (std::strcmp(argv[i], "--use-psis-deterministic") == 0)
            a.use_psis_deterministic = bopt(next("--use-psis-deterministic"));
        else if (std::strcmp(argv[i], "--use-delta-method") == 0)
            a.use_delta_method = bopt(next("--use-delta-method"));
        else if (std::strcmp(argv[i], "--rff-features") == 0)
            a.rff_features = std::atoi(next("--rff-features"));
        else if (std::strcmp(argv[i], "--gp-hssvd") == 0)
            a.use_hssvd_solver = bopt(next("--gp-hssvd"));
        else if (std::strcmp(argv[i], "--gp-hssvd-objective-contractions") == 0)
            a.use_hssvd_objective_contractions =
                bopt(next("--gp-hssvd-objective-contractions"));
        else if (std::strcmp(argv[i], "--gp-hssvd-dual-chop-tol") == 0)
            a.hssvd_dual_chop_tol = std::atof(next("--gp-hssvd-dual-chop-tol"));
        else if (std::strcmp(argv[i], "--gp-hssvd-dual-randomized-sketch") == 0)
            a.hssvd_dual_randomized_sketch =
                std::atoi(next("--gp-hssvd-dual-randomized-sketch"));
        else if (std::strcmp(argv[i], "--gp-hssvd-dual-lapack-rrr") == 0)
            a.hssvd_dual_lapack_rrr = bopt(next("--gp-hssvd-dual-lapack-rrr"));
        else if (std::strcmp(argv[i], "--gp-hssvd-local-active-set-size") == 0)
            a.hssvd_local_active_set_size =
                std::atoi(next("--gp-hssvd-local-active-set-size"));
        else if (std::strcmp(argv[i],
                             "--gp-hssvd-local-posterior-active-set-size") == 0)
            a.hssvd_local_posterior_active_set_size =
                std::atoi(next("--gp-hssvd-local-posterior-active-set-size"));
        else if (std::strcmp(argv[i], "--neb-per-image-min-train") == 0)
            a.per_image_min_train =
                std::atoi(next("--neb-per-image-min-train"));
        else if (std::strcmp(argv[i], "--neb-per-image-knn") == 0)
            a.per_image_knn = std::atoi(next("--neb-per-image-knn"));
        else if (std::strcmp(argv[i], "--gp-no-output-norm") == 0)
            a.disable_output_norm = bopt(next("--gp-no-output-norm"));
        else if (std::strcmp(argv[i], "--gp-zbl-prior-mean") == 0)
            a.use_zbl_prior_mean = bopt(next("--gp-zbl-prior-mean"));
        else if (std::strcmp(argv[i], "--gp-learn-noise") == 0)
            a.gp_learn_noise = bopt(next("--gp-learn-noise"));
        else if (std::strcmp(argv[i], "--gp-virtual-obs") == 0)
            a.gp_virtual_obs = bopt(next("--gp-virtual-obs"));
        else if (std::strcmp(argv[i], "--gp-virtual-obs-noise") == 0)
            a.gp_virtual_obs_noise = std::atof(next("--gp-virtual-obs-noise"));
        else if (std::strcmp(argv[i], "--gp-model-profile") == 0)
            a.model_profile = next("--gp-model-profile");
        else if (std::strcmp(argv[i], "--scalapack-block-size") == 0)
            a.scalapack_block_size = std::atoi(next("--scalapack-block-size"));
        else if (std::strcmp(argv[i], "--scalapack-nprow") == 0)
            a.scalapack_nprow = std::atoi(next("--scalapack-nprow"));
        else if (std::strcmp(argv[i], "--profile-predict-mean") == 0)
            a.profile_predict_mean = bopt(next("--profile-predict-mean"));
        else if (std::strcmp(argv[i], "--profile-energy-split") == 0)
            a.profile_energy_split = bopt(next("--profile-energy-split"));
        else if (std::strcmp(argv[i], "--profile-gradient-split") == 0)
            a.profile_gradient_split = bopt(next("--profile-gradient-split"));
        else if (std::strcmp(argv[i], "--theta-shift-skip-tol") == 0)
            a.theta_shift_skip_tol = std::atof(next("--theta-shift-skip-tol"));
        else if (std::strcmp(argv[i], "--theta-shift-skip-auto") == 0)
            a.theta_shift_skip_auto = bopt(next("--theta-shift-skip-auto"));
        else if (std::strcmp(argv[i], "--gp-warm-start-max-iter") == 0)
            a.gp_warm_start_max_iter =
                std::atoi(next("--gp-warm-start-max-iter"));
        else if (std::strcmp(argv[i], "--gp-opt-tol") == 0)
            a.gp_opt_tol = std::atof(next("--gp-opt-tol"));
        else if (std::strcmp(argv[i], "--gp-report-level") == 0)
            a.gp_report_level = std::atoi(next("--gp-report-level"));
        else if (std::strcmp(argv[i], "--trust-metric") == 0)
            a.trust_metric = next("--trust-metric");
        else if (std::strcmp(argv[i], "--use-adaptive-trust") == 0)
            a.use_adaptive_trust = bopt(next("--use-adaptive-trust"));
        else if (std::strcmp(argv[i], "--rho-trust") == 0)
            a.rho_trust = bopt(next("--rho-trust"));
        else if (std::strcmp(argv[i], "--trust-radius") == 0)
            a.trust_radius = std::atof(next("--trust-radius"));
        else if (std::strcmp(argv[i], "--trust-adaptive-A") == 0)
            a.trust_adaptive_A = std::atof(next("--trust-adaptive-A"));
        else if (std::strcmp(argv[i], "--trust-adaptive-floor") == 0)
            a.trust_adaptive_floor = std::atof(next("--trust-adaptive-floor"));
        else if (std::strcmp(argv[i], "--trust-t-min") == 0)
            a.trust_t_min = std::atof(next("--trust-t-min"));
        else if (std::strcmp(argv[i], "--inner-unc-relative") == 0)
            a.inner_unc_relative = std::atof(next("--inner-unc-relative"));
        else if (std::strcmp(argv[i], "--unc-convergence") == 0)
            a.unc_convergence = std::atof(next("--unc-convergence"));
        else if (std::strcmp(argv[i], "--ucb-kappa") == 0)
            a.ucb_kappa = std::atof(next("--ucb-kappa"));
        else if (std::strcmp(argv[i], "--use-triplet") == 0)
            a.use_triplet = bopt(next("--use-triplet")) ? 1 : 0;
        else if (std::strcmp(argv[i], "--dimer-use-global-gp") == 0)
            a.dimer_use_global_gp =
                bopt(next("--dimer-use-global-gp")) ? 1 : 0;
        else if (std::strcmp(argv[i], "--gp-hutch-probes") == 0)
            a.hutch_num_probes = std::atoi(next("--gp-hutch-probes"));
        else if (std::strcmp(argv[i], "--inner-conv-tol") == 0)
            a.inner_conv_tol = std::atof(next("--inner-conv-tol"));
        else if (std::strcmp(argv[i], "--gp-tol-divisor") == 0)
            a.gp_tol_divisor = std::atof(next("--gp-tol-divisor"));
        else if (std::strcmp(argv[i], "--num-bigiter-initparam") == 0)
            a.num_bigiter_initparam =
                std::atoi(next("--num-bigiter-initparam"));
        else if (std::strcmp(argv[i], "--trust-delta-explore") == 0)
            a.trust_delta_explore = std::atof(next("--trust-delta-explore"));
        else if (std::strcmp(argv[i], "--trust-half-life") == 0)
            a.trust_half_life = std::atoi(next("--trust-half-life"));
        else if (std::strcmp(argv[i], "--trust-ratio-at-limit") == 0)
            a.trust_ratio_at_limit = std::atof(next("--trust-ratio-at-limit"));
        else if (std::strcmp(argv[i], "--use-prune") == 0)
            a.use_prune = bopt(next("--use-prune"));
        else if (std::strcmp(argv[i], "--no-prune") == 0)
            a.use_prune = false;
        else if (std::strcmp(argv[i], "--variance-accept-tau") == 0)
            a.variance_accept_tau = std::atof(next("--variance-accept-tau"));
        else if (std::strcmp(argv[i], "--variance-accept-tau-relative") == 0)
            a.variance_accept_tau_relative =
                std::atof(next("--variance-accept-tau-relative"));
        else if (std::strcmp(argv[i], "--mmf-imspe-soft-threshold") == 0)
            a.mmf_imspe_soft_threshold =
                std::atof(next("--mmf-imspe-soft-threshold"));
        else if (std::strcmp(argv[i], "--imspe-refit-skip-relative-tol") == 0)
            a.imspe_refit_skip_relative_tol =
                std::atof(next("--imspe-refit-skip-relative-tol"));
        else if (std::strcmp(argv[i], "--scalefree-trust") == 0)
            a.scalefree_trust = bopt(next("--scalefree-trust"));
        else if (std::strcmp(argv[i], "--scalefree-tau") == 0)
            a.scalefree_tau = std::atof(next("--scalefree-tau"));
        else if (std::strcmp(argv[i], "--ls-prior") == 0)
            a.ls_prior = bopt(next("--ls-prior"));
        else if (std::strcmp(argv[i], "--principled-nugget") == 0)
            a.principled_nugget = bopt(next("--principled-nugget"));
        else if (std::strcmp(argv[i], "--kappa-max") == 0)
            a.kappa_max = std::atof(next("--kappa-max"));
        else if (std::strcmp(argv[i], "--nwchem-basis") == 0)
            a.nwchem_basis = next("--nwchem-basis");
        else if (std::strcmp(argv[i], "--nwchem-theory") == 0)
            a.nwchem_theory = next("--nwchem-theory");
        else if (std::strcmp(argv[i], "--nwchem-scf-type") == 0)
            a.nwchem_scf_type = next("--nwchem-scf-type");
        else if (std::strcmp(argv[i], "--nwchem-dft-xc") == 0)
            a.nwchem_dft_xc = next("--nwchem-dft-xc");
        else if (std::strcmp(argv[i], "--nwchem-dft-energy-convergence") == 0)
            a.nwchem_dft_energy_convergence =
                std::atof(next("--nwchem-dft-energy-convergence"));
        else if (std::strcmp(argv[i], "--nwchem-charge") == 0)
            a.nwchem_charge = std::atoi(next("--nwchem-charge"));
        else if (std::strcmp(argv[i], "--nwchem-multiplicity") == 0)
            a.nwchem_multiplicity =
                std::atoi(next("--nwchem-multiplicity"));
        else if (std::strcmp(argv[i], "--dump-cli-args") == 0)
            a.dump_cli_args = true;
    }
    if (!a.reactant_file || !a.product_file) {
        std::cerr
            << "Usage: gprn --reactant <r.con> --product <p.con> "
               "[--nimages N] --potential <name> [--model path.pt] "
               "[--nebmode standard|aie|oie|gp_oie] [--converged-force eV/A] "
               "[--max-iterations N] [--neb-max-inner-iter N] "
               "[--oie-fixed-point-measured-step true|false] "
               "[--oie-fixed-point-reparam true|false] "
               "[--oie-hook-reparam true|false] "
               "[--output gpr_neb_out.h5] [--write-con neb.con] "
               "[--acquisition priorityCascade|tpe|psbax|ucb|imspe|ei|"
               "max_variance|thompson] [--trace-band-history true] "
               "[--trace-con neb_trace.con] "
               "[--scalefree-trust true|false] [--scalefree-tau <double>] "
               "[--ls-prior true|false] [--principled-nugget true|false] "
               "[--kappa-max <double>] "
               "[--nwchem-basis <basis>] [--nwchem-theory <theory>] "
               "[--nwchem-scf-type <rhf|uhf|xc>] [--nwchem-dft-xc <xc>] "
               "[--nwchem-dft-energy-convergence <hartree>] "
               "[--nwchem-charge <integer>] [--nwchem-multiplicity <2S+1>] "
               "[--config params.bin]\n";
        std::exit(1);
    }
    return a;
}

// Prints every CliArgs field as a sorted "key=value" line, then the
// caller exits. Equivalence harness for the argum CLI port: this
// listing is captured before and after the parser rewrite, and the two
// captures must be byte-identical for the same argv.
void dumpCliArgs(const CliArgs& a)
{
    auto cstr = [](const char* s) { return s ? std::string(s) : std::string(); };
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

    add("reactant_file", cstr(a.reactant_file));
    add("product_file", cstr(a.product_file));
    add("config_file", cstr(a.config_file));
    add("n_images", std::to_string(a.n_images));
    add("potential", a.potential);
    add("model_path", cstr(a.model_path));
    add("nebmode", a.nebmode);
    add("climbing_image", bstr(a.climbing_image));
    add("climbing_image_converged_only", bstr(a.climbing_image_converged_only));
    add("ci_activation_tol", dstr(a.ci_activation_tol));
    add("ci_activation_factor", dstr(a.ci_activation_factor));
    add("converged_force", dstr(a.converged_force));
    add("max_iterations", std::to_string(a.max_iterations));
    add("spring_constant", dstr(a.spring_constant));
    add("spring_constant_min", dstr(a.spring_constant_min));
    add("neb_max_inner_iter", std::to_string(a.neb_max_inner_iter));
    add("oie_fixed_point_measured_step", bstr(a.oie_fixed_point_measured_step));
    add("oie_fixed_point_reparam", bstr(a.oie_fixed_point_reparam));
    add("oie_hook_reparam", bstr(a.oie_hook_reparam));
    add("lbfgs_max_move", dstr(a.lbfgs_max_move));
    add("lbfgs_memory", std::to_string(a.lbfgs_memory));
    add("lbfgs_inverse_curvature", dstr(a.lbfgs_inverse_curvature));
    add("lbfgs_finite_difference", dstr(a.lbfgs_finite_difference));
    add("lbfgs_auto_scale", bstr(a.lbfgs_auto_scale));
    add("lbfgs_angle_reset", bstr(a.lbfgs_angle_reset));
    add("lbfgs_distance_reset", bstr(a.lbfgs_distance_reset));
    add("lbfgs_sketch_history", std::to_string(a.lbfgs_sketch_history));
    add("lbfgs_sketch_seed", std::to_string(a.lbfgs_sketch_seed));
    add("lbfgs_sketch_h0_rank", std::to_string(a.lbfgs_sketch_h0_rank));
    add("lbfgs_sketch_h0_eps", dstr(a.lbfgs_sketch_h0_eps));
    add("reparam_period", std::to_string(a.reparam_period));
    add("reparam_tol", dstr(a.reparam_tol));
    add("eon_inner_mode", bstr(a.eon_inner_mode));
    add("use_mmf", bstr(a.use_mmf));
    add("mmf_trigger_force", dstr(a.mmf_trigger_force));
    add("mmf_trigger_factor", dstr(a.mmf_trigger_factor));
    add("mmf_max_steps", std::to_string(a.mmf_max_steps));
    add("mmf_angle_tol", dstr(a.mmf_angle_tol));
    add("mmf_max_phases", std::to_string(a.mmf_max_phases));
    add("mmf_max_inner_iter", std::to_string(a.mmf_max_inner_iter));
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
    add("use_geodesic_image_prior", bstr(a.use_geodesic_image_prior));
    add("use_geometric_spring", bstr(a.use_geometric_spring));
    add("acquisition", std::string(magic_enum::enum_name(a.acquisition)));
    add("use_three_phase_picker", bstr(a.use_three_phase_picker));
    add("seed_full_chain", bstr(a.seed_full_chain));
    add("evals_per_iter", std::to_string(a.evals_per_iter));
    add("seed", std::to_string(a.seed));
    add("output", cstr(a.output));
    add("con_output", cstr(a.con_output));
    add("trace_band_history", bstr(a.trace_band_history));
    add("trace_con_output", cstr(a.trace_con_output));
    add("device", a.device);
    add("metatomic_rotations", std::to_string(a.metatomic_rotations));
    add("metatomic_so3_probe", bstr(a.metatomic_so3_probe));
    add("metatomic_deterministic", bstr(a.metatomic_deterministic));
    add("metatomic_so3_policy",
        std::string(magic_enum::enum_name(a.metatomic_so3_policy)));
    add("max_wall_seconds", dstr(a.max_wall_seconds));
    add("metatomic_uncertainty", dstr(a.metatomic_uncertainty));
    add("uncertainty_mode", cstr(a.uncertainty_mode));
    add("hyperparameter_mode", cstr(a.hyperparameter_mode));
    add("hyperparameter_objective", cstr(a.hyperparameter_objective));
    add("use_psis_laplace", bstr(a.use_psis_laplace));
    add("use_psis_deterministic", bstr(a.use_psis_deterministic));
    add("use_delta_method", bstr(a.use_delta_method));
    add("rff_features", std::to_string(a.rff_features));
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
    add("use_zbl_prior_mean", bstr(a.use_zbl_prior_mean));
    add("gp_learn_noise", bstr(a.gp_learn_noise));
    add("gp_virtual_obs", bstr(a.gp_virtual_obs));
    add("gp_virtual_obs_noise", dstr(a.gp_virtual_obs_noise));
    add("model_profile", a.model_profile);
    add("scalapack_block_size", std::to_string(a.scalapack_block_size));
    add("scalapack_nprow", std::to_string(a.scalapack_nprow));
    add("profile_predict_mean", bstr(a.profile_predict_mean));
    add("profile_energy_split", bstr(a.profile_energy_split));
    add("profile_gradient_split", bstr(a.profile_gradient_split));
    add("theta_shift_skip_tol", dstr(a.theta_shift_skip_tol));
    add("theta_shift_skip_auto", bstr(a.theta_shift_skip_auto));
    add("gp_warm_start_max_iter", std::to_string(a.gp_warm_start_max_iter));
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
    add("imspe_refit_skip_relative_tol",
        dstr(a.imspe_refit_skip_relative_tol));
    add("scalefree_trust", bstr(a.scalefree_trust));
    add("scalefree_tau", dstr(a.scalefree_tau));
    add("ls_prior", bstr(a.ls_prior));
    add("principled_nugget", bstr(a.principled_nugget));
    add("kappa_max", dstr(a.kappa_max));
    add("nwchem_basis", a.nwchem_basis);
    add("nwchem_theory", a.nwchem_theory);
    add("nwchem_scf_type", a.nwchem_scf_type);
    add("nwchem_dft_xc", a.nwchem_dft_xc);
    add("nwchem_dft_energy_convergence", dstr(a.nwchem_dft_energy_convergence));
    add("nwchem_charge", std::to_string(a.nwchem_charge));
    add("nwchem_multiplicity", std::to_string(a.nwchem_multiplicity));
    add("dump_cli_args", bstr(a.dump_cli_args));

    std::sort(lines.begin(), lines.end());
    for (const auto& line: lines) std::cout << line << "\n";
}

// ---- .con loader -----------------------------------------------------

struct LoadedFrame {
    Eigen::VectorXd positions;        // flat 3*N
    std::vector<int> atomic_numbers;  // length N
    std::vector<char> moving_atoms;   // length N, true for non-fixed atoms
    std::vector<uint64_t> atom_ids;   // readcon spec-v2 column 5: the
                                      // original atom index of each
                                      // slot; follows the atom through
                                      // every permutation we apply
    bool any_fixed = false;           // frame carries fixed atoms
    std::array<double, 9> box{};      // row-major 3x3
};

#ifdef USE_READCON
LoadedFrame loadCon(const char* path)
{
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

    // CFrame.cell carries the .con lengths in Angstrom and CFrame.angles
    // the alpha/beta/gamma in degrees. Exactly-90-degree cells keep the
    // bit-exact diagonal box; anything else expands to the full
    // triclinic 3x3 (row-major lattice vectors) so the oracle sees the
    // declared cell instead of a silently orthogonalized one. Fall back
    // to the 25 A^3 box (Hermes ZBL eOn gh-188 workaround) when the .con
    // omits the cell.
    bool got_cell =
        (cf->cell[0] > 0.0) && (cf->cell[1] > 0.0) && (cf->cell[2] > 0.0);
    const bool orthogonal = (cf->angles[0] == 90.0) &&
                            (cf->angles[1] == 90.0) && (cf->angles[2] == 90.0);
    if (got_cell && !orthogonal) {
        out.box = gpr::io::cellMatrixFromLengthsAndAngles(
            {cf->cell[0], cf->cell[1], cf->cell[2]},
            {cf->angles[0], cf->angles[1], cf->angles[2]});
    } else {
        for (int d = 0; d < 3; ++d) {
            out.box[3 * d + d] = got_cell ? cf->cell[d] : 25.0;
        }
    }

    readcon::free_c_frame(cf);
    readcon::free_rkr_frame(frame);
    return out;
}
#endif

// Total wall-clock seconds spent inside the true-potential oracle
// (pot.force), summed across every GP-NEB outer pick and CI-dimer burst.
// Compared against the end-to-end Elapsed time, this splits the run into
// oracle vs GP/host work so the actual wall bottleneck is measured, not
// assumed. Printed at the end of a writer-rank-0 run.
double g_oracle_seconds = 0.0;

// Unknown values error out instead of silently mapping to the default:
// a misspelled mode running the wrong arm wastes an entire campaign
// before anyone notices (the --acquisition parser has the same policy).
[[noreturn]] void rejectFlagValue(const char* flag, const std::string& value)
{
    std::cerr << "Unknown value for " << flag << ": '" << value << "'\n";
    std::exit(1);
}

gpr::neb::NEBMode parseNebMode(const std::string& s)
{
    if (s == "standard") return gpr::neb::NEBMode::Standard;
    if (s == "oie") return gpr::neb::NEBMode::OIE;
    if (s == "aie") return gpr::neb::NEBMode::AIE;
    if (s == "gp_aie") return gpr::neb::NEBMode::GP_AIE;
    if (s == "gp_oie") return gpr::neb::NEBMode::GP_OIE;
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
    if (std::strcmp(s, "local-loo") == 0 ||
        std::strcmp(s, "local_loo") == 0) {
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
    return gpr::GPModelProfile::EXTENDED;
}

// Build the gp_setup callback that GPNEB will invoke once on entry to
// the GP-OIE branch. Reloads the reactant .con frame to populate
// (parameters, atoms_config) -- the same pair gprd builds via
// loadAtomsConfigurationFromFrame + the canonical GP-default block.
// Defaults mirror main.cpp lines 487-549.
#ifdef USE_READCON
std::function<void(gpr::InputParameters&, gpr::AtomsConfiguration&)>
makeGpSetup(const char* reactant_path, bool use_prune, int scalapack_block_size,
            int scalapack_nprow, bool profile_predict_mean,
            bool profile_energy_split, bool profile_gradient_split,
            double gp_opt_tol = 1e-3, int gp_report_level = 0)
{
    return [reactant_path, use_prune, scalapack_block_size, scalapack_nprow,
            profile_predict_mean, profile_energy_split, profile_gradient_split,
            gp_opt_tol, gp_report_level](
               gpr::InputParameters& params, gpr::AtomsConfiguration& atoms) {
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
        gpr::Coord R_init;
        gpr::io::loadAtomsConfigurationFromFrame(*cf, atoms, R_init, params);
        readcon::free_c_frame(cf);
        readcon::free_rkr_frame(frame);

        gpr::CanonicalDimerDefaultOptions dimer_defaults;
        dimer_defaults.report_level = gp_report_level;
        dimer_defaults.use_prune = use_prune;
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
    };
}
#endif

// ---- HDF5 writer for the converged path -----------------------------

#ifdef WITH_HDF5
void writePathH5(
    const std::string& path, const gpr::neb::GPNEBResult& result,
    const gpr::neb::OCINEBOracleCallSummary& oracle_summary)
{
    gpr::io::H5Dumper dump(path, gpr::io::H5Dumper::Mode::Overwrite);
    if (!result.path) return;
    const int n = result.path->numImages();
    for (int i = 0; i < n; ++i) {
        const auto& im = result.path->image(i);
        const std::string base = "/converged/" + std::to_string(i);
        dump.dump(base + "/positions", im.positions.data(),
                  static_cast<std::size_t>(im.positions.size()));
        if (im.gradient.size() > 0) {
            dump.dump(base + "/gradient", im.gradient.data(),
                      static_cast<std::size_t>(im.gradient.size()));
        }
        const double e = im.energy;
        dump.dump(base + "/energy", &e, 1);
    }
    const double barrier = result.barrier_energy;
    const double barrier_reverse = result.reverse_barrier_energy;
    const double n_outer =
        static_cast<double>(oracle_summary.outer_iterations);
    const double n_oracle = static_cast<double>(oracle_summary.total);
    const double n_oracle_endpts =
        static_cast<double>(oracle_summary.endpoints);
    const double n_oracle_init =
        static_cast<double>(oracle_summary.initial);
    const double n_oracle_outer =
        static_cast<double>(oracle_summary.outer);
    const double n_oracle_val =
        static_cast<double>(oracle_summary.validation);
    const double n_oracle_to_conv =
        static_cast<double>(oracle_summary.to_convergence);
    const double n_gp_refits =
        static_cast<double>(oracle_summary.hyperparameter_refits);
    const double n_fixed_theta =
        static_cast<double>(oracle_summary.fixed_theta_refreshes);
    const double conv = result.converged ? 1.0 : 0.0;
    const double conv_status =
        static_cast<double>(static_cast<int>(result.convergence_status));
    const double max_idx = static_cast<double>(result.max_energy_image);
    dump.dump("/summary/barrier_eV", &barrier, 1);
    dump.dump("/summary/barrier_reverse_eV", &barrier_reverse, 1);
    dump.dump("/summary/n_outer_iter", &n_outer, 1);
    dump.dump("/summary/oracle_calls", &n_oracle, 1);
    dump.dump("/summary/oracle_calls_to_convergence", &n_oracle_to_conv, 1);
    dump.dump("/summary/oracle_calls_endpoints", &n_oracle_endpts, 1);
    dump.dump("/summary/oracle_calls_initial", &n_oracle_init, 1);
    dump.dump("/summary/oracle_calls_outer", &n_oracle_outer, 1);
    dump.dump("/summary/oracle_calls_validation", &n_oracle_val, 1);
    dump.dump("/summary/gp_hyperparameter_refits", &n_gp_refits, 1);
    dump.dump("/summary/gp_fixed_theta_refreshes", &n_fixed_theta, 1);
    // Compatibility alias for trace readers.
    dump.dump("/summary/imspe_fixed_theta_refreshes", &n_fixed_theta, 1);
    dump.dump("/summary/converged", &conv, 1);
    dump.dump("/summary/convergence_status", &conv_status, 1);
    dump.dump("/summary/max_energy_image", &max_idx, 1);

    // Per-outer band history (opt-in via --trace-band-history). One group per
    // outer iteration holding the predicted band energies, the per-image
    // posterior ENERGY variance that drives max-variance acquisition, the NEB
    // force norms, and the live GP hyperparameters (magnSigma2, per-pairtype
    // length scales, likelihood noise). A variance-collapse failure shows as a
    // LOW /trace/<outer>/posterior_energy_variance at the unsampled saddle
    // ridge while /trace/<outer>/energies dips below the endpoints.
    if (!result.band_trace.empty()) {
        const double n_trace = static_cast<double>(result.band_trace.size());
        dump.dump("/trace/n_records", &n_trace, 1);
        for (const auto& rec: result.band_trace) {
            const std::string base = "/trace/" + std::to_string(rec.outer);
            const double outer_d = static_cast<double>(rec.outer);
            dump.dump(base + "/outer", &outer_d, 1);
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
            dump.dump(base + "/magn_sigma2", &rec.magn_sigma2, 1);
            dump.dump(base + "/sigma2_noise", &rec.sigma2_noise, 1);
            if (!rec.length_scales.empty())
                dump.dump(base + "/length_scales", rec.length_scales.data(),
                          rec.length_scales.size());
        }
    }
}
#endif

#ifdef USE_READCON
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

// Multi-frame readcon spec-v2 path writer: one frame per image, cell +
// per-atom metadata cloned from the reactant .con, per-frame JSON
// metadata line carrying energy / neb_band / neb_bead so downstream
// readcon consumers (the bench aggregation, chemparseplot) recover the
// band profile without touching the HDF5.
void writePathCon(const char* path, const gpr::neb::GPNEBResult& result,
                  const char* reactant_path,
                  const std::vector<std::vector<uint64_t>>& image_ids)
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

    const double cell[3] = {tmpl->cell[0], tmpl->cell[1], tmpl->cell[2]};
    const double angles[3] = {tmpl->angles[0], tmpl->angles[1],
                              tmpl->angles[2]};
    const int n_images = result.path->numImages();
    const auto n_atoms = tmpl->num_atoms;

    bool ok = true;
    for (int i = 0; i < n_images && ok; ++i) {
        const auto& im = result.path->image(i);
        if (im.positions.size() != static_cast<Eigen::Index>(3 * n_atoms)) {
            std::cerr << "write-con: image " << i << " has "
                      << im.positions.size() / 3 << " atoms, template has "
                      << n_atoms << "\n";
            ok = false;
            break;
        }
        char meta[192];
        std::snprintf(meta, sizeof meta,
                      "{\"energy\": %.17g, \"units\": \"eV\", "
                      "\"neb_band\": 0, \"neb_bead\": %d}",
                      im.energy, i);
        readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
            cell, angles, "Generated by gprn", meta, "", "");
        if (!builder) {
            ok = false;
            break;
        }
        // Tracked spec-v2 atom ids: image_ids carries the original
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
            if (readcon::rkr_frame_add_atom(
                    builder, symbol, im.positions[3 * a],
                    im.positions[3 * a + 1], im.positions[3 * a + 2],
                    atom.is_fixed, atom_id, atom.mass) != 0) {
                ok = false;
            }
        }
        if (!ok) {
            readcon::free_rkr_frame_builder(builder);
            break;
        }
        readcon::RKRConFrame* frame = readcon::rkr_frame_builder_build(builder);
        if (!frame) {
            ok = false;
            break;
        }
        const readcon::RKRConFrame* frames[] = {frame};
        if (readcon::rkr_writer_extend(writer, frames, 1) != 0) ok = false;
        readcon::free_rkr_frame(frame);
    }
    if (!ok) std::cerr << "write-con: failed writing " << path << "\n";

    readcon::free_rkr_writer(writer);
    readcon::free_c_frame(tmpl);
    readcon::free_rkr_frame(tmpl_frame);
}

// Multi-frame con-v2 writer for the per-outer band history. Emits one frame
// per (outer, image) carrying a JSON header with the outer index, the band
// position (neb_bead), the predicted energy, the per-image posterior ENERGY
// variance, and the NEB force norm, so the variance-collapse diagnosis can be
// reconstructed and visualized from the con trace alone. Requires the run to
// have recorded geometries (config.record_band_trace_geometry).
void writeTraceCon(const char* path, const gpr::neb::GPNEBResult& result,
                   const char* reactant_path)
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

    const double cell[3] = {tmpl->cell[0], tmpl->cell[1], tmpl->cell[2]};
    const double angles[3] = {tmpl->angles[0], tmpl->angles[1],
                              tmpl->angles[2]};
    const auto n_atoms = tmpl->num_atoms;

    bool ok = true;
    for (const auto& rec: result.band_trace) {
        const int n_images = static_cast<int>(rec.positions.size());
        for (int i = 0; i < n_images && ok; ++i) {
            const auto& pos = rec.positions[static_cast<size_t>(i)];
            if (pos.size() != static_cast<size_t>(3 * n_atoms)) {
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
            char meta[256];
            std::snprintf(meta, sizeof meta,
                          "{\"energy\": %.17g, \"units\": \"eV\", "
                          "\"neb_band\": %d, \"neb_bead\": %d, "
                          "\"posterior_energy_variance\": %.17g, "
                          "\"neb_force_norm\": %.17g}",
                          energy, rec.outer, i, var, fnorm);
            readcon::RKRConFrameBuilder* builder = readcon::rkr_frame_new(
                cell, angles, "Generated by gprn (band trace)", meta, "", "");
            if (!builder) {
                ok = false;
                break;
            }
            for (std::size_t a = 0; a < n_atoms && ok; ++a) {
                const auto& atom = tmpl->atoms[a];
                const auto z = atom.atomic_number;
                const char* symbol =
                    (z >= 1 && z <= 103) ? kElementSymbols[z] : "X";
                if (readcon::rkr_frame_add_atom(builder, symbol, pos[3 * a],
                                                pos[3 * a + 1], pos[3 * a + 2],
                                                atom.is_fixed, atom.atom_id,
                                                atom.mass) != 0) {
                    ok = false;
                }
            }
            if (!ok) {
                readcon::free_rkr_frame_builder(builder);
                break;
            }
            readcon::RKRConFrame* frame =
                readcon::rkr_frame_builder_build(builder);
            if (!frame) {
                ok = false;
                break;
            }
            const readcon::RKRConFrame* frames[] = {frame};
            if (readcon::rkr_writer_extend(writer, frames, 1) != 0) ok = false;
            readcon::free_rkr_frame(frame);
        }
    }
    if (!ok) std::cerr << "trace-con: failed writing " << path << "\n";

    readcon::free_rkr_writer(writer);
    readcon::free_c_frame(tmpl);
    readcon::free_rkr_frame(tmpl_frame);
}
#endif

}  // namespace

// ---- main -----------------------------------------------------------

int main(int argc, char** argv)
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

#ifdef GPR_LINALG_SCALAPACK
    MPI_Init(&argc, &argv);
#endif

    auto cli = parseCli(argc, argv);

    if (cli.dump_cli_args) {
        dumpCliArgs(cli);
#ifdef GPR_LINALG_SCALAPACK
        MPI_Finalize();
#endif
        return 0;
    }

#ifndef USE_READCON
    std::cerr << "gprn requires -Duse_readcon=true at build time.\n";
    return 1;
#else
    auto reactant = loadCon(cli.reactant_file);
    auto product = loadCon(cli.product_file);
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
        const auto assign = aux::alignProductToReactantMinDist(
            reactant.positions, product.positions, reactant.atomic_numbers,
            product.atomic_numbers);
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
            // declared immobile. Keep the endpoints as given.
            std::cerr << "endpoint-assign: frame has fixed atoms; keeping the "
                         "endpoints as given to leave them immobile\n";
        } else if (perm_identity) {
            // Identity correspondence with a non-trivial rigid frame: apply
            // the Kabsch rotation + translation; atom identity is preserved.
            product.positions = assign.aligned;
            std::cout << "Endpoint assignment: product rigidly aligned onto "
                         "the reactant frame (identity atom correspondence, "
                         "Hausdorff distance "
                      << assign.hausdorff << " A)\n";
        } else {
            // Genuine re-pairing: the minimum-total-distance assignment moved
            // atoms onto different partners (a scrambled input ordering).
            product.positions = assign.aligned;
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
                      << assign.hausdorff << " A)\n";
        }
    }
    gpr::neb::detail::broadcastEndpointAssignmentState(
        product.positions, product.atomic_numbers, product.atom_ids,
        product.moving_atoms);

    bool potential_available = cli.potential == "lj" || cli.potential == "cuh2";
#ifdef RGPOT_HAS_XTB
    potential_available = potential_available || cli.potential == "xtb" ||
                          cli.potential == "gfn2" || cli.potential == "gfnff";
#endif
#ifdef RGPOT_HAS_METATOMIC
    potential_available = potential_available || cli.potential == "metatomic";
    if (cli.potential == "metatomic" && !cli.model_path) {
        std::cerr << "--model required for metatomic\n";
        std::exit(1);
    }
#endif
#ifdef GPRN_HAS_RGPOT_NWCHEM
    potential_available = potential_available || cli.potential == "nwchem";
#endif
    if (!potential_available) {
        std::cerr << "unknown potential: " << cli.potential << "\n";
        std::exit(1);
    }

    int oracle_calls = 0;
    const std::string potential_name = cli.potential;
    const char* model_path = cli.model_path;
    const std::string device = cli.device;
    const long metatomic_rotations = cli.metatomic_rotations;
    const MetatomicSO3Policy metatomic_so3_policy = cli.metatomic_so3_policy;
    const double metatomic_uncertainty = cli.metatomic_uncertainty;
    const bool metatomic_so3_probe = cli.metatomic_so3_probe;
    const bool metatomic_deterministic = cli.metatomic_deterministic;
    const NwchemPotentialConfig nwchem_config =
        makeNwchemPotentialConfig(cli);
    const gpr::neb::NEBMode neb_mode = parseNebMode(cli.nebmode);
    const bool metatomic_so3_geometry_sensitive =
        gpr::neb::AdaptiveSo3Policy::endpointPathHasNearLinearBondedTriplet(
            reactant.positions, product.positions, reactant.atomic_numbers);
    const bool componentwise_neb_convergence =
        !cli.use_mmf &&
        (neb_mode == gpr::neb::NEBMode::GP_OIE ||
         neb_mode == gpr::neb::NEBMode::GP_AIE);
    const ConvergenceNormType adaptive_so3_force_norm =
        componentwise_neb_convergence ? ConvergenceNormType::LINF_NORM
                                      : ConvergenceNormType::L2_NORM;
    auto adaptive_so3_session =
        std::make_shared<gpr::neb::AdaptiveSo3SessionPolicy>(
            metatomic_so3_geometry_sensitive, cli.converged_force,
            reactant.positions.size(), adaptive_so3_force_norm);
    const bool adaptive_so3_transition_enabled =
        potential_name == "metatomic" && metatomic_rotations > 0 &&
        metatomic_so3_policy == MetatomicSO3Policy::Adaptive &&
        !metatomic_so3_probe;
    auto potential_factory = [potential_name, model_path, device,
                              metatomic_rotations, metatomic_so3_policy,
                              metatomic_so3_probe,
                              metatomic_uncertainty, metatomic_deterministic,
                              adaptive_so3_session,
                              adaptive_so3_transition_enabled,
                              nwchem_config] {
        if (potential_name == "lj") {
            return pot::PotentialWrapper::from_rgpot(
                std::make_shared<rgpot::LJPot>());
        }
        if (potential_name == "cuh2") {
            return pot::PotentialWrapper::from_rgpot(
                std::make_shared<rgpot::CuH2Pot>());
        }
#ifdef RGPOT_HAS_XTB
        if (potential_name == "xtb" || potential_name == "gfn2") {
            return pot::PotentialWrapper::from_rgpot(
                std::make_shared<rgpot::XTBPot>());
        }
        if (potential_name == "gfnff") {
            rgpot::XTBConfig cfg;
            cfg.method = rgpot::GFNMethod::GFNFF;
            return pot::PotentialWrapper::from_rgpot(
                std::make_shared<rgpot::XTBPot>(cfg));
        }
#endif
#ifdef GPRN_HAS_RGPOT_NWCHEM
        if (potential_name == "nwchem") {
            ::capnp::MallocMessageBuilder msg;
            auto params = msg.initRoot<::NWChemParams>();
            populateNwchemParams(params, nwchem_config);
            return pot::PotentialWrapper::from_rgpot(
                std::make_shared<rgpot::NWChemPot>(params.asReader()));
        }
#endif
#ifdef RGPOT_HAS_METATOMIC
        if (potential_name == "metatomic") {
            configureMetatomicTorchThreads();
            rgpot::MetatomicConfig raw_cfg;
            raw_cfg.model_path = model_path;
            raw_cfg.device = device;
            raw_cfg.uncertainty_threshold = metatomic_uncertainty;
            raw_cfg.torch_determinism =
                metatomic_deterministic
                    ? rgpot::TorchDeterminismPolicy::Strict
                    : rgpot::TorchDeterminismPolicy::Fast;

            rgpot::MetatomicConfig averaged_cfg = raw_cfg;
            averaged_cfg.n_symmetry_rotations = metatomic_rotations;
            averaged_cfg.random_rotation = metatomic_rotations > 0;
            averaged_cfg.so3_probe_scatter = false;
            averaged_cfg.uncertainty_threshold = -1.0;

            rgpot::MetatomicConfig probe_cfg = averaged_cfg;
            probe_cfg.so3_probe_scatter = true;

            const auto make_metatomic = [](const rgpot::MetatomicConfig& cfg) {
                return std::make_shared<pot::PotentialWrapper>(
                    pot::PotentialWrapper::from_rgpot(
                        std::make_shared<rgpot::MetatomicPot>(cfg)));
            };

            return pot::PotentialWrapper::from_force_with_uncertainty(
                [raw_cfg, averaged_cfg, probe_cfg, make_metatomic,
                 metatomic_rotations, metatomic_so3_policy,
                 metatomic_so3_probe, adaptive_so3_session,
                 adaptive_so3_transition_enabled,
                 raw_potential = std::shared_ptr<pot::PotentialWrapper>{},
                 probe_potential = std::shared_ptr<pot::PotentialWrapper>{},
                 averaged_potential =
                     std::shared_ptr<pot::PotentialWrapper>{}](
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
                          adaptive_mode == gpr::neb::
                                               AdaptiveSo3EvaluationMode::
                                                   ScatterProbe));
                    const bool use_average =
                        rotations_available &&
                        ((metatomic_so3_policy == MetatomicSO3Policy::Always &&
                          !metatomic_so3_probe) ||
                         (metatomic_so3_policy ==
                              MetatomicSO3Policy::Adaptive &&
                          adaptive_mode == gpr::neb::
                                               AdaptiveSo3EvaluationMode::
                                                   Averaged));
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
                            cached =
                                std::make_shared<pot::PotentialWrapper>(
                                    std::move(geometry));
                        };
                    if (use_probe) {
                        ensure_so3_potential(probe_cfg, probe_potential);
                        double local_force_noise = 0.0;
                        double* force_noise_out =
                            force_noise_rms ? force_noise_rms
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
                        ensure_so3_potential(averaged_cfg,
                                             averaged_potential);
                        averaged_potential->forceWithUncertainty(
                            N, R, atomicNrs, F, U, energy_noise_rms,
                            force_noise_rms, box);
                        return;
                    }
                    if (!raw_potential) {
                        raw_potential = make_metatomic(raw_cfg);
                    }
                    raw_potential->forceWithUncertainty(
                        N, R, atomicNrs, F, U, energy_noise_rms,
                        force_noise_rms, box);
                });
        }
#endif
        std::cerr << "unknown potential: " << potential_name << "\n";
        std::exit(1);
    };

    // Reactant and product share the same atomic-number list (NEB
    // assumption); the oracle bakes that in.
    double oracle_energy_noise_rms = 0.0;
    double oracle_force_noise_rms = 0.0;
    bool oracle_noise_updates_enabled = true;
    auto make_oracle = [&] {
        return gpr::neb::makeLazyPotentialOracle(
            potential_factory, reactant.atomic_numbers, reactant.box,
            oracle_calls, &g_oracle_seconds, &oracle_energy_noise_rms,
            &oracle_noise_updates_enabled, &oracle_force_noise_rms);
    };
    auto oracle = make_oracle();

    gpr::neb::GPNEBConfig config;
    config.mode = neb_mode;
    config.conv_tol = cli.converged_force;
    config.oracle_energy_noise_rms = &oracle_energy_noise_rms;
    config.oracle_force_noise_rms = &oracle_force_noise_rms;
    config.oracle_noise_rms = &oracle_energy_noise_rms;
    config.oracle_noise_updates_enabled = &oracle_noise_updates_enabled;
    config.oracle_evaluation_context =
        [adaptive_so3_session, metatomic_so3_policy, metatomic_rotations](
            const gpr::neb::NEBOracleEvaluationContext& context) {
            if (metatomic_rotations <= 0 ||
                metatomic_so3_policy != MetatomicSO3Policy::Adaptive) {
                adaptive_so3_session->setEvaluationContext({});
                return;
            }
            adaptive_so3_session->setEvaluationContext(context);
        };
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
    config.max_outer_iter = cli.max_iterations;
    config.spring_constant = cli.spring_constant;
    config.spring_constant_min = cli.spring_constant_min;
    config.max_inner_iter_gp = cli.neb_max_inner_iter;
    config.oie_fixed_point_measured_step =
        cli.oie_fixed_point_measured_step;
    config.oie_fixed_point_reparam = cli.oie_fixed_point_reparam;
    config.oie_hook_reparam = cli.oie_hook_reparam;
    config.lbfgs_max_move = cli.lbfgs_max_move;
    config.lbfgs_memory = cli.lbfgs_memory;
    config.lbfgs_inverse_curvature = cli.lbfgs_inverse_curvature;
    config.lbfgs_finite_difference = cli.lbfgs_finite_difference;
    config.lbfgs_auto_scale = cli.lbfgs_auto_scale;
    config.lbfgs_angle_reset = cli.lbfgs_angle_reset;
    config.lbfgs_distance_reset = cli.lbfgs_distance_reset;
    config.lbfgs_sketch_history = cli.lbfgs_sketch_history;
    config.lbfgs_sketch_seed = cli.lbfgs_sketch_seed;
    config.lbfgs_sketch_h0_rank = cli.lbfgs_sketch_h0_rank;
    config.lbfgs_sketch_h0_eps = cli.lbfgs_sketch_h0_eps;
    config.reparam_period = cli.reparam_period;
    config.reparam_tol = cli.reparam_tol;
    config.eon_inner_mode = cli.eon_inner_mode;
    config.climbing_image = cli.climbing_image;
    config.climbing_image_converged_only = cli.climbing_image_converged_only;
    config.ci_activation_tol = cli.ci_activation_tol;
    config.ci_activation_factor = cli.ci_activation_factor;
    config.use_idpp = cli.use_idpp;
    config.use_sidpp = cli.use_sidpp;
    config.sidpp_alpha = cli.sidpp_alpha;
    config.sidpp_geodesic = cli.sidpp_geodesic;
    config.use_geodesic_image_prior = cli.use_geodesic_image_prior;
    config.use_geometric_spring = cli.use_geometric_spring;
    config.acquisition = cli.acquisition;
    config.use_three_phase_picker = cli.use_three_phase_picker;
    config.imspe_refit_skip_relative_tol = cli.imspe_refit_skip_relative_tol;
    config.seed_full_chain = cli.seed_full_chain;
    config.evals_per_iter = cli.evals_per_iter;
    config.record_band_trace = cli.trace_band_history;
    config.record_band_trace_geometry =
        cli.trace_band_history && cli.trace_con_output != nullptr;
    config.seed = cli.seed;
    config.n_atoms = static_cast<int>(reactant.atomic_numbers.size());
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
    // Sentinel-guarded overrides: each flag defaults to "keep the
    // GPNEBConfig engine default" so the CLI surface is complete
    // without duplicating the defaults here.
    if (cli.unc_convergence >= 0.0)
        config.unc_convergence = cli.unc_convergence;
    if (cli.ucb_kappa >= 0.0) config.ucb_kappa = cli.ucb_kappa;
    if (cli.use_triplet >= 0) config.use_triplet = cli.use_triplet != 0;
    if (cli.dimer_use_global_gp >= 0)
        config.dimer_use_global_gp = cli.dimer_use_global_gp != 0;
    if (cli.hutch_num_probes >= 0)
        config.hutch_num_probes = cli.hutch_num_probes;
    if (cli.inner_conv_tol >= 0.0)
        config.inner_conv_tol = cli.inner_conv_tol;
    if (cli.gp_tol_divisor >= 0.0)
        config.gp_tol_divisor = cli.gp_tol_divisor;
    if (cli.num_bigiter_initparam >= 0)
        config.num_bigiter_initparam = cli.num_bigiter_initparam;
    config.use_psis_laplace = cli.use_psis_laplace;
    config.use_psis_deterministic = cli.use_psis_deterministic;
    config.use_delta_method = cli.use_delta_method;
    config.rff_features = cli.rff_features;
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
    config.use_zbl_prior_mean = cli.use_zbl_prior_mean;
    config.learn_likelihood_noise = cli.gp_learn_noise;
    config.use_virtual_observations = cli.gp_virtual_obs;
    config.virtual_obs_noise = cli.gp_virtual_obs_noise;
    config.model_profile = parseModelProfile(cli.model_profile);
    config.scalapack_block_size = cli.scalapack_block_size;
    config.scalapack_nprow = cli.scalapack_nprow;
    config.theta_shift_skip_tol = cli.theta_shift_skip_tol;
    config.theta_shift_skip_auto = cli.theta_shift_skip_auto;
    config.gp_warm_start_max_iter = cli.gp_warm_start_max_iter;
    config.hyperparameter_mode =
        parseHyperparameterMode(cli.hyperparameter_mode);
    config.hyperparameter_objective =
        parseHyperparameterObjectiveMode(cli.hyperparameter_objective);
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
    config.principled_nugget = cli.principled_nugget;
    config.kappa_max = cli.kappa_max;

    // Unified-schema capnp override: when --config is given, the NebParams
    // block (driver knobs, L-BFGS, trust, reparam), the GP-conditioning
    // blocks (HsSvd, length-scale prior), and the NebMmf block (applied
    // below, after the OCINEB CLI wiring) are authoritative -- covered
    // fields overwrite CLI flags. Run-setup paths (endpoints, potential,
    // model, device, nimages) and the GP profile/uncertainty selections
    // stay on the CLI. Guarded by USE_CAPNP; without the capnp build the
    // flag is inert.
#ifdef USE_CAPNP
    if (cli.config_file != nullptr) {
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
        config.gp_setup = makeGpSetup(
            cli.reactant_file, cli.use_prune, cli.scalapack_block_size,
            cli.scalapack_nprow, cli.profile_predict_mean,
            cli.profile_energy_split, cli.profile_gradient_split,
            cli.gp_opt_tol, cli.gp_report_level);
    }

    // Per-image atom-id tracking (readcon spec-v2 column 5). Every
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

    auto t_start = std::chrono::steady_clock::now();

    // OCINEB controller: NEB + optional dimer refinement on the
    // climbing image, sharing a single ActiveLearningSession so the
    // dimer phase warm-starts on the NEB's accumulated training_obs.
    auto make_session = [&config] {
        auto session =
            std::make_unique<gpr::neb::ActiveLearningSession>();
        session->gp_setup = config.gp_setup;
        return session;
    };
    auto session_owner = make_session();

    gpr::neb::OCINEBConfig oci_config;
    oci_config.use_mmf = cli.use_mmf;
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
    // The config file's NebMmf block is authoritative over the CLI wiring
    // above, mirroring loadNebConfigFromCapnp's precedence for NEB knobs.
    if (cli.config_file != nullptr) {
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
    int oracle_session_transition_calls = 0;
    auto run_oci_session = [&]() -> gpr::neb::OCINEBResult {
        for (;;) {
            try {
                return gpr::neb::runOCINEB(
                    oracle, reactant.positions, product.positions,
                    cli.n_images, config, oci_config, *session_owner);
            } catch (const gpr::neb::OracleSessionRestartRequested&) {
                if (!adaptive_so3_transition_enabled) throw;

                oracle_session_transition_calls = oracle_calls;
                const double trigger_force_noise =
                    adaptive_so3_session->triggerForceNoise();
                const auto* transition_checkpoint =
                    oracle_surface_transition_path->checkpoint();
                const bool path_checkpoint_installed =
                    transition_checkpoint &&
                    installOracleSessionPathCheckpoint(
                        config, *transition_checkpoint);
                adaptive_so3_session->beginAveragedSession();
                oracle_energy_noise_rms = 0.0;
                oracle_force_noise_rms = 0.0;
                oracle_noise_updates_enabled = true;
                oracle = make_oracle();
                session_owner = make_session();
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
                        << " exceeded force_tolerance="
                        << cli.converged_force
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
    if (cli.max_wall_seconds > 0.0) {
        int restart_attempt = 0;
        double last_attempt_s = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - t_start)
                                    .count();
        while (!(oci.dimer_ran ? oci.dimer_converged
                               : oci.neb_result.converged)) {
            const double elapsed_now =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start)
                    .count();
            if (elapsed_now + last_attempt_s > cli.max_wall_seconds) break;
            ++restart_attempt;
            std::cout << "[gprn] restart " << restart_attempt
                      << ": unconverged with wall remaining (elapsed="
                      << elapsed_now << "s of " << cli.max_wall_seconds
                      << "s)" << std::endl;
            const auto attempt_t0 = std::chrono::steady_clock::now();
            config.acquisition_seed_offset =
                restart_attempt * (config.max_outer_iter + 1);
            config.attempt_wall_seconds =
                cli.max_wall_seconds -
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start)
                    .count();
            oci = run_oci_session();
            oracle_call_ledger.record(oci);
            last_attempt_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - attempt_t0)
                                 .count();
        }
    }
    auto& result = oci.neb_result;
    auto t_end = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();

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
    const auto oracle_summary = oracle_call_ledger.reconcile(oracle_calls);
    const int oracle_to_conv = oracle_summary.to_convergence;
    const int total_oracle = oracle_summary.total;
    const bool overall_converged =
        oci.dimer_ran ? oci.dimer_converged : result.converged;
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
        std::cout << "Oracle time: " << g_oracle_seconds << "s ("
                  << (elapsed_s > 0.0 ? 100.0 * g_oracle_seconds / elapsed_s
                                      : 0.0)
                  << "% of wall, " << total_oracle
                  << " calls); GP/host time: " << (elapsed_s - g_oracle_seconds)
                  << "s\n";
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
                  << ", transition=" << oracle_summary.transition
                  << ")\n";
        std::cout << "Oracle calls (with validation): " << total_oracle
                  << "  (validation=" << oracle_summary.validation
                  << ")\n";
        std::cout << "GP hyperparameter refits: "
                  << oracle_summary.hyperparameter_refits
                  << "  (fixed-theta posterior refreshes="
                  << oracle_summary.fixed_theta_refreshes << ")\n";
        // Back-compat one-liner for downstream parsers.
        std::cout << "Oracle calls: " << total_oracle
                  << "  (neb="
                  << oracle_summary.endpoints + oracle_summary.initial +
                         oracle_summary.outer + oracle_summary.validation
                  << ", dimer=" << oracle_summary.dimer
                  << ", transition=" << oracle_summary.transition
                  << ")\n";
        std::cout << "Barrier energy (eV): " << oci.barrier_energy
                  << "  (forward: E_saddle - E_reactant)\n";
        std::cout << "Reverse barrier (eV): " << result.reverse_barrier_energy
                  << "  (E_saddle - E_product)\n";
        std::cout << "Max-energy image index: " << result.max_energy_image
                  << "\n";
        std::cout << "Converged: "
                  << (overall_converged ? (neb_model_noise_converged
                                               ? "yes (model-noise floor)"
                                               : "yes")
                                        : "no")
                  << (oci.dimer_ran ? "  (dimer-refined)" : "") << "\n";
    }

    // HDF5 single-writer: only rank 0 performs the filesystem side effect.
    // Other MPI ranks wait below before finalizing MPI.
#ifdef WITH_HDF5
    if (writer_rank == 0) {
        writePathH5(cli.output, result, oracle_summary);
        std::cout << "Path written to: " << cli.output << "\n";
    }
#else
    (void)cli.output;
    if (writer_rank == 0) std::cout << "(WITH_HDF5 not set; no .h5 output)\n";
#endif
    if (writer_rank == 0 && cli.con_output != nullptr) {
        if (result.path) ensure_image_ids(result.path->numImages());
        writePathCon(cli.con_output, result, cli.reactant_file, *image_ids);
        std::cout << "Con path written to: " << cli.con_output << "\n";
    }
    if (writer_rank == 0 && cli.trace_con_output != nullptr) {
        writeTraceCon(cli.trace_con_output, result, cli.reactant_file);
        std::cout << "Band-trace con written to: " << cli.trace_con_output
                  << " (" << result.band_trace.size() << " outer records)\n";
    }
#ifdef GPR_LINALG_SCALAPACK
    // Synchronise on the rank-0 HDF5 write before MPI_Finalize so the other
    // ranks do not tear down the BLACS grid (and the underlying MPI
    // communicator) while rank 0 is still flushing the file.
    if (mpi_active) MPI_Barrier(MPI_COMM_WORLD);
#endif

    (void)oracle_calls;

#ifdef GPR_LINALG_SCALAPACK
    MPI_Finalize();
#endif
    const int exit_code = overall_converged ? 0 : 2;
    // All results are computed, written, and the HDF5 file is closed (the
    // H5Dumper in writePathH5 is scope-destroyed); MPI is finalized. The
    // remaining C++ static-destructor phase tears down dlopen'd
    // ScaLAPACK/BLACS, libtorch, and HDF5 global state in an order that aborts
    // (SIGABRT/134) on the distributed build -- a teardown-only failure that
    // does not affect any output. Flush the streams and _Exit with the real
    // code, skipping those destructors, so the process returns the convergence
    // verdict cleanly.
    std::cout.flush();
    std::cerr.flush();
    std::_Exit(exit_code);
#endif  // USE_READCON
}
