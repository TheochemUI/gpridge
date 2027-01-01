// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file GPNEB.h
 * @brief GP-accelerated NEB: AIE and OIE variants.
 *
 * Orchestrates the surrogate loop for NEB path optimization:
 * 1. Evaluate images with oracle (all for AIE, selected for OIE)
 * 2. Train GP on accumulated observations
 * 3. Relax images on GP surface
 * 4. Repeat until convergence
 *
 * Standard / AIE / OIE branches plus a GP-accelerated OIE branch
 * with global L-BFGS inner relaxation, posterior-variance acquisition,
 * and an oracle-eval per outer iter (Garrido Torres / Koistinen
 * style).
 *
 * @see NEBPath, AcquisitionStrategy, GaussianProcessRegression
 */

#ifndef GPR_NEB_GPNEB_H_
#define GPR_NEB_GPNEB_H_

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "AcquisitionStrategy.h"
#include "BandTrace.h"
#include "NEBPath.h"
#include "OuterIterCompositionTrace.h"
#include "Session.h"    // gpr::neb::ActiveLearningSession
#include "gpr/Enums.h"  // gpr::HyperparameterOptimizationMode
#include "gpr/PublicLayout.h"
#include "gpr/auxiliary/ElementPairContactFloor.h"
#include "gpr/auxiliary/InternalCoordinates.h"
#include "gpr/linalg/LinalgThreads.h"
#include "gpr/ml/PhaseTimers.h"
#include "gpr/optimization/HarmonicPrefactor.h"
#include "gpr/optimization/SketchedHessianH0.h"
#include "gpr/optimization/StencilIndex.h"
#include "gpr/optimization/VibrationalStencil.h"
#include "structures/Structures.h"  // gpr::UncertaintyMode

namespace gpr {
class TrustRadius;

namespace neb {

/**
 * @brief NEB evaluation mode.
 */
enum class NEBMode {
    Standard,  // All images evaluated every iteration (no GP)
    AIE,       // All images evaluated on the true potential.
    OIE,       // One Image Evaluated per iteration (GP-accelerated)
    GP_AIE,    // GP inner relaxation, then oracle every interior image.
    GP_OIE,  // GP inner relaxation, then one oracle eval at the selected image.
    GP_LOCAL,  // Band relaxed on a pair-additive spline baseline of the
               // whole system plus a Cartesian GP residual over the atoms
               // that carry the path motion; one image measured per round.
};

/**
 * @brief Oracle function: positions -> (energy, gradient).
 */
using NEBOracle = std::function<std::pair<double, Eigen::VectorXd>(
    const Eigen::VectorXd& positions)>;

/// Whole-band oracle: evaluates every geometry in one call (an AOTI
/// band package runs one graph call per chunk). Same contract per
/// element as ~NEBOracle~; falls back internally when the potential
/// has no batch surface.
using NEBBatchOracle =
    std::function<std::vector<std::pair<double, Eigen::VectorXd>>(
        const std::vector<Eigen::VectorXd>& positions)>;

/**
 * @brief Analytic Hessian-vector product oracle: (positions, direction) ->
 *        H(positions) * direction (d(grad E)/dR * direction).
 *
 * Returns an empty vector when analytic HVP is unavailable on the underlying
 * potential so callers can fall back to finite differences.
 */
using NEBHvpOracle = std::function<Eigen::VectorXd(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& direction)>;

/**
 * @brief Batched analytic Hessian-vector product oracle:
 *        (positions, directions) -> H(positions) * directions.
 *
 * `directions` is `dof x n_dirs` (one Cartesian direction per column) and the
 * returned matrix has the same `dof x n_dirs` shape. Returns an empty matrix
 * when batched analytic HVP is unavailable on the underlying potential so
 * callers can fall back to single-vector HVP or finite differences.
 */
using NEBHvpBatchOracle = std::function<Eigen::MatrixXd(
    const Eigen::VectorXd& positions, const Eigen::MatrixXd& directions)>;

/**
 * @brief Posterior variance estimator for one joint oracle observation.
 *
 * The returned record contains the energy variance and every gradient
 * variance. OIE acquisition projects that complete record onto the quantity
 * resolved by each strategy.
 */
using ObservationVarianceEstimator =
    std::function<ObservationVariance(const Eigen::VectorXd& positions)>;

struct NEBOracleEvaluationContext {
    int image_index = -1;
    bool rejected_position = false;
    bool force_quality = false;
    bool minimum_mode_search = false;
    bool posterior_acquisition = false;
    bool current_chain_certificate = false;
    bool force_stencil = false;
};

struct NEBOracleOptimizationOutcome {
    int image_index = -1;
    double force_before = std::numeric_limits<double>::quiet_NaN();
    double force_after = std::numeric_limits<double>::quiet_NaN();
    bool comparable_true_pes_forces = false;
    bool certified_lower_saddle = false;
    bool converged = false;
};

class OracleForceProgressTracker {
public:
    explicit OracleForceProgressTracker(int n_images);

    [[nodiscard]] std::optional<NEBOracleOptimizationOutcome> observe(
        int image_index, double force_norm);

private:
    std::vector<double> previous_force_norm_;
};

struct NEBOracleSessionCheckpoint {
    EigenMatrix positions;
    int focal_image_index = -1;
};

[[nodiscard]] bool oracleContextRequestsAdaptiveSo3(
    const NEBOracleEvaluationContext& context);

class AdaptiveSo3Policy {
public:
    explicit AdaptiveSo3Policy(bool path_geometry_so3_sensitive);

    [[nodiscard]] bool shouldUse(
        const NEBOracleEvaluationContext& context) const;
    [[nodiscard]] bool shouldUse(const NEBOracleEvaluationContext& context,
                                 double force_noise_rms,
                                 double force_tolerance) const;

    [[nodiscard]] static bool endpointPathHasNearLinearBondedTriplet(
        const Eigen::VectorXd& reactant_positions,
        const Eigen::VectorXd& product_positions,
        const std::vector<int>& atomic_numbers,
        double min_angle_degrees = 165.0);

private:
    bool path_geometry_so3_sensitive_ = false;
};

enum class AdaptiveSo3EvaluationMode {
    Raw,
    ScatterProbe,
    Averaged,
};

/** Convert per-Cartesian-component force RMS to the selected force norm. */
[[nodiscard]] double forceComponentRmsForNorm(
    double component_rms, Eigen::Index degrees_of_freedom,
    ConvergenceNormType norm) noexcept;

/**
 * @brief Run-scoped adaptive SO(3) state.
 *
 * Force-critical contexts request scatter probes while the session uses the
 * raw oracle. A scatter sample above the requested force resolution is
 * adjudicated against comparable exact-force progress on the same image.
 * Raw progress leases the cheap surface; unresolved scatter requests a clean
 * session restart on one orbit-averaged oracle surface.
 */
class AdaptiveSo3SessionPolicy {
public:
    AdaptiveSo3SessionPolicy(bool path_geometry_so3_sensitive,
                             double component_force_tolerance,
                             Eigen::Index degrees_of_freedom,
                             ConvergenceNormType convergence_norm);

    void setEvaluationContext(
        const NEBOracleEvaluationContext& context) noexcept;
    [[nodiscard]] AdaptiveSo3EvaluationMode evaluationMode() const noexcept;
    void observeForceComponentRms(double component_rms) noexcept;
    void observeOptimizationOutcome(
        const NEBOracleOptimizationOutcome& outcome) noexcept;
    [[nodiscard]] bool restartRequested() const noexcept;
    [[nodiscard]] double triggerForceNoise() const noexcept;
    void beginAveragedSession() noexcept;
    [[nodiscard]] bool averagedSession() const noexcept;

private:
    enum class ProgressState {
        Probeable,
        AwaitingOutcome,
        RawLease,
    };

    AdaptiveSo3Policy probe_policy_;
    double component_force_tolerance_ = 0.0;
    Eigen::Index degrees_of_freedom_ = 0;
    ConvergenceNormType convergence_norm_ = ConvergenceNormType::LINF_NORM;
    std::atomic<AdaptiveSo3EvaluationMode> evaluation_mode_{
        AdaptiveSo3EvaluationMode::Raw};
    std::atomic<bool> averaged_session_{false};
    std::atomic<ProgressState> progress_state_{ProgressState::Probeable};
    std::atomic<bool> restart_requested_{false};
    std::atomic<double> trigger_force_noise_{0.0};
    std::atomic<int> current_context_image_{-1};
    std::atomic<int> trigger_image_{-1};
};

struct OracleSessionRestartRequested { };

/// Consecutive band geometries at which the oracle may fail (raise, or
/// return a non-finite energy or force) before the search stops with an
/// error. Each failure is a rejected trial: the image keeps its last
/// measured state, no row is recorded, and the band step shrinks.
inline constexpr int kMaxConsecutiveOracleFailures = 8;

enum class GPNEBConvergenceStatus {
    NotConverged = 0,
    ForceTolerance = 1,
    ModelNoiseFloor = 2,
};

struct OieFixedImageLease {
    int image_index = -1;
    bool retain_climbing_marker = false;
    bool model_growth_required = false;
    /// Keep the leased geometry fixed while ordinary posterior acquisition
    /// gathers information that can change a certified MMF action.
    bool allow_replaceable_acquisition = false;
};

/**
 * @brief Configuration for GP-NEB.
 */
struct GPNEBConfig {
    NEBMode mode = NEBMode::GP_OIE;
    /// Optional whole-batch oracle: when set, the points a rank owns of
    /// every oracle step (band images, stencil displacements, probes)
    /// go through one batched call instead of one oracle call per
    /// point. Not used while ~oracle_evaluation_context~ is set, since
    /// that hook acts per point.
    NEBBatchOracle batch_oracle;
    /// Optional analytic Hessian-vector product oracle: when set and
    /// active, block-Lanczos certification evaluates exact H(x) * v instead
    /// of finite-difference force pairs.
    NEBHvpOracle hvp_oracle;
    /// Optional batched analytic Cartesian Hessian-vector product oracle
    /// (column-wise `dof x n_dirs` directions -> `dof x n_dirs` actions)
    /// for multi-vector block-Lanczos saddle-index certification.
    NEBHvpBatchOracle hvp_batch_oracle;
    /// Optional capability predicate for lazy potentials behind `hvp_oracle`
    /// and `hvp_batch_oracle`. When unset, a non-empty callback is treated
    /// as available.
    std::function<bool()> has_hvp_oracle;
    /// pot::OracleBatchLayout::chunk for every oracle step: 0 shares the
    /// points out one by one and evaluates a rank's points in one call;
    /// K cuts a step into contiguous chunks of K points, so an engine
    /// whose batched forward depends on the batch composition gives the
    /// same values at every rank count.
    Eigen::Index oracle_batch_chunk = 0;
    double conv_tol = 0.05;  // max force convergence
    /// Explicit norm shared by measured forces, surrogate forces and refits.
    /// Omission preserves the physical-atom and whole-band defaults.
    std::optional<ConvergenceNormType> convergence_force_norm;
    // Live RMS uncertainty streams reported by the oracle. Energy noise floors
    // the GP likelihood after conversion to variance. Force noise smears the
    // requested force tolerance in quadrature. The legacy pointer is treated
    // as energy noise for existing callers.
    const double* oracle_energy_noise_rms = nullptr;
    const double* oracle_force_noise_rms = nullptr;
    const double* oracle_noise_rms = nullptr;
    bool* oracle_noise_updates_enabled = nullptr;
    /// Collective callback run after each MPI oracle batch to synchronize
    /// rank-local oracle noise streams into a single global median floor.
    std::function<void()> oracle_noise_sync;
    std::function<void(const NEBOracleEvaluationContext&)>
        oracle_evaluation_context;
    std::function<void(const NEBOracleOptimizationOutcome&)>
        oracle_optimization_outcome;
    // Oracle adapters request a clean training session when their physical
    // surface changes. GPNEB checks this collectively after oracle batches
    // and before retaining the returned observations.
    std::function<bool()> oracle_session_restart_requested;
    // Path checkpoint for a clean oracle-surface transition. The focal image
    // identifies the saddle neighborhood whose force stencil conditions the
    // replacement GP without mixing observations from two oracle surfaces.
    std::function<void(const NEBOracleSessionCheckpoint&)>
        oracle_session_path_checkpoint;
    int max_outer_iter = 200;
    // Interpret max_outer_iter as a budget PER IMAGE rather than per run.
    //
    // The acquisition oracles roughly one image per outer iteration, so
    // covering the band once costs nimages outers. An absolute budget
    // therefore hands a long band less of a chance per image than a short
    // one: at the same number, 18 images get 2.25x less coverage per image
    // than 8, and a configuration tuned at one image count is silently
    // wrong at another. Both Baker boards run so far differ in image count
    // as well as in the thing they meant to vary, so neither is a
    // controlled comparison.
    //
    // Off by default, because it changes what an existing --max-iterations
    // means and every recorded board was run under the absolute reading.
    // --gp-outer-budget-per-image.
    bool outer_budget_per_image = false;

    // Spread factor for the density-free half of the band-resolved test.
    // The band counts as resolved only when its worst image is within this
    // multiple of its typical image, which is a question whose answer does
    // not change with image count -- unlike the absolute variance bar,
    // whose fixed threshold a denser design clears without having learned
    // more. Non-positive disables the companion test and restores the
    // absolute bar alone. --gp-variance-spread-factor.
    double variance_spread_factor = 0.0;
    int max_inner_iter = 100;           // GP inner relaxation iterations
                                        // (legacy AIE branch only)
    double inner_step_size = 0.01;      // steepest descent step on GP surface
    double spring_constant = 5.0;       // = k_max for the energy-
                                        // weighted variable spring
    double spring_constant_min = -1.0;  // k_min for the variable
                                        // spring. Negative => derive
                                        // as 0.1 * spring_constant
                                        // at NEBPath construction.
    bool climbing_image = true;
    // Once climbing-image activates, restrict the convergence
    // criterion to the climbing-image NEB force only. Matches eOn's
    // `climbing_image_converged_only = true` semantics in neb_loose.
    // With this true, AIE/Standard converges in ~half the outer
    // iterations on the Baker reference set (per-cell parity with
    // eOn's NEB-CI). When false, the max NEB force across the entire
    // band must meet conv_tol, which is the academic textbook
    // convergence but ~2x more outer iters than eOn reports.
    bool climbing_image_converged_only = true;
    // An image outside the prediction kernel's support has no posterior
    // there, so it must not move on a GP mean that has reverted to its
    // prior. That is a statement about THAT image. With this true the
    // whole band stops instead, which is only the same thing when no
    // image is left that could move: a fitted ARD length scale sits well
    // below the band's own segment spacing (measured 8.6x below it on
    // baker_15_hocl), so a single blocking image routinely freezes
    // seventeen that are inside support. When false, blocking images are
    // deactivated for the pass and the rest relax; the band still stops
    // outright when EVERY interior image is blocked, since then no
    // relaxation is available and only an oracle at the blocker helps.
    // Length scales are not the knob here: raising them above chain
    // spacing over-smooths and moves the saddle (see the deliberate
    // exclusion documented on lengthscaleProjectionFloor).
    bool kernel_support_freezes_band = true;
    // CI activation requires the live band to pass max(ci_activation_tol,
    // ci_activation_factor * F0) -- the eOn force gate, with the absolute
    // tolerance arm standing alone when F0 (the initial force baseline) is
    // unset -- and an interior energy maximum on the current band (a
    // mountain-pass point). Peak-confidence, triplet-at-current-geometry,
    // and band-variance checks do not gate activation; that rigor lives on
    // the accept path instead (force tolerance, mountain-pass, band-maximum,
    // path ceiling, adjacent-perpendicular MEP certificate).
    // A band whose force is below conv_tol climbs whatever these two say. With
    // both at 0 that is the only start of the climb.
    // Defaults match eOn nebmmf's [Nudged Elastic Band] reference settings:
    // ci_after = 0.5 and ci_after_rel = 0.8.
    double ci_activation_tol = 0.5;
    double ci_activation_factor = 0.8;

    // Uncertainty-convergence threshold as a fraction of the physical GP
    // signal variance (output_scale^2 * magnSigma2). The effective variance
    // cap is unc_convergence times that physical signal when a fitted
    // signal is available, and this raw value for model-free helper calls.
    // A unit output scale leaves the cap at unc_convergence * magnSigma2.
    // GP-OIE uses the corresponding force-posterior ceiling to select which
    // image the climbing-image marker tracks, not to gate activation itself;
    // CI-candidate variance can still request an oracle before activation.
    double unc_convergence = 0.05;

    // Restricted-variance acquisition (qog0). When true, a proposed
    // interior whose reported energy posterior variance exceeds the
    // fitted physical likelihood (or is NaN/+inf) becomes an oracle
    // target. It is not AND-ed into proposalTrustCertified: that wiring
    // deadlocks Baker03 at inner=0 / exit=trust_cert. Default off is
    // byte-identical to the unflagged path.
    bool restricted_variance_acquisition = false;

    int n_atoms = 0;  // for IDPP
    /// Remove whole-molecule translation and rotation from path geometry and
    /// trial steps. This requires an isolated molecule with every atom free;
    /// periodic cells and fixed atoms retain their physical frame. Generic
    /// Cartesian objectives opt in explicitly.
    bool remove_molecular_rigid_motion = false;
    // Atomic numbers of the band's atoms (frame order). They key the
    // per-element-pair contact floor of the band domain (the ZBL prior's
    // repulsion onset); empty falls back to the endpoint scalar bound.
    std::vector<int> atomic_numbers;
    // Atoms of the frame the band does not move (fixed in the .con), as flat
    // positions and atomic numbers. The contact floor holds the moving atoms
    // off them as well as off each other; empty for a band of every atom.
    Eigen::VectorXd frozen_positions;
    std::vector<int> frozen_atomic_numbers;
    bool use_idpp = false;
    bool use_sidpp = true;  // sequential IDPP for initial path
    double sidpp_alpha = 0.33;
    // When use_sidpp is true, swaps the per-image distance-target
    // interpolation from linear (Smidstrup et al., classic IDPP) to
    // inverse-distance (Zhu, Thompson, Martinez 2019 geodesic).
    // Inverse-distance keeps close bonded pairs close for a larger
    // fraction of the chain index; better suited to bond breaking /
    // forming reactions where the linear-distance interpolation
    // overshoots to non-bonded geometries mid-chain.
    bool sidpp_geodesic = false;
    // The band engine's step retraction when the path is geodesic: the
    // per-image internal-coordinate retraction with its Jacobians every
    // inner iteration (true), or the Cartesian step (false). The path
    // construction and its per-outer geodesic reparametrization follow
    // sidpp_geodesic either way. The geodesic path selects the channel:
    // it keeps a breaking and a forming bond partial together, where the
    // linear-distance path breaks one before the other forms and the band
    // relaxes onto separated fragments (Baker 17_claisen: 0.92 eV above
    // the concerted saddle). The inner steps stay Cartesian by default;
    // the retraction is what each inner iteration pays for (17_claisen:
    // 42 s of a 45 s band; 16_oxirane: 12 s per outer at 18 images).
    bool geodesic_retraction = false;
    // Path-union topology. Gabriel is the default open
    // diametric-ball graph. Relative neighborhood (Toussaint 1980) is
    // a strict Gabriel subgraph for A/B; no distance cutoff.
    bool use_relative_neighborhood_graph = false;
    // Fit each image-local joint energy-force GP with a soft heat-kernel
    // covariance derived from the live whole-band path. This is independent
    // of SIDPP path construction and geodesic NEB step retraction. Mutually
    // exclusive with the default molecular manifold tensor
    // (ManifoldEnergyForceKernel on InternalCoordinateChart).
    bool use_geodesic_image_prior = false;
    std::vector<char> moving_atoms;
    // ASE-style 3x3 cell, row-major a, b, c. Zeros keep isolated-molecule
    // Cartesian pair vectors. A nonzero cell wraps InternalCoordinateSet
    // bonds through the LODE minimage mi_* ABI.
    std::array<double, 9> cell{};
    double pair_cutoff = 0.0;
    double pair_cutoff_width = 0.0;
    // Geometric (cubic-potential) NEB spring: F_par = k*(d_n^2 -
    // d_p^2)*tau. Perpendicular spring contribution cancels exactly
    // under transverse perturbations of dense meshes; K_eff = 4 k s
    // auto-softens dense chains. Lets the GP-NEB use significantly
    // more images without the small-spacing + stiff-k explosion.
    bool use_geometric_spring = false;
    /// UA-NEB: remove the tangent component of the band force in the
    /// Sigma^{-1} metric built from the surrogate's per-degree-of-freedom
    /// force variance, rather than the Euclidean one (Yu and Wang,
    /// DOI 10.48550/arxiv.2605.24401). A direction the model has not
    /// resolved then steers the band less than one it has. Off by default:
    /// with it off the projection arithmetic is untouched.
    bool uncertainty_aware_projection = false;
    // Default TPE: scores accuracy deficit (force residual + force UQ) with
    // saddle energy, not IMSPE energy-variance reduction alone (see
    // oie::oieUtility). IMSPE remains available via --acquisition imspe.
    AcquisitionType acquisition = AcquisitionType::TPE;
    // Three-phase dispatch (Phase 1: IMSPE pick; Phase 2: CI image;
    // Phase 3: dimer via outer_iter_hook). When false, falls through
    // to the legacy cascade (variance / force-targeted / rejected-
    // proposal). Kept as an escape hatch until the new path is
    // benchmarked across the full Baker24 sweep.
    bool use_three_phase_picker = true;
    // Exact IMSPE fixed-theta refresh gate. When > 0 and IMSPE picks
    // an ordinary chain image, the GP appends the oracle row and
    // refreshes the posterior at the current hyperparameters when
    // selected IMSPE gain / trace(K_post_chain) is below this
    // dimensionless tolerance. Zero disables the gate.
    double imspe_refit_skip_relative_tol = 0.0;
    // Seed the GP with oracle evaluations at every intermediate image
    // of the initial path before the outer loop starts. Disabled by
    // default: the canonical OIE references (Koistinen 2017/2019,
    // Garrido-Torres 2019) seed only the two endpoints and let the
    // max-variance acquisition sample the interior one image per round,
    // which is the source of the oracle-call saving over AIE. Oracling
    // all n_im-2 intermediates upfront costs an AIE-sized batch before
    // the loop even starts and builds a large gradient-enhanced
    // covariance whose per-outer SCG fit dominates wall time at high
    // image counts (1054-row fit at 36 images). Enable only to
    // reproduce ChemGP's gp_neb_oie path-seeded start.
    bool seed_full_chain = false;
    double ucb_kappa = 1.0;
    /// Acquisition seed offset for independent restarts: added to the
    /// outer counter wherever a deterministic acquisition seed is
    /// derived (TPE round, PS-BAX sampler), so restart k explores a
    /// different deterministic trajectory than restart k-1 while a
    /// single run stays bitwise reproducible.
    int acquisition_seed_offset = 0;
    /// Per-attempt wall budget in seconds. The outer loop exits
    /// honestly (unconverged, verdict printed) when its own elapsed
    /// time exceeds this, so a grinding attempt yields the remaining
    /// budget to the caller's restart loop instead of being killed
    /// verdict-less from outside. Non-positive disables.
    double attempt_wall_seconds = 0.0;
    /// Absolute deadline shared by the driver, nested hyperparameter fits,
    /// surrogate relaxation, certificates, and oracle entry points.
    std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit;
    /// Certificate-driven band refinement (runOCINEBRefined). A converged band
    /// whose CI-adjacent perpendicular true force exceeds
    /// band_certificate_force_scale is under-resolved at the ridge and is
    /// searched again at double the image count, up to band_refinement_max
    /// times. Zero refinements retains plain runOCINEB behaviour. A positive
    /// force scale requests an additional path-force criterion in eV/A;
    /// a non-positive value leaves convergence to the selected CI/path mode.
    int band_refinement_max = 0;
    double band_certificate_force_scale = 0.0;
    /// Optional molecular chart. Cartesian pair descriptors retain their
    /// chemical length scales when no chart is attached.
    bool attach_manifold_chart = false;
    /// Wall budget for the first (coarsest) refinement attempt so a band that
    /// cannot converge at the requested resolution yields to refinement
    /// instead of consuming the whole cell. Non-positive uses
    /// attempt_wall_seconds unchanged.
    double first_attempt_wall_seconds = 0.0;
    int evals_per_iter = 1;    // OIE: images per outer iteration
    bool use_triplet = false;  // evaluate i-1, i, i+1
    unsigned int seed = 42;
    bool verbose = true;
    // Record a per-outer-iteration band trace (energies, posterior energy
    // variance, hyperparameters) into GPNEBResult::band_trace. Off by default;
    // the driver enables it from the unified config Trace.bandHistory field.
    bool record_band_trace = false;
    // With record_band_trace, also query the fitted global GP at every image
    // after each outer iteration (mean, gradient and joint variance): the one
    // part of the trace the loop does not already hold. On by default so a
    // config that asks for the band trace keeps the full record; gprn turns
    // it on only with --trace-band-history.
    bool record_band_trace_snapshot = true;
    // Additionally retain per-(outer,image) geometries in each trace record so
    // the driver can emit con-v2 trace frames. Off by default to bound the
    // result size; enabled together with the con-v2 trace request.
    bool record_band_trace_geometry = false;
    // Record a composition-level per-outer snapshot (oracle target, theta,
    // barrier estimate, which convergence certificates fired, CI index, max
    // oracle force) into GPNEBResult::composition_trace. Off by default; the
    // golden-trace regression harness enables it. Deterministic content only.
    bool record_composition_trace = false;
    // Prefer the global band GP over an ordinary per-image Cartesian GP. An
    // eligible CI image carrying a fixed molecular tangent chart owns MMF so
    // the dimer and its action certificates use the constrained scalar-energy
    // posterior. Set false to prefer an eligible per-image model generally.
    bool dimer_use_global_gp = true;
    /// Select analytic GP curvature independently of the covariance solver.
    /// An unset override retains the solver-based selection.
    std::optional<bool> dimer_analytic_curvature;
    /// True-force secant curvature shared by the NEB, dimer and saddle
    /// handoff. All consumers are disabled by default.
    gpr::optim::SecantHessianConfig secant_hessian;
    bool has_initial_path = false;
    EigenMatrix initial_path;
    /// Spring rest lengths (one per segment of initial_path) a warm-started
    /// band holds for its whole attempt; empty keeps the zero-rest-length
    /// energy-weighted spring.
    std::vector<double> initial_rest_lengths;
    // A fidelity transition can carry a measured saddle neighborhood into a
    // clean session. Outer zero refines this image while its current oracle
    // stencil remains certified, then normal CI reassignment resumes.
    int oracle_transition_focal_image = -1;

    // ---- GP-OIE-specific knobs (mirror gprd CLI surface) ----------------
    //
    // Mirror of the dimer's --uncertainty-mode / --use-psis-laplace /
    // --use-delta-method / --rff-features chain so the gprn driver can
    // exercise the same layered MAP / LAPLACE_SLICE / RFF arms as gprd.
    // Each knob is forwarded one-to-one onto the freshly built
    // GaussianProcessRegression in the GP-OIE branch (see GPNEB.cpp).
    //
    // Each outer iteration trains from the accumulated observations.
    // Long-lived state belongs to the active-learning session, while
    // GP model ownership is scoped by explicit model leases.
    gpr::UncertaintyMode uncertainty_mode = gpr::UncertaintyMode::MAP;
    // Posterior variance the acquisition and certificates consume; Latent is
    // the nugget-free variance every backend agrees on.
    gpr::GaussianProcessRegression::VarianceConvention variance_convention =
        gpr::GaussianProcessRegression::VarianceConvention::Latent;
    bool use_psis_laplace = false;
    bool use_psis_deterministic = true;
    bool use_delta_method = false;
    // Disable output target standardization (raw E/G targets). Paired with the
    // HS-SVD backend (cond=1) to run normalization-free. --gp-no-output-norm.
    bool disable_output_normalization = false;
    // Floor the output standardization scale at the energy the gradient
    // data imply (GaussianProcessRegression::setOutputScaleFloor).
    bool output_scale_floor = false;
    // Residual-GP prior mean: train on E/G minus the ZBL repulsive pair prior
    // and add it back at prediction. The kernel and HS-SVD basis are unchanged.
    bool use_zbl_prior_mean = false;
    // Teng/Bao Morse force-field prior mean. Default off.
    bool use_ff_prior_mean = false;
    /// rgpot potential used as the residual prior mean. Empty selects none.
    std::string prior_mean_potential;
    // Learn the likelihood noise sigma2 as an SCG hyperparameter
    // (Empirical Bayes on the joint [E,F] misfit scale). Honored under
    // the NLML objective; the noise floor still applies after each
    // refit, so learning can only raise the noise above the floor.
    bool learn_likelihood_noise = false;
    /// Student-t degrees of freedom of the robust row model; 0 keeps the
    /// Gaussian likelihood.
    double robust_nu = 0.0;
    /// Stop each hyperparameter fit at the stationarity scale of the auto
    /// skip test (the model turns this on with that mode).
    bool fit_step_stop = true;
    // Virtual derivative observations (Riihimaki-Vehtari conjugate
    // constraints) at internal-trust clip points: when the inner loop
    // breaks on drift, pin the posterior toward the prior mean at the
    // drifted geometry with a conditioning-only observation. Rows never
    // enter hyperparameter fitting and retire when real data arrives
    // nearby. --gp-virtual-obs.
    bool use_virtual_observations = false;
    // Extra noise sigma^2 on virtual rows (raw target units). Soft
    // against the learned data noise so pins bias without forcing
    // interpolation. --gp-virtual-obs-noise.
    double virtual_obs_noise = 0.04;
    // Anchored cumulative drift budget for the inner loop (EMD from
    // the outer-start snapshot plus the cumulative travel cap). Off
    // leaves the kernel-support bound and the per-step certifier as
    // the only inner trust gates. --gp-drift-budget.
    bool use_drift_budget = true;
    // Post-convergence competing-channel survey: surrogate-only NEB
    // relaxations of perturbed initial bands on the final GP, reported
    // as [channel-survey] lines. Zero oracle cost, answer unchanged.
    // --gp-channel-survey.
    bool channel_survey = false;
    // Soft geodesic heat prior over the live band under the classic
    // stack: the session receives the current band as the reference
    // path each outer, and refits evidence-fit the additive amplitude
    // (zero optimum = exact atomistic fallback). Derivations:
    // docs/orgmode/explanation/theory/soft_geodesic_heat_kernel.org.
    // --gp-geodesic-prior.
    bool use_geodesic_prior = false;
    // Adaptive pruning: drop training observations whose exact block
    // downdate moves no band energy by one likelihood sigma. Shrinks
    // every later O(n^3) refit. On by default: an unpruned NEB training
    // set grows without bound and the refit wall grows cubically with it
    // (05_cyclopropyl: 326 observations, 787 s per outer). The dimer
    // path bounds itself through EMD dedup; the band path needs this.
    // --gp-adaptive-prune false restores the unbounded set.
    bool use_adaptive_prune = true;
    // Training-set growth between prune passes, matching the classic
    // refit cadence. --gp-adaptive-prune-growth.
    int adaptive_prune_growth = 5;
    // Hard ceiling on training observations, enforced at prune points by
    // dropping least-influential rows until the count is under it. Zero
    // leaves the set unbounded, which is what it is today: the threshold
    // prune fires only when a row moves the band by less than one
    // likelihood sigma, and across every Baker cell measured that never
    // happens, so no [prune] line is ever emitted while the set climbs
    // past 150. The kernel order is this count times (1 + 3 natoms) and
    // the append is two O(m^3) steps, so an unbounded count makes the run
    // quartic in outer iterations and a bounded one makes it linear.
    // --gp-adaptive-prune-max. Zero leaves the set unbounded, which is the
    // published run: that command passes 128 itself. A positive value is
    // opt-in. Rows within one kernel length of the live band are kept.
    int adaptive_prune_max_observations = 0;
    // Admit an acquisition as a training row only when it is farther from
    // every existing row than the model can resolve,
    // d = l sqrt(noise/signal) / 2, where signal is the physical signal
    // variance. This is what the dimer path already does, and the comment
    // above says in as many words that the band path needs the same.
    //
    // On by default, because it costs no information. Every acquisition
    // reaches the observation archive before any admission decision is
    // taken, pruning never touches the archive, and per-image models
    // re-select archived rows into their neighbourhoods. What this bounds
    // is the ACTIVE set the O(m^3) factorisation runs on, not the record
    // of what was sampled.
    //
    // The rows it declines are the ones closer together than the model can
    // tell apart at the live noise level, so they carry no curvature
    // information and only enlarge the factorisation.
    // --gp-resolution-dedup false restores the unbounded active set.
    bool use_resolution_dedup = true;

    /// Endpoint-exchange symmetry of a degenerate rearrangement: slot a of
    /// the mapped geometry takes atom symmetry_permutation[a]. The orthogonal
    /// map and translation are fitted to the band's own endpoints
    /// (~requireEndpointSymmetry~), which must each land within trust_radius
    /// of the other. Every oracle row then also trains the session at its
    /// symmetry image, an exact second observation for a potential
    /// invariant under relabelling like atoms and rigid (including
    /// improper) motion. Needs a session, mode GP_OIE or GP_AIE, an isolated
    /// molecule and every atom moving. Empty, the default, leaves the training
    /// set untouched. --gp-endpoint-symmetry.
    std::vector<int> symmetry_permutation;

    // Training-set appends between full hyperparameter refits. The refit
    // is 91% of an outer iteration and its cost is cubic in the kernel
    // order, so the cadence is the one speed lever that drops no data:
    // every row stays, theta is simply re-fitted less often.
    //
    // Session defaults this to 5 and nothing ever set it, so it has never
    // been varied. --gp-refit-cadence.
    int refit_training_revisions = 5;
    // Chemistry-constrained factorized hyperparameter refits: pairtype
    // lengthscale ratios fixed from descriptor spreads, global scale +
    // noise + prefactor solved on a handful of eigendecompositions per
    // refit instead of an SCG trajectory. --gp-chem-hyper.
    bool use_chem_factorized_hyper = false;
    // Coherent GP model family. Classic profiles (CHEMGP, GPRD_ZBL) override
    // independent objective/normalization knobs in applyConfigToGP.
    // The hyperparameter solver remains an independent choice.
    // EXTENDED leaves those knobs under their own controls.
    GPModelProfile model_profile = GPModelProfile::EXTENDED;
    bool active_posterior_refits = false;
    bool environment_residuals = false;
    // Descriptor of the environment residual candidate: soap (default) or ace.
    std::string environment_residual_descriptor = "soap";
    // Descriptor chart of the pullback-metric correction kernel: off, soap,
    // ace or morse. With metric_kernel_only it replaces the other candidates.
    std::string metric_kernel = "off";
    bool metric_kernel_only = false;
    // One compact atomic posterior serves every image and retains all rows.
    bool atomic_environments = false;
    // Additive two-body correction candidate of the active refit.
    bool additive_pair_residuals = false;
    // Statistic of the residual energies the GP reverts to off its data.
    PriorMeanStatistic prior_mean_statistic = PriorMeanStatistic::Mean;
    // GP conditioning knobs forwarded onto the GP-OIE GaussianProcessRegression
    // via applyConfigToGP. Each replaces a former getenv toggle (no env vars).
    // use_ls_prior: two-sided chemistry-centred log-Gaussian length-scale prior
    //   (was GPR_LS_PRIOR). principled_nugget: Marchildon-Zingg diagonal nugget
    //   bounding cond(K) <= kappa_max (was GPR_PRINCIPLED_NUGGET). kappa_max:
    //   that cap; 0 (or <=1) selects detail::principledKappaMaxDefault() (was
    //   GPR_KAPPA_MAX).
    // Default ON: Karvonen–Oates (NLML ill-posed on noiseless stationary
    // kernels) + Baker trajectory audit (kappa thrash without prior).
    // Selects the post-convergence index test on the linked librgsaddle.
    // CLI --rgsaddle-library and RGSADDLE_LIBRARY store this selection.
    // An empty string keeps the index test idle. RgsaddleClient::load
    // checks the ABI stamp of the linked library.
    std::string rgsaddle_library;
    /// Refine the converged band maximum with order-1 P-RFO on
    /// the true surface. The linked rgsaddle library runs it.
    bool rgsaddle_refine = false;
    bool use_ls_prior = true;
    /// Opt-in log-normal prior on the positive signal variance
    /// magnSigma2 (PriorLogNormal). Off keeps the half-Student-t
    /// (classic profiles) or half-Cauchy (MAP) magnitude prior.
    /// --gp-lognormal-magn-prior.
    bool use_lognormal_magn_prior = false;
    /// Population prior table (gpr/prior/PopulationPrior.h); empty is none.
    std::string gp_population_prior;
    // Floor the per-pair length-scale seed, MAP anchor, and INLA box at
    // the covalent descriptor scale (see
    // GaussianProcessRegression::setLengthScaleSeedChemicalFloor).
    bool ls_seed_chemical_floor = false;
    // Default ON: Marchildon–Zingg GE-GP conditioning (Baker kappa audit).
    bool principled_nugget = true;
    // Opt-in rigid-motion nullspace deflation for free systems (default off).
    bool use_rigid_null_deflation = false;
    // Refit on every retained row after a failed subset fit; false keeps the
    // subset estimator (GaussianProcessRegression::setSubsetFailureEscalation).
    bool subset_failure_escalation = true;
    // Largest first-step distance of a cold rgmin MAP fit in log-hyperparameter
    // units; 0 leaves the first step to the solver.
    double rgmin_initial_log_move = 1.0;
    // True lowers the opening step of the whole cold session so its first
    // trial moves at most the bound; false caps the first step only.
    bool rgmin_initial_log_move_whole_session = true;
    // Transplant the previous MAP fit's curvature record into the next fit
    // (GaussianProcessRegression::setRgminWarmStart); off opens every fit
    // afresh at the previous optimum.
    bool rgmin_warm_start = false;
    // Hold theta when an append leaves the fit subset as the last converged
    // fit left it (GaussianProcessRegression::setSkipUnchangedSubsetFit).
    bool skip_unchanged_subset_fit = false;
    // Refit on accumulated contradiction evidence of acquired rows rather
    // than on every row whose posterior spread exceeds the tolerance.
    bool evidence_refit_trigger = false;
    double kappa_max = 0.0;
    int rff_features = 0;
    // 0 derives the automatic force tolerance from the gradient noise.
    // Ignored unless rff_features == -1 (automatic selection).
    double rff_force_tol_fraction = 0.0;
    // Hutchinson stochastic-trace probes for the hyperparameter gradient
    // (0 = exact dense-inverse trace). Routed to the GP via applyConfigToGP.
    int hutch_num_probes = 0;
    // HS-SVD eigen-form solver backend (#87).
    bool use_hssvd_solver = true;
    bool use_hssvd_objective_contractions = true;
    // The struct defaults are the gprn CLI defaults: chop at 1e-6 and
    // take the dual route (nobs x nobs instead of N x N). The host
    // eigensolver is Eigen's self-adjoint solver.
    double hssvd_dual_chop_tol = 1e-6;
    int hssvd_dual_randomized_sketch = 0;
    bool hssvd_dual_lapack_rrr = true;
    int hssvd_local_active_set_size = 0;
    int hssvd_local_posterior_active_set_size = 0;
    /// Run the per-image local tier under the classic joint [E,F]
    /// profiles too: each interior image predicts from its own model of
    /// its k nearest rows once it has per_image_min_train of them, and
    /// the single global posterior is promoted to a random-feature
    /// regulariser (prior-mean aware) once every interior image is local.
    /// The exact global model then stops growing with the training set.
    bool local_tier_classic = false;
    int per_image_min_train = 3;
    int per_image_knn = 10;
    int scalapack_block_size = 0;
    int scalapack_nprow = 0;
    // Cancellation-free posterior variance reductions; applied process-wide
    // (see gpr::linalg::configureStablePosteriorVariance).
    bool stable_posterior_variance = false;
    // Scale-free MAP stationarity gate for fixed-theta posterior refresh:
    // skip hyperparameter optimization when ||H^{-1} g_new|| is below this
    // tolerance at the current MAP parameters. Zero disables the gate.
    double theta_shift_skip_tol = 0.0;
    // Use the GP optimizer's displacement tolerance as the fixed-theta
    // stationarity threshold.
    bool theta_shift_skip_auto = false;
    // Solver axis for hyperparameter_mode == RGMIN_OPT. Ignored
    // otherwise. Set from --hyperparameter-mode rgmin:<method>.
    // RGMIN_LBFGS is 3. An int keeps this header free of rgmin.h and
    // keeps the member in builds that do not link rgmin.
    int rgmin_method = 3;
    bool rgmin_method_set = false;
    gpr::HyperparameterOptimizationMode hyperparameter_mode =
        gpr::HyperparameterOptimizationMode::SCG;
    gpr::HyperparameterObjectiveMode hyperparameter_objective =
        gpr::HyperparameterObjectiveMode::NLML;
    /// True when the objective was named on the command line. A model
    /// profile (gprd_zbl, chemgp) carries its own default objective; an
    /// explicit request outranks that default instead of being silently
    /// replaced by it.
    bool hyperparameter_objective_explicit = false;
    // Rows the hyperparameter optimizer fits on (farthest-point subset);
    // 0 = every row. Canonical gprd: 10.
    int gp_fps_history = 10;
    // The anneal stage before the local hyperparameter fit: box-ensemble
    // work units (0 = off), chains, and the fit period.
    bool gp_anneal_stage = false;
    int gp_anneal_budget = 0;
    int gp_anneal_replicas = 4;
    int gp_anneal_every = 0;
    // Posterior variances conditioned on the nearest N training
    // configurations only (0 = the full solve).
    int gp_variance_subset = 0;
    // 0 disables the capped step.
    int max_inner_iter_gp = 0;  // GP-OIE inner relaxation budget. Nonpositive
                                // selects condition-driven stopping; positive
                                // values impose an explicit iteration cap.
    bool oie_fixed_point_measured_step =
        true;  // Query a trust-projected step along the current true NEB
               // force before considering band reparameterization.
    bool oie_fixed_point_reparam =
        true;  // Reparametrize the band once when the OIE outer map reaches a
               // fixed point without a CI certificate and measured-force
               // recovery cannot add information.
    bool oie_hook_reparam =
        true;  // Reparametrize after retained local OIE path motions when the
               // redistributed band already has exact oracle support.
    /// Optional first-order-saddle certificate on the converged climbing image:
    /// the true-PES curvature along the two lowest surrogate modes must satisfy
    /// c1 < 0 <= c2; otherwise the image is displaced along the offending
    /// mode and the band is warm-started again (bounded by 3N attempts).
    bool ci_index_certificate = false;
    /// Optional certificate of a stopped search. With true, a climbing
    /// image whose true force is under tolerance is certified by one
    /// Cartesian stencil, a convergence claim the force did not make is
    /// gated on the vibrational index, and a higher-order point is left
    /// along its extra negative mode. With false the search returns at the
    /// force stop and spends no further evaluation there; the index of the
    /// returned geometry is then a separate validation.
    bool force_stop_certificate = false;
    /// Coordinates the true-oracle Hessian stencils displace. Full measures
    /// every Cartesian coordinate. Vibrational measures only the vibrational
    /// directions; its resolution can call a borderline mode resolved where
    /// Full calls it unresolved.
    gpr::optim::VibrationalStencil vibrational_stencil =
        gpr::optim::VibrationalStencil::Full;
    /// Step of the climbing-image index certificate's central-difference
    /// stencil, the validation stencil's step.
    double ci_stencil_step = gpr::optim::defaultStencilStep();
    /// A later saddle stage owns certification. A force-stopped band
    /// hands the climbing image over and does not buy a Cartesian
    /// stencil: that stencil ends unresolved and the saddle measures
    /// the index at the geometry it reaches. When this is false the
    /// band is the final stage and a higher-order stencil still refuses
    /// the search.
    bool saddle_stage_follows = false;
    /// Require the relaxed segment midpoints to lie below the climbing image.
    /// This additional path-resolution check can purchase oracle observations.
    bool band_midpoint_certificate = false;
    /// A refinement resamples the converged band at the chord-leak
    /// equidistribution (images where the path turns under force) with the
    /// count set by the O(h^2) law, and the refined attempt holds that
    /// spacing through spring rest lengths (initial_rest_lengths) so the
    /// uniform springs cannot spread it out again. A lattice other than
    /// the 25 A vacuum box makes those rest lengths the minimum-image
    /// chords of the resampled path. A vacuum box or a zero cell keeps
    /// the Cartesian chords. A fixed atom is left out of that chord.
    /// A free chord that is not positive drops those rests.
    /// Off: the resampled band relaxes under the plain springs.
    bool hold_refined_spacing = true;
    /// Require the chord leak at the climbing-image neighbours to be within
    /// the force tolerance as well (stricter than the eight-image reference
    /// band, which carries the same leak); the leak is always reported.
    bool band_leak_bound = false;
    /// Re-climb the lowest certified image when the max band force makes
    /// no progress of one force tolerance. The quiet window is the longer
    /// of the ordered image pairs and the polished subspace. On by default
    /// for every band mode.
    bool band_stall = true;
    // -- GP_LOCAL: local Cartesian polish between true-force band steps --
    // Atoms whose endpoint displacement reaches this fraction of the largest
    // endpoint displacement form the polished set.
    double gp_local_fraction = 0.1;
    // Moving atoms within this distance of a selected atom join the set
    // (0 keeps the displacement selection alone).
    double gp_local_radius = 0.0;
    // Retained observations in the local model; older ones leave first.
    int gp_local_window = 16;
    // Largest displacement of a polished image from the band step that
    // preceded the polish, per image, in the local subspace (Angstrom).
    double gp_local_trust = 0.3;
    // Inner quasi-Newton iterations of one polish.
    int gp_local_inner_max = 20;
    // Marginal-likelihood iterations per outer refit (0 keeps the seed).
    int gp_local_refit_iters = 0;
    // Polish exit: local band force below this multiple of conv_tol.
    double gp_local_inner_tol_factor = 0.5;
    // Once the substrate force of a round is under the round tolerance,
    // hold the far atoms still and finish the local atoms on the pairs
    // that touch them alone.
    bool gp_local_phase = true;
    // Rebuild of the residual model on the refitted baseline, with the
    // substrate Hessian, every this many outers (0 never rebuilds).
    int gp_local_refit_every = 4;
    // Standard deviation of the energy and gradient channels.
    double gp_local_noise = 1e-3;
    // Pair-additive baseline: cutoff of the spline radial function in
    // Angstrom (0 disables the baseline) and its knot spacing.
    double gp_local_pair_cutoff = 9.5;
    // 0 derives the spacing from the force tolerance.
    double gp_local_pair_spacing = 0.0;
    // Trust radius of one substrate step in the far subspace (Angstrom).
    double gp_local_far_trust = 0.5;
    // Image displacement that refreshes its substrate Hessian (Angstrom).
    double gp_local_far_refresh = 0.05;
    // Measure every interior image of the seeded band before the first
    // relaxation; false starts from the endpoints alone.
    bool gp_local_initial_sweep = true;
    // Images measured per relaxation round: the worst unmeasured ones.
    int gp_local_batch = 1;
    // Rounds per extra image in the batch (0 keeps the batch fixed), and
    // the largest batch.
    int gp_local_batch_growth = 8;
    int gp_local_batch_max = 3;
    // Bands with at most this many interior images measure all of them
    // each round.
    int gp_local_sweep_images = 0;
    // Scale the local block of the band step by the inverse diagonal of
    // the baseline Hessian.
    bool gp_local_jacobi = false;
    // Neighbour radius that grows the local set after three stalled rounds
    // (0 never grows it).
    double gp_local_grow_radius = 3.0;
    // Halve a band step that raises the largest surrogate force by more
    // than half.
    bool gp_local_safeguard = true;
    // Keep the band quasi-Newton memory across outer iterations until the
    // models are refitted.
    bool gp_local_keep_memory = true;
    // Add the local GP residual on top of the baseline.
    bool gp_local_residual = true;
    // Baseline pairs beyond this distance are summed once per round and
    // held as a linear model (0 evaluates every pair on every step); a
    // positive refresh distance also resums them inside a round once an
    // atom moved that far.
    double gp_local_pair_split = 7.0;
    double gp_local_pair_tail_refresh = 0.0;
    // Substrate-step and local-polish cycles per outer iteration.
    int gp_local_cycles = 2;
    // Measure every image after each polish instead of one image per
    // outer iteration.
    bool gp_local_sweep = false;
    // Internal. A local band that stopped above the tolerance is searched
    // once more with substrate atoms sprung by the pair-model load. Not a
    // user setting: the first search leaves it false.
    bool gp_local_carry_springs = false;
    double lbfgs_max_move = 0.1;  // GP-OIE band L-BFGS max per-atom
                                  // Cartesian displacement, Angstrom.
                                  // Unweighted: not eOn's mass-weighted
                                  // Matter cap. The numeric default
                                  // matches the eOn nebmmf reference
                                  // config [Optimizer] max_move = 0.1.
                                  // eOn's general optimizer default is
                                  // 0.2, but the NEB chain L-BFGS is
                                  // run with a 2x tighter cap because
                                  // single-step Cartesian jumps past
                                  // ~0.1 flip sub-saddle tangents on
                                  // small molecules and trigger
                                  // angle-reset cascades.
                                  // Values >0.2 trigger a one-shot
                                  // warning on the first band step
                                  // (RgLbfgs or InternalLbfgs)
                                  // because the L-BFGS quadratic-model
                                  // trust region rarely holds past that.
    int lbfgs_memory = 20;        // GP-OIE band L-BFGS memory.

    /// Inner-band stepper. Production is RgLbfgs
    /// (dest search_direction + host stepPositions). InternalLbfgs
    /// stays the parity harness. RgFire is rgmin FIRE2 (dest
    /// FIRE search + host stepPositions), eOn's band default, opt-in
    /// on the rgmin seam. Rgsaddle is the linked rgsaddle
    /// BandSession; it does not need rgmin.
    enum class BandEngineKind {
        InternalLbfgs,
        RgLbfgs,
        RgFire,
        Rgsaddle,
        /// rgsaddle's Riemannian trust region on the band (RTR-tCG).
        RgsaddleRtr,
        /// rgsaddle's ODE12r adaptive Euler integrator on the band
        /// (Makri, Ortner, Kermode 2019), Euclidean metric.
        RgsaddleOde12r,
        /// ODE12r with the per-image exponential metric of Packwood
        /// et al. (2016), ODE12r-Exp.
        RgsaddleOde12rExp,
    };

    /// Whether a band engine kind runs on the rgsaddle library.
    static constexpr bool isRgsaddleEngine(BandEngineKind kind) noexcept
    {
        return kind == BandEngineKind::Rgsaddle ||
               kind == BandEngineKind::RgsaddleRtr ||
               kind == BandEngineKind::RgsaddleOde12r ||
               kind == BandEngineKind::RgsaddleOde12rExp;
    }
    BandEngineKind band_engine = BandEngineKind::RgLbfgs;
    double lbfgs_inverse_curvature = 0.01;  // Initial inverse Hessian scale.
    double lbfgs_finite_difference = 1e-6;  // Auto-scale curvature probe.
    bool lbfgs_auto_scale = true;
    bool lbfgs_angle_reset = true;
    bool lbfgs_distance_reset = true;
    /// Residual (eV/A) above which a 1/kappa step undershoots the
    /// Newton step and the curvature cap keeps the configured band
    /// trust. A step of length 1/kappa changes the force by 1 eV/A,
    /// so the default stays within a factor of two of the Newton step.
    static constexpr double kDefaultLbfgsNewtonAgreement = 2.0;
    double lbfgs_newton_agreement = kDefaultLbfgsNewtonAgreement;

    /// Reject a negative or non-finite agreement. Zero is off: the
    /// curvature cap keeps the configured band trust. The value is not
    /// clamped.
    static void requireLbfgsNewtonAgreement(double value)
    {
        if (std::isfinite(value) && value >= 0.0) return;
        throw std::invalid_argument(
            "band.lbfgs.newton_agreement must be finite and non-negative");
    }

    /// Parse --neb-band-engine. Empty selects the production default
    /// (RgLbfgs). Unknown names return false.
    static bool parseBandEngineKind(const std::string& name,
                                    BandEngineKind& out) noexcept
    {
        if (name.empty()) {
            out = BandEngineKind::RgLbfgs;
            return true;
        }
        if (name == "internal-lbfgs") {
            out = BandEngineKind::InternalLbfgs;
            return true;
        }
        if (name == "rg-lbfgs") {
            out = BandEngineKind::RgLbfgs;
            return true;
        }
        if (name == "rg-fire") {
            out = BandEngineKind::RgFire;
            return true;
        }
        if (name == "rg-saddle") {
            out = BandEngineKind::Rgsaddle;
            return true;
        }
        if (name == "rg-saddle-rtr") {
            out = BandEngineKind::RgsaddleRtr;
            return true;
        }
        if (name == "rg-saddle-ode12r") {
            out = BandEngineKind::RgsaddleOde12r;
            return true;
        }
        if (name == "rg-saddle-ode12r-exp") {
            out = BandEngineKind::RgsaddleOde12rExp;
            return true;
        }
        return false;
    }

    // Sketched L-BFGS history sub-sampling. Gower-Richtarik (2015)
    // sketch-and-project view: at each two-loop call, sub-sample
    // m_sketch < memory pairs from the curvature history uniformly at
    // random, build the inverse-Hessian apply from the sketched subset
    // only. Equivalent to a {0,1}-sketch matrix S_k with m_sketch
    // unit-rows selecting which (s_i, y_i) participate.
    //
    // 0 (default) disables sketching and uses the full history (=
    // standard L-BFGS). Values in [1, memory) activate sketching. The
    // RNG is seeded once via lbfgs_sketch_seed.
    //
    // Use case: post-CI-activation runs where the L-BFGS history
    // contains stale pairs from before the gradient field
    // discontinuously changed. Random refresh decontaminates the H
    // approximation probabilistically; cheaper than a full reset.
    int lbfgs_sketch_history = 0;
    uint64_t lbfgs_sketch_seed = 1;
    // Nystrom-sketched chain Hessian for the L-BFGS H0 slot
    // (Frangella-Tropp-Udell SIMAX 2023, doi:10.1137/21M1466244).
    // 0 = scalar gamma * I (legacy). 1 <= k <= chain_dof activates the
    // rank-k Nystrom approximation, rebuilt once per outer iter from
    // k Hessian-vector products computed via FD on the band-force
    // functor; column-distributed across MPI ranks for true strong
    // scaling on the HvP phase. See SketchedHessianH0.h.
    int lbfgs_sketch_h0_rank = 0;
    double lbfgs_sketch_h0_eps = 1e-3;

    // ---- Path reparametrization ----------------------------------
    // Compatibility fields for callers that still populate the legacy
    // periodic / spacing-triggered controls. GP-NEB reparametrizes only
    // after a retained hook motion changes the band geometry; the
    // operation is evaluated in the same active inverse-distance metric
    // as geodesic SIDPP and resets L-BFGS state because curvature pairs
    // are indexed against the replaced parameterization.
    int reparam_period = 0;
    double reparam_tol = -1.0;

    // ---- eOn GP-NEB inner-mode ------------------------------------
    // Match the eOn GPSurrogateJob reference (client/GPSurrogateJob.cpp
    // + client/NudgedElasticBand.cpp:200-423): the inner LBFGS loop
    // runs to NEB-convergence on the current GP with NO per-step
    // variance/trust rejection, and the worst-image picker is plain
    // argmax over per_image_var (no IMSPE/UCB/triplet/CI cascade).
    // Default off so existing callers see no behaviour change; turn
    // on to disable the per-step rejection inside the inner loop and
    // collapse the acquisition picker to max-variance.
    bool eon_inner_mode = false;

    double inner_conv_tol = 0.05;  // GP-OIE inner-loop GP-force tol:
                                   // matches the outer fmax so the
                                   // inner relaxation does not run
                                   // tighter than the outer
                                   // convergence requires.
    double gp_tol_divisor = 10.0;  // GP-OIE adaptive inner tolerance
                                   // divisor near convergence. Far
                                   // from convergence the effective
                                   // divisor relaxes toward 2; the
                                   // fixed inner_conv_tol remains the
                                   // lower bound.

    // Relative CI-residual ratio for the MMF hook trigger
    // (shouldRunOciMmfHookOnCurrentTrueCi): the hook may open when
    // ci_force <= inner_unc_relative * max_band_force while both sit
    // above conv_tol. The inner relaxation itself carries no
    // variance-based halt -- posterior variance says nothing about
    // force-direction error; excursion control is the geometric EMD
    // trust/drift certifier plus the internal step trust.
    // 0 disables the relative trigger term.
    double inner_unc_relative = 0.0;

    // Best-path-restart guard (CatLearn ML-NEB; analog of
    // CatLearn best-path rewind (activelearning.py check_fmax): track the
    // chain at the lowest whole-band max force seen. If a later outer's
    // force is strictly worse than that held best (same observable, no
    // multiplicative threshold), rewind before the next inner relaxation.

    // ---- Warm-start + pruning (mirror AtomicDimer.cpp:1218-1233) ----
    // num_bigiter_initparam: number of outer iters where the GP
    // hyperparameter seeds are re-derived from target and descriptor
    // statistics. After this, setHyperparameters is
    // called with update_*_param=false so SCG warm-starts from the
    // previous fit instead of re-seeding. Without warm-start, every
    // outer iter blows away the previous fit and SCG lands in a
    // different local minimum, producing wildly different GP forces
    // across iters (max_gp_F observed swinging 0.05 -> 173 -> 0.28).
    // Default 1: re-init only at outer=0; warm-start from then on.
    int num_bigiter_initparam = 1;

    DistanceMetricType trust_metric = DistanceMetricType::EMD;
    // The adaptive trust machinery can throttle inner relaxation before the
    // surrogate reaches a useful band optimum. Off by default; the calibrated
    // fixed radius below is the certificate.
    bool use_adaptive_trust = false;
    // Empirical gradient-fidelity radius: strong disagreement at a measured
    // row contracts by 1/4; strong agreement permits expansion by two. The
    // shared trust-region component supplies its numerical floor, and the
    // physical cap is max(trust_adaptive_floor,
    // trust_adaptive_A/sqrt(n_atoms)). The exploration schedule's trust_t_min
    // does not constrain contraction.
    bool rho_trust = false;
    double trust_radius = 0.5;
    double trust_adaptive_A = 1.3;
    double trust_adaptive_floor = 0.25;
    double trust_t_min = 0.15;
    double trust_delta_explore = 0.35;
    int trust_half_life = 50;
    double trust_ratio_at_limit = 0.4;
    // Scale-free trust region (TuRBO/LABCAT fraction-of-spread). When enabled
    // the EMD trust radius is anchored to scalefree_tau * median pairwise EMD
    // spread of the training set, so tau stays a dimensionless O(1) knob that
    // auto-rescales per system. Replaces the former GPR_SCALEFREE_TRUST /
    // GPR_SCALEFREE_TAU env toggles (no env vars).
    //
    // Default OFF: enabling it makes the converged barrier depend on the image
    // count. At high resolution the closely spaced images drive the
    // acquisition/CI into high-variance extrapolation; the surrogate forces
    // blow up (max_gp_F ~ 80, max_var ~ 20) and the climbing image hops between
    // spurious maxima, so 03_h2co converges to 3.112 at 8 images but ~0 at 18.
    // The saddle is a property of the PES, not the discretisation. The
    // validated tracked baseline never enabled this; keep it off until the
    // trust radius is made resolution-invariant.
    bool scalefree_trust = false;
    double scalefree_tau = 0.5;

    // GP-OIE handoff bridge: caller supplies a callback that builds the
    // (parameters, atoms_config) pair the GP needs to .initialize().
    // Kept as a callback rather than holding a copy of those structures
    // so the lightweight GPNEBConfig stays POD-ish; the callback is
    // populated by main_neb.cpp from the loaded .con frame. The GP modes
    // (GP_OIE, GP_AIE) require it and gpNEB throws std::invalid_argument
    // when it is empty; the modes without a GP ignore it.
    std::function<void(gpr::InputParameters&, gpr::AtomsConfiguration&)>
        gp_setup;

    /// Optional joint energy-and-gradient variance estimator for OIE. An
    /// empty callback supplies zero uncertainty; force-based strategies then
    /// reduce to their deterministic force score.
    ObservationVarianceEstimator observation_variance_estimator;

    /// Per-outer-iter hook fired AFTER the climbing-image marker is
    /// (re)assigned. The hook can mutate ~path.image(ci_idx)~ (move
    /// the CI image position to a dimer-refined location, update its
    /// energy and gradient) and append observations to the session.
    /// Setting ~converged~ to true breaks the outer loop.
    ///
    /// The OCINEB controller uses this hook to run short MMF bursts
    /// on the CI image while the NEB outer loop is still iterating,
    /// so the dimer's translated position feeds back into the next
    /// NEB inner relaxation rather than being dropped at the end of
    /// the run.
    using OuterIterHook = std::function<void(
        NEBPath& path, int ci_image_idx, int outer_iter,
        ActiveLearningSession& session, bool& converged, bool trap_detected)>;
    OuterIterHook outer_iter_hook;

    /// Optional feedback fired when an outer hook reports convergence but the
    /// GP-NEB on-path certificate rejects it. OCINEB uses this to back off
    /// deterministic MMF replays until OIE adds information to the surrogate.
    using OuterIterHookReject =
        std::function<void(const NEBPath& path, int ci_image_idx,
                           int outer_iter, ActiveLearningSession& session)>;
    OuterIterHookReject outer_iter_hook_reject;

    /// Optional pre-oracle request for hooks that require a true climbing-image
    /// force before they can run. The callback sees the current GP-relaxed
    /// climbing-image force and returns true only when the hook is eligible to
    /// consume a current true CI oracle.
    using CurrentCiOraclePriority =
        std::function<bool(const NEBPath& path, int ci_image_idx,
                           int outer_iter, double ci_force)>;
    CurrentCiOraclePriority current_ci_oracle_priority;

    /// Optional pre-inner request for OCI handoff controllers. It may bypass
    /// the GP-OIE inner relaxation only when GPNEB has already verified a
    /// current-chain certificate and the caller confirms a quiet handoff state.
    using OieInnerHandoffPriority = std::function<bool(
        const NEBPath& path, int ci_image_idx, int outer_iter, double ci_force,
        double max_chain_energy_variance, double posterior_variance_threshold,
        bool current_chain_certificate, bool planned_current_chain_or_ci,
        const ActiveLearningSession* session)>;
    OieInnerHandoffPriority oie_inner_handoff_priority;

    /// Optional block-coordinate ownership for one interior image during an
    /// OIE inner relaxation. The provider is evaluated once per outer step;
    /// an invalid or endpoint index leaves the full band mobile.
    using OieFixedImage = std::function<int(const NEBPath& path,
                                            int ci_image_idx, int outer_iter)>;
    OieFixedImage oie_fixed_image;

    /// Extended fixed-image ownership for controllers that must preserve the
    /// climbing marker while requesting one posterior-growth acquisition.
    using OieFixedImageLeaseProvider = std::function<OieFixedImageLease(
        const NEBPath& path, int ci_image_idx, int outer_iter)>;
    OieFixedImageLeaseProvider oie_fixed_image_lease;

    /// Null keeps every training decision the engine already makes.
    /// The pointer is not owned. It must outlive the search.
    const policy::TrainingPolicy* training_policy = nullptr;
    /// Label published to the policy. runOCINEB sets OciNeb.
    policy::SearchKind training_search_kind = policy::SearchKind::Neb;

    /// Called after every local-band record with the history inputs and
    /// the live model's retained inputs, both oldest first. Empty skips it.
    std::function<void(const std::vector<Eigen::VectorXd>& history,
                       const std::vector<Eigen::VectorXd>& live)>
        gp_local_row_probe;

    /// gp-state.npz loaded into the session before the search. Empty
    /// leaves the session unseeded. A directory or an output path is
    /// resolved the same way as the driver's --restart flag.
    std::string restart_state_path;
};

namespace detail {

/// Coordinates of the atoms whose endpoint displacement reaches `fraction`
/// of the largest endpoint displacement, grown by every atom within
/// `radius` of a selected one. A periodic `box` measures the displacement
/// and the neighbour distance on the minimum image. Inputs of a length not
/// divisible by three select single coordinates and ignore `box`. No
/// endpoint motion selects every coordinate.
std::vector<Eigen::Index> selectLocalPolishDofs(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    double fraction, double radius,
    const gpr::geometry::PairBox* box = nullptr);

class BandRelaxationEngine;

/// Evaluate one root-selected position once and share its energy and gradient.
/// Every participating rank receives an oracle refusal or session restart.
[[nodiscard]] std::pair<double, Eigen::VectorXd> evaluateOieOraclePosition(
    const Eigen::VectorXd& positions, const NEBOracle& oracle);

[[nodiscard]] OieFixedImageLease resolveOieFixedImageLease(
    const GPNEBConfig& config, const NEBPath& path, int ci_image_idx,
    int outer_iter);

/// Gives a staged adjacent-MEP trial exclusive band ownership over a
/// competing CI-local recovery lease.
[[nodiscard]] OieFixedImageLease arbitrateOieRecoveryBandOwnership(
    OieFixedImageLease local_recovery_lease, int ci_idx,
    int adjacent_recovery_ci_idx, int adjacent_recovery_target_idx);

/// Holds the measured local geometry required by a recovery model-growth
/// lease across whole-band restarts and inner surrogate relaxation.
class OieRecoveryStencilAnchor {
public:
    /// Returns true when the active owner or lease state changes.
    bool update(const NEBPath& path, const OieFixedImageLease& lease);

    /// Replaces the anchored triplet after an exact recovery step commits.
    bool reanchor(const NEBPath& path, const OieFixedImageLease& lease);

    [[nodiscard]] bool active() const noexcept
    {
        return owner_image_ >= 0;
    }
    [[nodiscard]] int ownerImage() const noexcept
    {
        return owner_image_;
    }

    /// Restores the owner triplet and invalidates geometry-dependent values.
    bool restore(NEBPath& path);

    /// Freezes the owner triplet while preserving any stricter existing mask.
    void applyActiveImageMask(std::vector<char>& active_images,
                              int n_images) const;

    /// Drops the anchored triplet; a live lease re-snapshots from the
    /// current path on the next update. Called when a band restore
    /// invalidates the anchored geometry.
    void clear();

private:
    int owner_image_ = -1;
    std::vector<Eigen::VectorXd> positions_;
    bool committed_handoff_pending_ = false;
    bool release_after_restore_ = false;
};

struct OieRecoveryGrowthTrial {
    int image_index = -1;
    std::vector<Eigen::VectorXd> source_stencil_positions;
    Eigen::VectorXd positions;
    double energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd gradient;
    Eigen::VectorXd source_force_vector;
    Eigen::VectorXd trial_force_vector;
    double source_force = std::numeric_limits<double>::infinity();
    double trial_force = std::numeric_limits<double>::infinity();

    [[nodiscard]] bool improvesForce() const noexcept;
};

[[nodiscard]] std::optional<OieRecoveryGrowthTrial> makeOieRecoveryGrowthTrial(
    const NEBPath& path, int image_index, const Eigen::VectorXd& positions,
    double energy, const Eigen::VectorXd& gradient);

bool commitOieRecoveryGrowthTrial(NEBPath& path,
                                  const OieRecoveryGrowthTrial& trial);

/// Record the measured observation of an accepted recovery-growth step as a
/// current-chain row. A row the training set still holds came from the
/// acquisition batch, which archived it and counted the draw: only its
/// certificate is recorded, with or without a policy. Otherwise the row is
/// appended. ~admitted_this_outer_step~ says the batch admitted the row and the
/// outer step's retention then dropped it: it is appended without a second
/// archive entry, and the policy is not asked a second time. A row the batch
/// never admitted is a new oracle result: it is archived and the training set
/// is retained under ~policy~. The session revision is marked so the refit
/// does not ask in place of retention. Returns true when retention changed the
/// training set.
bool admitRecoveryGrowthObservation(
    ActiveLearningSession& session, const policy::TrainingPolicy* policy,
    int image_index, const Eigen::VectorXd& positions, double energy,
    const Eigen::VectorXd& gradient, bool admitted_this_outer_step);

[[nodiscard]] int resolveOieFixedImage(const GPNEBConfig& config,
                                       const NEBPath& path, int ci_image_idx,
                                       int outer_iter);

[[nodiscard]] int resolveOieLocalRecoveryImage(
    int fixed_image, int ci_candidate_idx,
    bool ci_candidate_posterior_confident);

[[nodiscard]] bool oieLocalRecoveryOwnsReplaceableWork(
    int n_images, int local_recovery_image,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current);

[[nodiscard]] bool oieLocalRecoverySuppressesReplaceableWork(
    bool local_recovery_owns_replaceable_work,
    bool allow_replaceable_acquisition = false);

[[nodiscard]] bool shouldAcquireOieOwnerModelGrowth(bool model_growth_required);

[[nodiscard]] int selectOieRecoveryCandidateCertificateImage(
    int n_images, int recovery_owner, bool model_growth_required,
    int candidate_image, bool candidate_handover_certified);

[[nodiscard]] bool shouldDeferOieFixedPointRecovery(
    bool local_recovery_owns_replaceable_work, bool oracle_target_selected);

/// Resolution attempts and MMF grants belong to one set of measured data.
/// Repeated visits to that state retain the cycle detector's history.
struct OieFixedPointHistory {
    std::vector<Eigen::VectorXd> resolutions;
    std::vector<Eigen::VectorXd> mmf_grants;

    void observeTraining(Eigen::Index row_count, std::uint64_t revision);

private:
    Eigen::Index row_count_ = -1;
    std::uint64_t revision_ = 0;
};

[[nodiscard]] bool shouldActivateClimbingImage(const GPNEBConfig& config,
                                               bool ci_active, int outer,
                                               double band_force, double f0,
                                               double ci_candidate_variance);

[[nodiscard]] bool shouldEvaluateClimbingImageCandidate(
    const GPNEBConfig& config, bool ci_active, int outer, double band_force,
    double f0, double ci_candidate_variance,
    std::optional<double> signal_variance);

[[nodiscard]] bool shouldSampleCurrentChainForCiActivation(
    const GPNEBConfig& config, bool ci_active, int outer, double band_force,
    double f0);

struct OieChainCertificateTarget {
    double deficit = 0.0;
    int image_index = -1;
};

[[nodiscard]] OieChainCertificateTarget selectCurrentOieChainCertificateTarget(
    bool saddle_handoff_needs_ci_oracle, int ci_idx,
    bool climbing_image_converged_only, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double force_tolerance, double variance_threshold,
    int adjacent_recovery_target_idx = -1,
    double adjacent_recovery_deficit = 0.0);

/// Image indices whose bond graphs enter the path-union primitive
/// set: endpoints, climbing images, then every current image.
/// Duplicates are dropped; endpoints stay first so a forming or
/// breaking pair at reactant or product cannot leave the set.
[[nodiscard]] std::vector<int> pathAwareTopologyImageIndices(
    const NEBPath& path);

[[nodiscard]] std::shared_ptr<const gpr::geometry::InternalCoordinateSet>
makeMolecularInternalCoordinatesForPath(const NEBPath& path,
                                        const GPNEBConfig& config);

[[nodiscard]] std::shared_ptr<const gpr::geometry::InternalCoordinateSet>
makeGeodesicInternalCoordinatesForPath(const NEBPath& path,
                                       const GPNEBConfig& config);

/// Anchor a nonredundant tangent chart at one image geometry. A null
/// internals pointer, a non-finite geometry, or a rank-0 SVD returns
/// an empty chart so the caller can leave Sexpat Cartesian.
[[nodiscard]] std::shared_ptr<const gpr::geometry::InternalCoordinateChart>
makeImageInternalCoordinateChart(
    std::shared_ptr<const gpr::geometry::InternalCoordinateSet> internals,
    const Eigen::VectorXd& positions);

/// Pull image ~i~'s joint energy-force GP onto the molecular tangent
/// chart. Reuses a live chart whose internals pointer and anchor match.
/// A missing or invalid chart clears any stale manifold dispatch.
bool attachImageManifoldChart(
    ActiveLearningSession& session, int i,
    const std::shared_ptr<const gpr::geometry::InternalCoordinateSet>&
        internals,
    const Eigen::VectorXd& positions);

/// Pull the campaign GLOBAL Sexpat onto the molecular tangent chart.
/// Reuses a live chart whose internals pointer and anchor match. A
/// missing or invalid chart clears any stale global manifold dispatch.
bool attachGlobalManifoldChart(
    ActiveLearningSession& session,
    const std::shared_ptr<const gpr::geometry::InternalCoordinateSet>&
        internals,
    const Eigen::VectorXd& positions);

/// Same dispatch for a session-less GP-OIE run that owns only the stack
/// Sexpat. Training observations rematerialize the posterior when present.
bool attachGlobalManifoldChart(
    gpr::GaussianProcessRegression& gp, const gpr::Observation* training_obs,
    const std::shared_ptr<const gpr::geometry::InternalCoordinateSet>&
        internals,
    const Eigen::VectorXd& positions);

/// CHEMGP / GPRD_ZBL production path: put the campaign global Sexpat
/// on the molecular chart when internals exist. Leaves Cartesian Sexpat
/// when the topology is missing. Does not enable the geodesic image prior.
void attachClassicGlobalManifoldChart(const GPNEBConfig& config,
                                      const NEBPath& path,
                                      ActiveLearningSession* session,
                                      gpr::GaussianProcessRegression& gp,
                                      const gpr::Observation& training_obs);

[[nodiscard]] int selectCurrentChainPriorityForOieOracle(
    bool ci_active, int ci_idx, bool ci_activation_needs_oracle,
    int ci_candidate_idx, double ci_certificate_deficit,
    double chain_certificate_deficit,
    bool saddle_handoff_needs_ci_oracle = false,
    bool ci_candidate_handover_needs_oracle = false,
    bool ci_convergence_needs_oracle = false, int chain_certificate_idx = -1,
    bool accepted_drift_pending = false);

[[nodiscard]] double oieSaddleCertificateDeficit(
    int saddle_candidate_idx, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance, double conv_tol,
    double variance_threshold);

[[nodiscard]] double oieSaddleForceConfirmationDeficit(int saddle_candidate_idx,
                                                       const NEBPath& path,
                                                       double conv_tol);

[[nodiscard]] bool shouldRequestOieSaddleForceConfirmation(
    double predicted_force, double convergence_force_tolerance);

/// Lower confidence bound on the climbing image's force magnitude,
/// used to ask whether its convergence is plausible under the
/// posterior rather than asserted by the posterior mean. Returns the
/// mean unchanged when no usable variance or kappa is supplied.
[[nodiscard]] double oieSaddleForceLowerConfidenceBound(
    double predicted_force, double gradient_variance_trace, double kappa);

[[nodiscard]] double oieSaddleNeighborhoodCertificateDeficit(
    int saddle_center_idx, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance, double conv_tol,
    double variance_threshold);

[[nodiscard]] bool shouldExpandOciHandoffStencil(
    bool ci_active, bool saddle_handoff_needs_ci_oracle,
    double local_certificate_deficit);

[[nodiscard]] std::vector<int> selectOciHandoffStencilOracleTargets(
    int ci_idx, int n_images, const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current);

[[nodiscard]] std::vector<int> selectOciHandoffCertificateOracleTargets(
    int ci_idx, const NEBPath& path, const ActiveLearningSession& session);

[[nodiscard]] std::vector<int> selectOieActivationTripletOracleTargets(
    int ci_candidate_idx, int n_images,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current,
    const std::vector<double>& posterior_energy_variance);

[[nodiscard]] double oieCurrentTrueForceCertificate(
    const NEBPath& path, const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current);

struct OieBandForceSummary {
    double max_neb_force = 0.0;
    double max_measured_neb_force = std::numeric_limits<double>::quiet_NaN();
    int measured_images = 0;
    int interior_images = 0;
};

/// Force diagnostics use current image provenance and exclude fixed endpoints.
[[nodiscard]] OieBandForceSummary summarizeOieBandForces(const NEBPath& path);

[[nodiscard]] bool shouldRetainOieRestartSnapshot(
    bool ci_active, const char* inner_exit, int accepted_inner_steps,
    double relaxed_gp_force, bool measured_reparam_restart_protected = false);

[[nodiscard]] bool shouldProtectMeasuredProposalRestart(
    bool candidate_applied, bool improved_before_refit,
    bool improved_after_refit) noexcept;

[[nodiscard]] bool shouldScheduleOiePathMotionReparam(const GPNEBConfig& config,
                                                      bool path_moved);
[[nodiscard]] bool shouldScheduleOieHookReparam(const GPNEBConfig& config,
                                                bool hook_moved_chain);
[[nodiscard]] bool shouldQueueOieHookReparamCandidate(
    bool proposal_moves_band, bool all_candidate_images_observed) noexcept;

[[nodiscard]] bool gpInnerIterationAllowed(int inner_iteration,
                                           int configured_limit);

[[nodiscard]] bool oieAttemptWallBudgetExhausted(
    double elapsed_seconds, double longest_outer_seconds,
    double budget_seconds) noexcept;

[[nodiscard]] bool shouldStopOieInnerAtCoordinateResolution(
    const Eigen::VectorXd& accepted_positions,
    const Eigen::VectorXd& proposed_positions) noexcept;

struct OieInnerHandoffPrecheck {
    bool handoff_data_ready = false;
    bool current_chain_certificate = false;
    bool current_saddle_stencil_certificate = false;
    bool soft_quiet_blocked_after_reject = false;
    bool trusted_recovery_active = false;
    bool trusted_retry_progress_pending = false;
    bool oie_quiet_handoff_stalled = false;
    bool rejected_seed_replay = false;
    bool planned_current_chain_or_ci = false;
    double ci_force = std::numeric_limits<double>::quiet_NaN();
    double handoff_force_threshold = std::numeric_limits<double>::quiet_NaN();
};

[[nodiscard]] bool shouldBypassOieInnerForHandoff(
    const OieInnerHandoffPrecheck& state, int accepted_inner_steps);

struct OieLowerBarrierEvidence {
    bool true_pes_local_max = false;
    bool adjacent_mep_checked = false;
    bool adjacent_mep = false;
    bool second_order = false;

    [[nodiscard]] bool independentlyCertified() const noexcept
    {
        return second_order ||
               (true_pes_local_max && adjacent_mep_checked && adjacent_mep);
    }
};

enum class OieLowerBarrierAction {
    KeepCurrent,
    CompleteCurrentCertificate,
    RestoreCertifiedBest,
};

[[nodiscard]] const char* oieLowerBarrierActionName(
    OieLowerBarrierAction action) noexcept;

/// Continuation learns from measured climbing forces in its active phase.
/// NaN marks a missing measurement; surrogate forces carry no reward.
[[nodiscard]] double oieContinuationMerit(bool ci_active,
                                          bool climbing_image_converged_only,
                                          const NEBPath& path);

/// Reward of a restore-or-continue decision: the relative improvement of the
/// best merit measured before the decision. The retained climb holds that
/// best merit, so a restore returns the merit to it and earns zero unless the
/// search then measures a lower one; a decrease from a merit above the best
/// is not an improvement for either arm. NaN when the reference is not a
/// positive finite merit or the current force is negative or nonfinite.
[[nodiscard]] double oieContinuationReward(double best_merit_at_pull,
                                           double merit_now) noexcept;

struct OieContinuationArm {
    int pulls = 0;
    double reward_sum = 0.0;
    double reward_sum_sq = 0.0;
};

/// Draw from a uniform Beta prior updated with fractional rewards in [0, 1].
/// The two Gamma variates are independent and consumed in a fixed order.
[[nodiscard]] double sampleOieContinuationReward(const OieContinuationArm& arm,
                                                 std::mt19937_64& rng);

/// A decision stays pending until its measured climbing force is available.
class OieContinuationRewards {
public:
    [[nodiscard]] bool pending() const noexcept
    {
        return selected_ >= 0;
    }
    [[nodiscard]] const OieContinuationArm& arm(bool restore) const noexcept
    {
        return restore ? restore_ : continue_;
    }
    [[nodiscard]] bool begin(bool restore, double measured_merit) noexcept;
    void observe(double measured_merit) noexcept;

private:
    OieContinuationArm continue_, restore_;
    int selected_ = -1;
    double best_ = std::numeric_limits<double>::infinity();
    double reference_ = std::numeric_limits<double>::quiet_NaN();
};

/// Resolve a lower current barrier against a retained true-PES climb. A local
/// maximum receives its adjacent MEP check before restoration; a completed MEP
/// or second-order saddle certificate makes the lower branch authoritative.
/// posterior_spread is the posterior standard deviation of the band's
/// energies. A current barrier above the best measured climb by more than
/// sqrt(2) spreads carries more than one nat of evidence against the band
/// the surrogate relaxed into (07_dacp2: 6.4 eV against a measured 0.9 eV
/// climb at a spread of 1.3 eV after a 512-step surrogate relaxation);
/// that band is restored to the best measured one. NaN disables the test.
[[nodiscard]] OieLowerBarrierAction selectOieLowerBarrierAction(
    bool have_best_climb_positions, int best_climb_ci_idx,
    double best_climb_barrier, double best_climb_force, double current_barrier,
    const OieLowerBarrierEvidence& current_evidence,
    double posterior_spread = std::numeric_limits<double>::quiet_NaN());

/// CI-only acceptance requires a measured saddle and its physical force.
/// Neighbour-force and retained-path merits do not enter this phase's stop.
[[nodiscard]] bool shouldAcceptOieCiOnlyConvergence(
    bool pending_band_action_active, bool ci_active,
    bool climbing_image_converged_only, bool ci_force_is_measured,
    bool saddle_energy_ok, bool below_path_ceiling, double ci_force,
    double model_noise_tol);

/// True when a stored certified-climb geometry is the best seed for the next
/// outer. A finite lower-force latest restart path takes priority because it
/// is the active trust-bounded climb branch. A finite lower-barrier latest
/// branch at another climbing marker also takes priority because it represents
/// the active saddle branch. When a bounded stall budget is supplied and
/// exhausted without improving the stored climb merit, restoration yields to
/// the live walk so the band cannot cycle on a stalled shoulder.
[[nodiscard]] bool shouldUseOieBestClimbRestart(
    bool ci_active, bool have_best_climb_positions, double best_climb_force,
    double latest_restart_force = std::numeric_limits<double>::infinity(),
    int best_climb_ci_idx = -1,
    double best_climb_barrier = std::numeric_limits<double>::infinity(),
    int latest_climb_ci_idx = -1,
    double latest_climb_barrier = std::numeric_limits<double>::infinity(),
    int best_climb_stalled_restores = 0,
    int max_best_climb_stalled_restores = 0);

[[nodiscard]] bool shouldPreferLatestOieClimbRestart(
    bool ci_active, bool have_latest_climb_positions,
    bool latest_climb_from_drift);

enum class OieRelaxationRestartSource {
    CurrentPath,
    BestPath,
    LatestEqual,
    LatestClimb,
    BestClimb,
};

/// Select exactly one relaxation-start geometry. The current accepted band is
/// the default; retained climb/path snapshots replace it only when their
/// explicit selection predicates hold. A frozen sweep keeps its current
/// geometry so accumulated true-PES certificates remain valid.
[[nodiscard]] OieRelaxationRestartSource selectOieRelaxationRestartSource(
    bool frozen_sweep, bool use_best_climb, bool use_best_path,
    bool use_latest_climb, bool use_latest_equal);

[[nodiscard]] double oieRestartReferenceForce(bool ci_active,
                                              bool have_best_climb_positions,
                                              double best_path_force,
                                              double best_climb_force);

[[nodiscard]] bool shouldRetainOieHookRestartSnapshot(bool ci_active,
                                                      bool hook_ran,
                                                      bool hook_converged);

[[nodiscard]] bool shouldPromoteOieHookRestartSnapshot(
    bool hook_ran, bool hook_converged, bool hook_left_chain_moved);

/// Restore pre-hook geometry when MMF claimed convergence but the hook did
/// not satisfy the full on-path convergence certificate.
[[nodiscard]] bool shouldRestoreRejectedOieHookConvergence(bool hook_converged,
                                                           bool hook_certified);

[[nodiscard]] bool shouldRetainRejectedOieHookSaddleForRethread(
    bool hook_converged, bool hook_certified, bool saddle_energy_ok,
    bool adjacent_mep_ok);

[[nodiscard]] bool shouldSkipOieInnerAfterRejectedHookConvergence(
    bool hook_converged, bool hook_certified);

[[nodiscard]] bool shouldSkipOieInnerAfterRejectedHookAttempt(
    bool hook_ran, bool hook_added_training, bool hook_converged,
    bool hook_certified, bool hook_moved_chain);

[[nodiscard]] bool shouldRetainOieBestClimbSnapshot(
    bool ci_active, double candidate_force, double best_climb_force,
    bool true_saddle_energy_certificate,
    double candidate_barrier = std::numeric_limits<double>::infinity(),
    double best_climb_barrier = std::numeric_limits<double>::infinity());

[[nodiscard]] bool isOieCurrentCiForceAnchor(bool ci_active,
                                             bool oracle_updates_current_path,
                                             int oracle_idx, int ci_idx,
                                             int max_force_idx);

[[nodiscard]] double oieClimbMeritForce(
    bool ci_active, bool oracle_updates_current_path, int oracle_idx,
    int ci_idx, double ci_force, double whole_band_force,
    int whole_band_force_idx, bool convergence_uses_ci_only);

[[nodiscard]] bool shouldUseCiOnlyClimbMerit(bool mmf_handoff_snapshot,
                                             bool convergence_uses_ci_only);

[[nodiscard]] bool isTruePesSaddleEnergyCandidate(double saddle_energy,
                                                  double reactant_energy,
                                                  double product_energy);

/// True when a measured image can be the saddle of the band: it lies at least
/// as high as both endpoints, it does not rest in the well of one of them,
/// and no measured image refutes that it is the maximum of the band.
/// ~force_quiet_tol~: an evaluated interior image only counts as a
/// band-maximum counterexample when its maximum atomic force is at or
/// below this tolerance. The full Euclidean norm of the stored gradient
/// is not the comparison. A non-stationary point's energy is an upper
/// bound on the MEP nearby and refutes nothing.
[[nodiscard]] bool hasTruePesSaddleEnergyCertificate(
    const NEBPath& path, int saddle_index, double force_quiet_tol,
    bool force_quiet_adjacent = false);

/// True when a band can be taken up again from a climbing image: like
/// hasTruePesSaddleEnergyCertificate, but an image on the flank of the
/// barrier counts as well. From there the slope leads down to an endpoint,
/// and the force takes the image up. No search stops on this answer.
[[nodiscard]] bool climbsTowardTruePesSaddle(const NEBPath& path,
                                             int climbing_index,
                                             double force_quiet_tol);

/// MEP certificate over available exact CI-adjacent gradients. Callers that
/// require an exhaustive certificate fill the adjacent stencil first;
/// missing gradients provide no refuting evidence here. The value is
/// NEBPath::forceMagnitude of the perpendicular true force: the maximum
/// atomic force when the coordinates are atomic, and the Euclidean norm
/// otherwise, the same norm as the climbing-image saddle force.
[[nodiscard]] double ciPerpendicularForceResidual(const NEBPath& path,
                                                  int image_idx);

[[nodiscard]] Eigen::VectorXd ciPerpendicularForceVector(const NEBPath& path,
                                                         int image_idx);

/// True-PES path certificate on a returned band: the climbing image's two
/// interior neighbours each carry a perpendicular true force below
/// band_force_scale. Read off the stored gradients, not Image::evaluated,
/// which the inner relaxation clears. A quiet climbing image is the saddle ON
/// the minimum energy path only when the band runs through it; measured over
/// the Baker board this separates every on-reference saddle (worst neighbour
/// <= 0.775 eV/A) from every off-minimum-energy-path one (>= 1.7).
/// Perpendicular-force leak of a force parallel to the true path tangent when
/// it is projected with the chord tangent at @p image_idx, expressed through
/// its measured along-chord component: abs(F_along) tan(phi/2), with phi the
/// turning angle between the two chords meeting there. A lattice other
/// than the 25 A vacuum box makes these inter-image chords use the
/// minimum image on the periodic axes. A zero cell keeps the Cartesian
/// difference. Derived, not tuned
/// (scripts/derive_chord_tangent_bound.py).
[[nodiscard]] double chordTangentPerpendicularLeak(const NEBPath& path,
                                                   int image_idx,
                                                   double tangential_force);

/// Constant-free band-resolution certificate. Both neighbours of the
/// climbing image carry a chord-perpendicular true force, in the same
/// norm the search stops on, no larger than the chord-discretization
/// leak in that norm plus the convergence tolerance. The leak is
/// tan(phi/2) times the along-chord force: a force parallel to the true
/// tangent projects onto the chord as cos(phi/2) along and sin(phi/2)
/// across. Replaces the measured band_certificate_force_scale tier when
/// that scale is non-positive.
/// @p bound_leak adds the condition leak <= force_tol at both neighbours:
/// stricter than the reference CI-NEB, whose eight-image band carries the
/// same leak, so it is off unless asked for (--band-leak-bound).
[[nodiscard]] bool bandDiscretizationCertificateHolds(const NEBPath& path,
                                                      double force_tol,
                                                      bool bound_leak = false);

/// The quantities behind bandDiscretizationCertificateHolds, for reporting.
/// leak_max and residual_max belong to the same neighbour: the one whose
/// unexplained perpendicular force (residual - leak) is larger. The leak
/// is abs(F_along) tan(phi/2) on the band tangent, so it scales with the
/// slope left at that neighbour when the climb stops; the decision is
/// residual - leak against the tolerance, not the leak against it.
struct BandDiscretizationCertificate {
    bool evaluated = false;  ///< a climbing image with two neighbours existed
    bool holds = false;
    double leak_max = 0.0;
    double residual_max = 0.0;
    int worst_image = -1;
};
[[nodiscard]] BandDiscretizationCertificate bandDiscretizationCertificateReport(
    const NEBPath& path, double force_tol, bool bound_leak = false);

[[nodiscard]] bool bandPathCertificateHolds(const NEBPath& path,
                                            double band_force_scale);

/// Spring rest lengths that equidistribute the chord-tangent leak. At image
/// j the leak is abs(F_along) tan(phi_j/2) at the current spacing h_j, i.e.
/// (1/2) m_j h_j with the monitor m_j = 2 leak_j / h_j (force times path
/// curvature); a segment's monitor is the larger of its two images' and the
/// rest lengths are proportional to 1/M_i with the total path length kept,
/// so every segment carries the same leak. A segment whose monitor is below
/// 2 force_tol / L already satisfies the leak bound at the whole path length,
/// so the monitor is floored there (derived, not tuned). A lattice other
/// than the 25 A vacuum box makes these segment lengths use the minimum
/// image on the periodic axes. A zero cell keeps the Cartesian
/// difference. Returns an empty vector when the band has no usable
/// gradients.
[[nodiscard]] std::vector<double> chordLeakSpringRestLengths(
    const NEBPath& path, double force_tol);

/// Resample the band's polyline to @p n_images_total images (endpoints
/// kept) so that each coarse segment receives new images in proportion to
/// its rest length: the cumulative rest-length fraction is interpolated
/// linearly in the image index. A lattice other than the 25 A vacuum box
/// makes this arc-length resampling use the minimum image on the periodic
/// axes. A zero cell keeps the Cartesian difference. With empty
/// @p rest_lengths the spacing is equal arc length. Used to warm-start a
/// refined band from its converged coarse parent.
[[nodiscard]] EigenMatrix resamplePathByRestLengths(
    const NEBPath& path, int n_images_total,
    const std::vector<double>& rest_lengths);

/// Local h-refinement at the ridge: insert the midpoint of the two segments
/// adjacent to the highest-energy image (the images the certificate reads)
/// and return the new positions, @p rest_lengths receiving the chord lengths
/// of the new polyline so springs with those rest lengths hold the refined
/// spacing. A lattice other than the 25 A vacuum box makes these chords
/// use the minimum image on the periodic axes. A zero cell keeps the
/// Cartesian difference. A fixed atom is left out of that chord.
/// The leak at the climbing-image neighbours is
/// O(h^2) next to the saddle, so one insertion quarters it. Returns an
/// empty matrix when the band has no interior climbing image.
[[nodiscard]] EigenMatrix insertMidpointsAroundClimbingImage(
    const NEBPath& path, std::vector<double>* rest_lengths,
    int subdivisions = 1);

/// Number of subdivisions of each ridge segment that brings a chord leak
/// down to the tolerance in one refinement: the leak next to the saddle is
/// O(h^2), so a leak of `leak` at spacing h needs spacing h / sqrt(leak/tol),
/// i.e. ceil(sqrt(leak / tol)) pieces per segment (at least one, at most
/// eight so a spike of any size adds a bounded number of images).
[[nodiscard]] int ridgeSubdivisionsForLeak(double leak, double force_tol);

[[nodiscard]] int selectLargestFailingCiAdjacentPerpendicularForce(
    const NEBPath& path, int ci_idx, double force_tol);

/// Largest failing perpendicular residual over every interior image except
/// the climbing image: the search set of the band-wide accept certificate.
[[nodiscard]] int selectLargestFailingBandPerpendicularForce(
    const NEBPath& path, int ci_idx, double force_tol);

/// Recovery target for the MEP trial machinery. Searches the whole interior
/// band (the accept certificate's set), so any certificate-blocking image is
/// serviceable, with CI-adjacent images the common case.
[[nodiscard]] int selectOieAdjacentMepRecoveryTarget(
    bool ci_active, bool local_recovery_owner, const NEBPath& path, int ci_idx,
    double energy_force_tol, double mep_force_tol);

[[nodiscard]] bool ciAdjacentPerpendicularForceConverged(const NEBPath& path,
                                                         int ci_idx,
                                                         double conv_tol);

/// Whole-band MEP certificate: every interior image holds true-PES data
/// and its perpendicular force residual sits under force_tol (the
/// reference CI-NEB convergence criterion).
[[nodiscard]] bool bandPerpendicularForceConverged(const NEBPath& path,
                                                   double force_tol);

[[nodiscard]] bool hasOieHookConvergenceCertificate(const NEBPath& path,
                                                    int saddle_index,
                                                    double energy_force_tol,
                                                    double mep_force_tol,
                                                    bool climbing_only = false);

[[nodiscard]] std::string oieHookConvergenceRejectionDiagnostic(
    const NEBPath& path, int saddle_index, double energy_force_tol,
    double mep_force_tol, bool climbing_only = false);

[[nodiscard]] bool shouldAcceptOieHookConvergence(
    bool hook_converged, const NEBPath& path, int saddle_index,
    double energy_force_tol, double mep_force_tol, bool climbing_only = false);

[[nodiscard]] bool oieHookChemistryQuietAtTolerance(bool hook_converged,
                                                    bool saddle_energy_ok,
                                                    double ci_force,
                                                    double effective_force_tol);

class GlobalLBFGSOptimizer;

struct OieClimbingImageMarkerRefreshState {
    int previous_ci_idx = -1;
    int current_ci_idx = -1;
    bool changed = false;
};

/// Confidence, in posterior standard deviations of the energy
/// difference, that a rival must reach to take the climbing marker.
void setClimbingImageReassignConfidence(double confidence,
                                        double energy_noise_sigma) noexcept;

void refreshOieClimbingImageMarker(bool ci_active, NEBPath& path);

void refreshOieClimbingImageMarker(
    bool ci_active, NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width);

void refreshOieClimbingImageMarker(
    bool ci_active, NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling);

void refreshOieClimbingImageMarkerFromPosteriorCandidate(
    bool ci_active, NEBPath& path, int posterior_candidate_idx,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling, int previous_ci_idx = -1);

[[nodiscard]] OieClimbingImageMarkerRefreshState
refreshOieClimbingImageMarkerAndResetHistory(bool ci_active, NEBPath& path,
                                             BandRelaxationEngine& optimizer);

[[nodiscard]] OieClimbingImageMarkerRefreshState
refreshOieClimbingImageMarkerAndResetHistory(bool ci_active, NEBPath& path,
                                             BandRelaxationEngine& optimizer,
                                             int protected_ci_idx);

/// Saddle-bracket eligibility for the best-path restart snapshot: evaluated
/// interior TRUE energies must place a maximum above both endpoints (force
/// alone favours minima, so a valley-sagged band would otherwise become the
/// permanent restart anchor). At least one evaluated interior image required.
[[nodiscard]] bool bandBracketsSaddle(const NEBPath& path);

[[nodiscard]] int activeClimbingMarkerIndex(const NEBPath& path);

/// Bead the climbing-image stop names.
///
/// The installed marker is the image whose parallel force is inverted.
/// A step can move the energy maximum onto a neighbour while that
/// marker is unchanged. With no marker, the highest-energy image
/// remains the candidate.
[[nodiscard]] inline int climbingStopImage(const NEBPath& path)
{
    const int climbing = activeClimbingMarkerIndex(path);
    if (climbing > 0 && climbing < path.numImages() - 1) return climbing;
    return path.highestEnergyImageIndex();
}

[[nodiscard]] int selectOieClimbingImageIndex(bool ci_active,
                                              const NEBPath& path);

[[nodiscard]] int selectOieClimbingImageIndex(
    bool ci_active, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width);

[[nodiscard]] int selectOieClimbingImageIndex(
    bool ci_active, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling);

[[nodiscard]] bool restoreOiePathPositions(
    NEBPath& path, const std::vector<Eigen::VectorXd>& positions,
    bool preserve_climbing_marker);

/// Restore a band and the true-PES measurement at its retained climb.
/// Invalid snapshots leave the path unchanged.
[[nodiscard]] bool restoreOieMeasuredClimb(
    NEBPath& path, const std::vector<Eigen::VectorXd>& positions,
    int climbing_index, double energy, const Eigen::VectorXd& gradient);

[[nodiscard]] double effectivePosteriorVarianceThreshold(
    const GPNEBConfig& config, std::optional<double> signal_variance);

[[nodiscard]] double updateInitialForceBaseline(double current_baseline,
                                                double oracle_force,
                                                bool ci_active);

[[nodiscard]] double oieActivationOracleForce(
    bool oracle_updates_current_path, double oracle_target_force,
    bool current_ci_oracle_updates_path, double current_ci_oracle_force);

[[nodiscard]] bool posteriorVarianceExceedsTolerance(double max_variance,
                                                     double threshold);

[[nodiscard]] bool posteriorVarianceConverged(double max_variance,
                                              double threshold);

struct OieBandPosteriorReadiness {
    bool energy_resolved = true;
    bool force_resolved = true;
    int acquisition_image = -1;
    double max_energy_ratio = 0.0;
    double max_force_ratio = 0.0;
    std::vector<double> per_image_deficit;

    [[nodiscard]] bool resolved() const noexcept
    {
        return energy_resolved && force_resolved;
    }
};

/// Select the current-chain image that must be measured after a GP band step.
/// A resolved joint posterior permits another inner step; an unresolved
/// posterior hands its highest-deficit unobserved image to the oracle.
[[nodiscard]] int selectOieInnerProposalAcquisitionImage(
    const OieBandPosteriorReadiness& readiness) noexcept;

/// @brief The image that the posterior named before the relaxation, or -1
/// when the relaxed band does not need that measurement any more.
///
/// The relaxation has moved the image. Where the posterior resolves it now,
/// or a training row has its place, a measurement teaches the model nothing.
/// The next relaxation would then start and end as this one did, and name the
/// same image again, while the image that stopped it is never measured.
[[nodiscard]] int retainOieAcquisitionImage(
    int image, const OieBandPosteriorReadiness& relaxed,
    const std::vector<char>& image_observed_current) noexcept;

/// Assess the complete energy-and-gradient posterior over an indexed band.
/// Endpoint entries are ignored. The force ceiling is the larger of the
/// requested L2 force tolerance squared and the D-channel likelihood floor.
///
/// Images already carrying a joint (E,G) training row at the current geometry
/// do not gate energy_resolved / force_resolved and are never chosen as
/// acquisition_image: that row has exhausted local information, so residual
/// LOO/prior-scale variance is a model diagnostic (max_*_ratio), not a
/// re-acquisition target. Only unobserved interiors can leave the band
/// unresolved and select the next joint acquire.
[[nodiscard]] OieBandPosteriorReadiness assessOieBandPosteriorReadiness(
    const std::vector<ObservationVariance>& per_image_variance,
    double energy_variance_threshold, double force_tolerance,
    double likelihood_noise_variance,
    const std::vector<char>& image_observed_current = {});

/// NaN stays NaN. +Inf stays the maximally uncertain sentinel.
/// Negative finite values clamp to 0.
[[nodiscard]] double sanitizePosteriorVariance(double variance);

/// Fitted Gaussian likelihood in the physical output frame.
///
/// `likelihoodNoiseVariance()` is the training diagonal (the physical
/// likelihood divided by the squared output scale). Reported energy
/// variance and the joint observation covariance are multiplied by the
/// squared output scale, so a noise floor or a new-observation nugget in
/// those physical units is `likelihoodNoiseVariance() * outputScale()^2`.
/// A unit scale leaves the training diagonal unchanged.
[[nodiscard]] double physicalLikelihoodVariance(
    const gpr::GaussianProcessRegression& model) noexcept;

/// True when the energy posterior variance sits at or below the fitted
/// likelihood noise. NaN and +inf are uncertified. Negative finite
/// artifacts sanitize to 0. Invalid (non-positive or non-finite) noise
/// does not trigger: the predicate returns true.
[[nodiscard]] bool posteriorVarianceWithinNoiseFloor(double variance,
                                                     double noise_variance);

/// Interior-only chain form of posteriorVarianceWithinNoiseFloor.
/// Missing rows are uncertified. n_images <= 2 is certified.
[[nodiscard]] bool chainPosteriorVarianceWithinNoiseFloor(
    const std::vector<double>& posterior_energy_variance, int n_images,
    double noise_variance);

[[nodiscard]] double oieTerminalSweepReferenceForce(
    double pre_oracle_relaxed_force, double post_oracle_force,
    bool has_true_force_eval);

[[nodiscard]] bool oieCiPosteriorForceCertificate(bool ci_active,
                                                  double current_ci_force,
                                                  double ci_variance,
                                                  double conv_tol,
                                                  double variance_threshold);

[[nodiscard]] double effectiveModelNoiseTolerance(const GPNEBConfig& config);

/// Forward barrier relative to the reactant endpoint (image 0).
[[nodiscard]] double forwardBarrierEnergy(const NEBPath& path,
                                          int saddle_image);

void throwIfOracleSessionRestartRequested(
    const std::function<bool()>& restart_requested);

[[nodiscard]] bool publishOracleSessionPathCheckpoint(
    const GPNEBConfig& config, const NEBPath& path, int focal_image_index = -1);

enum class OracleSessionBootstrapScope {
    FocalStencil,
    FullPath,
};

[[nodiscard]] int bootstrapOracleSessionFromCheckpoint(
    const NEBOracleSessionCheckpoint& checkpoint, NEBOracle& oracle,
    const std::function<void(const NEBOracleEvaluationContext&)>&
        evaluation_context,
    ActiveLearningSession& session,
    OracleSessionBootstrapScope scope =
        OracleSessionBootstrapScope::FocalStencil);

[[nodiscard]] bool activateOracleTransitionFocalClimbingImage(
    const GPNEBConfig& config, NEBPath& path,
    const ActiveLearningSession& session, int outer_iteration);

[[nodiscard]] bool modelNoiseRaisesConvergenceTolerance(
    const GPNEBConfig& config);

[[nodiscard]] const double* oracleEnergyNoiseRmsPtr(
    const GPNEBConfig& config) noexcept;

[[nodiscard]] bool outerConvergenceCertifiedByTolerance(
    const GPNEBConfig& config, const NEBPath& path, bool ci_active,
    double convergence_force);

[[nodiscard]] double imspeRelativeGain(double selected_score,
                                       double chain_trace);

/// Common force-error budget resolving every measured row in a batch.
/// Each row uses its live force scale, bounded below by final tolerance.
[[nodiscard]] double oracleBatchForceResolution(
    const gpr::Observation& acquired, ConvergenceNormType force_norm,
    double force_tolerance);

[[nodiscard]] bool shouldUseFixedThetaRefreshFromImspe(
    const GPNEBConfig& config, AcquisitionType acquisition,
    double selected_score, double chain_trace, bool reinit_hyperparams,
    bool frozen_sweep, bool rejected_proposal,
    bool oracle_updates_current_path);

[[nodiscard]] bool shouldUseFixedThetaRefreshAfterAcquisition(
    const GPNEBConfig& config, AcquisitionType acquisition,
    double selected_imspe_score, double imspe_chain_trace,
    bool reinit_hyperparams, bool frozen_sweep, bool rejected_proposal,
    bool oracle_updates_current_path);

[[nodiscard]] bool shouldUseFixedThetaRefreshForOracleBatch(
    const GPNEBConfig& config, AcquisitionType acquisition,
    std::size_t oracle_batch_size, double selected_imspe_score,
    double imspe_chain_trace, bool reinit_hyperparams, bool frozen_sweep,
    bool rejected_proposal, bool oracle_updates_current_path,
    bool model_boundary_evidence, bool recovery_model_growth = false);

/// OCI-MMF burst gate. Explicit controller ownership, stencil,
/// CI-quiet/band-loud, and acquisition-idle residual legs. Idle handoff is
/// force-certified rather than variance-tuned. An exact adjacent-stencil MEP
/// failure keeps ownership with the band optimizer because CI-only MMF cannot
/// repair the measured neighbor residual. A climbing image whose true force
/// is already under the final tolerance does not hand off: that geometry is
/// the result.
[[nodiscard]] bool shouldRunOciMmfHookOnCurrentTrueCi(
    bool ci_active, int hook_ci_idx, int oracle_idx,
    bool oracle_updates_current_path, int n_images, bool hook_ci_evaluated,
    int max_force_idx,
    double ci_force = std::numeric_limits<double>::infinity(),
    double max_band_force = 0.0, double conv_tol = 0.0,
    double max_chain_energy_variance = std::numeric_limits<double>::infinity(),
    double posterior_variance_threshold = 0.0, double inner_unc_relative = 0.0,
    bool controller_requests_handoff = false,
    bool adjacent_mep_certificate_failed = false);

[[nodiscard]] bool shouldPrioritizeCurrentCiOracleForOciMmfHandoff(
    bool controller_requests_handoff, bool ci_active, int ci_idx, int n_images,
    double ci_force, double conv_tol, double max_chain_energy_variance,
    double posterior_variance_threshold);

/// Row selects the image when the variance observation carries a whole band
/// rather than one probe; a single-row observation keeps the default.
[[nodiscard]] ObservationVariance jointObservationVariance(
    const gpr::Observation& variance, Eigen::Index row = 0);

/// Evaluate the union of global prediction and force-certificate queries in
/// one batch. Each marginal variance uses the same fitted training covariance.
[[nodiscard]] std::vector<ObservationVariance> evaluateOieGlobalVariances(
    const std::vector<char>& prediction_required,
    const std::vector<char>& force_certification_required,
    const std::function<void(const std::vector<char>&,
                             std::vector<ObservationVariance>&)>& evaluate);

/// Preserve reported energy uncertainty while recovering the latent gradient
/// covariance used to certify force-driven band motion.
[[nodiscard]] ObservationVariance jointForceCertificationVariance(
    const ObservationVariance& reported_variance,
    double reported_variance_calibration);

[[nodiscard]] double observationGradientVarianceTrace(
    const ObservationVariance& variance);

[[nodiscard]] bool shouldFlagGpMinTrap(double max_gp_force, double oracle_force,
                                       double conv_tol, double inner_conv_tol,
                                       const char* inner_exit = nullptr);

[[nodiscard]] bool shouldFlagMmfHandoffTrap(double gp_force,
                                            double oracle_force,
                                            double handoff_threshold);

[[nodiscard]] bool shouldInvalidateOieClimbRestartSnapshot(
    bool ci_active, bool oracle_updates_current_path, int oracle_idx,
    int ci_idx, double gp_force, double oracle_force, double conv_tol,
    double inner_conv_tol, const char* inner_exit = nullptr);

[[nodiscard]] std::optional<double> oieBbForceStepLength(
    const Eigen::VectorXd& previous_position,
    const Eigen::VectorXd& previous_force,
    const Eigen::VectorXd& current_position,
    const Eigen::VectorXd& current_force);

class MeasuredBandRecoveryState {
public:
    explicit MeasuredBandRecoveryState(int n_images);

    [[nodiscard]] bool observeAcceptedStep(
        int image_index, const Eigen::VectorXd& previous_position,
        const Eigen::VectorXd& previous_force,
        const Eigen::VectorXd& current_position,
        const Eigen::VectorXd& current_force);

    [[nodiscard]] double inverseCurvature(int image_index,
                                          double fallback) const noexcept;

    void reset() noexcept;

private:
    std::vector<double> inverse_curvature_;
};

[[nodiscard]] std::optional<double> measuredSecantBacktrackFraction(
    const Eigen::VectorXd& source_position, const Eigen::VectorXd& source_force,
    const Eigen::VectorXd& trial_position, const Eigen::VectorXd& trial_force);

enum class MeasuredResidualStepAction {
    Accept,
    Backtrack,
    Reject,
};

struct MeasuredResidualStepAssessment {
    MeasuredResidualStepAction action = MeasuredResidualStepAction::Reject;
    std::optional<double> backtrack_fraction;
};

[[nodiscard]] MeasuredResidualStepAssessment assessMeasuredResidualStep(
    const Eigen::VectorXd& source_position, const Eigen::VectorXd& source_force,
    double source_residual, const Eigen::VectorXd& trial_position,
    const Eigen::VectorXd& trial_force, double trial_residual,
    bool trial_certificate);

struct AdjacentMepTrialAssessment {
    MeasuredResidualStepAssessment step;
    Eigen::VectorXd perpendicular_force;
    double residual = std::numeric_limits<double>::quiet_NaN();
    bool saddle_energy_certificate = false;
};

class AdjacentMepRecoveryState {
public:
    [[nodiscard]] bool arm(const NEBPath& path, int ci_idx, int target_idx,
                           double force_tol);
    void clear() noexcept;

    [[nodiscard]] bool activeFor(const NEBPath& path, int ci_idx) const;
    [[nodiscard]] int ciIndex() const noexcept
    {
        return ci_idx_;
    }
    [[nodiscard]] int targetImage() const noexcept
    {
        return target_idx_;
    }
    [[nodiscard]] double sourceResidual() const noexcept
    {
        return source_residual_;
    }
    [[nodiscard]] double deficit() const noexcept;

    [[nodiscard]] bool stageTrial(const NEBPath& path);
    [[nodiscard]] bool setPendingTrialPosition(Eigen::VectorXd positions);
    [[nodiscard]] bool backtrackPendingTrial(double fraction);
    void clearPendingTrial() noexcept
    {
        pending_trial_position_.resize(0);
    }
    [[nodiscard]] bool hasPendingTrial() const noexcept
    {
        return pending_trial_position_.size() > 0;
    }
    [[nodiscard]] const Eigen::VectorXd& pendingTrialPosition() const noexcept
    {
        return pending_trial_position_;
    }

    [[nodiscard]] bool restoreSource(NEBPath& path) const;
    /// Return only the target image to its measured source.
    [[nodiscard]] bool restoreTargetSource(NEBPath& path) const;
    [[nodiscard]] AdjacentMepTrialAssessment assessPendingTrial(
        const NEBPath& source_path, double trial_energy,
        const Eigen::VectorXd& trial_gradient, double energy_force_tol) const;
    [[nodiscard]] AdjacentMepTrialAssessment observePendingTrial(
        const NEBPath& source_path, double trial_energy,
        const Eigen::VectorXd& trial_gradient, double energy_force_tol);
    [[nodiscard]] bool commitPendingTrial(
        NEBPath& path, double trial_energy,
        const Eigen::VectorXd& trial_gradient);
    [[nodiscard]] std::optional<double> takeMeasuredInverseCurvature() noexcept
    {
        auto curvature = measured_inverse_curvature_;
        measured_inverse_curvature_.reset();
        return curvature;
    }

private:
    int ci_idx_ = -1;
    int target_idx_ = -1;
    double force_tol_ = 0.0;
    double source_residual_ = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd ci_position_;
    std::vector<Image> source_path_images_;
    Image source_image_;
    Eigen::VectorXd source_tangent_;
    Eigen::VectorXd source_perpendicular_force_;
    Eigen::VectorXd pending_trial_position_;
    std::optional<double> measured_inverse_curvature_;

    void retainMeasuredInverseCurvature(const Eigen::VectorXd& trial_gradient);
};

bool applyOieMeasuredClimbingImageStep(
    NEBPath& path, int image_idx, ActiveLearningSession& session,
    NEBOracle& oracle, int& oracle_calls, bool project_rotations,
    double conv_tol, double max_radius, double& radius,
    bool surrogate_measured_non_descent, int outer, bool verbose,
    const std::array<double, 9>& cell,
    const gpr::geometry::ElementPairContactFloor& contact_floor,
    bool* marginal_progress = nullptr, bool* counted_refusal = nullptr);

bool applyOieBbForceCorrection(NEBPath& path, int image_idx,
                               const Eigen::VectorXd& previous_position,
                               const Eigen::VectorXd& previous_force,
                               const Eigen::VectorXd& current_force,
                               double conv_tol, double max_step);

[[nodiscard]] bool shouldApplyOieTrueForceBbCorrection(
    bool ci_active, bool current_ci_oracle_updates_path, int current_ci_idx,
    int previous_ci_idx, double current_ci_force, double previous_ci_force,
    bool true_saddle_energy_certificate);

[[nodiscard]] double oieGpInnerTolerance(const GPNEBConfig& config,
                                         double smallest_oracle_force,
                                         bool ci_active);

/// True force that the band has reached: that of the image planned for the
/// measurement, and that of the whole band when every interior image is
/// measured. planned_force is infinite without a planned image.
[[nodiscard]] double oieReachedForce(const NEBPath& path, double planned_force);

[[nodiscard]] double oieGpForceErrorTolerance(const GPNEBConfig& config,
                                              double inner_tolerance,
                                              double oracle_force,
                                              double predicted_force,
                                              double force_error);

// A measured force discrepancy sets a local stopping margin throughout
// one surrogate relaxation, including trial geometries without oracle rows.
// A different climbing image cannot inherit another image's discrepancy.
class OieMeasuredForceMargin {
public:
    void observe(int image_index, double oracle_force, double force_error);
    double tolerance(const GPNEBConfig& config, int image_index,
                     double inner_tolerance, double predicted_force) const;

private:
    int image_index_ = -1;
    double oracle_force_ = 0.0;
    double force_error_ = 0.0;
};

[[nodiscard]] double oieGpRelaxationForce(const GPNEBConfig& config,
                                          bool ci_active, double chain_force,
                                          double ci_force,
                                          bool ci_saddle_energy_certified);

[[nodiscard]] bool oieGpInnerForceConverged(bool climbing_only_phase,
                                            double relaxation_force,
                                            double chain_force,
                                            double relaxation_tolerance,
                                            double chain_tolerance);

struct OieRelaxableForceMeasure {
    double max_force = 0.0;
    double climbing_force = std::numeric_limits<double>::infinity();
};

[[nodiscard]] OieRelaxableForceMeasure measureOieRelaxableForces(
    const NEBPath& path, int ci_image_idx, int fixed_image_idx);

[[nodiscard]] bool isImageWithinTrainingTrust(
    const Eigen::VectorXd& positions, const gpr::Observation& training_obs,
    const gpr::TrustRadius& trust, double trust_threshold);

[[nodiscard]] bool clipImageToOuterTrust(Eigen::VectorXd& positions,
                                         const gpr::Observation& training_obs,
                                         const gpr::TrustRadius& trust,
                                         double trust_threshold);

[[nodiscard]] bool imageWithinPredictionKernelSupport(
    const Eigen::VectorXd& positions,
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::Observation& global_observations,
    const gpr::FieldMatrixd& global_length_scale,
    const gpr::Observation* local_observations = nullptr,
    const gpr::FieldMatrixd* local_length_scale = nullptr);

[[nodiscard]] bool imageWithinPredictionKernelSupport(
    const Eigen::VectorXd& positions,
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::Observation& global_observations,
    const gpr::SexpatCF& global_kernel,
    const gpr::Observation* local_observations = nullptr,
    const gpr::SexpatCF* local_kernel = nullptr);

[[nodiscard]] bool precisionPoolEnergyGradient(
    double global_energy, const Eigen::VectorXd& global_gradient,
    double global_variance, double local_energy,
    const Eigen::VectorXd& local_gradient, double local_variance,
    double& pooled_energy, Eigen::VectorXd& pooled_gradient);

/// Kernel support and the selected measured geometric bound govern motion.
[[nodiscard]] bool imageWithinSurrogateTrust(
    const Eigen::VectorXd& positions,
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::Observation& global_observations,
    const gpr::SexpatCF& global_kernel,
    const gpr::Observation& trust_observations, const gpr::TrustRadius& trust,
    std::optional<double> measured_radius);

// Each outer may move an atom by at most one configured band step. One
// probe inside the force tolerance does not open the geometric trust
// radius: that single pass is what let a later outer take a full
// trust-radius walk.
[[nodiscard]] inline bool surrogateOuterStepExceeded(double max_atom_motion,
                                                     double max_step)
{
    if (!(max_step > 0.0) || !std::isfinite(max_step) ||
        !std::isfinite(max_atom_motion)) {
        return false;
    }
    return max_atom_motion >= max_step;
}

[[nodiscard]] bool precisionPoolVariance(double global_variance,
                                         double local_variance,
                                         double& pooled_variance);

/// Require the whole interior band, or only a selected CI and its neighbours,
/// to have observations at their current positions.
[[nodiscard]] bool allInteriorImagesObserved(const NEBPath& path,
                                             const gpr::Observation& obs,
                                             int climbing_image = -1);

class GlobalLBFGSObjective;

[[nodiscard]] bool acceptTrustCertifiedProposal(
    GlobalLBFGSObjective& objective, const Eigen::VectorXd& accepted_positions,
    const std::function<bool()>& trust_at_current, int max_bisections = 12,
    Eigen::VectorXd* rejected_positions = nullptr,
    const std::function<bool(Eigen::VectorXd&)>& project_to_trust = {},
    const std::function<double()>& certified_step = {});

/// Keep the largest segment of a proposed band step whose joint posterior is
/// resolved. The boundary search runs to floating-point coordinate resolution,
/// so posterior admission has no iteration-count tuning parameter.
[[nodiscard]] bool acceptPosteriorCertifiedProposal(
    GlobalLBFGSObjective& objective, const Eigen::VectorXd& accepted_positions,
    const std::function<bool()>& posterior_resolved_at_current,
    Eigen::VectorXd* rejected_positions = nullptr);

[[nodiscard]] bool shouldProbeRejectedProposalVariance(bool step_certified,
                                                       bool drift_break);

[[nodiscard]] bool shouldLatchRejectedProposalAcquisition(bool step_certified,
                                                          bool drift_break);

[[nodiscard]] int selectAcceptedDriftCurrentChainPriority(
    bool step_certified, bool drift_break, int drift_image,
    int n_images) noexcept;

[[nodiscard]] bool isAcceptedDriftCurrentChainPriorityPending(
    int drift_image, int n_images, const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current) noexcept;

[[nodiscard]] bool cumulativeTrustTravelExceeded(
    const std::vector<double>& accumulated_travel,
    const std::vector<double>& proposed_step_travel, double trust_threshold);

[[nodiscard]] int selectUnobservedAcquisitionIndex(
    const std::vector<double>& scores, const std::vector<char>& eligible,
    const std::vector<Eigen::VectorXd>& positions,
    const gpr::Observation& training_obs, int current_idx);

/// Jones / Rasmussen-Williams 5.4.1 expected improvement for a maximizer.
/// EI = (mu - mu_best) Phi(z) + sigma phi(z), z = (mu - mu_best) / sigma.
/// Zero when sigma is not positive.
[[nodiscard]] double expectedImprovementScore(double mu, double mu_best,
                                              double sigma);

/// Eligible interior maximizer of EI. Images with non-positive EI or
/// non-positive predictive standard deviation are ignored.
[[nodiscard]] int selectExpectedImprovementImage(
    const std::vector<double>& energies,
    const std::vector<double>& energy_variances,
    const std::vector<char>& eligible);

/// EI only interrupts relaxation above the energy-variance budget. With the
/// incumbent chosen as the largest predicted band energy, mu <= mu_best and
/// EI <= sigma / sqrt(2*pi). Positive EI within that bound carries no evidence
/// against continuing relaxation. A zero budget requires exact certainty.
[[nodiscard]] bool shouldStopOieInnerForExpectedImprovement(
    int accepted_inner_steps, int ei_image, double ei_score,
    double energy_variance_threshold = 0.0);

struct ProposalAcquisitionTarget {
    int image_index = -1;
    Eigen::VectorXd positions;

    [[nodiscard]] explicit operator bool() const
    {
        return image_index > 0 && positions.size() > 0;
    }

    void clear()
    {
        image_index = -1;
        positions.resize(0);
    }
};

[[nodiscard]] ProposalAcquisitionTarget prepareOieBoundaryAcquisition(
    ProposalAcquisitionTarget target, const gpr::Observation& training_obs,
    const gpr::TrustRadius& trust, double trust_threshold);

/// Oracle the unobserved proposed image whose energy variance fails the
/// noise-floor predicate. Observed residual variance is not a target
/// (Baker03 tail). Highest uncertified variance wins; NaN/+inf rank
/// above every finite value.
[[nodiscard]] ProposalAcquisitionTarget
selectRestrictedVarianceAcquisitionTarget(
    const Eigen::VectorXd& proposal_positions, Eigen::Index image_dof,
    const std::vector<double>& posterior_energy_variance, double noise_variance,
    const gpr::Observation& training_obs);

struct OieInnerProposalDecision {
    bool accept = true;
    ProposalAcquisitionTarget acquisition;
};

/// The reference OIE policy relaxes on the joint energy-gradient GP, uses
/// geometric support to stop inner motion, and samples posterior force
/// variance between relaxation bursts.
[[nodiscard]] bool usesClassicOieRelaxation(
    AcquisitionType acquisition) noexcept;

/// Persistent geometry of one trust-certified whole-band action. The source
/// remains the accepted band while joint oracle observations refine the fixed
/// trial. A resolved trial is committed coherently instead of image by image.
class OiePendingBandAction {
public:
    [[nodiscard]] bool stage(AcquisitionType acquisition,
                             const Eigen::VectorXd& source_positions,
                             const Eigen::VectorXd& trial_positions,
                             Eigen::Index image_dof);
    void clear();

    [[nodiscard]] bool active() const noexcept;
    [[nodiscard]] bool sourceMatches(const Eigen::VectorXd& positions) const;
    [[nodiscard]] const Eigen::VectorXd& sourcePositions() const noexcept;
    [[nodiscard]] const Eigen::VectorXd& trialPositions() const noexcept;
    [[nodiscard]] Eigen::Index imageDof() const noexcept;

private:
    Eigen::VectorXd source_positions_;
    Eigen::VectorXd trial_positions_;
    Eigen::Index image_dof_ = 0;
};

struct OieBandActionAcquisition {
    ProposalAcquisitionTarget target;
    double force_variance_reduction = std::numeric_limits<double>::quiet_NaN();
    double target_force_variance = std::numeric_limits<double>::quiet_NaN();
};

/// Select the unobserved joint oracle atom with the largest exact reduction
/// of force covariance over a fixed whole-band action.
[[nodiscard]] OieBandActionAcquisition selectOieBandActionAcquisition(
    const Eigen::VectorXd& action_positions, Eigen::Index image_dof,
    const EigenMatrix& posterior_covariance,
    const gpr::Observation& training_obs, double noise_variance);

/// A joint-posterior deficit rejects the trial band and turns its selected
/// image into an off-path energy-and-gradient acquisition. Only a resolved
/// trial may become the accepted band.
[[nodiscard]] OieInnerProposalDecision decideOieInnerProposal(
    const OieBandPosteriorReadiness& readiness,
    const Eigen::VectorXd& proposal_positions, Eigen::Index image_dof,
    const gpr::Observation& training_obs);

[[nodiscard]] bool shouldSkipOieInnerForPendingAcquisition(
    const ProposalAcquisitionTarget& pending_acquisition,
    bool candidate_applied = false, int current_band_acquisition_image = -1,
    bool force_posterior_unresolved = false,
    bool activation_stencil_pending = false);

/// Preempt deterministic inner relaxation when an unresolved force posterior
/// has a trust-admitted PS-BAX action target. A resolved band advances on the
/// GP mean before PS-BAX samples an action from the updated geometry.
[[nodiscard]] bool shouldPreemptOieInnerForPosteriorAction(
    AcquisitionType acquisition, bool ci_active, bool force_posterior_resolved,
    const ProposalAcquisitionTarget& posterior_action) noexcept;

/// True when the force posterior is unresolved and no unobserved current-chain
/// acquisition image is available. Assess only marks force unresolved for
/// unobserved interiors, so this is the fall-through when a deficit exists but
/// the target index was not materialised (not residual-on-observed freeze).
[[nodiscard]] bool shouldSkipOieInnerForUnresolvedForcePosterior(
    bool force_resolved, int current_band_acquisition_image) noexcept;

using ReparametrizationTrustDistance =
    std::function<double(int, const Eigen::VectorXd&)>;

struct ReparametrizationSupportMetric {
    double limit = 0.0;
    ReparametrizationTrustDistance evaluate;
};

using ReparametrizationObservationPredicate =
    std::function<bool(int, const Eigen::VectorXd&)>;

/// True when the measured non-climbing band residual is dominated by the
/// tangential spring component that redistribution can remove.
[[nodiscard]] bool hasMeasuredReparametrizationNeed(const NEBPath& path,
                                                    int protected_image = -1);

/// Admit fixed-point redistribution only when it addresses a measured
/// tangential defect and every proposed image remains in current GP support.
[[nodiscard]] bool shouldLaunchFixedPointReparametrization(
    const NEBPath& path, const std::vector<Eigen::VectorXd>& proposed_positions,
    const std::vector<ReparametrizationSupportMetric>& support_metrics,
    int protected_image = -1);

/// Build a redistributed-band proposal without mutating the accepted path.
/// The optional anchor remains fixed in the proposal.
[[nodiscard]] std::vector<Eigen::VectorXd> proposeReparametrizedBand(
    const NEBPath& accepted_path, const GPNEBConfig& config,
    int anchor_index = -1);

[[nodiscard]] ProposalAcquisitionTarget selectUnobservedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    const std::vector<ReparametrizationSupportMetric>& support_metrics,
    const ReparametrizationObservationPredicate& is_observed);

[[nodiscard]] ProposalAcquisitionTarget selectUnobservedBandProposalTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions, int preferred_image,
    const std::vector<ReparametrizationSupportMetric>& support_metrics,
    const ReparametrizationObservationPredicate& is_observed);

[[nodiscard]] ProposalAcquisitionTarget
selectUnsupportedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    const std::vector<ReparametrizationSupportMetric>& support_metrics);

[[nodiscard]] ProposalAcquisitionTarget
selectUnsupportedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    double trust_threshold,
    const ReparametrizationTrustDistance& distance_to_training);

[[nodiscard]] ProposalAcquisitionTarget
selectUnsupportedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    const gpr::Observation& training_obs, const gpr::TrustRadius& trust,
    double trust_threshold);

enum class OieOracleSelectionArm {
    None = 0,
    ActivationPriority,
    RejectedProposal,
    CurrentChainPriority,
    CertificateDeficit,
    AcceptedDrift,
    PredictionKernelDrift,
    FrozenSweep,
    CurrentClimbingImage,
    Variance,
    FirstUnobserved,
    RecoveryModelGrowth,
    TPE,
    PSBAX,
    ExpectedImprovement,
};

enum class OieAcceptedDriftKind {
    GeometricTrustBoundary = 0,
    PredictionKernelBoundary,
};

struct OieAcceptedDriftTarget {
    int image_index = -1;
    OieAcceptedDriftKind kind = OieAcceptedDriftKind::GeometricTrustBoundary;

    OieAcceptedDriftTarget(int image_index_ = -1,
                           OieAcceptedDriftKind kind_ =
                               OieAcceptedDriftKind::GeometricTrustBoundary)
        : image_index(image_index_), kind(kind_)
    {
    }
};

[[nodiscard]] const char* oieOracleSelectionArmName(
    OieOracleSelectionArm arm) noexcept;

[[nodiscard]] bool oieSelectionArmUsesPosteriorAcquisition(
    OieOracleSelectionArm arm) noexcept;

struct OieOracleTargetDecision {
    int image_index = -1;
    OieOracleSelectionArm arm = OieOracleSelectionArm::None;
    bool requires_force_quality = false;

    [[nodiscard]] bool selectedByRejectedProposal() const;
    [[nodiscard]] bool selectedByPosteriorAcquisition() const;
    [[nodiscard]] bool replaceableByPosteriorAcquisition() const;
    [[nodiscard]] bool replaceableByPosteriorActionAcquisition() const;
};

class OieOracleTargetPlanner {
public:
    /// ~acquisition_noise_floor~: likelihood noise sigma_n^2. A
    /// candidate whose predictive energy variance sits at or below it
    /// yields a row the admission gate drops, so the exploration arms
    /// skip it; certificate arms are unaffected. Non-positive
    /// disables the floor.
    /// ~local_recovery_image~ identifies an active fixed-image MMF lease.
    /// Replaceable posterior arms yield to an exclusive lease once it has
    /// current true data; certificate and rejected-proposal arms retain
    /// priority. An action-wait lease keeps the geometry fixed but allows
    /// replaceable acquisition to alter the certified dimer action.
    /// CI-only convergence gives the current climbing geometry priority over
    /// ordinary uncertainty measurements elsewhere in a supported band.
    OieOracleTargetPlanner(
        int n_images, bool frozen_sweep, bool ci_active, int ci_idx,
        const std::vector<char>& image_evaluated,
        const std::vector<char>& image_observed_current,
        const std::vector<char>& image_posterior_certified_current,
        const std::vector<double>& per_image_var,
        double acquisition_noise_floor = 0.0, int local_recovery_image = -1,
        bool allow_replaceable_acquisition = false,
        bool climbing_image_converged_only = false,
        std::vector<char> image_acquisition_unavailable = {});

    [[nodiscard]] OieOracleTargetDecision selectPriorityTarget(
        const ProposalAcquisitionTarget& rejected_proposal_acquisition,
        bool variance_exceeded, int max_var_idx,
        int current_chain_priority_idx = -1,
        OieAcceptedDriftTarget accepted_drift = {},
        bool current_chain_required = true,
        const ProposalAcquisitionTarget& pending_band_action = {}) const;

    [[nodiscard]] OieOracleTargetDecision selectPosteriorAcquisitionTarget(
        const OieOracleTargetDecision& fallback, int image_index,
        OieOracleSelectionArm arm) const;

    /// Select an informative off-path geometry produced by a posterior action.
    /// Current-chain observation flags do not apply to this distinct geometry.
    [[nodiscard]] OieOracleTargetDecision selectPosteriorActionTarget(
        const OieOracleTargetDecision& fallback,
        const ProposalAcquisitionTarget& target,
        bool target_within_training_trust, double posterior_force_variance,
        double force_noise_floor, OieOracleSelectionArm arm) const;

    /// Select exact current-chain data required by a recovery certificate.
    /// Coarse per-image evaluation flags do not satisfy this request.
    /// A blocking drift preserves the target that restores kernel support.
    /// CI-only convergence preserves a pending current-CI measurement.
    [[nodiscard]] OieOracleTargetDecision
    selectRequiredCurrentChainMeasurementTarget(
        const OieOracleTargetDecision& fallback, int image_index,
        OieAcceptedDriftTarget blocking_drift = {}) const;

    /// An exhausted surrogate solve can acquire its unresolved band posterior
    /// before an ordinary CI row. Measured convergence and owned actions keep
    /// priority; this does not impose whole-band convergence on the CI.
    [[nodiscard]] OieOracleTargetDecision selectSurrogateRepairTarget(
        const OieOracleTargetDecision& fallback, const char* inner_exit,
        const OieBandPosteriorReadiness& readiness,
        bool measurement_owned) const;

    [[nodiscard]] OieOracleTargetDecision selectRecoveryModelGrowthTarget(
        const OieOracleTargetDecision& fallback, int image_index) const;

    /// Replace idle, variance, and ordinary accepted-drift arms with a
    /// positive-EI unobserved image. Certificate, rejected-proposal, and
    /// prediction-kernel-boundary arms stay in front.
    [[nodiscard]] OieOracleTargetDecision selectExpectedImprovementTarget(
        const OieOracleTargetDecision& fallback, int image_index) const;

    /// When true path force still exceeds problem tolerance, re-measure the
    /// max-force current-chain image even if it already carries a training row.
    /// Idle/rejected/off-path thrash grows ntrain without reducing residual
    /// force (Baker campaign: arm=rejected + acq_target=-1 for ~90% of outers).
    [[nodiscard]] OieOracleTargetDecision selectForceResidualRemeasureTarget(
        const OieOracleTargetDecision& fallback, int max_force_image,
        double max_band_force, double force_tolerance) const;

private:
    [[nodiscard]] bool isInterior(int idx) const;
    [[nodiscard]] bool isCurrentAcquisitionAvailable(int idx) const;
    [[nodiscard]] bool isEvaluated(int idx) const;
    [[nodiscard]] bool isObservedCurrent(int idx) const;
    [[nodiscard]] bool isPosteriorCertified(int idx) const;
    [[nodiscard]] bool hasTrueCurrentOracleData(int idx) const;
    [[nodiscard]] bool hasCurrentOracleData(int idx) const;
    [[nodiscard]] int firstUnobservedInterior() const;
    [[nodiscard]] int bestVarianceTarget(int max_var_idx) const;
    [[nodiscard]] OieOracleTargetDecision decision(
        int image_index, OieOracleSelectionArm arm) const;

    int n_images_;
    bool frozen_sweep_;
    bool ci_active_;
    int ci_idx_;
    const std::vector<char>& image_evaluated_;
    const std::vector<char>& image_observed_current_;
    const std::vector<char>& image_posterior_certified_current_;
    const std::vector<double>& per_image_var_;
    double acquisition_noise_floor_ = 0.0;
    int local_recovery_image_ = -1;
    bool allow_replaceable_acquisition_ = false;
    bool climbing_image_converged_only_ = false;
    // Refusal excludes a purchase without supplying an observation or
    // constraining a distinct off-path proposal for the same image.
    std::vector<char> image_acquisition_unavailable_;
    [[nodiscard]] bool clearsNoiseFloor(int idx) const;
};

/// Prefer current-chain force residual remeasure over idle or rejected-proposal
/// thrash when the true band force remains above problem tolerance.
[[nodiscard]] bool shouldPreferForceResidualRemeasure(
    const OieOracleTargetDecision& decision, double max_band_force,
    double force_tolerance) noexcept;

/// One unmeasured off-band rejected proposal is kept so that trial is
/// oracled. The guard remembers it. A different unmeasured proposal does
/// not keep the same protection while the band force is still above the
/// tolerance: that stream adds a covariance row every outer and leaves
/// the force where it was.
struct OffBandResidualGuard {
    bool armed = false;
    Eigen::VectorXd positions;
};

[[nodiscard]] bool protectUnmeasuredOffBandProposal(
    OffBandResidualGuard& guard, bool selected_by_rejected,
    bool proposal_has_positions, bool coincides_with_band,
    bool proposal_in_training, const Eigen::VectorXd& proposal,
    double residual_force, double force_tolerance);

/// The guard trades an unprotected proposal for a remeasure of the image
/// that still carries the band force. When the remeasure has no image, a
/// proposal the ledger lacks is the only measurement on offer and keeps it:
/// dropping it leaves the outer with nothing to measure, and the next outer
/// repeats the same state.
[[nodiscard]] bool keepProposalWithoutRemeasure(bool proposal_has_positions,
                                                bool proposal_in_training,
                                                int remeasure_image) noexcept;

/// A pending acquisition whose geometry is already in the training set
/// must not keep the inner relaxation skipped while the band force is
/// still above the tolerance. Releasing it lets the band move.
[[nodiscard]] bool releaseTrainedPendingAcquisition(
    ProposalAcquisitionTarget& acquisition, const gpr::Observation& training,
    bool residual_force_open);

[[nodiscard]] int selectOieOracleTarget(
    int n_images, bool frozen_sweep, bool ci_active, int ci_idx,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current,
    const std::vector<double>& per_image_var,
    const ProposalAcquisitionTarget& rejected_proposal_acquisition,
    bool variance_exceeded, int max_var_idx,
    int current_chain_priority_idx = -1,
    bool* selected_by_rejected_proposal = nullptr);

[[nodiscard]] int selectOieOracleTarget(
    int n_images, bool frozen_sweep, bool ci_active, int ci_idx,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current,
    const std::vector<char>& image_posterior_certified_current,
    const std::vector<double>& per_image_var,
    const ProposalAcquisitionTarget& rejected_proposal_acquisition,
    bool variance_exceeded, int max_var_idx,
    int current_chain_priority_idx = -1,
    bool* selected_by_rejected_proposal = nullptr);

[[nodiscard]] ProposalAcquisitionTarget selectRejectedProposalAcquisitionTarget(
    const Eigen::VectorXd& proposal_positions, Eigen::Index image_dof,
    const std::vector<double>& scores, const std::vector<char>& eligible,
    const gpr::Observation& training_obs, int current_idx);

[[nodiscard]] int findRestorableObservationRow(const gpr::Observation& obs,
                                               const Image& image);

bool restoreObservedImageIfPresent(const gpr::Observation& obs, Image& image);

/// Copy the oracle row measured at this image's current positions onto the
/// image. A gradient stored from another geometry is not that force.
bool adoptMeasuredOracleRow(NEBPath& path, int index,
                            const gpr::Observation& measured, double* force);

/// True when the oracle row at the image's current positions is below
/// `tolerance` in the path's stopping norm. A force equal to the tolerance
/// is not below it. No row at those positions is not a pass: the stored
/// gradient may belong to a step that was not returned. With
/// `require_energy_bracket` the image also has to lie above both endpoints,
/// as an image does that ends a search on its own.
bool measuredForceBelowFinalTolerance(NEBPath& path, int index,
                                      double tolerance,
                                      bool require_energy_bracket,
                                      const gpr::Observation& measured,
                                      double* force);

/// Refresh one image for surrogate relaxation or for measured-band assessment.
bool refreshOieImage(Image& image, const gpr::Observation& observations,
                     bool preserve_evaluated,
                     const std::function<void(Image&)>& predict);

bool restoreObservedImagesAndRefreshForces(
    const gpr::Observation& obs, NEBPath& path,
    std::vector<char>& image_observed_current,
    std::vector<char>& image_evaluated);

struct OieCurrentObservationState {
    bool restored_current_observations = false;
    int ci_idx = -1;
};

struct OieClimbingImageActivationState {
    bool ci_active = false;
    int ci_idx = -1;
};

[[nodiscard]] bool oieClimbingImageActivationCertificate(
    bool band_force_gate_ready, bool saddle_exists) noexcept;

/// The change of energy a measured image's climbing step predicts (NaN when
/// there is no prediction); see oieClimbingStepEnergyChange.
using OieClimbingEnergyChange = std::function<double(const NEBPath&, int)>;

/// g.d + d^T H d / 2 on the surrogate Hessian H at a measured image for the
/// climbing step d of applyOieMeasuredClimbingImageStep at the radius: the
/// trust-region step of the model with its lowest curvature reversed, in
/// the complement of the rigid motions. NaN without a negative curvature.
[[nodiscard]] double oieClimbingStepEnergyChange(const NEBPath& path,
                                                 int image_idx,
                                                 ActiveLearningSession& session,
                                                 bool project_rotations,
                                                 double radius);

/// The measured candidate's predicted saddle energy E + change does not
/// exceed the measured incumbent's.
[[nodiscard]] bool measuredClimbRefutesHandover(
    const NEBPath& path, int candidate_idx, int incumbent_idx,
    const OieClimbingEnergyChange& climb_change);

[[nodiscard]] OieCurrentObservationState restoreOieCurrentObservationsAndMarker(
    const gpr::Observation& obs, NEBPath& path, bool ci_active,
    int posterior_candidate_idx, int certified_ci_idx,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling,
    std::vector<char>& image_observed_current,
    std::vector<char>& image_evaluated,
    bool require_true_handover_certificate = false, int protected_ci_idx = -1,
    const OieClimbingEnergyChange& climb_change = {});

[[nodiscard]] OieClimbingImageActivationState updateOieClimbingImageActivation(
    const GPNEBConfig& config, NEBPath& path, bool ci_active,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling, int certified_ci_idx = -1,
    bool band_force_gate_ready = true);

/// Reconcile the measured climbing candidate with the refitted posterior.
void refreshOieClimbingImageAfterRefit(
    const GPNEBConfig& config, NEBPath& path, bool ci_active,
    int posterior_candidate_idx, int previous_ci_idx, int protected_ci_idx,
    const std::vector<double>& posterior_energy_variance,
    double variance_ceiling, const OieClimbingEnergyChange& climb_change = {});

[[nodiscard]] bool shouldStartTerminalSweep(
    double relaxed_gp_force, double max_chain_var, double uncertainty_threshold,
    bool has_true_force_eval, double max_true_force_eval, double conv_tol,
    bool ci_force_confident, bool ci_only_convergence_active = false);

struct GlobalLBFGSOptions {
    int memory = 20;
    double inverse_curvature = 0.01;
    double finite_difference = 1e-6;
    bool auto_scale = true;
    bool angle_reset = true;
    bool distance_reset = true;
    // Sketched L-BFGS history sub-sampling (Gower-Richtarik 2015
    // sketch-and-project view). 0 = use full history (standard
    // L-BFGS). 1 <= k < memory selects k pairs uniformly at random
    // per two-loop call.
    int sketch_history = 0;
    uint64_t sketch_seed = 1;
    // Nystrom-sketched chain Hessian for the L-BFGS H0 slot
    // (Frangella-Tropp-Udell SIMAX 2023, doi:10.1137/21M1466244).
    // When > 0, every outer iter builds a rank-k Nystrom approximation
    // of the chain Hessian via k Hessian-vector products (one per
    // sketch column, distributed across MPI ranks; see
    // gpr/optimization/SketchedHessianH0.h for the math layout). The
    // chain L-BFGS two-loop applies this in place of scalar gamma * I
    // as the initial inverse-Hessian estimate. Replicated apply with
    // O(n * k) cost; sub-second for n up to a few thousand and k <= 30.
    // 0 keeps the legacy scalar H0.
    int sketch_h0_rank = 0;
    // FD step for the Nystrom Hessian-vector probes (Angstrom for
    // Cartesian band coordinates). Small enough to stay inside the
    // L-BFGS quadratic-model trust region; large enough that two
    // gradient calls do not cancel to round-off.
    double sketch_h0_eps = 1e-3;
    /// See GPNEBConfig::lbfgs_newton_agreement.
    double newton_agreement = GPNEBConfig::kDefaultLbfgsNewtonAgreement;
};

/// One-shot stderr warning when max_move exceeds the 0.2 A L-BFGS
/// quadratic-model trust region (eOn default). Shared by
/// InternalLbfgsEngine and RgLbfgsEngine.
void emitMaxMoveTrustRegionWarning(double max_move, bool& warned);

[[nodiscard]] double maxBandMotion(const Eigen::VectorXd& step,
                                   Eigen::Index image_dof);

/// @brief Cap each Cartesian atom independently for a native band trial.
/// Return true if any triple changed.
[[nodiscard]] bool clipAtomicMoves(Eigen::VectorXd& trial, double max_move);

/// Unweighted per-atom Cartesian cap. @p max_move is a length in
/// Angstrom: the largest atom's Euclidean norm is scaled to at most
/// that length, and every other component of @p step takes the same
/// scale. This is not a mass-weighted Matter displacement. eOn weights
/// its cap by the Matter object; limitBandMotion and the dest engines'
/// atom clips do not divide the step by mass. Non-positive or
/// non-finite @p max_move returns a zero step. The numeric default
/// elsewhere stays 0.1.
[[nodiscard]] Eigen::VectorXd limitBandMotion(const Eigen::VectorXd& step,
                                              Eigen::Index image_dof,
                                              double max_move);

struct NEBBandObjectiveGeodesicOptions {
    bool enabled = false;
    int n_atoms = 0;
    std::vector<char> moving_atoms;
    // Atomic numbers (frame order) for the per-element-pair contact floor;
    // empty keeps the scalar endpoint bound alone.
    std::vector<int> atomic_numbers;
    // Fixed atoms the moving atoms must also stay off (GPNEBConfig).
    Eigen::VectorXd frozen_positions;
    std::vector<int> frozen_atomic_numbers;
    std::shared_ptr<const gpr::geometry::InternalCoordinateSet>
        internal_coordinates;
    // Minimum-interatomic-distance step limit (Goswami 2026 Eq. 5.3, r_limit
    // in [0, 1)): each atom's displacement is capped at
    // 0.5 * (1 - r_limit) * d_min, so a single step cannot close any contact
    // below r_limit * d_min. The trust radius catches feature-space
    // extrapolation; this catches the physically unacceptable geometry the
    // feature-space metric can miss. The endpoint minimum also fixes a
    // contact floor at r_limit * d_endpoint across all steps. <= 0 disables.
    double min_distance_ratio_limit = 0.0;
    std::array<double, 9> cell{};
    // Per-primitive internal trust radii derived from the band's own
    // discretization (internalTrustFromPathSpacing): a relaxation step may
    // change each internal by about one inter-image spacing before it jumps
    // past the resolution of the band itself. Empty disables the constraint;
    // entries <= 0 leave that primitive unconstrained. Units follow the
    // primitive (Angstrom for bonds, radians for angles/dihedrals), so no
    // cross-unit mixing enters the scale test.
    Eigen::VectorXd internal_trust_per_primitive;
};

// Median adjacent-image |dq_k| per primitive over the path: the band's own
// internal-coordinate discretization scale. Primitives the path does not
// traverse (zero median spacing) get 0 and stay unconstrained.
[[nodiscard]] Eigen::VectorXd internalTrustFromPathSpacing(
    const NEBPath& path,
    const gpr::geometry::InternalCoordinateSet& internal_coordinates);

class GlobalLBFGSObjective {
public:
    virtual ~GlobalLBFGSObjective() = default;

    [[nodiscard]] virtual Eigen::VectorXd positions() const = 0;
    [[nodiscard]] virtual Eigen::VectorXd force() const = 0;
    virtual void setPositions(const Eigen::VectorXd& positions) = 0;
    /// Whether a proposal preserves the objective's physical domain.
    /// Trust interpolation and projection must check the resulting point:
    /// a minimum pair distance does not define a convex set. An infeasible
    /// seed may recover without increasing its domain violation.
    [[nodiscard]] virtual bool stepAdmissible(const Eigen::VectorXd& from,
                                              const Eigen::VectorXd& to) const
    {
        return from.size() == to.size() && from.allFinite() && to.allFinite();
    }
    virtual bool refresh(bool finite_difference_step) = 0;
    [[nodiscard]] virtual Eigen::Index imageDof() const = 0;
    [[nodiscard]] virtual Eigen::VectorXd difference(
        const Eigen::VectorXd& a, const Eigen::VectorXd& b) const;
    [[nodiscard]] virtual Eigen::VectorXd stepPositions(
        const Eigen::VectorXd& positions, const Eigen::VectorXd& step) const;
    [[nodiscard]] virtual double maxMotion(const Eigen::VectorXd& step) const;
    /// Same unweighted per-atom Cartesian cap as limitBandMotion
    /// (Angstrom). Not a mass-weighted Matter displacement.
    [[nodiscard]] virtual Eigen::VectorXd limitMotion(
        const Eigen::VectorXd& step, double max_move) const;
    /// Merit function value at the current positions (after refresh): the
    /// sum of the surrogate energies of the images this objective moves.
    /// NaN when the objective has no energy (the default), in which case a
    /// trust-region engine cannot form a reduction ratio and must decline.
    [[nodiscard]] virtual double merit() const
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    /// Remove, image by image, the component of @p v along the band
    /// tangent (the nudging projector P_perp). The identity when the
    /// objective has no band structure.
    [[nodiscard]] virtual Eigen::VectorXd projectPerpendicular(
        const Eigen::VectorXd& v) const
    {
        return v;
    }
    /// Retraction onto equal arc-length spacing after a perpendicular step
    /// (the string method's re-spacing). Surrogate data must be refreshed
    /// afterwards. No-op by default.
    virtual void respace() { }
};

class NEBBandObjective final : public GlobalLBFGSObjective {
public:
    explicit NEBBandObjective(NEBPath& path, std::function<bool()> refresh = {},
                              NEBBandObjectiveGeodesicOptions geodesic = {},
                              int fixed_image_index = -1,
                              std::vector<char> active_images = {});

    [[nodiscard]] Eigen::VectorXd positions() const override;
    [[nodiscard]] Eigen::VectorXd force() const override;
    void setPositions(const Eigen::VectorXd& positions) override;
    [[nodiscard]] bool stepAdmissible(const Eigen::VectorXd& from,
                                      const Eigen::VectorXd& to) const override;
    bool refresh(bool finite_difference_step) override;
    [[nodiscard]] Eigen::Index imageDof() const override;
    [[nodiscard]] Eigen::VectorXd stepPositions(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& step) const override;
    [[nodiscard]] double merit() const override;
    [[nodiscard]] Eigen::VectorXd projectPerpendicular(
        const Eigen::VectorXd& v) const override;
    void respace() override;

    /// Replace the active-image mask. The optimisation vector is
    /// n_interior * per whatever the mask holds, so narrowing it mid-relaxation
    /// changes which images move, not the problem dimension. The caller owns
    /// resetting the optimizer: the curvature history was accumulated over a
    /// different set of moving images.
    void setActiveImages(std::vector<char> active_images);
    [[nodiscard]] const std::vector<char>& activeImages() const noexcept
    {
        return active_images_;
    }
    /// Number of requested geodesic retractions that failed and therefore
    /// used the explicitly reported Cartesian trial.
    [[nodiscard]] std::size_t geodesicRetractionFallbacks() const noexcept
    {
        return geodesic_retraction_fallbacks_;
    }

private:
    NEBPath& path_;
    std::function<bool()> refresh_;
    NEBBandObjectiveGeodesicOptions geodesic_;
    gpr::geometry::ElementPairContactFloor contact_floor_;
    int fixed_image_index_ = -1;
    std::vector<char> active_images_;
    bool clean_ = false;
    mutable std::size_t geodesic_retraction_fallbacks_ = 0;

    [[nodiscard]] bool imageIsActive(int image_idx) const;
    [[nodiscard]] bool hasFrozenContacts() const noexcept;
};

ProposalAcquisitionTarget holdOieUnsupportedImages(
    NEBBandObjective& objective, const Eigen::VectorXd& accepted_positions,
    const std::vector<char>& blocked_images);

/// Band diagnostic stream. A search sets it from its verbose flag;
/// otherwise the lines stay on std::cout.
std::ostream& bandLog();

/// Trust cap for one L-BFGS band step.
///
/// The configured cap is kept while the residual is still falling, and
/// for any cap above the 0.2 A band trust. A step that saturates a cap
/// inside that trust and does not reduce the residual has stopped on a
/// curvature limit cycle: when that residual is already inside
/// kappa * cap and at most lbfgs_newton_agreement (default 2 eV/A), the
/// next cap is 1/kappa, and not below 1e-4 A. That length changes the
/// force by 1 eV/A, so it stays within a factor of two of the Newton
/// step only up to that residual. A larger residual keeps the configured
/// cap, because 1/kappa would undershoot the Newton step and stall a
/// descent that the band trust still finishes. A descent that is still
/// improving, or that never saturates the cap, is unchanged.
struct CurvatureStepCap {
    bool saturated = false;
    double force_before = 0.0;
    double limit = 0.0;

    void reset() noexcept
    {
        saturated = false;
        force_before = 0.0;
        limit = 0.0;
    }

    [[nodiscard]] double resolve(
        double max_move, double kappa, double force_motion,
        double newton_agreement = GPNEBConfig::kDefaultLbfgsNewtonAgreement)
    {
        double used = max_move;
        if (limit > 0.0 && std::isfinite(limit) && limit < used) used = limit;
        // 0.2 A is the band trust (warnIfMaxMoveExceedsTrustRegion).
        // A larger cap is an unclipped step, not the limit cycle.
        constexpr double kBandTrust = 0.2;
        const bool stopped = saturated && std::isfinite(force_before) &&
                             std::isfinite(force_motion) &&
                             force_motion >= force_before * (1.0 - 1.0e-8);
        if (!(stopped && std::isfinite(max_move) && max_move > 0.0 &&
              max_move <= kBandTrust && kappa > 0.0 && std::isfinite(kappa) &&
              force_motion > 0.0 && force_motion < kappa * max_move)) {
            return used;
        }
        // F/kappa is the Newton step and 1/kappa changes the force by
        // 1 eV/A, so the ratio of the two lengths is F. Above
        // newton_agreement the stored 1/kappa cap is shorter than that
        // Newton step by more than the agreement factor. The extended LJ
        // pentamer hits this at F = 11 eV/A (kappa 164 eV/A^2): the 0.1 A
        // trust reaches the reference barrier and 0.006 A does not. The
        // narrow climb (F about 1.8) and the Muller-Brown handoff
        // (F about 1.2) stay under the default 2 eV/A.
        if (force_motion > newton_agreement) return used;
        constexpr double kFloor = 1.0e-4;
        const double shrunk = std::max(1.0 / kappa, kFloor);
        if (shrunk < used) {
            bandLog() << "[band] curvature-cap " << used << " -> " << shrunk
                      << " kappa=" << kappa << " force=" << force_motion
                      << std::endl;
            limit = shrunk;
            used = shrunk;
        }
        return used;
    }

    void observe(double step_motion, double configured_max_move,
                 double force_motion) noexcept
    {
        saturated = std::isfinite(step_motion) &&
                    std::isfinite(configured_max_move) &&
                    configured_max_move > 0.0 &&
                    step_motion >= configured_max_move * (1.0 - 1.0e-8);
        if (saturated && std::isfinite(force_motion))
            force_before = force_motion;
    }
};

class GlobalLBFGSOptimizer {
public:
    explicit GlobalLBFGSOptimizer(GlobalLBFGSOptions options = {});

    void reset();
    bool update(const GlobalLBFGSObjective& objective,
                const Eigen::VectorXd& r1, const Eigen::VectorXd& r0,
                const Eigen::VectorXd& f1, const Eigen::VectorXd& f0);
    bool step(GlobalLBFGSObjective& objective, double max_move,
              std::optional<double> initial_inverse_curvature = std::nullopt);

    // Rebuild the Nystrom-sketched H0 from a fresh batch of
    // Hessian-vector products at the current band position. No-op
    // when options_.sketch_h0_rank <= 0. Intended to be called once
    // per outer iter (the same cadence that adds a new (s, y) pair to
    // the L-BFGS history); the sketch then services every two-loop
    // call until the next rebuild.
    //
    // The HvP functor must compute H * v at the current band geometry
    // (e.g. via FD on the band-force functor). Since the band force can
    // be collective, every rank evaluates every probe in the same order.
    void rebuildSketchedH0(
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& hvp,
        int n_dof);

    /// Mark the climbing-image segment for exclusion when its secant
    /// contribution is nonpositive. Positive reflected curvature contributes
    /// to both the history and inverse-curvature scale. Negative offset
    /// disables the block policy.
    void setCurvatureExclusion(Eigen::Index offset, Eigen::Index len) noexcept
    {
        curvature_exclude_offset_ = offset;
        curvature_exclude_len_ = len;
    }

    [[nodiscard]] int iteration() const
    {
        return iteration_;
    }
    [[nodiscard]] int historySize() const
    {
        return static_cast<int>(s_history_.size());
    }
    [[nodiscard]] double lastCurvatureDot() const
    {
        return last_curvature_dot_;
    }
    // Curvature scale kappa = (s . y) / (s . s) along the most recent
    // accepted L-BFGS step -- the Rayleigh quotient of the (band) Hessian
    // in the step direction. CurvatureStepCap turns this into the trust
    // cap after a saturated step inside the 0.2 A band trust that did
    // not reduce the residual, once that residual is inside kappa * cap.
    // The next cap is 1/kappa when the residual is at most
    // lbfgs_newton_agreement. A static cap of 0.1 A against
    // kappa ~ 1.8e3 eV/A^2 plateaus the band force near kappa * cap
    // (about 180 eV/A). That residual is above the default agreement
    // bound, so 1/kappa would undershoot the Newton step and the
    // configured cap is kept. A residual that is still falling keeps
    // the configured cap.
    // Returns 0 when no positive curvature pair has been recorded yet.
    [[nodiscard]] double lastCurvatureScale() const
    {
        if (s_history_.empty()) return 0.0;
        const double ss = s_history_.back().squaredNorm();
        if (!(ss > 0.0) || !std::isfinite(last_curvature_dot_)) return 0.0;
        const double kappa = last_curvature_dot_ / ss;
        return (std::isfinite(kappa) && kappa > 0.0) ? kappa : 0.0;
    }

private:
    void clearHistory();
    void warnIfMaxMoveExceedsTrustRegion(double max_move);
    [[nodiscard]] Eigen::VectorXd getStep(
        GlobalLBFGSObjective& objective, double max_move,
        const Eigen::VectorXd& force, const Eigen::VectorXd& positions,
        std::optional<double> initial_inverse_curvature);

    GlobalLBFGSOptions options_;
    int iteration_ = 0;
    std::deque<Eigen::VectorXd> s_history_;
    std::deque<Eigen::VectorXd> y_history_;
    std::deque<double> rho_history_;
    Eigen::VectorXd r_prev_;
    Eigen::VectorXd f_prev_;
    double last_curvature_dot_ = 0.0;
    Eigen::Index curvature_exclude_offset_ = -1;
    Eigen::Index curvature_exclude_len_ = 0;
    bool max_move_warned_ = false;
    CurvatureStepCap curvature_cap_;
    uint64_t sketch_rng_state_ = 0;  // splitmix64 state; 0 = uninitialized
    // Nystrom-sketched chain Hessian H0. nullptr when sketch_h0_rank
    // is 0 (default = scalar H0). Lazily constructed on first step()
    // once n_dof is known from the objective; rebuilt every outer iter
    // from k band Hessian products. See gpr/optimization/SketchedHessianH0.h.
    std::unique_ptr<gpr::optim::SketchedHessianH0> sketched_h0_;
};

/// Extracted inner-band engine. The live GP-OIE burst
/// stays in gpNEB(); this type is the BandRelaxationEngine surface the
/// inner L-BFGS already is. Delegates to GlobalLBFGSOptimizer so the
/// existing step/reset/sketch contract is bit-identical.
class BandRelaxationEngine {
public:
    virtual ~BandRelaxationEngine() = default;
    virtual void reset() = 0;
    virtual bool step(
        GlobalLBFGSObjective& objective, double max_move,
        std::optional<double> initial_inverse_curvature = std::nullopt) = 0;
    virtual void rebuildSketchedH0(
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& hvp,
        int n_dof) = 0;
    virtual void setCurvatureExclusion(Eigen::Index offset,
                                       Eigen::Index len) noexcept = 0;
    [[nodiscard]] virtual int iteration() const = 0;
    [[nodiscard]] virtual int historySize() const = 0;
    [[nodiscard]] virtual double lastCurvatureDot() const = 0;
    [[nodiscard]] virtual double lastCurvatureScale() const = 0;
};

class InternalLbfgsEngine final : public BandRelaxationEngine {
public:
    explicit InternalLbfgsEngine(GlobalLBFGSOptions options = {})
        : impl_(options)
    {
    }

    void reset() override
    {
        impl_.reset();
    }
    bool step(
        GlobalLBFGSObjective& objective, double max_move,
        std::optional<double> initial_inverse_curvature = std::nullopt) override
    {
        return impl_.step(objective, max_move, initial_inverse_curvature);
    }
    void rebuildSketchedH0(
        const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& hvp,
        int n_dof) override
    {
        impl_.rebuildSketchedH0(hvp, n_dof);
    }
    void setCurvatureExclusion(Eigen::Index offset,
                               Eigen::Index len) noexcept override
    {
        impl_.setCurvatureExclusion(offset, len);
    }
    [[nodiscard]] int iteration() const override
    {
        return impl_.iteration();
    }
    [[nodiscard]] int historySize() const override
    {
        return impl_.historySize();
    }
    [[nodiscard]] double lastCurvatureDot() const override
    {
        return impl_.lastCurvatureDot();
    }
    [[nodiscard]] double lastCurvatureScale() const override
    {
        return impl_.lastCurvatureScale();
    }

    bool update(const GlobalLBFGSObjective& objective,
                const Eigen::VectorXd& r1, const Eigen::VectorXd& r0,
                const Eigen::VectorXd& f1, const Eigen::VectorXd& f0)
    {
        return impl_.update(objective, r1, r0, f1, f0);
    }

private:
    GlobalLBFGSOptimizer impl_;
};

/// Propose one geometry step from a fully measured NEB band. The source path
/// remains unchanged; finite-difference curvature is disabled because forces
/// away from the source geometry have not been observed.
/// If path-derived internal limits collapse the step below training-coordinate
/// resolution, retry in Cartesian coordinates with displacement/contact limits.
/// An unresolved Cartesian step is rejected rather than reported as a proposal.
enum class MeasuredNebStepStatus {
    NotRequested,
    Proposed,
    InvalidPath,
    InvalidSelection,
    InvalidImageState,
    InvalidPosteriorSample,
    MissingMeasurement,
    NonFiniteForce,
    Stationary,
    OptimizerRejected,
};

[[nodiscard]] const char* measuredNebStepStatusName(
    MeasuredNebStepStatus status) noexcept;

[[nodiscard]] std::vector<Eigen::VectorXd> proposeMeasuredNebStep(
    const NEBPath& path, const GPNEBConfig& config, int selected_image = -1,
    MeasuredNebStepStatus* status = nullptr);

/// Materialize a joint posterior E/G sample on every interior image and run
/// the production measured-band NEB action. The source path remains unchanged.
[[nodiscard]] std::vector<Eigen::VectorXd> proposePsBaxSampledNebStep(
    const NEBPath& path, const Eigen::VectorXd& interior_observation_sample,
    const GPNEBConfig& config, MeasuredNebStepStatus* status = nullptr);

struct PsBaxActionProposal {
    ProposalAcquisitionTarget target;
    MeasuredNebStepStatus status = MeasuredNebStepStatus::NotRequested;
    double force_variance = std::numeric_limits<double>::quiet_NaN();
    bool trust_projected = false;
    bool trust_certified = false;
};

using PsBaxTrustProjector = std::function<bool(Eigen::VectorXd&)>;
using PsBaxTrustCertificate = std::function<bool(const Eigen::VectorXd&)>;

/// Draw a joint E/G band realization, execute one production NEB action, and
/// return the trust-certified action output with largest unresolved force
/// variance. The accepted band and GP training set remain unchanged.
[[nodiscard]] PsBaxActionProposal proposePsBaxActionAcquisition(
    const NEBPath& path, gpr::GaussianProcessRegression& gp,
    const gpr::Observation& training_obs, const GPNEBConfig& config,
    std::uint64_t posterior_seed, const PsBaxTrustProjector& project_to_trust,
    const PsBaxTrustCertificate& trust_certified);

/// Materialize a selected saddle stencil from exact observations before
/// proposing its measured NEB step. The source path remains unchanged.
[[nodiscard]] std::vector<Eigen::VectorXd> proposeCertifiedMeasuredNebStep(
    const NEBPath& path, const gpr::Observation& observations,
    const GPNEBConfig& config, int selected_image,
    MeasuredNebStepStatus* status = nullptr);

/// Materialize a selected saddle stencil from the session's durable
/// current-chain certificates before proposing its measured NEB step.
[[nodiscard]] std::vector<Eigen::VectorXd> proposeCertifiedMeasuredNebStep(
    const NEBPath& path, const ActiveLearningSession& session,
    const GPNEBConfig& config, int selected_image,
    MeasuredNebStepStatus* status = nullptr);

/// Derive distinct owner-local growth candidates from a measured NEB step and
/// the observed local trajectory. Trust and posterior ranking remain caller
/// policies because they depend on the active image model.
[[nodiscard]] std::vector<Eigen::VectorXd> oieRecoveryGrowthCandidates(
    const Eigen::VectorXd& source, const Eigen::VectorXd& measured_proposal,
    const gpr::Observation& local_observations);

[[nodiscard]] int selectOieRecoveryGrowthCandidate(
    const std::vector<char>& admissible, const std::vector<double>& variances,
    const std::vector<double>& trust_distances, int measured_step_index,
    int secant_backtrack_index);

/// Build a candidate band that moves only the selected interior image to its
/// proposed position. This lets one oracle call produce a fully measured band
/// whose true-force merit can be compared with the current anchor.
[[nodiscard]] std::vector<Eigen::VectorXd> isolateBandProposalImage(
    const NEBPath& source,
    const std::vector<Eigen::VectorXd>& proposed_positions, int selected_image);

struct MeasuredBandProposalAssessment {
    bool fully_measured = false;
    bool accept = false;
    std::optional<double> inverse_curvature;
};

/// Compare two fully measured bands and derive a scalar inverse-Hessian seed
/// from their exact NEB-force secant. Incomplete oracle state yields an empty
/// assessment.
[[nodiscard]] MeasuredBandProposalAssessment assessMeasuredBandProposal(
    const NEBPath& source, const NEBPath& candidate);

/// Return descending true NEB-force norms for a fully measured band, or the
/// physical maximum atomic force of a selected measured climbing image.
/// An empty profile denotes incomplete or non-finite oracle data.
[[nodiscard]] std::vector<double> measuredBandForceProfile(
    const NEBPath& path, int climbing_image = -1);

/// Assess a measured single-image climbing recovery without altering its
/// terminal saddle-force certificate.
[[nodiscard]] MeasuredResidualStepAssessment assessMeasuredClimbingStep(
    const NEBPath& source, const NEBPath& candidate, int climbing_image);

/// Select the force-limiting interior image of a fully measured band.
/// Returns -1 when any required oracle value is unavailable or non-finite.
[[nodiscard]] int selectMeasuredBandForceTarget(const NEBPath& path);

/// Replace an accepted path with a fully measured candidate without dropping
/// its exact oracle state. Returns false for incompatible or incomplete bands.
/// A selected climbing image permits a measured update of that image alone.
[[nodiscard]] bool commitMeasuredBandCandidate(
    NEBPath& accepted_path, const NEBPath& measured_candidate,
    int climbing_image = -1);

[[nodiscard]] bool shouldAcceptMeasuredBandCandidate(
    double candidate_max_force, double anchor_max_force) noexcept;

[[nodiscard]] bool shouldAcceptMeasuredBandCandidate(
    const std::vector<double>& candidate_force_profile,
    const std::vector<double>& anchor_force_profile) noexcept;

/// Empirical scale of the posterior variance from one measurement: the
/// squared force prediction error over the reported force variance (plus
/// the likelihood noise per coordinate), floored at one.
[[nodiscard]] double measuredVarianceCalibration(double force_error,
                                                 double reported_force_variance,
                                                 Eigen::Index dof,
                                                 double noise_variance);

/// Largest ratio of squared force error to reported variance that a
/// calibrated posterior produces 95 times in 100, for `dof` force
/// components: the upper 95% point of a chi-square variable over its
/// degrees of freedom. 2.1 at 6 components, 1.52 at 24, 1.16 at 234.
[[nodiscard]] double posteriorSquaredErrorBound(Eigen::Index dof);

/// A drift step is not a move the posterior supports when the measured
/// squared force error, over the posterior's expected squared error (the
/// gradient-variance trace plus the likelihood noise on each coordinate),
/// exceeds posteriorSquaredErrorBound, or when that expected error is zero
/// and the residual is not. A ratio of one is the mean of a calibrated
/// posterior, which half of its own steps exceed, so one is not the cut.
[[nodiscard]] bool driftAdvanceOutsidePosterior(double force_error,
                                                double reported_force_variance,
                                                Eigen::Index dof,
                                                double noise_variance);

/// Restore the outer's starting band only when that outer kept a certified
/// drift, the contradicting oracle row is that band geometry, and the
/// measured force error is outside the posterior. A refused drift, or a
/// residual at some other geometry, leaves the band where it is.
[[nodiscard]] bool keptDriftOutsidePosterior(
    bool kept_advance, bool measured_on_band, double force_error,
    double reported_force_variance, Eigen::Index dof, double noise_variance);

/// Adapt the measured-error radius independently of the exploration schedule.
[[nodiscard]] double gradientFidelityTrustRadius(const GPNEBConfig& config,
                                                 double radius,
                                                 double fidelity);

/// Climb along the resolved negative mode of the climbing image's secant.
/// Every other outcome clears the direction, so the climb follows the live
/// path tangent.
void installSecantClimbingDirection(NEBPath& path,
                                    ActiveLearningSession* session,
                                    const GPNEBConfig& config);
}  // namespace detail

/// Posterior factorizations of one GP-NEB or OCINEB search.
/// hssvd counts stable-basis factorizations. cholesky counts dense
/// training-covariance factorizations. Both stay zero until a search
/// records them.
struct PosteriorFactorizationCounts {
    std::size_t hssvd = 0;
    std::size_t cholesky = 0;
};

/// While one of these is alive, runGpOieNeb adds the band GP's new
/// factorizations to counts. Nested scopes add to the innermost counts.
class PosteriorFactorizationScope {
public:
    explicit PosteriorFactorizationScope(PosteriorFactorizationCounts& counts);
    ~PosteriorFactorizationScope();
    PosteriorFactorizationScope(const PosteriorFactorizationScope&) = delete;
    PosteriorFactorizationScope& operator=(const PosteriorFactorizationScope&) =
        delete;

private:
    PosteriorFactorizationCounts* previous_;
};

/// Push a GPNEBConfig onto a GP: profile first, then the explicit
/// objective and every switch keyed on the effective objective.
void applyConfigToGP(const GPNEBConfig& config,
                     gpr::GaussianProcessRegression& gp);

/**
 * @brief Result of GP-NEB optimization.
 */
enum class GPNEBStopReason {
    /// No terminal condition has been assigned, a certificate refused the
    /// geometry that met the force condition, or the search stopped above
    /// the force tolerance with outer iterations left.
    Unspecified,
    /// The requested force and certificate conditions were satisfied.
    Converged,
    /// No outer iteration of the configured budget is left.
    IterationBudget,
    /// The shared monotonic wall-clock deadline was reached.
    WallClockLimit,
};

struct GPNEBResult {
    std::unique_ptr<NEBPath> path;
    bool converged = false;
    GPNEBStopReason stop_reason = GPNEBStopReason::Unspecified;
    GPNEBConvergenceStatus convergence_status =
        GPNEBConvergenceStatus::NotConverged;
    /// The vibrational-index gate ran on this result.
    bool index_checked = false;
    /// A force-quiet point failed the index-1 gate, and no budget remains or
    /// the band shows no way on.
    bool index_refused = false;
    /// The gate stepped the climbing image; the caller resumes the search.
    bool index_continue = false;
    int index_negative = 0;
    int index_unresolved = 0;
    double index_resolution = 0.0;
    /// True-surface force evaluations spent by the gate. The surrogate
    /// Hessian does not contribute.
    int index_gate_true_calls = 0;
    // Aggregate count (kept for back-compat). Equal to
    //   oracle_calls_endpoints
    //   + oracle_calls_initial
    //   + oracle_calls_outer
    //   + oracle_calls_validation.
    // Use oracle_calls_to_convergence for the algorithmic-cost number
    // (excludes the post-convergence PES validation pass).
    int oracle_calls = 0;
    /// Rows loaded from a seed file before the search. They are not
    /// included in oracle_calls.
    int prior_observations = 0;
    // Endpoint evaluations (always 2 in standard runs, evaluated once
    // before the outer loop).
    int oracle_calls_endpoints = 0;
    // Initial-design intermediate evaluations (zero for OIE/GP-OIE
    // modes; n_im-2 for Standard/AIE).
    int oracle_calls_initial = 0;
    // Worst-image acquisitions made inside the outer loop. Exactly one
    // per outer iter in OIE/GP-OIE.
    int oracle_calls_outer = 0;
    // Post-convergence full-chain re-evaluation. Cosmetic cost: makes
    // barrier_energy / max_energy_image PES-true rather than
    // GP-predicted. NOT part of the algorithmic cost-to-convergence.
    int oracle_calls_validation = 0;
    int hyperparameter_refits = 0;
    int fixed_theta_refreshes = 0;
    int outer_iterations = 0;
    int max_energy_image = 0;
    /// Oracle force, in the stopping norm, at the geometry in
    /// `max_energy_image`, on every exit. Infinity while that geometry
    /// has no oracle row.
    double returned_true_force = std::numeric_limits<double>::infinity();
    // Forward barrier: E_saddle - E_reactant (image[0]).
    double barrier_energy = 0.0;
    // Reverse barrier: E_saddle - E_product (image[N-1]). For
    // exothermic reactions this is the larger number (the barrier the
    // product must climb to reach the saddle); for endothermic, it's
    // the smaller. Reported together with barrier_energy so the kinetic
    // picture (rate in either direction) is fully visible without
    // recomputing from the path.
    double reverse_barrier_energy = 0.0;
    // The band's own saddle, retained when dimer refinement later
    // overwrites barrier_energy / reverse_barrier_energy with the
    // refined saddle's. Both directions are kept so each stage reports a
    // consistent pair: forward minus reverse is E_product - E_reactant
    // for either stage, since the endpoints do not move. NaN until the
    // band produces a barrier.
    double ci_barrier_energy = std::numeric_limits<double>::quiet_NaN();
    double ci_reverse_barrier_energy = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> max_force_history;
    // Per-outer-iteration band trace (energies, posterior variance,
    // hyperparameters). Populated only when GPNEBConfig::record_band_trace is
    // set; empty otherwise. Used by the driver's h5 / con-v2 trace writers and
    // by the variance-collapse diagnosis.
    std::vector<OieBandTraceRecord> band_trace;
    // Composition-level outer-iter snapshots for golden-trace regression.
    // Populated only when GPNEBConfig::record_composition_trace is set.
    std::vector<OuterIterCompositionTraceRecord> composition_trace;
    /// Post-convergence force-stop stencil. Counted as validation, not
    /// as another force-loop search.
    int force_stop_certificate_calls = 0;
    bool force_stop_certified = false;
    /// The climbing image and any measured stencil are the saddle
    /// stage's starting point. A deferred stop measured nothing.
    bool force_stop_hand_off = false;
    /// The saddle owns the index. This stage did not measure a stencil.
    bool force_stop_deferred = false;
    /// The stencil was measured and did not resolve an index. A following
    /// saddle stage also receives a minimum, with no negative mode, this way.
    bool force_stop_inconclusive = false;
    /// Stencils of this result. A session copies its cache here before
    /// the certificate, so a resumed band reuses its own measurements
    /// and not those of another potential.
    std::shared_ptr<ForceStopStencilCache> force_stop_stencil_cache;
    Eigen::MatrixXd force_stop_positions;
    /// Orthonormal Cartesian directions of that stencil, one column each.
    Eigen::MatrixXd force_stop_directions;
    Eigen::MatrixXd force_stop_gradients;
    Eigen::VectorXd force_stop_energies;
    /// Lowest Cartesian modes of the measured Hessian, lowest first.
    Eigen::MatrixXd force_stop_modes;
    double force_stop_displacement = 0.0;
    bool force_stop_center_reused = false;
    double force_stop_wall_s = 0.0;
    /// Mode probes from certifyAdaptiveStencilIndex, rows of positions and
    /// gradients, plus the bounds that fixed the index. Empty when that
    /// refinement was not run.
    Eigen::MatrixXd force_stop_refinement_positions;
    Eigen::MatrixXd force_stop_refinement_gradients;
    double force_stop_negative_upper = 0.0;
    double force_stop_positive_lower = 0.0;
    double force_stop_negative_pair_upper = 0.0;
    bool force_stop_refinement_recorded = false;
    bool force_stop_refinement_higher_order = false;
    /// Stable-basis factorizations of the band GP. Filled for a result
    /// rebuilt from the C API. Zero for a result returned by gpNEB itself.
    long hssvd_factorizations = 0;
    /// Dense Cholesky factorizations of that GP's training covariance.
    long cholesky_factorizations = 0;
    // Algorithmic cost: endpoints + initial design + outer-iter
    // acquisitions. Excludes validation pass.
    int oracle_calls_to_convergence() const
    {
        return oracle_calls_endpoints + oracle_calls_initial +
               oracle_calls_outer;
    }
    /// Reason for a search that ends without convergence: the budget when no
    /// outer iteration is left, and none for a stall or a refused geometry.
    [[nodiscard]] static constexpr GPNEBStopReason unconvergedReason(
        long begun, long budget) noexcept
    {
        return begun >= budget ? GPNEBStopReason::IterationBudget
                               : GPNEBStopReason::Unspecified;
    }
    /// Take back a convergence that a certificate or a measurement refutes.
    /// A search that had stopped for another reason keeps that reason.
    void withdrawConvergence(
        GPNEBStopReason reason = GPNEBStopReason::Unspecified)
    {
        converged = false;
        convergence_status = GPNEBConvergenceStatus::NotConverged;
        if (stop_reason == GPNEBStopReason::Converged) stop_reason = reason;
    }
    /// Harmonic prefactor halves for reactant, transition and product.
    /// Empty when this search did not compute that point. Owned by the
    /// result, so a later search does not replace them.
    std::array<std::optional<gpr::htst::Half>, 3> harmonic_halves{};
};

/**
 * @brief Run GP-accelerated NEB.
 *
 * @param oracle Energy/gradient evaluation function
 * @param initial Initial state positions (flat)
 * @param final_state Final state positions (flat)
 * @param n_images Number of intermediate images
 * @param config NEB configuration
 * @param session Optional active-learning session used to share observations
 *                and restore session state
 * @return GPNEBResult
 */
GPNEBResult gpNEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  const GPNEBConfig& config = {},
                  ActiveLearningSession* session = nullptr);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_GPNEB_H_
