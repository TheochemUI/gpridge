// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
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
 * with QuickMin inner relaxation, posterior-variance acquisition,
 * and an oracle-eval per outer iter (Garrido Torres / Koistinen
 * style).
 *
 * @see NEBPath, AcquisitionStrategy, GaussianProcessRegression
 */

#ifndef GPR_NEB_GPNEB_H_
#define GPR_NEB_GPNEB_H_

#include <Eigen/Dense>
#include <functional>
#include <memory>
#include <vector>

#include "AcquisitionStrategy.h"
#include "NEBPath.h"
#include "Session.h"                // gpr::neb::ActiveLearningSession
#include "gpr/Enums.h"              // gpr::HyperparameterOptimizationMode
#include "structures/Structures.h"  // gpr::UncertaintyMode

namespace gpr {
class TrustRadius;

namespace neb {

/**
 * @brief NEB evaluation mode.
 */
enum class NEBMode {
    Standard,  // All images evaluated every iteration (no GP)
    AIE,       // All Images Evaluated with GP inner relaxation
               // (legacy: every iter retrains, oracle every image)
    OIE,       // One Image Evaluated per iteration (GP-accelerated)
    GP_AIE,    // Compatibility spelling for the GP-OIE branch.
    GP_OIE,  // GP inner relaxation, then one oracle eval at the selected image.
};

/**
 * @brief Posterior variance estimator: positions -> scalar predictive
 *        variance of the energy (or any monotonic proxy for "how uncertain
 *        is my current surrogate at these positions"). Consumed by
 *        OIE acquisition strategies (MaxVariance, UCB, ThompsonSampling).
 *
 * Default binding: returns 1.0 (constant) which degrades MaxVariance/UCB/
 * ThompsonSampling to MaxForce + random noise -- the legacy behaviour.
 *
 * Production bindings wrap
 * GaussianProcessRegression::calculateVarianceDispatched so the Laplace mixture
 * variance drives OIE image selection (more force calls on genuinely uncertain
 * images, fewer where the GP is already confident).
 */
using VarianceEstimator =
    std::function<double(const Eigen::VectorXd& positions)>;

/**
 * @brief Configuration for GP-NEB.
 */
struct GPNEBConfig {
    NEBMode mode = NEBMode::GP_OIE;
    double conv_tol = 0.01;  // max force convergence
    int max_outer_iter = 50;
    int max_inner_iter = 100;           // GP inner relaxation iterations
                                        // (legacy AIE branch only)
    double inner_step_size = 0.01;      // steepest descent step on GP surface
    double spring_constant = 0.1;       // = k_max for the energy-
                                        // weighted variable spring
    double spring_constant_min = -1.0;  // k_min for the variable
                                        // spring. Negative => derive
                                        // as 0.1 * spring_constant
                                        // at NEBPath construction.
    bool climbing_image = true;
    double ci_activation_tol = 0.5;  // GP-relaxed max NEB force at
                                     // which climbing image activates.
                                     // Matches MATLAB T_CIon_gp.

    // Uncertainty-convergence threshold (variance, eV^2). One of
    // the two gates for the Acq. 2 phase switch (the other is
    // phase1_min_iter). Tighter is better when combined with
    // warm-start hyperparam optimization: Phase 1 explores until
    // the GP is genuinely confident across the chain (max chain
    // variance < unc_convergence) before CI activation. Looser
    // thresholds let CI start while the GP still has high
    // variance at the saddle region, leaving Phase 2 oracle
    // samples chasing a GP that has not yet learned the saddle.
    // 0.05 eV^2 (~0.22 eV posterior std) is the empirically right
    // setting for PET-MAD HCN; tune to 0.0025 (canonical, 0.05 eV
    // std) for EMT-scale benches where variance lands in 1e-3 eV^2.
    double unc_convergence = 0.05;

    // Minimum number of outer iters of pure exploration before the
    // phase-2 (CI) transition is allowed to fire. The Acq. 2
    // variance gate alone is unsafe in practice: at iter 0 the GP
    // posterior variance can be degenerately small (sparse data +
    // broad data-driven length scale -> kernel decays slowly ->
    // posterior variance near magnSigma2_prior ~ 0). Without a
    // floor on iter count, ci_active flips at iter 0 and the
    // climb force is applied while the GP has no oracle data on
    // any intermediate image, blowing up the chain. The variance
    // gate AND outer >= phase1_min_iter must both hold for the
    // phase transition.
    int phase1_min_iter = 10;
    int n_atoms = 0;  // for IDPP
    bool use_idpp = true;
    bool use_sidpp = false;  // sequential IDPP for initial path
    double sidpp_alpha = 0.33;
    // Geometric (cubic-potential) NEB spring: F_par = k*(d_n^2 -
    // d_p^2)*tau. Perpendicular spring contribution cancels exactly
    // under transverse perturbations of dense meshes; K_eff = 4 k s
    // auto-softens dense chains. Lets the GP-NEB use significantly
    // more images without the small-spacing + stiff-k explosion.
    bool use_geometric_spring = false;
    AcquisitionType acquisition = AcquisitionType::ThompsonSampling;
    double ucb_kappa = 1.0;
    int evals_per_iter = 1;    // OIE: images per outer iteration
    bool use_triplet = false;  // evaluate i-1, i, i+1
    unsigned int seed = 42;
    bool verbose = true;
    bool has_initial_path = false;
    EigenMatrix initial_path;

    // ---- GP-OIE-specific knobs (mirror gprd CLI surface) ----------------
    //
    // Mirror of the dimer's --uncertainty-mode / --use-psis-laplace /
    // --use-delta-method / --rff-features chain so the gprn driver can
    // exercise the same layered MAP / LAPLACE_SLICE / RFF arms as gprd.
    // Each knob is forwarded one-to-one onto the freshly built
    // GaussianProcessRegression in the GP-OIE branch (see GPNEB.cpp).
    //
    // No hidden across-iter cache state on the GP: each outer iter
    // retrains from scratch on the accumulated training observations
    // (matches the cache-free post-PR-redesign rule).
    gpr::UncertaintyMode uncertainty_mode = gpr::UncertaintyMode::MAP;
    bool use_psis_laplace = false;
    bool use_psis_deterministic = true;
    bool use_delta_method = false;
    int rff_features = 0;
    int scalapack_block_size = 0;
    int scalapack_nprow = 0;
    gpr::HyperparameterOptimizationMode hyperparameter_mode =
        gpr::HyperparameterOptimizationMode::SCG;
    int max_inner_iter_gp = 20;    // GP-OIE inner relaxation steps:
                                   // upper bound on QuickMin steps
                                   // per outer iter. Both phases
                                   // typically exit early on the
                                   // unc gate or trust rejection,
                                   // so the cap is the safety
                                   // ceiling that prevents an
                                   // un-anchored inner loop from
                                   // drifting the chain far from
                                   // training in one outer iter
                                   // (20 steps * 0.04 max_step =
                                   // 0.8 A movement upper bound).
    double inner_conv_tol = 0.05;  // GP-OIE inner-loop GP-force tol:
                                   // matches the outer fmax so the
                                   // inner relaxation does not run
                                   // tighter than the outer
                                   // convergence requires.

    // Inner-loop uncertainty abort gate: break the inner GP
    // relaxation when max GP posterior variance across the chain
    // exceeds this threshold. The displacement-based trust radius
    // catches "stepped too far from a training point"; this gate
    // catches "stepped into a low-density region where the GP mean
    // gradient is meaningless". Required for stable convergence on
    // small training sets where QuickMin can drift between well-
    // sampled clusters even while staying within trust distance.
    // Threshold in the same units as `calculateVarianceDispatched`
    // output (energy variance, eV^2). Default 0.5 eV^2 ~ 0.7 eV std.
    // Set to a non-positive value to disable.
    double unc_inner_abort = 0.5;

    // ---- Warm-start + pruning (mirror AtomicDimer.cpp:1218-1233) ----
    // num_bigiter_initparam: number of outer iters where the GP
    // hyperparameter seeds are re-derived from data statistics
    // (mean_y, range_y, range_x). After this, setHyperparameters is
    // called with update_*_param=false so SCG warm-starts from the
    // previous fit instead of re-seeding. Without warm-start, every
    // outer iter blows away the previous fit and SCG lands in a
    // different local minimum, producing wildly different GP forces
    // across iters (max_gp_F observed swinging 0.05 -> 173 -> 0.28).
    // Default 1: re-init only at outer=0; warm-start from then on.
    int num_bigiter_initparam = 1;

    // use_prune + prune knobs: drop training points whose max gradient
    // exceeds prune_threshold once training size grows past
    // start_prune_at. AtomicDimer's defaults
    // (start_prune_at=10, nprune_vals=4, prune_threshold=0.5) are
    // calibrated for dimer sampling near a stationary point where
    // forces should be small. For NEB, the oracle samples along a
    // reaction path where forces are naturally O(1-10) eV/A even at a
    // converged image, so the dimer defaults would prune every point
    // we just added; we observed ntrain stuck at 32 with prune+append
    // cancelling each iter. Default off; the warm-start fix below is
    // what stabilises the GP for NEB. Callers can opt in via
    // --use-prune true with a NEB-appropriate prune_threshold (>= 100
    // eV/A) when sampling explicitly crashed geometries.
    bool use_prune = false;
    int start_prune_at = 16;         // start pruning once N_train > this
    int nprune_vals = 1;             // attempt to drop this many per call
    double prune_threshold = 100.0;  // eV/A: gradient magnitude cutoff
    DistanceMetricType trust_metric = DistanceMetricType::EMD;
    bool use_adaptive_trust = true;
    double trust_radius = 0.5;
    double trust_adaptive_A = 1.3;
    double trust_adaptive_floor = 0.25;
    double trust_t_min = 0.15;
    double trust_delta_explore = 0.35;
    int trust_half_life = 50;
    double trust_ratio_at_limit = 0.4;

    // GP-OIE handoff bridge: caller supplies a callback that builds the
    // (parameters, atoms_config) pair the GP needs to .initialize().
    // Kept as a callback rather than holding a copy of those structures
    // so the lightweight GPNEBConfig stays POD-ish; the callback is
    // populated by main_neb.cpp from the loaded .con frame. Empty in
    // unit tests / direct in-process callers, in which case GP-OIE
    // uses acquisition without an internal GP.
    std::function<void(gpr::InputParameters&, gpr::AtomsConfiguration&)>
        gp_setup;

    /// Optional variance estimator for OIE. If unset, variances default to
    /// 1.0 (legacy placeholder). When wired to a GP with uncertainty_mode
    /// set to LAPLACE, the OIE loop picks images by proper predictive
    /// variance instead of a constant -- which is what makes MaxVariance,
    /// UCB, and ThompsonSampling actually do their jobs.
    VarianceEstimator variance_estimator;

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
    using OuterIterHook =
        std::function<void(NEBPath& path, int ci_image_idx, int outer_iter,
                           ActiveLearningSession& session, bool& converged)>;
    OuterIterHook outer_iter_hook;

    /// MMF activation is owned by the installed controller hook. GP-NEB
    /// only provides the climbing-image callback point.
};

namespace detail {

[[nodiscard]] bool shouldActivateClimbingImageFromGpForce(
    const GPNEBConfig& config, bool ci_active, int outer, double max_gp_force);

[[nodiscard]] int selectPhase2OracleImage(int ci_image_idx, int highest_idx,
                                          int num_images);

[[nodiscard]] bool shouldApplyOracleFallbackForGpMinTrap(
    double max_gp_force, double oracle_force, double conv_tol,
    double inner_conv_tol);

[[nodiscard]] bool shouldApplyTrustRejectionFallback(bool ci_active,
                                                    int trust_stop_idx,
                                                    bool oracle_force_ok);

[[nodiscard]] int consumePendingOracleImage(int& pending_oracle_idx,
                                            int num_images);

bool queuePendingOracleImageAfterFallback(bool fallback_applied, int image_idx,
                                          int num_images,
                                          int& pending_oracle_idx);

[[nodiscard]] bool clipImageToOuterTrust(Eigen::VectorXd& positions,
                                         const gpr::Observation& training_obs,
                                         const gpr::TrustRadius& trust,
                                         double trust_threshold);

[[nodiscard]] bool precisionPoolEnergyGradient(
    double global_energy, const Eigen::VectorXd& global_gradient,
    double global_variance, double local_energy,
    const Eigen::VectorXd& local_gradient, double local_variance,
    double& pooled_energy, Eigen::VectorXd& pooled_gradient);

[[nodiscard]] bool precisionPoolVariance(double global_variance,
                                         double local_variance,
                                         double& pooled_variance);

[[nodiscard]] bool applyOracleFallbackStep(
    NEBPath& path, int image_idx, const Eigen::VectorXd& projected_force,
    double conv_tol, double max_step);

}  // namespace detail

/**
 * @brief Result of GP-NEB optimization.
 */
struct GPNEBResult {
    std::unique_ptr<NEBPath> path;
    bool converged = false;
    // Aggregate count (kept for back-compat). Equal to
    //   oracle_calls_endpoints
    //   + oracle_calls_initial
    //   + oracle_calls_outer
    //   + oracle_calls_validation.
    // Use oracle_calls_to_convergence for the algorithmic-cost number
    // (excludes the post-convergence PES validation pass).
    int oracle_calls = 0;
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
    int outer_iterations = 0;
    int max_energy_image = 0;
    double barrier_energy = 0.0;
    std::vector<double> max_force_history;
    // Algorithmic cost: endpoints + initial design + outer-iter
    // acquisitions. Excludes validation pass.
    int oracle_calls_to_convergence() const
    {
        return oracle_calls_endpoints + oracle_calls_initial +
               oracle_calls_outer;
    }
};

/**
 * @brief Oracle function: positions -> (energy, gradient).
 */
using NEBOracle = std::function<std::pair<double, Eigen::VectorXd>(
    const Eigen::VectorXd& positions)>;

/**
 * @brief Run GP-accelerated NEB.
 *
 * @param oracle Energy/gradient evaluation function
 * @param initial Initial state positions (flat)
 * @param final_state Final state positions (flat)
 * @param n_images Number of intermediate images
 * @param config NEB configuration
 * @return GPNEBResult
 */
GPNEBResult gpNEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  const GPNEBConfig& config = {},
                  ActiveLearningSession* session = nullptr);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_GPNEB_H_
