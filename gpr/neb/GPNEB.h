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
#include "gpr/Enums.h"               // gpr::HyperparameterOptimizationMode
#include "structures/Structures.h"   // gpr::UncertaintyMode

namespace gpr {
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
    GP_OIE,    // GP inner relaxation, then one oracle eval at the selected image.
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
 * Production bindings wrap GaussianProcessRegression::calculateVarianceDispatched
 * so the Laplace mixture variance drives OIE image selection (more force
 * calls on genuinely uncertain images, fewer where the GP is already
 * confident).
 */
using VarianceEstimator =
    std::function<double(const Eigen::VectorXd& positions)>;

/**
 * @brief Configuration for GP-NEB.
 */
struct GPNEBConfig {
    NEBMode mode = NEBMode::GP_OIE;
    double conv_tol = 0.01;           // max force convergence
    int max_outer_iter = 50;
    int max_inner_iter = 100;         // GP inner relaxation iterations
                                      // (legacy AIE branch only)
    double inner_step_size = 0.01;    // steepest descent step on GP surface
    double spring_constant = 0.1;
    bool climbing_image = true;
    double ci_activation_tol = 0.5;   // activate CI when max_f < this
    int ci_activation_min_iter = 1000;  // alternative time gate (OR
                                        // condition with the force
                                        // gate above). Defaults to a
                                        // very large value so the
                                        // force gate is the live one;
                                        // setting this lower forces
                                        // CI on after that many outer
                                        // iters regardless of the GP
                                        // surface state. Use with care:
                                        // CI on a sparse GP overshoots
                                        // (the climb pushes the max-E
                                        // image into territory the GP
                                        // cannot resolve and the chain
                                        // oscillates between climb
                                        // overshoot and untrained
                                        // relaxation).

    // Early-stopping convergence on barrier stability. If the last
    // bar_stable_window oracle-pass barrier estimates fall within
    // bar_stable_tol eV of each other, declare converged. This is
    // the right convergence criterion for active-learning GP-NEB
    // when the GP cannot resolve the saddle to sub-eV/A force
    // tolerance (typical for small molecules without a CI sample):
    // the barrier estimate locks well before the strict force-tol
    // criterion. Without early stop the active learning keeps
    // sampling, drifts the chain off the saddle, and degrades the
    // best barrier estimate that was already in hand at iter ~10.
    int bar_stable_window = 5;
    double bar_stable_tol = 0.05;     // eV: chemical accuracy band for
                                      // an SCF-based surrogate barrier.
                                      // 0.02 was too tight: even when
                                      // the chain has locked into the
                                      // saddle basin the oracle samples
                                      // it acquires per outer iter jog
                                      // the GP-predicted energy at the
                                      // max-E image by O(0.03 eV), so
                                      // a 5-iter window misses 0.02 by
                                      // a hair on PET-MAD HCN. 0.05
                                      // matches the standard "1 kcal/mol"
                                      // chemical-accuracy band.
    int n_atoms = 0;                  // for IDPP
    bool use_idpp = true;
    AcquisitionType acquisition = AcquisitionType::ThompsonSampling;
    double ucb_kappa = 1.0;
    int evals_per_iter = 1;           // OIE: images per outer iteration
    bool use_triplet = false;         // evaluate i-1, i, i+1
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
    gpr::HyperparameterOptimizationMode hyperparameter_mode =
        gpr::HyperparameterOptimizationMode::SCG;
    int max_inner_iter_gp = 10;       // GP-OIE inner relaxation steps:
                                      // bounded low so the chain cannot
                                      // slide off the saddle ridge on
                                      // the GP surface during one outer
                                      // iter. The uncertainty inner-
                                      // abort gate handles early exit
                                      // when the GP cannot resolve the
                                      // current chain region.
    double inner_conv_tol = 1e-3;     // GP-OIE inner-loop GP-force tolerance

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
    int start_prune_at = 16;     // start pruning once N_train > this
    int nprune_vals = 1;         // attempt to drop this many per call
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
};

/**
 * @brief Result of GP-NEB optimization.
 */
struct GPNEBResult {
    std::unique_ptr<NEBPath> path;
    bool converged = false;
    int oracle_calls = 0;
    int outer_iterations = 0;
    int max_energy_image = 0;
    double barrier_energy = 0.0;
    std::vector<double> max_force_history;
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
                  const GPNEBConfig& config = {});

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_GPNEB_H_
