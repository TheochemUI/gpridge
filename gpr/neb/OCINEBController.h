// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file OCINEBController.h
 * @brief GP-OCINEB controller -- faithful port of the eOn
 *        ~NEBOcinebController~ pattern (eOn/client/
 *        NEBOcinebController.{h,cpp}, formerly RONEB, renamed in
 *        eOn commit ~ca5173ce~).
 *
 * Drives interleaved NEB + MMF (Modified Mode Following / dimer)
 * iterations sharing a single ~ActiveLearningSession~: short MMF
 * bursts on the climbing image fire WITHIN the NEB outer loop,
 * with the dimer's translated CI position written back into the
 * chain so the next NEB inner relaxation refines around the new
 * point. Stable CI tracking, adaptive trigger threshold,
 * Helped / MaxIterations / Skipped / PositiveCurvature status
 * feedback, and converged-eigenvector caching all match the eOn
 * controller.
 *
 * @see ActiveLearningSession, AtomicDimer, GPNEB.
 */

#ifndef GPR_NEB_OCINEB_CONTROLLER_H_
#define GPR_NEB_OCINEB_CONTROLLER_H_

#include <Eigen/Dense>

#include "GPNEB.h"
#include "Session.h"

namespace gpr {
namespace neb {

/// Outcome of one MMF burst, mirroring eOn's enum class.
enum class MMFStatus : int {
    Helped = 0,            ///< Mode converged, alignment in tol.
    MaxIterations = 1,     ///< Hit dimer iter cap; usable but no signal.
    Skipped = -1,          ///< Invalid input or mode drifted outside tol.
    PositiveCurvature = -2,///< CI was a minimum; restore position.
};

/// Result of one ~OCINEBController::run~ invocation.
struct MMFRunResult {
    /// Oracle force at CI image AFTER MMF (= conv_force input if
    /// MMF was Skipped / PositiveCurvature).
    double newForce = 0.0;
    /// True iff newForce < force_tolerance.
    bool convergedAfterMMF = false;
    /// Whether the caller should reset its outer optimiser state
    /// (the chain moved more than max_move * image_count during
    /// MMF, so QuickMin momentum / LBFGS history is stale).
    bool shouldResetOptimizer = false;
    /// Number of oracle calls the dimer made (added to the
    /// session's running total).
    int oracle_calls = 0;
    /// Final dimer-status for reporting / accounting.
    MMFStatus status = MMFStatus::Skipped;
    /// Alignment of final mode to current path tangent.
    double alignment = 0.0;
};

/// OCINEB controller config. All fields match the eOn
/// ~OCINEBController::Config~ shape so existing parameter
/// sweeps over there transfer.
struct OCINEBConfig {
    /// Master switch. False -> ~runOCINEB~ degenerates to bare NEB.
    bool use_mmf = false;

    /// Absolute trigger threshold. If conv_force < trigger_force,
    /// MMF fires regardless of the adaptive ~current_threshold~.
    /// Default 0.5 eV/A.
    double trigger_force = 0.5;

    /// Initial adaptive trigger threshold = trigger_factor *
    /// baseline_force where baseline_force is the conv_force at
    /// the first MMF-eligible NEB outer iter. Default 3.0.
    double trigger_factor = 3.0;

    /// Max dimer iters per MMF burst. Default 6. An MMF burst
    /// REFINES a near-saddle climbing image -- it is not a
    /// from-scratch saddle search. The dimer oracles ~once per
    /// iteration (the per-image GP is data-starved at burst start),
    /// so a 20-step budget spends ~20 oracle calls and, when the
    /// burst does not converge, the whole walk is discarded
    /// (MaxIterations restores the pre-burst CI). 6 steps cap the
    /// wasted-burst cost; if the dimer cannot refine the saddle in
    /// 6 steps the chain was not ready and MMF re-fires on a later
    /// outer iter once the NEB loop has relaxed further.
    long max_steps = 6;

    /// Number of consecutive NEB outer iters the CI image must
    /// stay on the same index BEFORE MMF can fire (eOn's
    /// ciStabilityCounter compares with > not >=, so this is the
    /// number of confirmation iters after the first one). Default 3.
    long ci_stability_count = 3;

    /// Mode-alignment tolerance: if the dimer's converged
    /// eigenvector and the current path tangent have
    /// |dot product| < angle_tol, treat as Skipped (mode drifted).
    /// Default 0.5.
    double angle_tol = 0.5;

    /// Force tolerance used for the "already converged, no need
    /// to fire MMF" gate inside ~shouldTrigger~. Default mirrors
    /// the NEB's ~conv_tol~.
    double force_tolerance = 0.05;

    /// Per-burst dimer outer-iter cap (passes through to
    /// AtomicDimer's ~num_bigiter~). Default 4: an MMF burst
    /// refines a near-saddle CI, so it needs a refinement-sized
    /// phase budget, not the from-scratch saddle-search budget of
    /// the standalone dimer. See ~max_steps~.
    int dimer_max_phases = 4;

    /// Per-burst dimer inner-iter cap (passes through to
    /// AtomicDimer's ~num_iter~). Default 25.
    int dimer_max_inner_iter = 25;

    /// Keep the dimer's final position when a burst hits the
    /// step cap (MaxIterations) but the final oracle force is
    /// strictly lower than the pre-burst force. The legacy
    /// behaviour unconditionally restored the pre-burst CI on
    /// MaxIterations -- discarding every oracle call of a burst
    /// that did make partial progress. The restore exists to
    /// guard the force-explosion case (observed 4.45 -> 4538
    /// eV/A), so it is kept whenever the final force is NOT an
    /// improvement. Default true; set false to recover the
    /// always-restore behaviour.
    bool keep_force_improving_burst = true;

    /// Optional override for the initial dimer axis. If empty,
    /// uses the cached mode if available, otherwise the path's
    /// improved (energy-weighted) tangent at the CI image.
    Eigen::VectorXd initial_orient;

    /// Perturbation along the initial mode applied to the CI
    /// position before each MMF burst. Required for the dimer to
    /// have non-zero starting gradient on systems where the
    /// chain has already converged to a GP+oracle fixed point.
    /// 0 disables.
    double perturb_along_tangent = 0.05;

    /// Hard cap on per-burst CI image displacement (Angstroms).
    /// Disabled by default in the GP-era design: when the dimer
    /// shares the session GP, the dimer's eigenvalue + alignment
    /// checks are the principled gates on "did this find a real
    /// saddle". Capping by Euclidean displacement would discard
    /// legitimate convergence trajectories that happen to walk
    /// >0.5 A from the pre-burst CI position (observed on
    /// baker_02_hcch: dimer walked 0.69 A to a true negative-
    /// curvature point and was rejected, leaving the chain in a
    /// non-physical extrapolation regime). Set to a positive
    /// value to re-enable the cap; negative or 0 disables.
    double max_burst_displacement = -1.0;
};

/// Stateful controller. Persistent state (current_threshold,
/// cached_mode, ci_stability_counter, ...) lives across calls so
/// adaptive logic actually adapts.
class OCINEBController {
public:
    explicit OCINEBController(OCINEBConfig cfg);

    /// Seed the adaptive threshold from the first MMF-eligible
    /// conv_force. Must be called once before ~shouldTrigger~.
    void initBaseline(double baseline_force);
    bool baselineSet() const { return baseline_force_ > 0.0; }

    /// True iff the trigger conditions are met for the current
    /// NEB state. Mirrors eOn's
    /// ~OCINEBController::shouldTrigger~ exactly.
    bool shouldTrigger(double convForce, bool ci_active,
                       long climbingImage, long numImages) const;

    /// Update the stability counter for the current climbing
    /// image. Reset on CI-index change; also invalidates the
    /// cached mode in that case.
    void updateStability(long climbingImage);

    /// Run one MMF burst on the CI image: kick along the seed
    /// mode, instantiate AtomicDimer, execute up to max_steps,
    /// harvest result + status + alignment. Writes the
    /// dimer-translated coord into ~path.image(ci_image_idx)~
    /// on Helped; restores pre-kick coord on PositiveCurvature.
    MMFRunResult run(NEBPath& path, int ci_image_idx,
                     NEBOracle& oracle,
                     const GPNEBConfig& neb_config,
                     ActiveLearningSession& session);

    /// Current adaptive trigger threshold (eOn ~current_threshold_~).
    double threshold() const { return current_threshold_; }
    long stabilityCount() const { return ciStabilityCounter_; }

private:
    OCINEBConfig cfg_;

    // Adaptive trigger state (matches eOn members).
    double current_threshold_ = -1.0;
    double baseline_force_ = -1.0;

    // Stability counter.
    long previousClimbingImage_ = -1;
    long ciStabilityCounter_ = 0;
    long mmf_iterations_used_ = 0;

    // Mode caching: previous burst's converged eigenvector seeds
    // the next, dramatically cuts rotation cost when the CI
    // image is moving along a stable reaction coordinate.
    bool has_cached_mode_ = false;
    Eigen::VectorXd cached_mode_;

    void updateThresholdSuccess(double convForce, double newForce);
    void updateThresholdBackoff(double alignment);
};

/// OCINEB result: NEB summary + dimer accounting + final CI
/// position. Same shape as before but populated from the
/// interleaved NEB+MMF run, not a one-shot post-NEB dimer.
struct OCINEBResult {
    GPNEBResult neb_result;
    bool dimer_ran = false;
    bool dimer_converged = false;
    int dimer_oracle_calls = 0;
    int mmf_bursts = 0;
    double barrier_energy = 0.0;
    Eigen::VectorXd ci_final_position;
};

/// Entry point. Builds a stateful ~OCINEBController~, installs
/// its run-method as the NEB's per-outer-iter hook, then calls
/// ~gpNEB~ with the session. The hook fires after every NEB
/// outer iter once CI is active, drives MMF bursts via the
/// controller, and writes results back into the chain.
OCINEBResult runOCINEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                       const Eigen::VectorXd& final_state, int n_images,
                       const GPNEBConfig& neb_config,
                       const OCINEBConfig& oci_config,
                       ActiveLearningSession& session);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_OCINEB_CONTROLLER_H_
