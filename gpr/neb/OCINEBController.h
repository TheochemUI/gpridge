// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file OCINEBController.h
 * @brief GP-OCINEB controller: NEB then dimer-style refinement on
 *        the climbing image, sharing a single ~ActiveLearningSession~.
 *
 * Minimal first cut. Runs ~gpNEB~ with the session; if the chain
 * comes back un-converged with a stable climbing image, hands the
 * CI image position to ~AtomicDimer~ pre-seeded with the session's
 * training_obs, executes the dimer to drive force-at-CI below
 * conv_tol, and harvests the result back into the session.
 *
 * Future iterations will interleave NEB <-> Dimer multiple times
 * with the adaptive trigger threshold from the eOn ~OCINEBController~.
 *
 * @see ActiveLearningSession, AtomicDimer, NEBOraclePotential
 */

#ifndef GPR_NEB_OCINEB_CONTROLLER_H_
#define GPR_NEB_OCINEB_CONTROLLER_H_

#include <Eigen/Dense>

#include "GPNEB.h"
#include "Session.h"

namespace gpr {
namespace neb {

/// Controller config. The MVP just exposes the on/off switch + the
/// dimer-side caps; the adaptive trigger machinery lives in a
/// follow-up.
struct OCINEBConfig {
    /// Master switch. If false, ~runWithCI~ degenerates to ~gpNEB~.
    bool use_mmf = false;

    /// Cap on dimer relaxation phases inside ~execute~. Smaller
    /// values trade saddle-search accuracy for wall time. Default
    /// 20 is enough to converge HCN PET-MAD class systems.
    int dimer_max_phases = 20;

    /// Per-phase cap on dimer rotation iterations. Default 25.
    int dimer_max_rot_iter = 25;

    /// Per-phase cap on dimer translation iterations. Default 25.
    int dimer_max_trans_iter = 25;

    /// Initial dimer axis seed. If empty, the tangent at the CI
    /// image (= ~image[i+1].positions - image[i-1].positions~,
    /// normalised) is used.
    Eigen::VectorXd initial_orient;

    /// Perturb the CI image position by this fraction of the path
    /// tangent before each MMF burst. Required to escape the
    /// chain's GP+oracle joint fixed point (where the gradient
    /// is essentially zero and the dimer cannot find a mode to
    /// follow). 0.05 Angstrom is enough on HCN PET-MAD class
    /// systems. Set to 0 to disable.
    double perturb_along_tangent = 0.05;

    /// Number of consecutive NEB outer iters with the same CI
    /// image required before an MMF burst fires. Mirrors eOn
    /// ~NEBOcinebController::ci_stability_count~. Default 3.
    int ci_stability_count = 3;

    /// Once stability is met, fire MMF every ~mmf_stride~ outer
    /// iters. Default 5 means: NEB runs ~5~ outer iters,
    /// MMF burst, NEB ~5~ more, MMF, ... The interleaved pattern
    /// lets the dimer-translated CI position feed back into the
    /// next NEB inner relaxation instead of being absorbed back
    /// into the chain's GP fixed point (the failure mode of the
    /// post-NEB one-shot dimer).
    int mmf_stride = 5;

    /// Phase 1 length hint used to align the mmf_stride boundary.
    /// Should match ~GPNEBConfig::phase1_min_iter~. Default 10.
    int phase1_min_iter_hint = 10;
};

struct OCINEBResult {
    /// The NEB result (path, oracle calls, barrier, etc.) before
    /// the dimer phase.
    GPNEBResult neb_result;

    /// Whether the dimer phase ran. False if the NEB already
    /// converged or use_mmf was off.
    bool dimer_ran = false;

    /// Whether the dimer reported convergence (force-at-CI <
    /// force_tolerance).
    bool dimer_converged = false;

    /// Oracle calls inside the dimer phase. Added on top of
    /// ~neb_result.oracle_calls~ for the total.
    int dimer_oracle_calls = 0;

    /// Final barrier estimate after the dimer phase (or
    /// ~neb_result.barrier_energy~ if the dimer did not run).
    double barrier_energy = 0.0;

    /// Final CI image position after the dimer phase.
    Eigen::VectorXd ci_final_position;
};

/// Run NEB then (optionally) dimer-refine the climbing image. The
/// caller-owned ~session~ carries the GP + training_obs across both
/// phases so no oracle calls are wasted.
///
/// Requires ~neb_config.gp_setup~ and ~oci_config.use_mmf == true~
/// for the dimer to fire. Without either, returns the bare
/// ~gpNEB~ result wrapped in an ~OCINEBResult~.
OCINEBResult runOCINEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                       const Eigen::VectorXd& final_state, int n_images,
                       const GPNEBConfig& neb_config,
                       const OCINEBConfig& oci_config,
                       ActiveLearningSession& session);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_OCINEB_CONTROLLER_H_
