// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "GPNEB.h"
#include "Session.h"
#include "gpr/AtomicDimer.h"

namespace gpr {
namespace neb {

/// Outcome of one MMF burst, mirroring eOn's enum class.
enum class MMFStatus : int {
    Helped = 0,              ///< Mode converged, alignment in tol.
    MaxIterations = 1,       ///< Hit dimer iter cap; usable but no signal.
    Skipped = -1,            ///< Invalid input or mode drifted outside tol.
    PositiveCurvature = -2,  ///< CI was a minimum; restore position.
};

enum class MMFRejectKind {
    None = 0,
    UncertifiedPath,
    ForceOnlyBelowEndpoint,
    SeedEnergyDescent,
    Displacement,
    /// Recovery portfolio had negative-curvature phases but none accepted
    /// after true-PES certification (Baker 05 freeze).
    RecoveryPortfolioExhausted,
};

/// Scheduler that owns the first MMF lease. Classical OCINEB follows the
/// adaptive force handoff directly. A GP-assisted band retains ownership until
/// its information/optimization state certifies that local MMF is the next
/// useful action.
enum class MmfHandoffPolicy : std::uint8_t {
    Auto = 0,
    ClassicalAdaptive,
    GpBandFallback,
};

/// Result of one ~OCINEBController::run~ invocation.
struct MMFRunResult {
    /// Oracle force at CI image before this MMF burst.
    double previousForce = std::numeric_limits<double>::quiet_NaN();
    /// Oracle force at CI image AFTER MMF (= conv_force input if
    /// MMF was Skipped / PositiveCurvature). NaN until the burst
    /// records that force. Zero is a measured converged residual,
    /// so it cannot stand in for an unrecorded Skipped result.
    double newForce = std::numeric_limits<double>::quiet_NaN();
    /// True iff newForce < force_tolerance.
    bool convergedAfterMMF = false;
    /// Whether the caller should reset its outer optimiser state.
    bool shouldResetOptimizer = false;
    /// Number of oracle calls the dimer made (added to the
    /// session's running total).
    int oracle_calls = 0;
    /// Final dimer-status for reporting / accounting.
    MMFStatus status = MMFStatus::Skipped;
    /// The climbing-image dimer stopped on oracle failures (its start, or
    /// past its consecutive-failure bound); the band kept its measured
    /// climbing image and the refinement certifies nothing.
    bool refinement_failed = false;
    /// Alignment of final mode to current path tangent.
    double alignment = 0.0;
    /// Min-mode rotational angle (radians) at the converged saddle, from
    /// AtomicDimer::getFinalRotationAngle(). NaN if the burst did not converge.
    double final_rotation_omega = std::numeric_limits<double>::quiet_NaN();
    /// True iff the dimer min-mode is angle-certified at the saddle: the burst
    /// found a negative-curvature mode AND final_rotation_omega is within the
    /// rotation tolerance. The caller may then accept the saddle on angle +
    /// curvature rather than on the force-only gate (flat / late saddles whose
    /// force lingers in the (conv_tol, 2 conv_tol) band).
    bool min_mode_angle_certified = false;
    /// Latest min-mode curvature at the converged midpoint (NaN if unset).
    /// Force-only Helped requires this strictly negative for convergence.
    double final_mode_curvature = std::numeric_limits<double>::quiet_NaN();
    /// A non-Helped recovery phase was accepted and written to the chain.
    bool trusted_recovery_advanced = false;
    /// This invocation retained a non-Helped recovery with lower force.
    /// Persistent controller state may describe an older recovery; callers
    /// use this burst-local certificate for immediate continuation.
    bool force_improving_recovery_advanced = false;
    /// The accepted recovery has negative curvature and a true-PES energy
    /// above both endpoints, so it can renew its local saddle lease.
    bool recovery_saddle_certified = false;
    /// The accepted phase advances the chain without a terminal saddle
    /// certificate. The outer band must refresh path topology before another
    /// local MMF lease can consume the geometry.
    bool requires_outer_path_refresh = false;
    /// A true-PES sample was taken along the rejected min-mode after the
    /// recovery portfolio scored only the seed. The same seed does not
    /// re-fire; the probe is the live sample.
    bool mode_probe_acquired = false;
    /// The accepted recovery strictly lowers a certified true-PES saddle
    /// energy, independently of its instantaneous force change.
    bool certified_lower_saddle_advanced = false;
    /// The recovery selector found no acceptable phase to hand back.
    bool recovery_selection_exhausted = false;
    /// The dimer force-converged, but path/endpoint/EMD guards rejected the
    /// handback and restored the band-placed climbing image.
    bool rejected_helped_handback = false;
    /// Reason for rejected_helped_handback, used by recovery-gate policy.
    MMFRejectKind reject_kind = MMFRejectKind::None;
};

struct OCINEBConfig;

namespace detail {

struct MmfRecoveryCandidate {
    int phase = -1;
    double curvature = 0.0;
    double recovery_force = std::numeric_limits<double>::infinity();
    double displacement = std::numeric_limits<double>::infinity();
    double saddle_energy = std::numeric_limits<double>::infinity();
    bool saddle_certified = false;
    bool path_mode_certified = false;
    bool measured_descent_certified = false;
};

struct MmfRecoverySelectionStats {
    int negative_curvature_candidates = 0;
    int invalid_candidates = 0;
    int force_improving_candidates = 0;
    int out_of_trust_candidates = 0;
    int directional_out_of_trust_candidates = 0;
    int threshold_rejected_candidates = 0;
    int no_trust_threshold_rejected_candidates = 0;
    int certified_lower_energy_candidates = 0;
    int uncertified_lower_energy_candidates = 0;
    int uncertified_energy_descent_candidates = 0;
    int accepted_candidates = 0;
};

struct MmfRecoveryPhaseEvidence {
    double energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd gradient;
    bool oracle_certified = false;
};

/// Convert a dimer phase's relative energy and row gradient into reusable
/// absolute true-PES evidence. Invalid or surrogate-filled records return an
/// uncertified result and must be evaluated by the recovery oracle.
[[nodiscard]] MmfRecoveryPhaseEvidence recordedMmfRecoveryPhaseEvidence(
    const atmd::AtomicDimer::DimerPhaseRecord& phase, double energy_zero,
    Eigen::Index expected_dimension);

void appendAcceptedMmfRecoveryObservation(ActiveLearningSession& session,
                                          int image_idx, const Image& accepted);

struct MmfRecoveryAcceptanceDecision {
    bool accepted = false;
    bool finite_input = false;
    bool force_improves = false;
    bool has_displacement_trust = false;
    bool within_displacement_trust = false;
    bool lower_valid_saddle_energy = false;
    bool uncertified_energy_descent = false;
    /// The true-PES force decreases at a phase inside the current EMD trust
    /// region. The outer path can consume this local continuation without
    /// treating it as a terminal saddle certificate.
    bool measured_trust_bounded_progress = false;
    bool measured_path_continuation = false;
    bool threshold_limited = false;
    bool threshold_passed = false;
};

[[nodiscard]] MmfRecoveryAcceptanceDecision classifyMmfRecovery(
    double pre_force, double recovery_force, double recovery_displacement,
    double max_displacement, double acceptance_force_threshold,
    bool keep_force_improving_burst,
    double reference_saddle_energy = std::numeric_limits<double>::quiet_NaN(),
    double candidate_saddle_energy = std::numeric_limits<double>::quiet_NaN(),
    double reactant_energy = std::numeric_limits<double>::quiet_NaN(),
    double product_energy = std::numeric_limits<double>::quiet_NaN(),
    bool candidate_saddle_certified = false,
    bool candidate_path_mode_certified = false,
    bool candidate_measured_descent_certified = false);

[[nodiscard]] bool shouldAcceptMmfRecovery(
    double pre_force, double recovery_force, double recovery_displacement,
    double max_displacement, double acceptance_force_threshold,
    bool keep_force_improving_burst,
    double reference_saddle_energy = std::numeric_limits<double>::quiet_NaN(),
    double candidate_saddle_energy = std::numeric_limits<double>::quiet_NaN(),
    double reactant_energy = std::numeric_limits<double>::quiet_NaN(),
    double product_energy = std::numeric_limits<double>::quiet_NaN(),
    bool candidate_saddle_certified = false,
    bool candidate_path_mode_certified = false,
    bool candidate_measured_descent_certified = false);

[[nodiscard]] bool shouldRejectUncertifiedMmfRecoveryHandback(
    double recovery_force, double recovery_displacement,
    double max_displacement, double force_tolerance);

[[nodiscard]] double effectiveMmfRecoveryDisplacementCap(double configured_cap,
                                                         double left_spacing,
                                                         double right_spacing);

[[nodiscard]] bool shouldRejectUncertifiedHelpedDisplacement(
    bool dimer_converged, bool helped_angle_certified,
    double helped_displacement, double max_displacement);

/// Force-only Helped whose energy sits below either path endpoint is a side
/// saddle or below-endpoint stationary point. Refuse before commit so the
/// adaptive threshold is not updated from an invalid handback.
[[nodiscard]] bool shouldRejectForceOnlyHelpedBelowEndpoints(
    bool dimer_converged, bool helped_angle_certified,
    double dimer_final_energy, double reactant_energy, double product_energy);

[[nodiscard]] std::string forceOnlyHelpedBelowEndpointDiagnostic(
    double dimer_final_energy, double reactant_energy, double product_energy);

[[nodiscard]] std::string trustedRecoveryAdvanceDiagnostic(
    atmd::DimerRelaxationTerminationReason termination_reason,
    int recovery_phase, std::size_t phase_count, double curvature,
    double recovery_baseline, double recovery_force, double raw_pre_force,
    double raw_force, double reference_energy, double candidate_energy,
    double reactant_energy, double product_energy, bool saddle_certified);

/// max(NEB, raw) handoff baseline for recovery phase selection (15_hocl).
[[nodiscard]] double mmfRecoveryForceBaseline(double pre_neb_force,
                                              double pre_raw_force);

[[nodiscard]] int chooseMmfRecoveryPhase(
    const std::vector<MmfRecoveryCandidate>& candidates, double pre_force,
    double max_displacement, double acceptance_force_threshold,
    bool keep_force_improving_burst,
    double reference_saddle_energy = std::numeric_limits<double>::quiet_NaN(),
    double reactant_energy = std::numeric_limits<double>::quiet_NaN(),
    double product_energy = std::numeric_limits<double>::quiet_NaN(),
    MmfRecoverySelectionStats* stats = nullptr,
    bool allow_directional_out_of_trust_recovery = false);

[[nodiscard]] bool shouldRetainMmfObservation(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& anchor,
    const gpr::AtomsConfiguration& atoms_config, double max_displacement);

[[nodiscard]] bool shouldCommitMmfObservation(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& anchor,
    const gpr::AtomsConfiguration& atoms_config, double max_displacement);

[[nodiscard]] bool shouldHarvestRejectedMmfObservation(
    bool helped, bool trusted_recovery_advanced,
    const Eigen::VectorXd& positions, const Eigen::VectorXd& anchor,
    const gpr::AtomsConfiguration& atoms_config, double max_displacement);

[[nodiscard]] double successThresholdAfterMmf(double handoff_force,
                                              double mmf_force,
                                              double baseline_threshold);

[[nodiscard]] double rejectedMmfBackoffThreshold(double current_force,
                                                 double force_tolerance,
                                                 double baseline_threshold);

/// Information gate after restore/reject (BAX / Koistinen). The snapshot
/// includes rows retained from the rejected lease, so only information
/// acquired by a subsequent outer iteration can reopen MMF.
enum class MmfInformationGate : std::uint8_t {
    Open = 0,
    AwaitingFirstTrainingGrowth = 1,
    /// The first dimer action is certified and remains unchanged. Ordinary
    /// band acquisition supplies the information that can change the action.
    AwaitingActionChange = 3,
};

using MmfSurrogateFingerprint = ActiveLearningSession::SurrogateFingerprint;

/// Exact first MMF action selected by the configured dimer and model lease.
struct MmfPosteriorActionFingerprint {
    MmfSurrogateFingerprint surrogate;
    atmd::DimerSurrogateActionCertificate action;
};

[[nodiscard]] MmfPosteriorActionFingerprint probeMmfPosteriorAction(
    ActiveLearningSession& session, int image_idx, bool dimer_use_global_gp,
    const Eigen::VectorXd& seed, const Eigen::VectorXd& seed_gradient,
    const Eigen::VectorXd& initial_mode, const GPNEBConfig& neb_config,
    const OCINEBConfig& oci_config);

/// A model mutation is actionable only when the configured dimer selects a
/// different first action at the rejected seed.
[[nodiscard]] bool mmfPosteriorActionChanged(
    const MmfPosteriorActionFingerprint& action_now,
    const MmfPosteriorActionFingerprint& action_at_last_reject);

/// Advance when the model lease MMF would consume differs from the rejected
/// lease snapshot; refresh_snapshot is reserved for a multi-stage policy.
[[nodiscard]] MmfInformationGate advanceMmfInformationGateOnSurrogateChange(
    MmfInformationGate gate, const MmfSurrogateFingerprint& surrogate_now,
    const MmfSurrogateFingerprint& surrogate_at_last_reject,
    bool* refresh_snapshot);

[[nodiscard]] bool mmfSurrogateChanged(
    const MmfSurrogateFingerprint& surrogate_now,
    const MmfSurrogateFingerprint& surrogate_at_last_reject);

[[nodiscard]] bool shouldSuppressMmfUntilTrainingGrows(MmfInformationGate gate);

[[nodiscard]] double mmfThresholdForce(double neb_force, double raw_force);

//! True iff the climbing image is the Bayes action under additive pairwise
//! posterior maximum loss, risk(i)=sum_j P(E_j >= E_i). Reads
//! Image::posterior_variance published on the path by the GP-OIE loop.
[[nodiscard]] bool ciPosteriorConfident(const NEBPath& path, int ci_idx,
                                        double kappa);

/// Force-only Helped is premature unless (1) the converged mode has negative
/// curvature (true saddle direction; blocks Baker 12 force-only lock on a
/// non-saddle critical point) and (2) CI was already active at outer start
/// (ci_stable_outer_count >= 1; blocks same-outer activation false TS).
/// Angle-certified Helped is never premature.
[[nodiscard]] bool isPrematureForceOnlyHelped(bool is_helped_status,
                                              bool force_certified,
                                              bool helped_angle_certified,
                                              int ci_stable_outer_count,
                                              bool helped_negative_curvature);

/// Path-local certificate for force-only Helped. Angle-certified Helped is
/// certified independently; otherwise the absolute cosine between the
/// minimum mode and path tangent must meet
/// the configured cosine tolerance (paper 0.85-0.9; GP-surrogate default 0.3).
[[nodiscard]] bool forceOnlyHelpedPathCertified(bool helped_angle_certified,
                                                double alignment,
                                                double alignment_cos_tol);

/// A path-uncertified force-converged trajectory still contains measured
/// negative-curvature phases that the recovery portfolio can certify.
[[nodiscard]] bool shouldSearchMmfRecoveryPortfolio(bool dimer_converged,
                                                    bool helped_ran_away,
                                                    bool helped_path_certified,
                                                    bool found_saddle_mode);

[[nodiscard]] bool mmfForceCertifiedForConvergence(double dimer_force,
                                                   double band_force,
                                                   double force_tolerance);

/// Second-order MMF/OCI burst acceptance. Force below tolerance alone is not
/// enough (any stationary point has low force). Accept angle-certified Helped;
/// force-only Helped also needs a path certificate. Recovery handbacks accept
/// when force is certified and min-mode curvature is finite and strictly
/// negative.
[[nodiscard]] bool mmfBurstConvergedAfterAcceptance(
    MMFStatus status, bool force_certified, bool helped_angle_certified,
    double final_mode_curvature, bool helped_path_certified = false);

[[nodiscard]] bool applyDimerSaddleSummary(GPNEBResult& result,
                                           int dimer_saddle_image_idx);

[[nodiscard]] bool shouldPureLockAfterMmfReject(
    MMFStatus status, bool force_improved, bool adaptive_threshold_seeded,
    MMFRejectKind reject_kind = MMFRejectKind::None);
[[nodiscard]] bool shouldPureLockAfterMmfReject(
    MMFStatus status, bool force_improved, bool trusted_recovery_advanced,
    bool adaptive_threshold_seeded,
    MMFRejectKind reject_kind = MMFRejectKind::None);

/// True when a recovery portfolio was scored and no phase accepted. Used to
/// tag RecoveryPortfolioExhausted without pure-locking the whole run.
[[nodiscard]] bool isRecoveryPortfolioExhaustedReject(
    bool recovery_selection_exhausted, int accepted_candidates);

/// A curvature scan exhausts recovery when it contains no saddle mode, or
/// when scoring those modes selects no phase and accepts no candidate.
[[nodiscard]] bool isMmfRecoveryPortfolioExhausted(bool found_saddle_mode,
                                                   int selected_phase,
                                                   int accepted_candidates);

/// Seed-only exhausted portfolio: a negative mode exists, nothing improved
/// the residual, and no phase was accepted. The informative next action is
/// one true-PES sample along that mode, not a far-band drift.
///
/// `out_of_trust_candidates` is the number of negative-mode recoveries
/// already scored outside the EMD trust ball. A further step along that
/// same mode is the same walk; Jones EI owns that sample.
[[nodiscard]] bool shouldAcquireMmfMinModeProbe(
    bool found_saddle_mode, int selected_phase, int accepted_candidates,
    int negative_curvature_candidates, int force_improving_candidates,
    int out_of_trust_candidates = 0);

/// After an out-of-trust MMF reject, hold the dimer lease until a new
/// true-PES row arrives (EI / OIE oracle). A GP recovery trial that
/// only shuffles the climbing image does not count.
[[nodiscard]] bool shouldHoldMmfForExpectedImprovement(
    bool wait_for_true_sample, Eigen::Index ntrain,
    Eigen::Index ntrain_at_hold);

/// Step length for the min-mode true-PES probe. Prefers half the recovery
/// trust, at least twice the dimer seed kick, and never beyond the burst
/// displacement cap.
[[nodiscard]] double mmfMinModeProbeStep(double recovery_disp_cap,
                                         double seed_kick,
                                         double max_burst_displacement);

/// Unit-mode offset of the climbing-image seed. Empty when the mode is
/// unusable or the step is not positive.
[[nodiscard]] Eigen::VectorXd minModeProbePosition(const Eigen::VectorXd& seed,
                                                   const Eigen::VectorXd& mode,
                                                   double step);

[[nodiscard]] bool isMmfAdaptiveThresholdSeeded(double current_threshold);

/// Pure-lock re-lease is global (not CI-scoped): residual under the adaptive
/// bar or strictly below the recorded pure-reject force reopens the gate.
[[nodiscard]] bool shouldLeaseAfterPureRejectProgress(
    bool pure_reject_lock, bool improved_under_backoff,
    bool improved_since_pure_reject = false);

/// After pure-lock or recovery-portfolio exhaustion, OIE quiet-stall with a
/// current-chain certificate and exact saddle stencil is Bayesian evidence
/// that acquisition alone cannot lower the residual. Re-lease MMF (voids the
/// adaptive bar). Pure-lock is not required: uncertified portfolio exhaustion
/// intentionally skips pure-lock so quiet-stall can re-fire once the local
/// saddle data is current.
[[nodiscard]] bool shouldLeaseAfterExhaustedQuietStall(
    bool pure_reject_lock, bool exhausted_recovery_reject_applies,
    bool oie_quiet_handoff_stalled, bool oie_acquisition_quiet,
    bool current_chain_certificate, bool current_saddle_stencil_certificate,
    bool ci_posterior_confident, bool ci_is_energy_maximum);

/// Identical rejected seeds stay blocked unless independent evidence reopens
/// the lease: a trap, measured residual progress, or a certified quiet stall
/// after an exhausted recovery portfolio.
[[nodiscard]] bool shouldBlockRejectedSeedReplay(
    bool rejected_seed_replay, bool trap_detected,
    bool improved_since_pure_reject, bool exhausted_quiet_stall_lease);

/// A min-mode true-PES probe already updated the local posterior. Re-running
/// the dimer rotation on the same rejected seed is replay, not a new sample.
[[nodiscard]] bool shouldSkipMmfAfterSpentMinModeProbe(
    bool min_mode_probe_spent, bool rejected_seed_replay,
    bool rejected_seed_position_matches);

/// True-PES energy certificate for a recovery phase: energy is finite and
/// strictly above both endpoints (same floor as Helped / outer acceptance).
[[nodiscard]] bool isTruePesRecoverySaddleEnergyCertified(
    double true_energy, double reactant_energy, double product_energy);

/// True-PES recovery saddle certificate: endpoint-valid energy plus a raw
/// Cartesian force within the live convergence tolerance.
[[nodiscard]] bool isTruePesRecoverySaddleCertified(double true_energy,
                                                    double recovery_force,
                                                    double force_tolerance,
                                                    double reactant_energy,
                                                    double product_energy);

/// Climbing-image hop transition for pure-lock / FI-recovery state.
/// Force-improving recovery pure-locks at an image-local post residual; that
/// scale does not transfer when the marker hops (Baker 09). Pure restore-reject
/// pure-lock stays global (Baker 08).
struct PureLockHopState {
    bool pure_reject_lock = false;
    double pure_reject_force = std::numeric_limits<double>::quiet_NaN();
    bool force_improving_recovery_active = false;
    bool trusted_recovery_active = false;
};
[[nodiscard]] PureLockHopState pureLockStateAfterCiHop(PureLockHopState state);

[[nodiscard]] double resolveMmfSeedDisplacement(
    double configured_displacement, bool force_improving_recovery_active,
    bool trusted_recovery_active);

/// After a force-improving non-Helped recovery lands the residual under the
/// adaptive threshold, keep the lease on the same climbing image while the
/// true-PES recovery evidence remains current and force-improving.
[[nodiscard]] bool shouldImmediateRereleaseAfterFi(
    bool force_improving_recovery_active, double post_force,
    double current_threshold, double force_tolerance);

[[nodiscard]] bool shouldImmediateRereleaseAfterOciRecovery(
    bool force_improving_recovery_active, bool trusted_recovery_active,
    double post_force, double current_threshold, double force_tolerance,
    bool current_saddle_stencil_certificate = false);

[[nodiscard]] bool shouldImmediateRereleaseAfterOciRecovery(
    const MMFRunResult& burst, double current_threshold, double force_tolerance,
    bool current_saddle_stencil_certificate = false);

/// An accepted uncertified recovery changes the CI geometry and delegates the
/// next decision to a refreshed outer-path certificate. Its prior one-shot MMF
/// attempt therefore does not apply to the refreshed geometry.
[[nodiscard]] bool mmfAttemptConsumedAfterRecovery(
    bool mmf_attempted, bool trusted_recovery_advanced,
    bool requires_outer_path_refresh);

/// Continue an accepted local MMF recovery until it converges or loses one of
/// its data-derived lease certificates. The runner refreshes the adaptive
/// threshold and consults both the live stencil and each burst's true-PES
/// saddle certificate, so termination does not depend on a fixed retry budget.
template <typename ThresholdProvider, typename StencilProvider,
          typename SessionRestartProvider, typename RereleaseRunner>
MMFRunResult continueImmediateOciRecovery(
    MMFRunResult burst, double force_tolerance,
    ThresholdProvider current_threshold, StencilProvider current_stencil,
    SessionRestartProvider session_restart_requested, RereleaseRunner rerelease)
{
    const std::function<bool()> restart_requested =
        std::move(session_restart_requested);
    for (;;) {
        throwIfOracleSessionRestartRequested(restart_requested);
        if (burst.convergedAfterMMF) break;
        const double threshold = current_threshold();
        if (!shouldImmediateRereleaseAfterOciRecovery(
                burst, threshold, force_tolerance, current_stencil())) {
            break;
        }
        burst = rerelease(burst, threshold);
    }
    return burst;
}

template <typename ThresholdProvider, typename StencilProvider,
          typename RereleaseRunner>
MMFRunResult continueImmediateOciRecovery(MMFRunResult burst,
                                          double force_tolerance,
                                          ThresholdProvider current_threshold,
                                          StencilProvider current_stencil,
                                          RereleaseRunner rerelease)
{
    return continueImmediateOciRecovery(
        std::move(burst), force_tolerance, std::move(current_threshold),
        std::move(current_stencil), [] { return false; }, std::move(rerelease));
}

[[nodiscard]] bool shouldPreserveFiRecoveryGateAfterRetry(
    bool force_improving_recovery_active, double pre_force,
    double current_threshold, double force_tolerance,
    bool recovery_selection_exhausted = false);

[[nodiscard]] bool shouldPreserveTrustedRecoveryGateAfterRetry(
    bool trusted_recovery_active, MMFStatus status, bool force_improved,
    bool trusted_recovery_advanced, bool rejected_helped_handback,
    MMFRejectKind reject_kind = MMFRejectKind::None,
    bool recovery_selection_exhausted = false);

[[nodiscard]] bool shouldRecordRejectedSeedForRecoveryGate(
    bool preserve_fi_recovery_gate, bool preserve_trusted_recovery_gate);

[[nodiscard]] double trustedRetryRejectForceAfterRetry(
    bool preserve_trusted_recovery_gate,
    double existing_trusted_retry_reject_force, double retry_reject_force);

[[nodiscard]] bool shouldHarvestAcceptedRecoveryObservation(
    bool trusted_recovery_advanced);

[[nodiscard]] bool shouldKeepTrustedRecoveryGateAfterAdvance(
    bool trusted_recovery_advanced, bool force_improved);

/// A CI oracle selected from a GP-under-threshold handoff is a posterior
/// update, not an immediate MMF trap. Promote only a prior handoff state whose
/// mismatch survives into a later hook invocation.
[[nodiscard]] bool shouldPromoteCurrentCiHandoffMismatchToTrap(
    int handoff_outer_iter, int hook_outer_iter, double gp_force,
    double oracle_force, double handoff_threshold);

/// Preserve a pending GP handoff prediction for the same climbing image until
/// a hook can compare it with true-PES evidence.
[[nodiscard]] bool shouldRefreshCurrentCiHandoffPrediction(
    bool pending_request, int pending_ci, bool current_request,
    int current_ci) noexcept;

/// True when OIE has no useful band acquisition left for the MMF handoff:
/// the max chain variance is at the likelihood noise floor. Noise-floor
/// exhaustion voids the adaptive force threshold (nothing left to sample at
/// any residual). Soft OIE-quiet handoff is separate
/// (~isOieAcquisitionQuietForMmf~) and keeps the threshold.
[[nodiscard]] bool isBandInformationExhaustedForMmf(
    double max_chain_energy_variance, double likelihood_noise_variance,
    double posterior_variance_threshold, double inner_unc_relative);

/// Soft MMF handoff: whole-chain energy variance is already at/below the
/// active OIE posterior certificate scale, so another band oracle is not
/// expected to inform the climbing-image residual. Unlike noise-floor
/// exhaustion this does not void the adaptive near-saddle force threshold
/// (Baker 15: soft exhaustion without a threshold fired wall-scale rejects).
[[nodiscard]] bool isOieAcquisitionQuietForMmf(
    double max_chain_energy_variance, double posterior_variance_threshold);

/// Exact local force stencil consumed by an OCI dimer handoff. Certificates
/// must match the live positions of the climbing image and its interior
/// neighbors; uncertainty elsewhere in the band does not enter this proof.
[[nodiscard]] bool hasCurrentOciSaddleStencilCertificate(
    const ActiveLearningSession& session, const NEBPath& path, int ci_idx);

/// A replacement oracle session can refine the explicitly carried focal
/// saddle before its sparse GP reconstructs the rest of the band. Both live
/// force certificates bind the configured focal image to that physical
/// surface; no posterior ranking is needed for this handoff.
[[nodiscard]] bool isOracleTransitionFocalHandoff(
    int configured_focal_image, int ci_image_idx,
    bool current_chain_certificate, bool current_saddle_stencil_certificate);

/// MMF handoff data is ready after either a whole-band uncertainty certificate
/// or an exact local saddle-stencil certificate whose CI is both the posterior
/// saddle and the current energy maximum. Readiness seeds the adaptive force
/// scale; it does not bypass that force gate.
[[nodiscard]] bool isOciMmfHandoffDataReady(
    bool band_acquisition_quiet, bool current_saddle_stencil_certificate,
    bool ci_posterior_confident, bool ci_is_energy_maximum);

[[nodiscard]] bool isForceImprovingRecoveryStalledHandoff(
    bool force_improving_recovery_active, bool ci_posterior_confident,
    bool current_chain_certificate, bool oie_acquisition_quiet,
    bool oie_quiet_handoff_stalled);

[[nodiscard]] bool isTrustedRecoveryStalledHandoff(
    bool trusted_recovery_active, bool ci_posterior_confident,
    bool current_chain_certificate, bool ci_is_energy_maximum,
    bool oie_acquisition_quiet, bool oie_quiet_handoff_stalled);

[[nodiscard]] bool shouldUseTrustedRecoveryStalledHandoff(
    bool trusted_retry_progress_pending, bool trusted_recovery_stalled_handoff);

[[nodiscard]] bool isTrustedRecoveryProgressHandoff(
    bool trusted_recovery_active, double trusted_retry_reject_force,
    double conv_force, double current_threshold, bool ci_posterior_confident,
    bool ci_is_energy_maximum, bool rejected_seed_replay,
    bool current_chain_certificate, bool oie_quiet_handoff_stalled,
    bool oie_acquisition_quiet);

[[nodiscard]] bool isCurrentChainCertifiedHandoff(
    bool trusted_retry_progress_pending, bool current_chain_certificate,
    bool rejected_seed_replay, bool ci_posterior_confident,
    bool ci_is_energy_maximum, bool oie_acquisition_quiet,
    bool exhausted_recovery_reject_active = false);

[[nodiscard]] bool exhaustedRecoveryRejectAppliesToCi(
    bool exhausted_recovery_reject_active, long reject_climbing_image,
    long climbing_image);

/// An exhausted recovery requires a refreshed matching saddle stencil before
/// MMF can retry.
[[nodiscard]] bool shouldRequestCurrentCiOracleForExhaustedRecovery(
    bool exhausted_recovery_reject_active, long reject_climbing_image,
    long climbing_image);

/// A moved, exactly measured saddle candidate provides new evidence after an
/// exhausted recovery portfolio without waiting for whole-band variance.
[[nodiscard]] bool isRefreshedExhaustedRecoveryHandoff(
    bool exhausted_recovery_reject_applies, bool current_chain_certificate,
    bool current_saddle_stencil_certificate, bool rejected_seed_replay,
    bool rejected_seed_position_matches, bool ci_posterior_confident,
    bool ci_is_energy_maximum);

/// Active MMF recovery owns the climbing-image geometry while it has an
/// improving or trusted candidate to continue.
[[nodiscard]] bool activeMmfRecoveryOwnsClimbingImage(
    bool force_improving_recovery_active, bool trusted_recovery_active);

[[nodiscard]] int activeOieRecoveryOwnerImage(
    int recorded_owner_image, int current_ci_image,
    bool force_improving_recovery_active, bool trusted_recovery_active);

/// OIE keeps an accepted MMF saddle candidate fixed while recovery continues.
/// A rejected handback releases the active recovery lease without discarding
/// the controller's retry policy.
[[nodiscard]] bool shouldHoldOieFixedImage(bool force_improving_recovery_active,
                                           bool trusted_recovery_active);

[[nodiscard]] bool shouldHoldOieFixedImage(bool force_improving_recovery_active,
                                           bool trusted_recovery_active,
                                           bool rejected_recovery_seed);

[[nodiscard]] bool shouldRequestOieRecoveryModelGrowth(
    bool force_improving_recovery_active, bool trusted_recovery_active,
    bool rejected_recovery_seed, MmfInformationGate info_gate);

[[nodiscard]] bool shouldSuppressMmfRecoveryRetry(
    bool force_improving_recovery_active, bool trusted_recovery_active,
    MmfInformationGate info_gate);

[[nodiscard]] bool shouldReleaseOieRecoveryForCertifiedHandover(
    bool active_recovery, int recovery_owner_image, int candidate_image,
    bool candidate_posterior_confident, bool candidate_chain_certificate,
    bool candidate_saddle_stencil_certificate);

[[nodiscard]] bool shouldReleaseOieExhaustedRecoveryForCertifiedHandover(
    bool exhausted_recovery_reject_active, int rejected_image,
    int candidate_image, bool candidate_posterior_confident,
    bool candidate_chain_certificate,
    bool candidate_saddle_stencil_certificate);

[[nodiscard]] bool shouldReleaseOieRecoveryForInvalidatedOwner(
    bool active_recovery, int recovery_owner_image, int retry_image,
    bool recovery_model_growth_ready, bool band_force_converged,
    bool owner_chain_certificate, bool owner_saddle_stencil_certificate,
    bool owner_posterior_confident, bool owner_is_energy_maximum);

[[nodiscard]] bool shouldAdvanceOieRecoveryInformationGate(
    bool active_recovery, int recovery_owner_image, int retry_image);

[[nodiscard]] OieFixedImageLease makeOieRecoveryFixedImageLease(
    int ci_image_idx, bool force_improving_recovery_active,
    bool trusted_recovery_active, bool rejected_recovery_seed,
    MmfInformationGate info_gate, bool recovery_retry_blocked = false);

/// An exhausted MMF selection anchors its matching rejected saddle while OIE
/// gathers posterior information from the rest of the band.
[[nodiscard]] OieFixedImageLease makeOieExhaustedRecoveryFixedImageLease(
    int ci_image_idx, bool exhausted_recovery_reject_active,
    long reject_climbing_image);

/// Exhausted recovery grows the rejected owner's model while that image is
/// still the saddle candidate. A distinct candidate leaves acquisition free
/// to build its handover certificate.
[[nodiscard]] OieFixedImageLease makeOieExhaustedRecoveryEvidenceLease(
    int ci_image_idx, bool exhausted_recovery_reject_active,
    long reject_climbing_image, int candidate_image);

[[nodiscard]] bool isOieRecoveryOwnerModelGrowthReady(
    bool model_growth_requested, const MmfSurrogateFingerprint& surrogate_now,
    const MmfSurrogateFingerprint& surrogate_at_request);

[[nodiscard]] bool isOieRecoveryModelGrowthCertified(
    int recovery_owner_image, int retry_image, bool recovery_model_growth_ready,
    bool current_chain_certificate, bool current_saddle_stencil_certificate,
    bool recovery_owner_is_energy_maximum);

[[nodiscard]] bool isOieExhaustedRecoveryModelGrowthCertified(
    int recovery_owner_image, int retry_image, bool recovery_model_growth_ready,
    bool current_chain_certificate, bool current_saddle_stencil_certificate,
    bool recovery_owner_is_energy_maximum, bool rejected_seed_replay);

[[nodiscard]] bool shouldUseSurfaceUpdatedTrapRetryForCurrentCiOracle(
    bool trap_surface_updated, bool trusted_recovery_active,
    double trusted_retry_reject_force, double conv_force,
    double current_threshold);

[[nodiscard]] bool shouldRetireTrustedRetryAfterProgress(
    bool trusted_recovery_active, double trusted_retry_reject_force,
    double conv_force, double current_threshold);

[[nodiscard]] bool shouldTriggerMmf(
    const OCINEBConfig& cfg, double convForce, bool ci_active,
    long climbingImage, long numImages, bool ci_posterior_confident,
    double current_threshold, bool trap_detected, bool trap_backoff_active,
    bool trap_surface_updated = false,
    MmfInformationGate info_gate = MmfInformationGate::Open,
    bool ci_is_energy_maximum = false, bool band_information_exhausted = false,
    bool oie_acquisition_quiet = false, bool oie_acquisition_stalled = false,
    bool certified_recovery_stalled_handoff = false,
    bool certified_handoff = false);

[[nodiscard]] double resolveDimerVarianceTauRelative(
    const GPNEBConfig& neb_config, const OCINEBConfig& oci_config);

[[nodiscard]] bool shouldInstallOciMmfHook(const GPNEBConfig& neb_config,
                                           const OCINEBConfig& oci_config);

[[nodiscard]] MmfHandoffPolicy resolveMmfHandoffPolicy(
    MmfHandoffPolicy configured, NEBMode mode);

[[nodiscard]] bool shouldUseHssvdAnalyticDimerCurvature(
    const GPNEBConfig& neb_config);
[[nodiscard]] bool shouldUseHssvdAnalyticDimerCurvature(
    const GPNEBConfig& neb_config, bool has_spectral_posterior);

[[nodiscard]] double resolveOciForceTolerance(const OCINEBConfig& oci_config);

/// Base NEB force criterion for MMF *lease* decisions. Unlike
/// resolveOciForceTolerance, this ignores the live model-noise provider so
/// oracle force/energy noise cannot freeze the dimer while the band is hot.
[[nodiscard]] double mmfLeaseForceTolerance(const OCINEBConfig& oci_config);

[[nodiscard]] gpr::InputParameters buildDimerParameters(
    const GPNEBConfig& neb_config, const OCINEBConfig& oci_config,
    gpr::AtomsConfiguration& tmp);

[[nodiscard]] gpr::InputParameters buildDimerParameters(
    const GPNEBConfig& neb_config, const OCINEBConfig& oci_config,
    gpr::AtomsConfiguration& tmp, bool use_analytic_hssvd);

/// @brief Start a dimer with fresh observations and the band's GP settings.
void initializeFreshDimer(atmd::AtomicDimer& dimer, const GPNEBConfig& band,
                          const OCINEBConfig& config,
                          const gpr::AtomsConfiguration& atoms,
                          const gpr::Observation& middle,
                          const Eigen::VectorXd& orientation);

}  // namespace detail

/// OCINEB controller config. All fields match the eOn
/// ~OCINEBController::Config~ shape so existing parameter
/// sweeps over there transfer.
struct OCINEBConfig {
    /// Master switch. False -> ~runOCINEB~ degenerates to bare NEB.
    bool use_mmf = false;

    /// RgMinMode dimer for the climbing-image burst. Default false
    /// keeps AtomicDimer as the campaign / parity harness. When true
    /// the burst binds RgMinMode::kOciBurstKind (Dimer, not Lanczos).
    bool rg_minmode_dimer = false;

    /// First-lease scheduler. Auto preserves classical adaptive OCINEB for
    /// true-PES Standard/OIE/AIE runs and uses MMF as a measured fallback for
    /// GP-assisted modes. Explicit values are authoritative for composed
    /// workflows and bindings.
    MmfHandoffPolicy handoff_policy = MmfHandoffPolicy::Auto;

    /// Absolute trigger override. When > 0, MMF fires as soon as
    /// conv_force drops below it, bypassing the adaptive
    /// ~current_threshold~. This is the "static handover" protocol; a
    /// fixed 0.5 eV/A override triggers the dimer prematurely, so it
    /// follows the local lowest mode to a saddle off the reaction
    /// path (OCI-NEB paper, System 01 / HCN). Default 0.0: disabled,
    /// so the trigger is purely the adaptive relative threshold.
    double trigger_force = 0.0;

    /// Relative trigger factor lambda_rel (OCI-NEB). The adaptive
    /// trigger threshold is ~trigger_factor * baseline_force~, where
    /// baseline_force is the conv_force at the first MMF-eligible NEB
    /// outer iter; MMF hands over once the chain has relaxed to this
    /// fraction of that handover baseline. Default 0.31, the OCI-NEB
    /// paper optimum.
    double trigger_factor = 0.31;

    /// Optional MMF step budget N_mmf. Nonpositive values leave termination
    /// to the dimer certificates; positive values are explicit caller caps.
    long max_steps = 0;

    /// Alignment COSINE tolerance alpha_tol (the absolute mode/tangent dot
    /// product, a cosine in
    /// [0,1], NOT a rotation angle -- distinct from the dimer min-mode rotation
    /// omega used for saddle certification). The dimer is initialized along the
    /// NEB tangent; the burst runs while the rotated axis stays aligned,
    /// abs(dot(d, tau)) >= alignment_cos_tol, and aborts when alignment drops
    /// below it. Default 0.85.
    double alignment_cos_tol = 0.85;

    /// Force tolerance used for the "already converged, no need
    /// to fire MMF" gate inside ~shouldTrigger~. Default mirrors
    /// the NEB's ~conv_tol~.
    double force_tolerance = 0.05;
    /// Optional live tolerance provider. Values above force_tolerance raise
    /// the OCI/MMF certificate to the model-noise-supported force scale.
    std::function<double()> effective_force_tolerance;

    /// Per-burst dimer outer-iteration budget (passes through to
    /// AtomicDimer's ~num_bigiter~). Nonpositive values are condition-driven;
    /// positive values are explicit caller budgets.
    int dimer_max_phases = 0;

    /// Per-burst dimer inner-iteration budget (passes through to
    /// AtomicDimer's ~num_iter~). Nonpositive values are condition-driven;
    /// positive values are explicit caller budgets.
    int dimer_max_inner_iter = 0;

    /// GP-surface rotations per dimer translation in an MMF burst.
    /// The alignment gate is evaluated on the rotated dimer axis, so
    /// relaxation-phase rotations are part of the OCI-NEB control law.
    int dimer_max_rot_iter = 10;

    /// Xiao contour curvature restraint; zero disables, paper uses 5 Angstrom.
    double dimer_kappa_beta = 0.0;

    /// Evaluate the forward dimer image through the oracle at each
    /// dimer phase. The improved dimer curvature is a one-sided
    /// finite difference, so molecular OCINEB keeps this enabled.
    bool dimer_eval_image1 = true;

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

    /// Optional per-burst CI image displacement cap, measured in EMD
    /// (earth-mover) units -- the same metric the dimer's early-stop
    /// uses. Non-positive values leave MMF acceptance to the saddle-energy,
    /// force, curvature, and adjacent-path certificates.
    double max_burst_displacement = 0.0;

    /// Dimer posterior-variance acceptance gate, expressed as a
    /// fraction of the physical GP signal variance. When > 0, a
    /// dimer outer phase that would query the true potential first
    /// probes the posterior variance at the candidate; if it is below
    /// ~dimer_variance_tau_rel * output_scale^2 * magnSigma2(now)~ the
    /// GP mean replaces
    /// the oracle call. A finite value is authoritative, including 0
    /// to disable the relative gate. The NaN sentinel leaves the gate
    /// disabled unless the caller supplies an explicit threshold.
    double dimer_variance_tau_rel = std::numeric_limits<double>::quiet_NaN();

    /// Absolute dimer posterior-variance gate (eV^2). Takes
    /// precedence over ~dimer_variance_tau_rel~ when > 0. Default 0
    /// (defer to the relative gate).
    double dimer_variance_tau_abs = 0.0;

    /// IMSPE soft-skip threshold for the dimer. When > 0, a
    /// candidate that passes the variance gate (var >= tau) is
    /// additionally scored by IMSPE over the dimer's EMD-filtered
    /// recent-query ring buffer; a score below the threshold
    /// suppresses the oracle call (GP mean used instead). Default 0
    /// leaves the soft gate disabled; the variance gate alone fixes
    /// the thrashing, and the soft threshold has no system-adaptive
    /// default.
    double dimer_imspe_soft_threshold = 0.0;

    /// EMD-filtered ring-buffer size for the dimer IMSPE soft-skip.
    int dimer_imspe_history_size = 16;
};

struct OCINEBDiagnostics {
    double current_threshold = -1.0;
    double baseline_force = -1.0;
    bool soft_quiet_blocked_after_reject = false;
    bool pure_reject_lock = false;
    bool trap_backoff_active = false;
    bool trap_surface_updated = false;
    bool uncertified_hook_reject_active = false;
    bool oie_quiet_handoff_stalled = false;
    bool force_improving_recovery_active = false;
    bool trusted_recovery_active = false;
    bool exhausted_recovery_reject_active = false;
    double trusted_retry_reject_force =
        std::numeric_limits<double>::quiet_NaN();
    detail::MmfInformationGate info_gate = detail::MmfInformationGate::Open;
    detail::MmfSurrogateFingerprint mmf_surrogate_at_last_reject;
    long mmf_reject_climbing_image = -1;
    int recovery_owner_image = -1;
};

/// Stateful controller. Persistent per-climbing-image state
/// (current_threshold, cached_mode, ...) lives across calls so the
/// adaptive logic actually adapts.
// One dimer-trajectory row held back for the band model: the geometry the
// dimer visited and what the oracle returned there.
struct StagedDimerObservation {
    Eigen::VectorXd positions;
    double energy = 0.0;
    Eigen::VectorXd gradient;
};

namespace detail {
[[nodiscard]] std::vector<StagedDimerObservation> stageDimerObservationUpdates(
    const gpr::Observation& initial, const gpr::Coord& positions,
    const gpr::FieldMatrixd& energies, const gpr::Coord& gradients,
    double energy_origin);

/// Give a burst or index-escape dimer the band's secant options. The dimer
/// carries no quadratic mean of its own, and it keeps the orientation its
/// caller chose: it replays the rows of the whole band, and that secant is
/// not the curvature of the image the caller seeded from.
void configureBurstDimerSecant(atmd::AtomicDimer& dimer,
                               const optim::SecantHessianConfig& band);
}  // namespace detail

class OCINEBController {
public:
    explicit OCINEBController(OCINEBConfig cfg);

    /// Seed the adaptive threshold from the first residual whose resulting
    /// adaptive bar remains above force_tolerance. Smaller bars cannot lease
    /// MMF before NEB convergence.
    void initBaseline(double baseline_force);
    bool baselineSet() const
    {
        return baseline_force_ > 0.0;
    }
    void recordMmfHandoffForce(double handoff_force,
                               bool handoff_data_ready = false);

    /// Whether MMF has enough scheduler evidence to interrupt GP band work.
    /// GP fallback requires a measured trap or certified likelihood-floor
    /// exhaustion until its first MMF lease has been consumed.
    [[nodiscard]] bool shouldPrepareMmfHandoff(
        bool trap_detected = false, bool band_information_exhausted = false,
        bool current_chain_certificate = false) const;

    /// True iff the trigger conditions are met for the current
    /// NEB state.
    /// ~trap_detected~ marks a GP fixed-point trap: the inner GP
    /// relaxation has converged but the true oracle force at the
    /// climbing image is still above conv_tol. In that state the
    /// relative threshold never fires (conv_force cannot fall further
    /// on the surrogate), so the trap is its own trigger path.
    /// ~stagnation_handoff~ leases the dimer after the band walk has
    /// stopped above the force tolerance. It does not lower the bar
    /// for a walk that is still descending.
    bool shouldTrigger(double convForce, bool ci_active, long climbingImage,
                       long numImages, bool ci_posterior_confident,
                       bool trap_detected = false, std::size_t ntrain_now = 0,
                       bool ci_is_energy_maximum = false,
                       bool band_information_exhausted = false,
                       bool oie_acquisition_quiet = false,
                       bool rejected_seed_replay = false,
                       bool current_chain_certificate = false,
                       bool current_saddle_stencil_certificate = false,
                       bool rejected_seed_position_matches = false,
                       bool stagnation_handoff = false) const;

    /// Record that retained MMF observations have refactorized the GP
    /// posterior used by the trap decision.
    void recordMmfPosteriorUpdate();

    /// Enter AwaitingFirstTrainingGrowth with the model lease MMF consumed.
    void noteMmfRejectSurrogateSnapshot(
        detail::MmfSurrogateFingerprint surrogate);

    /// Enter the information wait with the posterior action MMF would consume.
    void noteMmfRejectActionSnapshot(
        detail::MmfPosteriorActionFingerprint action);

    /// Advance the information gate when the model lease MMF would consume
    /// changes.
    void noteMmfSurrogateChange(detail::MmfSurrogateFingerprint surrogate);

    /// Advance when the live GP posterior changes the first MMF decision,
    /// mode, or resolved trial geometry at the rejected seed.
    void noteMmfActionChange(detail::MmfPosteriorActionFingerprint action);

    /// Record that the rejected action consumed a true-potential mode probe.
    void noteMmfMinModeProbeConsumed()
    {
        min_mode_probe_spent_ = true;
        pending_min_mode_probe_lease_ = false;
        trap_surface_updated_ = false;
        uncertified_hook_reject_active_ = false;
    }

    /// Preview the first action selected by the same seed, model lease, and
    /// dimer configuration used by ~run~. The preview never invokes the
    /// accurate potential.
    [[nodiscard]] detail::MmfPosteriorActionFingerprint previewMmfAction(
        ActiveLearningSession& session, const NEBPath& path, int ci_image_idx,
        const GPNEBConfig& neb_config) const;

    /// Retire a stale recovery owner after another saddle candidate carries
    /// posterior confidence and an exact true-PES handover stencil.
    void releaseRecoveryOwnerForCertifiedHandover(
        const Eigen::VectorXd& owner_position, long owner_image);

    /// Retire an exhausted rejected-saddle lease after a different candidate
    /// carries the complete true-PES handover certificate.
    void releaseExhaustedRecoveryForCertifiedHandover();

    /// The chain posterior is everywhere at or below the likelihood
    /// noise floor: the OIE has no admissible information left to
    /// supply, so waiting for training growth is vacuous and the
    /// burst's own fresh oracle rows are the only remaining
    /// information source. Opens the gate -- unless the climbing image
    /// still sits bitwise at the position of the last REJECTED burst
    /// AND the surrogate is unchanged since that reject: the fresh
    /// dimer is a deterministic function of its seed geometry and the
    /// surrogate it consumes, so re-firing there replays the identical
    /// rejected trajectory every outer.
    void openInformationGateAtNoiseFloor(
        const Eigen::VectorXd& ci_position,
        detail::MmfSurrogateFingerprint surrogate_now, long climbingImage = -1)
    {
        if (uncertified_hook_reject_active_) return;
        if (detail::shouldSuppressMmfRecoveryRetry(
                force_improving_recovery_active_, trusted_recovery_active_,
                mmf_info_gate_)) {
            return;
        }
        // A fresh dimer replays the rejected trajectory only when its seed
        // geometry AND the surrogate it consumes are both unchanged. Once
        // the surrogate has grown since the reject (the burst's own oracle
        // rows or recovery-growth evidence), re-firing acts on new
        // information; vetoing on position alone pins a converged-quiet CI
        // on the rejected seed forever while its true force sits above
        // tolerance.
        if (rejectedMmfSeedReplay(ci_position, surrogate_now, climbingImage)) {
            return;
        }
        mmf_info_gate_ = detail::MmfInformationGate::Open;
        // Rejected-action evidence remains the baseline for replay checks.
        // Do NOT clear pure_reject_lock_ here: noise-floor open is not a
        // Helped certificate. Only Helped (updateThresholdSuccess) or a
        // climbing-image marker change should re-arm MMF after a pure
        // restore-reject.
    }

    [[nodiscard]] bool rejectedMmfSeedPositionMatches(
        const Eigen::VectorXd& ci_position,
        const gpr::AtomsConfiguration* atoms_config = nullptr,
        long climbingImage = -1) const;

    /// A deterministic replay requires both the rejected seed geometry and
    /// the surrogate information consumed by MMF to be unchanged.
    [[nodiscard]] bool rejectedMmfSeedReplay(
        const Eigen::VectorXd& ci_position,
        detail::MmfSurrogateFingerprint surrogate, long climbingImage = -1,
        const gpr::AtomsConfiguration* atoms_config = nullptr) const;

    [[nodiscard]] bool rejectedMmfSeedReplay(
        const Eigen::VectorXd& ci_position,
        const detail::MmfPosteriorActionFingerprint& action,
        long climbingImage = -1,
        const gpr::AtomsConfiguration* atoms_config = nullptr) const;

    /// Record the seed geometry of a rejected burst (see
    /// ~openInformationGateAtNoiseFloor~).
    void noteMmfRejectCiPosition(const Eigen::VectorXd& ci_position,
                                 long climbingImage = -1)
    {
        mmf_reject_ci_position_ = ci_position;
        mmf_reject_climbing_image_ = climbingImage;
    }

    /// Treat a force-converged MMF burst that failed GP-NEB's on-path
    /// certificate as a rejected lease for adaptive-trigger purposes.
    void recordUncertifiedMmfHookReject(
        double convForce, const Eigen::VectorXd& ci_position,
        detail::MmfSurrogateFingerprint surrogate, long climbingImage = -1);

    void recordUncertifiedMmfHookReject(
        double convForce, const Eigen::VectorXd& ci_position,
        detail::MmfPosteriorActionFingerprint action, long climbingImage = -1);

    /// True iff the GP-NEB picker should spend its current oracle on the
    /// climbing image so the MMF hook can run with a true CI force.
    bool wantsCurrentCiOracle(double convForce, bool ci_active,
                              long climbingImage, long numImages, int outerIter,
                              bool ci_posterior_confident,
                              bool trap_detected = false,
                              std::size_t ntrain_now = 0,
                              bool ci_is_energy_maximum = false);

    /// Track the current climbing image: on a CI-index change, persist the
    /// outgoing image's adaptive trigger state and restore the incoming
    /// one (also invalidating the cached mode). The handover gate is the
    /// GP posterior confidence, so there is no stability counter to keep.
    void updateStability(long climbingImage);

    /// Idempotent stability update keyed by GP-NEB outer iteration.
    void updateStabilityForOuter(long climbingImage, int outerIter);

    /// Run one MMF burst on the CI image: kick along the seed
    /// mode, instantiate AtomicDimer, execute up to max_steps,
    /// harvest result + status + alignment. Writes the
    /// dimer-translated coord into ~path.image(ci_image_idx)~
    /// on Helped; restores pre-kick coord on PositiveCurvature.
    /// ~trap_detected~ routes a trapped-CI burst to a FRESH local surrogate
    /// (the standalone gprd path) instead of leasing the over-smoothed session
    /// GP: at a GP fixed-point trap the leased global theta would just re-trap
    /// the dimer, so a sharp local fit on fresh oracle rows is required.
    MMFRunResult run(NEBPath& path, int ci_image_idx, NEBOracle& oracle,
                     const GPNEBConfig& neb_config,
                     ActiveLearningSession& session,
                     bool trap_detected = false);

    /// Current adaptive trigger threshold (eOn ~current_threshold_~).
    double threshold() const
    {
        return current_threshold_;
    }

    /// Snapshot of trigger-gate state for verbose run diagnostics.
    [[nodiscard]] OCINEBDiagnostics diagnostics() const
    {
        return {current_threshold_,
                baseline_force_,
                soft_quiet_blocked_after_reject_,
                pure_reject_lock_,
                trap_backoff_active_,
                trap_surface_updated_,
                uncertified_hook_reject_active_,
                oie_quiet_handoff_stalled_,
                force_improving_recovery_active_,
                trusted_recovery_active_,
                exhausted_recovery_reject_active_,
                trusted_retry_reject_force_,
                mmf_info_gate_,
                mmf_surrogate_at_last_reject_,
                mmf_reject_climbing_image_,
                recovery_owner_image_};
    }

private:
    // Run the burst against the session GP under a model lease. The lease keeps
    // the band-warm model and its scoped restore returns the hyperparameters at
    // exit, so the whole sequence has to live inside one scope.
    void runBurstUnderSessionModelLease(
        int ci_image_idx, NEBOracle& oracle, const GPNEBConfig& neb_config,
        ActiveLearningSession& session, const Eigen::VectorXd& initialMode,
        const gpr::Observation& middle_point, atmd::AtomicDimer& dimer,
        bool per_image_ready, MMFRunResult& result,
        std::vector<StagedDimerObservation>& staged_dimer_observations);

    // Run the burst directly on the true potential, as gprd does: no model
    // lease, no session GP, the dimer builds its own surrogate from the oracle
    // calls it makes.
    void runBurstOnTruePotential(
        NEBOracle& oracle, const GPNEBConfig& neb_config,
        ActiveLearningSession& session, bool trap_detected,
        const Eigen::VectorXd& initialMode,
        const gpr::Observation& middle_point, atmd::AtomicDimer& dimer,
        double pre_neb_force, bool has_gp, MMFRunResult& result,
        std::vector<StagedDimerObservation>& staged_dimer_observations);

    // Classify how the burst ended -- helped, a trusted advance, or neither --
    // and apply the band writeback and adaptive-threshold bookkeeping each
    // outcome implies.
    void recordBurstOutcome(NEBPath& path, int ci_image_idx,
                            const GPNEBConfig& neb_config,
                            ActiveLearningSession& session,
                            const Eigen::VectorXd& savedPositions,
                            bool adaptive_threshold_seeded, bool force_improved,
                            double threshold_pre_force,
                            double threshold_post_force, MMFRunResult& result);

    struct CiAdaptiveState {
        double current_threshold = -1.0;
        double baseline_force = -1.0;
        bool trap_backoff_active = false;
        bool trap_surface_updated = false;
        bool has_cached_mode = false;
        bool mmf_attempted = false;
        bool soft_quiet_blocked_after_reject = false;
        bool uncertified_hook_reject_active = false;
        bool oie_quiet_handoff_stalled = false;
        bool exhausted_recovery_reject_active = false;
        double best_oie_quiet_handoff_force =
            std::numeric_limits<double>::quiet_NaN();
        double trusted_retry_reject_force =
            std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXd cached_mode;
    };

    OCINEBConfig cfg_;
    [[nodiscard]] double forceTolerance() const;
    [[nodiscard]] std::optional<Eigen::VectorXd> initialModeForPath(
        const NEBPath& path, int ci_image_idx) const;

    // Adaptive trigger state (matches eOn members).
    double current_threshold_ = -1.0;
    double baseline_force_ = -1.0;

    /// Reject-marker scoped: after a rejected MMF burst, soft OIE-quiet
    /// leases are blocked for that climbing-image marker until a Helped
    /// success or a certified stale-seed handoff.
    bool soft_quiet_blocked_after_reject_ = false;

    /// Pure restore-reject suppresses re-leases globally (all CI markers)
    /// until Helped, residual drops below pure_reject_force_, the adaptive
    /// threshold accepts the residual, or band noise-floor exhausts.
    /// CI-scoped pure-lock re-armed on every climbing-image hop and burned
    /// multi-dozen non-Helped dimer oracles on Baker 01.
    bool pure_reject_lock_ = false;
    /// Residual force at the last pure rejected burst on the handoff scale.
    /// Reopen pure_lock when the residual drops strictly below this after OIE.
    double pure_reject_force_ = std::numeric_limits<double>::quiet_NaN();

    // Per-climbing-image adaptive-state tracking (no stability counter:
    // the GP posterior confidence is the handover gate).
    long previousClimbingImage_ = -1;
    int lastStabilityOuter_ = -1;
    long lastStabilityClimbingImage_ = -1;
    long mmf_iterations_used_ = 0;
    long mmf_bursts_fired_ = 0;
    bool mmf_attempted_ = false;
    bool trap_backoff_active_ = false;
    bool trap_surface_updated_ = false;
    bool uncertified_hook_reject_active_ = false;
    bool oie_quiet_handoff_stalled_ = false;
    bool force_improving_recovery_active_ = false;
    bool trusted_recovery_active_ = false;
    int recovery_owner_image_ = -1;
    bool exhausted_recovery_reject_active_ = false;
    bool pending_min_mode_probe_lease_ = false;
    bool min_mode_probe_spent_ = false;
    bool mmf_wait_for_true_sample_ = false;
    Eigen::Index mmf_wait_ntrain_ = 0;
    double trusted_retry_reject_force_ =
        std::numeric_limits<double>::quiet_NaN();
    double best_oie_quiet_handoff_force_ =
        std::numeric_limits<double>::quiet_NaN();
    detail::MmfInformationGate mmf_info_gate_ =
        detail::MmfInformationGate::Open;
    detail::MmfSurrogateFingerprint mmf_surrogate_at_last_reject_;
    detail::MmfPosteriorActionFingerprint mmf_action_at_last_reject_;
    Eigen::VectorXd mmf_reject_ci_position_;
    long mmf_reject_climbing_image_ = -1;

    // Mode caching: previous burst's converged eigenvector seeds
    // the next, dramatically cuts rotation cost when the CI
    // image is moving along a stable reaction coordinate.
    bool has_cached_mode_ = false;
    Eigen::VectorXd cached_mode_;
    std::unordered_map<long, CiAdaptiveState> ci_adaptive_state_;

    void saveAdaptiveState(long climbingImage);
    void loadAdaptiveState(long climbingImage);
    void retireTrustedRetryIfProgressed(double handoff_force);
    void updateThresholdSuccess(double convForce, double newForce);
    void updateThresholdBackoff(double convForce);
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
    /// Climbing-image index certificate (see certifyClimbingImageIndex).
    bool ci_index_evaluated = false;
    /// Number of band refinements (image doublings) folded into this result.
    int refinements = 0;
    /// Band discretization certificate on the returned band (leak and
    /// chord-perpendicular residual at the climbing-image neighbours).
    bool band_certificate_evaluated = false;
    bool band_certificate_holds = false;
    double band_certificate_leak = 0.0;
    double band_certificate_residual = 0.0;
    /// Surrogate midpoint check of the returned band (certifyBandMidpoints).
    bool band_midpoint_evaluated = false;
    bool band_midpoint_holds = false;
    double band_midpoint_excess = 0.0;
    int band_midpoint_segment = -1;
    bool ci_index_certified = false;
    int ci_index_attempts = 0;
    int ci_index_oracle_calls = 0;
    double ci_index_curvature1 = 0.0;
    double ci_index_curvature2 = 0.0;
    bool ci_index_verified = false;
    double ci_index_residual1 = 0.0;
    double ci_index_residual2 = 0.0;
};

/// The opt-in climbing-image index certificate measured this point and
/// refused it. An unevaluated or unverified certificate is not a
/// refutation: the curvature was not established.
inline bool ciIndexCertificateRefuted(const OCINEBResult& result)
{
    return result.ci_index_evaluated && result.ci_index_verified &&
           !result.ci_index_certified;
}

/// Whether a finished OCINEB attempt may be called converged. A refuted
/// index certificate is not a saddle, and neither is a vibrational-index
/// refusal. The band or dimer flag alone does not settle the run.
inline bool ocinebReportsConverged(const OCINEBResult& result)
{
    const bool converged =
        result.dimer_ran ? result.dimer_converged : result.neb_result.converged;
    return converged && !ciIndexCertificateRefuted(result) &&
           !result.neb_result.index_refused;
}

struct OCINEBOracleCallSummary {
    int attempts = 0;
    int endpoints = 0;
    int initial = 0;
    int outer = 0;
    int validation = 0;
    int dimer = 0;
    int certificate = 0;
    int transition = 0;
    int to_convergence = 0;
    int total = 0;
    int outer_iterations = 0;
    int hyperparameter_refits = 0;
    int fixed_theta_refreshes = 0;
};

/// Aggregates completed OCINEB attempts while the provider counter remains
/// authoritative for calls made by aborted oracle-surface sessions.
///
/// provider_calls must be the communicator-wide count. parallelEvaluate
/// shards the PES (point i on rank i % nprocs), so a rank-local
/// increment is a slice of the ledger and fails the invariant below.
int reduceOracleProviderCalls(int local_calls);

class OCINEBOracleCallLedger {
public:
    void record(const OCINEBResult& attempt)
    {
        const auto& neb = attempt.neb_result;
        const int neb_breakdown =
            neb.oracle_calls_endpoints + neb.oracle_calls_initial +
            neb.oracle_calls_outer + neb.oracle_calls_validation;
        if (neb_breakdown != neb.oracle_calls ||
            attempt.dimer_oracle_calls < 0) {
            throw std::logic_error("inconsistent OCINEB oracle accounting");
        }
        ++attempts_;
        endpoints_ += neb.oracle_calls_endpoints;
        initial_ += neb.oracle_calls_initial;
        outer_ += neb.oracle_calls_outer;
        validation_ += neb.oracle_calls_validation;
        dimer_ += attempt.dimer_oracle_calls;
        outer_iterations_ += neb.outer_iterations;
        hyperparameter_refits_ += neb.hyperparameter_refits;
        fixed_theta_refreshes_ += neb.fixed_theta_refreshes;
    }

    /// Saddle-polish oracle calls made after the band converged. They are
    /// part of the search that produces the reported barrier, so they count
    /// as outer calls (to convergence), never as validation.
    void recordPolish(int calls)
    {
        if (calls < 0) throw std::logic_error("negative polish oracle count");
        outer_ += calls;
    }

    /// Oracle calls spent on the climbing-image index certificate
    /// (Hessian-vector probes); they are part of the converged answer, not
    /// of the band relaxation, so they are reported on their own.
    void recordCertificate(int calls)
    {
        if (calls < 0)
            throw std::logic_error("negative certificate oracle count");
        certificate_ += calls;
    }

    /// Independent force measurements made solely to validate the final saddle.
    void recordValidation(int calls)
    {
        if (calls < 0)
            throw std::logic_error("negative validation oracle count");
        validation_ += calls;
    }

    [[nodiscard]] OCINEBOracleCallSummary reconcile(int provider_calls) const
    {
        const int completed_calls = endpoints_ + initial_ + outer_ +
                                    validation_ + dimer_ + certificate_;
        if (provider_calls < completed_calls) {
            throw std::logic_error(
                "provider oracle count is smaller than completed attempts (" +
                std::to_string(provider_calls) + " < " +
                std::to_string(completed_calls) + ")");
        }
        OCINEBOracleCallSummary summary;
        summary.attempts = attempts_;
        summary.endpoints = endpoints_;
        summary.initial = initial_;
        summary.outer = outer_;
        summary.validation = validation_;
        summary.dimer = dimer_;
        summary.certificate = certificate_;
        summary.transition = provider_calls - completed_calls;
        summary.to_convergence = provider_calls - validation_;
        summary.total = provider_calls;
        summary.outer_iterations = outer_iterations_;
        summary.hyperparameter_refits = hyperparameter_refits_;
        summary.fixed_theta_refreshes = fixed_theta_refreshes_;
        return summary;
    }

private:
    int attempts_ = 0;
    int endpoints_ = 0;
    int initial_ = 0;
    int outer_ = 0;
    int validation_ = 0;
    int dimer_ = 0;
    int certificate_ = 0;
    int outer_iterations_ = 0;
    int hyperparameter_refits_ = 0;
    int fixed_theta_refreshes_ = 0;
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

/// Measured min-mode curvature of the latest helped burst in this process.
/// Quiet NaN until a burst converges to a saddle.
double testingHelpedModeCurvature();

/// runOCINEB with certificate-driven band refinement (GPNEBConfig::
/// band_refinement_max, band_certificate_force_scale,
/// first_attempt_wall_seconds). The first attempt uses @p session; each
/// refinement doubles the image count and runs on a fresh session rebuilt from
/// neb_config.gp_setup, since the per-image models are indexed to the image
/// count. With band_refinement_max == 0 this is exactly runOCINEB. Shared by
/// the gprn CLI and the Python bindings so both get the same acceptance
/// behaviour.
OCINEBResult runOCINEBRefined(NEBOracle oracle, const Eigen::VectorXd& initial,
                              const Eigen::VectorXd& final_state, int n_images,
                              GPNEBConfig neb_config,
                              const OCINEBConfig& oci_config,
                              ActiveLearningSession& session);

/// Measure the returned band's certificates and recover an invalid saddle
/// through the shared GP and oracle. The result retains every certificate
/// measurement and recovery call.
void certifyOCINEBResult(OCINEBResult& result, NEBOracle oracle,
                         const Eigen::VectorXd& initial,
                         const Eigen::VectorXd& final_state, int n_images,
                         const GPNEBConfig& neb_config,
                         const OCINEBConfig& oci_config,
                         ActiveLearningSession& session);

/// Outcome of the GP-dimer search launched when the climbing-image index
/// certificate refuses a point (index two or more, or a minimum-like
/// stationary point). The search is the standalone gprd algorithm on the
/// session's global surrogate: relax the dimer on the surrogate, pay the
/// oracle at the midpoint, refit, repeat until the true force at the
/// midpoint is below the tolerance. Every oracle row it took is appended
/// to the session before returning.
struct IndexEscapeResult {
    bool converged = false;         ///< true-force convergence at the midpoint
    bool wall_clock_limit = false;  ///< shared search deadline expired
    int oracle_calls = 0;           ///< oracle rows the search paid
    int phases = 0;                 ///< measured dimer phases
    double force = std::numeric_limits<double>::quiet_NaN();
    double curvature = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd positions;  ///< final midpoint
    double energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd gradient;  ///< true gradient at the final midpoint
};

/// Run the standalone GP dimer from the measured seed ~x_seed~, ~e_seed~,
/// ~g_seed~ in the shared session, oriented along ~mode_seed~.
/// A finite ~energy_ceiling~ requests a downhill recovery from a verified
/// higher-index point. A minimum escape uses infinity to allow an uphill
/// search. The dimer checks measured forces and rotation before stopping;
/// its caller certifies the complete Hessian index. A measured interatomic
/// distance below ratio_at_limit times the seed's minimum aborts the search.
IndexEscapeResult runIndexEscapeGpDimer(
    const OCINEBConfig& oci_config, const GPNEBConfig& neb_config,
    ActiveLearningSession& session, NEBOracle& oracle,
    const Eigen::VectorXd& x_seed, double e_seed, const Eigen::VectorXd& g_seed,
    const Eigen::VectorXd& mode_seed, double energy_ceiling);

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_OCINEB_CONTROLLER_H_
