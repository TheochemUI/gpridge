// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "OCINEBController.h"

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "../auxiliary/MlflowFileStore.h"
#include "../linalg/SafeMath.h"
#include "BandChordDisplacement.h"
#include "SaddlePolish.h"
#include "VibrationalIndexGate.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

#include "../ml/PhaseTimers.h"
#include "NEBOraclePotential.h"
#include "RgMinMode.h"
#include "RgsaddleClient.h"
#include "gpr/AtomicDimer.h"
#include "gpr/ParameterDefaults.h"
#include "gpr/auxiliary/Distance.h"
#include "gpr/neb/oie/AcquisitionPolicy.h"
#include "gpr/optimization/SecantCurvature.h"
#include "gpr/optimization/SecantHessian.h"

namespace gpr {
namespace neb {

namespace {
double& helpedModeCurvatureSlot()
{
    static double value = std::numeric_limits<double>::quiet_NaN();
    return value;
}
}  // namespace

double testingHelpedModeCurvature()
{
    return helpedModeCurvatureSlot();
}

namespace detail {

struct OracleNoiseUpdatePause {
    explicit OracleNoiseUpdatePause(bool* enabled_in)
        : enabled(enabled_in), previous(enabled_in ? *enabled_in : true)
    {
        if (enabled) *enabled = false;
    }

    ~OracleNoiseUpdatePause()
    {
        if (enabled) *enabled = previous;
    }

    bool* enabled = nullptr;
    bool previous = true;
};

bool isLowerValidSaddleEnergy(double reference_saddle_energy,
                              double candidate_saddle_energy,
                              double reactant_energy, double product_energy)
{
    return std::isfinite(reference_saddle_energy) &&
           std::isfinite(candidate_saddle_energy) &&
           candidate_saddle_energy < reference_saddle_energy &&
           isTruePesSaddleEnergyCandidate(candidate_saddle_energy,
                                          reactant_energy, product_energy);
}

MmfRecoveryPhaseEvidence recordedMmfRecoveryPhaseEvidence(
    const atmd::AtomicDimer::DimerPhaseRecord& phase, double energy_zero,
    Eigen::Index expected_dimension)
{
    MmfRecoveryPhaseEvidence evidence;
    if (!phase.oracle_certified || phase.gradient.rows() != 1 ||
        phase.gradient.cols() != expected_dimension ||
        !phase.gradient.allFinite() || !std::isfinite(phase.energy) ||
        !std::isfinite(energy_zero)) {
        return evidence;
    }
    evidence.energy = phase.energy + energy_zero;
    if (!std::isfinite(evidence.energy)) return evidence;
    evidence.gradient = phase.gradient.row(0).transpose();
    evidence.oracle_certified = true;
    return evidence;
}

void appendAcceptedMmfRecoveryObservation(ActiveLearningSession& session,
                                          int image_idx, const Image& accepted)
{
    if (image_idx < 0 || !accepted.evaluated ||
        accepted.positions.size() == 0 || accepted.gradient.size() == 0 ||
        accepted.positions.size() != accepted.gradient.size() ||
        !accepted.positions.allFinite() || !accepted.gradient.allFinite() ||
        !std::isfinite(accepted.energy)) {
        return;
    }
    session.appendCurrentChainObservation(
        image_idx, accepted.positions, accepted.energy, accepted.gradient,
        ObservationRetention::RecordAcquisition,
        optim::SecantAccounting::AlreadyCounted);
}

MmfRecoveryAcceptanceDecision classifyMmfRecovery(
    double pre_force, double recovery_force, double recovery_displacement,
    double max_displacement, double acceptance_force_threshold,
    bool keep_force_improving_burst, double reference_saddle_energy,
    double candidate_saddle_energy, double reactant_energy,
    double product_energy, bool candidate_saddle_certified,
    bool candidate_path_mode_certified,
    bool candidate_measured_descent_certified)
{
    MmfRecoveryAcceptanceDecision decision;
    if (!std::isfinite(pre_force) || !std::isfinite(recovery_force) ||
        !(pre_force >= 0.0) || !(recovery_force >= 0.0)) {
        return decision;
    }
    decision.finite_input = true;
    decision.force_improves = recovery_force < pre_force;
    decision.threshold_limited = acceptance_force_threshold > 0.0 &&
                                 std::isfinite(acceptance_force_threshold);
    decision.threshold_passed = decision.threshold_limited &&
                                recovery_force < acceptance_force_threshold;
    // Recovery handbacks move the chain geometry, so they obey the same EMD
    // trust ball used for committing dimer observations.
    decision.has_displacement_trust =
        std::isfinite(max_displacement) && max_displacement > 0.0;
    if (decision.has_displacement_trust) {
        decision.within_displacement_trust =
            std::isfinite(recovery_displacement) &&
            recovery_displacement <= max_displacement;
    }
    decision.uncertified_energy_descent =
        !candidate_saddle_certified && std::isfinite(reference_saddle_energy) &&
        std::isfinite(candidate_saddle_energy) &&
        candidate_saddle_energy < reference_saddle_energy;
    decision.measured_path_continuation = decision.force_improves &&
                                          candidate_path_mode_certified &&
                                          candidate_measured_descent_certified;
    decision.measured_trust_bounded_progress =
        decision.force_improves && candidate_measured_descent_certified &&
        decision.has_displacement_trust && decision.within_displacement_trust;
    // A lower-energy nonstationary phase is usable only as local continuation
    // evidence: its true force improves, the dimer mode remains aligned with
    // the path tangent, and either the geometry stays in the original EMD
    // trust ball or every accepted measured descent renews the trust center.
    // The outer path refreshes before another MMF lease consumes this shoulder.
    const bool trusted_path_aligned_progress =
        decision.force_improves && candidate_path_mode_certified &&
        ((decision.has_displacement_trust &&
          decision.within_displacement_trust) ||
         decision.measured_path_continuation);
    if (decision.uncertified_energy_descent && !trusted_path_aligned_progress &&
        !decision.measured_trust_bounded_progress) {
        return decision;
    }
    if (decision.has_displacement_trust) {
        if (!decision.within_displacement_trust &&
            !decision.measured_path_continuation) {
            return decision;
        }
        decision.lower_valid_saddle_energy =
            candidate_saddle_certified &&
            isLowerValidSaddleEnergy(reference_saddle_energy,
                                     candidate_saddle_energy, reactant_energy,
                                     product_energy);
        if (!decision.force_improves) {
            // A dimer translation along a negative mode can raise the NEB
            // force while staying on the ridge. That step is the dimer
            // method. Uncertified energy descent (lower than the current
            // saddle, not force-certified) is the off-ridge walk.
            const bool on_ridge_min_mode =
                !decision.uncertified_energy_descent &&
                isTruePesSaddleEnergyCandidate(candidate_saddle_energy,
                                               reactant_energy, product_energy);
            decision.accepted =
                decision.lower_valid_saddle_energy || on_ridge_min_mode;
            return decision;
        }
        if (!keep_force_improving_burst && decision.threshold_limited &&
            !decision.threshold_passed) {
            decision.accepted = decision.lower_valid_saddle_energy;
            return decision;
        }
        // A saddle on the minimum energy path lies above both connected
        // minima; a recovery candidate whose energy has fallen below an
        // endpoint has walked the climbing image off the ridge into a
        // basin, not toward a transition state. Force improvement alone
        // was admitting it (Baker 02 at np16: the alignment-termination
        // recovery advanced the CI to energy -22.11 below the reactant,
        // reporting a negative barrier, and one MPI rank aborted inside
        // the descent). The endpoint floor is the same true-PES test the
        // burst acceptance already applies. It needs both endpoints.
        // Unknown endpoints, and an unevaluated candidate energy, stay
        // on the force and trust gates.
        if (std::isfinite(candidate_saddle_energy) &&
            std::isfinite(reactant_energy) && std::isfinite(product_energy) &&
            !isTruePesSaddleEnergyCandidate(candidate_saddle_energy,
                                            reactant_energy, product_energy)) {
            decision.accepted = false;
            return decision;
        }
        decision.accepted = true;
        return decision;
    }
    // Without a geometry trust bound, recovery must beat the adaptive
    // near-saddle bar so partial force improvements cannot walk the CI
    // off-ridge. keep_force_improving only relaxes the threshold gate inside
    // an explicit EMD ball.
    (void)keep_force_improving_burst;
    if (!decision.force_improves) {
        return decision;
    }
    if (!decision.threshold_limited) {
        return decision;
    }
    // Same endpoint floor as the trust-bounded branch: a below-endpoint
    // candidate is off the MEP, not a transition state. Unknown endpoints
    // do not apply the floor.
    if (std::isfinite(candidate_saddle_energy) &&
        std::isfinite(reactant_energy) && std::isfinite(product_energy) &&
        !isTruePesSaddleEnergyCandidate(candidate_saddle_energy,
                                        reactant_energy, product_energy)) {
        return decision;
    }
    decision.accepted = decision.threshold_passed;
    return decision;
}

bool shouldAcceptMmfRecovery(
    double pre_force, double recovery_force, double recovery_displacement,
    double max_displacement, double acceptance_force_threshold,
    bool keep_force_improving_burst, double reference_saddle_energy,
    double candidate_saddle_energy, double reactant_energy,
    double product_energy, bool candidate_saddle_certified,
    bool candidate_path_mode_certified,
    bool candidate_measured_descent_certified)
{
    return classifyMmfRecovery(
               pre_force, recovery_force, recovery_displacement,
               max_displacement, acceptance_force_threshold,
               keep_force_improving_burst, reference_saddle_energy,
               candidate_saddle_energy, reactant_energy, product_energy,
               candidate_saddle_certified, candidate_path_mode_certified,
               candidate_measured_descent_certified)
        .accepted;
}

bool shouldRejectUncertifiedMmfRecoveryHandback(double recovery_force,
                                                double recovery_displacement,
                                                double max_displacement,
                                                double force_tolerance)
{
    if (!std::isfinite(recovery_force) || recovery_force <= 0.0) {
        return false;
    }
    if (!std::isfinite(force_tolerance) || force_tolerance <= 0.0) {
        return false;
    }
    if (!std::isfinite(max_displacement) || max_displacement <= 0.0) {
        return false;
    }
    if (std::isfinite(recovery_displacement) &&
        recovery_displacement <= max_displacement) {
        return false;
    }
    // Outside the EMD trust ball a recovery phase is directional evidence, not
    // a saddle certificate. At convergence-scale force it can anchor the chain
    // to an off-path saddle without the dimer angle certificate.
    return (recovery_force - force_tolerance) <= force_tolerance;
}

bool isConvergenceScaleForce(double force, double force_tolerance)
{
    if (!std::isfinite(force) || force <= 0.0) return false;
    if (!std::isfinite(force_tolerance) || force_tolerance <= 0.0) {
        return false;
    }
    return (force - force_tolerance) <= force_tolerance;
}

double effectiveMmfRecoveryDisplacementCap(double configured_cap,
                                           double left_spacing,
                                           double right_spacing)
{
    if (std::isfinite(configured_cap) && configured_cap > 0.0) {
        return configured_cap;
    }

    double cap = std::numeric_limits<double>::infinity();
    if (std::isfinite(left_spacing) && left_spacing > 0.0) {
        cap = std::min(cap, left_spacing);
    }
    if (std::isfinite(right_spacing) && right_spacing > 0.0) {
        cap = std::min(cap, right_spacing);
    }
    return std::isfinite(cap) ? cap : configured_cap;
}

bool shouldRejectUncertifiedHelpedDisplacement(bool dimer_converged,
                                               bool helped_angle_certified,
                                               double helped_displacement,
                                               double max_displacement)
{
    if (!dimer_converged || helped_angle_certified) return false;
    if (!std::isfinite(max_displacement) || max_displacement <= 0.0) {
        return false;
    }
    return !std::isfinite(helped_displacement) ||
           helped_displacement > max_displacement;
}

bool shouldRejectForceOnlyHelpedBelowEndpoints(bool dimer_converged,
                                               bool helped_angle_certified,
                                               double dimer_final_energy,
                                               double reactant_energy,
                                               double product_energy)
{
    // Force-only Helped with energy below either endpoint is a side saddle or
    // below-endpoint stationary point. Angle-certified Helped is governed by
    // its angle certificate and the downstream path certificate.
    if (!dimer_converged || helped_angle_certified) return false;
    return !isTruePesSaddleEnergyCandidate(dimer_final_energy, reactant_energy,
                                           product_energy);
}

std::string forceOnlyHelpedBelowEndpointDiagnostic(double dimer_final_energy,
                                                   double reactant_energy,
                                                   double product_energy)
{
    std::ostringstream os;
    const double endpoint_floor = std::max(reactant_energy, product_energy);
    os << "force-only below path endpoints: E=" << dimer_final_energy
       << ", reactant=" << reactant_energy << ", product=" << product_energy
       << ", endpoint_floor=" << endpoint_floor
       << ", forward_barrier=" << (dimer_final_energy - reactant_energy)
       << ", reverse_barrier=" << (dimer_final_energy - product_energy);
    return os.str();
}

std::string trustedRecoveryAdvanceDiagnostic(
    atmd::DimerRelaxationTerminationReason termination_reason,
    int recovery_phase, std::size_t phase_count, double curvature,
    double recovery_baseline, double recovery_force, double raw_pre_force,
    double raw_force, double reference_energy, double candidate_energy,
    double reactant_energy, double product_energy, bool saddle_certified)
{
    const bool lower_valid_energy =
        std::isfinite(reference_energy) && std::isfinite(candidate_energy) &&
        candidate_energy < reference_energy &&
        isTruePesSaddleEnergyCandidate(candidate_energy, reactant_energy,
                                       product_energy);
    const char* termination = "relaxation handback";
    switch (termination_reason) {
        case atmd::DimerRelaxationTerminationReason::ForceConverged:
            termination = "force-converged termination";
            break;
        case atmd::DimerRelaxationTerminationReason::MeasuredNonDescent:
            termination = "true-PES non-descent handback";
            break;
        case atmd::DimerRelaxationTerminationReason::DegenerateProbe:
            termination = "degenerate-probe handback";
            break;
        case atmd::DimerRelaxationTerminationReason::MeasuredIndexZero:
            termination = "measured index-zero handback";
            break;
        case atmd::DimerRelaxationTerminationReason::MeasuredHigherOrder:
            termination = "higher-order handback";
            break;
        case atmd::DimerRelaxationTerminationReason::UninformativeRotation:
            termination = "uninformative-rotation handback";
            break;
        case atmd::DimerRelaxationTerminationReason::AlignmentLoss:
            termination = "alignment termination";
            break;
        case atmd::DimerRelaxationTerminationReason::InteratomicCollapse:
            termination = "interatomic-collapse termination";
            break;
        case atmd::DimerRelaxationTerminationReason::InvalidAtomsConfiguration:
            termination = "invalid-atoms-configuration termination";
            break;
        case atmd::DimerRelaxationTerminationReason::OracleBudget:
            termination = "oracle-budget termination";
            break;
        case atmd::DimerRelaxationTerminationReason::WallClockLimit:
            termination = "wall-clock limit termination";
            break;
        case atmd::DimerRelaxationTerminationReason::InvalidParameters:
            termination = "invalid-parameters termination";
            break;
        case atmd::DimerRelaxationTerminationReason::PhaseBudget:
            termination = "step-budget termination";
            break;
        case atmd::DimerRelaxationTerminationReason::UncertifiedForceStop:
            termination = "uncertified-force termination";
            break;
        case atmd::DimerRelaxationTerminationReason::Unspecified:
            break;
    }
    std::ostringstream os;
    os << termination << ", advanced CI to trusted negative-curvature phase "
       << recovery_phase << "/" << phase_count << " (curv = " << curvature
       << ", recovery force " << recovery_baseline << " -> " << recovery_force
       << ", raw force " << raw_pre_force << " -> " << raw_force << ", "
       << (saddle_certified ? "saddle energy " : "candidate energy ")
       << reference_energy << " -> " << candidate_energy
       << ", lower_valid_energy=" << (lower_valid_energy ? 1 : 0)
       << ", saddle_certified=" << (saddle_certified ? 1 : 0) << ")";
    return os.str();
}

/// Handoff baseline for recovery: max of NEB and raw dimer forces so a phase
/// that improves the worse metric can advance (Baker 15: all-phase reject
/// when NEB-only baseline was already low while the true residual stayed
/// high — phases with intermediate NEB force were discarded).
double mmfRecoveryForceBaseline(double pre_neb_force, double pre_raw_force)
{
    double baseline = 0.0;
    bool any = false;
    if (std::isfinite(pre_neb_force) && pre_neb_force > 0.0) {
        baseline = pre_neb_force;
        any = true;
    }
    if (std::isfinite(pre_raw_force) && pre_raw_force > 0.0) {
        baseline = any ? std::max(baseline, pre_raw_force) : pre_raw_force;
        any = true;
    }
    return any ? baseline : std::numeric_limits<double>::infinity();
}

int chooseMmfRecoveryPhase(const std::vector<MmfRecoveryCandidate>& candidates,
                           double pre_force, double max_displacement,
                           double acceptance_force_threshold,
                           bool keep_force_improving_burst,
                           double reference_saddle_energy,
                           double reactant_energy, double product_energy,
                           MmfRecoverySelectionStats* stats,
                           bool allow_directional_out_of_trust_recovery)
{
    int best_phase = -1;
    int best_acceptance_rank = std::numeric_limits<int>::max();
    int best_certificate_rank = std::numeric_limits<int>::max();
    double best_energy = std::numeric_limits<double>::infinity();
    double best_force = std::numeric_limits<double>::infinity();
    double best_curvature = std::numeric_limits<double>::infinity();
    for (const MmfRecoveryCandidate& candidate: candidates) {
        if (!std::isfinite(candidate.curvature) ||
            !(candidate.curvature < 0.0)) {
            continue;
        }
        const MmfRecoveryAcceptanceDecision decision = classifyMmfRecovery(
            pre_force, candidate.recovery_force, candidate.displacement,
            max_displacement, acceptance_force_threshold,
            keep_force_improving_burst, reference_saddle_energy,
            candidate.saddle_energy, reactant_energy, product_energy,
            candidate.saddle_certified, candidate.path_mode_certified,
            candidate.measured_descent_certified);
        if (stats) {
            ++stats->negative_curvature_candidates;
            if (!decision.finite_input) {
                ++stats->invalid_candidates;
            }
            if (decision.force_improves) {
                ++stats->force_improving_candidates;
            }
            if (isLowerValidSaddleEnergy(reference_saddle_energy,
                                         candidate.saddle_energy,
                                         reactant_energy, product_energy)) {
                if (candidate.saddle_certified) {
                    ++stats->certified_lower_energy_candidates;
                } else {
                    ++stats->uncertified_lower_energy_candidates;
                }
            }
            if (decision.uncertified_energy_descent) {
                ++stats->uncertified_energy_descent_candidates;
            }
            if (decision.has_displacement_trust &&
                !decision.within_displacement_trust) {
                ++stats->out_of_trust_candidates;
            }
        }
        const bool directional_out_of_trust =
            allow_directional_out_of_trust_recovery && !decision.accepted &&
            decision.force_improves && !decision.uncertified_energy_descent &&
            decision.has_displacement_trust &&
            !decision.within_displacement_trust;
        if (stats && directional_out_of_trust) {
            ++stats->directional_out_of_trust_candidates;
        }
        const int acceptance_rank =
            decision.accepted ? 0 : (directional_out_of_trust ? 1 : -1);
        if (stats) {
            if (decision.force_improves && !decision.accepted) {
                if (decision.has_displacement_trust &&
                    decision.within_displacement_trust &&
                    decision.threshold_limited && !decision.threshold_passed) {
                    ++stats->threshold_rejected_candidates;
                } else if (!decision.has_displacement_trust) {
                    ++stats->no_trust_threshold_rejected_candidates;
                }
            }
        }
        if (acceptance_rank < 0) {
            continue;
        }
        if (stats) ++stats->accepted_candidates;
        const int certificate_rank = candidate.saddle_certified ? 0 : 1;
        const bool candidate_has_energy =
            std::isfinite(candidate.saddle_energy);
        const bool best_has_energy = std::isfinite(best_energy);
        bool prefer_candidate = false;
        if (acceptance_rank != best_acceptance_rank) {
            prefer_candidate = acceptance_rank < best_acceptance_rank;
        } else if (certificate_rank != best_certificate_rank) {
            prefer_candidate = certificate_rank < best_certificate_rank;
        } else if (candidate.saddle_certified) {
            if (candidate_has_energy != best_has_energy) {
                prefer_candidate = candidate_has_energy;
            } else if (candidate_has_energy &&
                       candidate.saddle_energy != best_energy) {
                prefer_candidate = candidate.saddle_energy < best_energy;
            } else if (candidate.recovery_force != best_force) {
                prefer_candidate = candidate.recovery_force < best_force;
            } else {
                prefer_candidate = candidate.curvature < best_curvature;
            }
        } else if (candidate.recovery_force != best_force) {
            prefer_candidate = candidate.recovery_force < best_force;
        } else if (candidate_has_energy != best_has_energy) {
            prefer_candidate = candidate_has_energy;
        } else if (candidate_has_energy &&
                   candidate.saddle_energy != best_energy) {
            prefer_candidate = candidate.saddle_energy < best_energy;
        } else {
            prefer_candidate = candidate.curvature < best_curvature;
        }
        // Trust gates decide whether a phase is usable. Within one trust tier,
        // a certified saddle outranks an uncertified shoulder. Certified
        // saddles retain the lower-energy branch; trajectory shoulders rank by
        // true residual because their energies are not saddle energies.
        if (prefer_candidate) {
            best_acceptance_rank = acceptance_rank;
            best_certificate_rank = certificate_rank;
            best_phase = candidate.phase;
            best_energy = candidate.saddle_energy;
            best_force = candidate.recovery_force;
            best_curvature = candidate.curvature;
        }
    }
    return best_phase;
}

double successThresholdAfterMmf(double handoff_force, double mmf_force,
                                double baseline_threshold)
{
    if (!std::isfinite(handoff_force) || handoff_force <= 0.0)
        return baseline_threshold;
    if (!std::isfinite(mmf_force) || mmf_force <= 0.0 ||
        mmf_force >= handoff_force)
        return baseline_threshold;

    double threshold = handoff_force;
    if (std::isfinite(baseline_threshold) && baseline_threshold > 0.0)
        threshold = std::min(threshold, baseline_threshold);
    return threshold;
}

double rejectedMmfBackoffThreshold(double current_force, double force_tolerance,
                                   double baseline_threshold)
{
    if (!std::isfinite(current_force) || current_force <= 0.0)
        return baseline_threshold;
    if (!std::isfinite(force_tolerance) || force_tolerance <= 0.0 ||
        current_force <= force_tolerance)
        return baseline_threshold;

    // After reject, require a substantial residual drop before re-lease.
    // Use half the failed force, floored at the geometric mean, so eOn-style
    // progress is still required.
    const double geo = std::sqrt(current_force * force_tolerance);
    double threshold = std::max(geo, 0.5 * current_force);
    if (std::isfinite(baseline_threshold) && baseline_threshold > 0.0)
        threshold = std::min(threshold, baseline_threshold);
    return threshold;
}

MmfInformationGate advanceMmfInformationGateOnSurrogateChange(
    MmfInformationGate gate, const MmfSurrogateFingerprint& surrogate_now,
    const MmfSurrogateFingerprint& surrogate_at_last_reject,
    bool* refresh_snapshot)
{
    if (refresh_snapshot) *refresh_snapshot = false;
    if (gate == MmfInformationGate::Open) return gate;
    if (gate == MmfInformationGate::AwaitingActionChange) return gate;
    if (!mmfSurrogateChanged(surrogate_now, surrogate_at_last_reject)) {
        return gate;
    }
    // One subsequent surrogate change reopens the lease.
    if (gate == MmfInformationGate::AwaitingFirstTrainingGrowth) {
        return MmfInformationGate::Open;
    }
    return gate;
}

bool mmfSurrogateChanged(
    const MmfSurrogateFingerprint& surrogate_now,
    const MmfSurrogateFingerprint& surrogate_at_last_reject)
{
    return surrogate_now != surrogate_at_last_reject;
}

bool mmfPosteriorActionChanged(
    const MmfPosteriorActionFingerprint& action_now,
    const MmfPosteriorActionFingerprint& action_at_last_reject)
{
    if (action_now.surrogate.owner != action_at_last_reject.surrogate.owner) {
        return true;
    }
    const auto& current = action_now.action;
    const auto& rejected = action_at_last_reject.action;
    if (!current.valid || !rejected.valid) return false;
    const auto valid_geometry = [](const gpr::Coord& positions) {
        return positions.rows() == 1 && positions.cols() > 0 &&
               positions.allFinite();
    };
    if ((current.trial_positions.size() > 0 &&
         !valid_geometry(current.trial_positions)) ||
        (rejected.trial_positions.size() > 0 &&
         !valid_geometry(rejected.trial_positions)))
        return false;
    // Releasing a rejected action requires new geometry at the observation
    // admission scale. Inner dimer stagnation uses floating-point resolution.
    if (valid_geometry(current.trial_positions) &&
        valid_geometry(rejected.trial_positions) &&
        !positionsCoincide(current.trial_positions.row(0).transpose(),
                           rejected.trial_positions.row(0).transpose()))
        return true;

    if (current.termination != rejected.termination ||
        current.proposal_action != rejected.proposal_action ||
        current.residual_action != rejected.residual_action ||
        current.force_norm != rejected.force_norm) {
        return true;
    }

    if (std::isfinite(current.curvature) && std::isfinite(rejected.curvature) &&
        std::signbit(current.curvature) != std::signbit(rejected.curvature)) {
        return true;
    }
    if (current.termination ==
        atmd::DimerSurrogateActionTermination::ForceConverged) {
        return false;
    }

    if (current.mode.size() == 0 ||
        current.mode.size() != rejected.mode.size() ||
        !current.mode.allFinite() || !rejected.mode.allFinite()) {
        return false;
    }
    const double current_norm = current.mode.norm();
    const double rejected_norm = rejected.mode.norm();
    if (!(std::isfinite(current_norm) && current_norm > 0.0 &&
          std::isfinite(rejected_norm) && rejected_norm > 0.0 &&
          std::isfinite(current.rotation_tolerance) &&
          current.rotation_tolerance > 0.0 &&
          std::isfinite(rejected.rotation_tolerance) &&
          rejected.rotation_tolerance > 0.0)) {
        return false;
    }
    const Eigen::Map<const Eigen::VectorXd> cur_v(current.mode.data(),
                                                  current.mode.size());
    const Eigen::Map<const Eigen::VectorXd> rej_v(rejected.mode.data(),
                                                  rejected.mode.size());
    // Kahan §12 acute axis angle preserves precision near parallel modes.
    const double angle = gpr::safemath::kahanAcuteAxisAngle(cur_v, rej_v);
    if (!std::isfinite(angle)) return false;
    const double rotation_tolerance =
        std::min(current.rotation_tolerance, rejected.rotation_tolerance);
    return angle > rotation_tolerance;
}

bool shouldSuppressMmfUntilTrainingGrows(MmfInformationGate gate)
{
    return gate != MmfInformationGate::Open;
}

double mmfThresholdForce(double neb_force, double raw_force)
{
    if (std::isfinite(neb_force) && neb_force > 0.0) return neb_force;
    if (std::isfinite(raw_force) && raw_force > 0.0) return raw_force;
    return neb_force;
}

bool ciPosteriorConfident(const NEBPath& path, int ci_idx, double kappa)
{
    (void)kappa;
    // Pairwise Bayes risk for "image i is not the band maximum":
    // risk(i)=sum_j P(E_j >= E_i), using the Gaussian marginal difference
    // E_i - E_j ~ N(mu_i - mu_j, var_i + var_j). The union bound makes
    // risk(i) an upper bound on the posterior probability that any challenger
    // beats image i, so risk(i) < 1/2 is a posterior-majority handover
    // certificate. The decision is invariant to energy zero shifts and
    // positive energy-unit rescaling.
    if (ci_idx <= 0 || ci_idx >= path.numImages() - 1) return false;
    const auto posterior_risk = [&](int idx) -> double {
        if (idx <= 0 || idx >= path.numImages() - 1) {
            return std::numeric_limits<double>::infinity();
        }
        const auto& image_i = path.image(idx);
        const double e_i = image_i.energy;
        const double v_i = image_i.posterior_variance;
        if (!std::isfinite(e_i) || !std::isfinite(v_i) || v_i < 0.0) {
            return std::numeric_limits<double>::infinity();
        }
        double risk = 0.0;
        for (int j = 1; j < path.numImages() - 1; ++j) {
            if (j == idx) continue;
            const auto& image_j = path.image(j);
            const double p = oie::gaussianExceedanceProbability(
                e_i, v_i, image_j.energy, image_j.posterior_variance);
            if (!std::isfinite(p)) return p;
            risk += p;
        }
        return risk;
    };
    const double ci_risk = posterior_risk(ci_idx);
    if (!std::isfinite(ci_risk)) return false;
    constexpr double binary_bayes_decision_boundary = 0.5;
    if (!(ci_risk < binary_bayes_decision_boundary)) return false;
    double best_risk = ci_risk;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (i == ci_idx) continue;
        const double challenger_risk = posterior_risk(i);
        // A NaN risk is not a challenger. std::min used to keep the finite
        // side; treating NaN as "the CI is not the peak" withheld every
        // dimer lease on a band that still had one unresolved image.
        if (!std::isfinite(challenger_risk)) continue;
        best_risk = std::min(best_risk, challenger_risk);
    }
    return ci_risk <=
           std::nextafter(best_risk, std::numeric_limits<double>::infinity());
}

bool isPrematureForceOnlyHelped(bool is_helped_status, bool force_certified,
                                bool helped_angle_certified,
                                int ci_stable_outer_count,
                                bool helped_negative_curvature)
{
    if (!is_helped_status || !force_certified) return false;
    if (helped_angle_certified) return false;
    // Non-saddle force convergence (non-negative final curvature) locks Baker
    // 12 on a false high critical point (~4.58 eV vs 3.17). Require a
    // negative-curvature min-mode even when omega is not fully certified.
    if (!helped_negative_curvature) return true;
    // Same-outer CI activation (count==0): restoring blocks early false lock
    // while allowing force-only Helped once CI was already active at outer
    // start (passJ greens 05/06/11).
    return ci_stable_outer_count < 1;
}

bool forceOnlyHelpedPathCertified(bool helped_angle_certified, double alignment,
                                  double alignment_cos_tol)
{
    if (helped_angle_certified) return true;
    if (!std::isfinite(alignment) || !std::isfinite(alignment_cos_tol)) {
        return false;
    }
    const double a = std::abs(alignment);
    if (a > 1.0 || alignment_cos_tol < 0.0 || alignment_cos_tol > 1.0) {
        return false;
    }
    // Cosine gate: |v_min · tau| >= cos_tol (paper 0.85-0.9; surrogate 0.3).
    // Squared power would require |a| >= sqrt(0.3)≈0.55 at cos_tol=0.3 and
    // rejected force-only Helped with |a|~0.40 that still tracks the band
    // (Baker 02 path-cert thrash on a wrong high barrier).
    return a >= alignment_cos_tol;
}

bool shouldSearchMmfRecoveryPortfolio(bool dimer_converged,
                                      bool helped_ran_away,
                                      bool helped_path_certified,
                                      bool found_saddle_mode)
{
    if (!found_saddle_mode) return false;
    if (!dimer_converged) return true;
    return !helped_ran_away && !helped_path_certified;
}

bool mmfForceCertifiedForConvergence(double dimer_force, double band_force,
                                     double force_tolerance)
{
    if (!std::isfinite(force_tolerance) || force_tolerance <= 0.0) {
        return false;
    }
    const double achieved_force =
        (std::isfinite(dimer_force) && dimer_force > 0.0) ? dimer_force
                                                          : band_force;
    return std::isfinite(achieved_force) && achieved_force < force_tolerance;
}

bool mmfBurstConvergedAfterAcceptance(MMFStatus status, bool force_certified,
                                      bool helped_angle_certified,
                                      double final_mode_curvature,
                                      bool helped_path_certified)
{
    // Angle-certified Helped is a saddle certificate.
    if (helped_angle_certified) return true;
    // Force-only Helped can update the chain geometry, but terminal
    // convergence requires a path certificate. Recovery handbacks use force
    // certification plus strictly negative min-mode curvature.
    if (status == MMFStatus::Helped && !helped_path_certified) return false;
    const bool negative_mode_curvature =
        std::isfinite(final_mode_curvature) && final_mode_curvature < 0.0;
    return force_certified && negative_mode_curvature;
}

bool applyDimerSaddleSummary(GPNEBResult& result, int dimer_saddle_image_idx)
{
    if (!result.path) return false;
    if (dimer_saddle_image_idx <= 0 ||
        dimer_saddle_image_idx >= result.path->numImages() - 1) {
        return false;
    }
    const auto& saddle = result.path->image(dimer_saddle_image_idx);
    const auto& reactant = result.path->image(0);
    const auto& product = result.path->image(result.path->numImages() - 1);
    if (!saddle.evaluated || !std::isfinite(saddle.energy) ||
        !std::isfinite(reactant.energy) || !std::isfinite(product.energy) ||
        !isTruePesSaddleEnergyCandidate(saddle.energy, reactant.energy,
                                        product.energy)) {
        return false;
    }
    // Keep the band's own pair before the refined saddle replaces it, so
    // both stages can be reported. First refinement wins: later ones
    // would record an already-refined saddle as the band's.
    if (!std::isfinite(result.ci_barrier_energy)) {
        result.ci_barrier_energy = result.barrier_energy;
        result.ci_reverse_barrier_energy = result.reverse_barrier_energy;
    }
    result.max_energy_image = dimer_saddle_image_idx;
    result.barrier_energy = saddle.energy - reactant.energy;
    result.reverse_barrier_energy = saddle.energy - product.energy;
    return true;
}

bool shouldPureLockAfterMmfReject(MMFStatus status, bool force_improved,
                                  bool adaptive_threshold_seeded,
                                  MMFRejectKind reject_kind)
{
    return shouldPureLockAfterMmfReject(status, force_improved,
                                        /*trusted_recovery_advanced=*/false,
                                        adaptive_threshold_seeded, reject_kind);
}

bool shouldPureLockAfterMmfReject(MMFStatus status, bool force_improved,
                                  bool trusted_recovery_advanced,
                                  bool adaptive_threshold_seeded,
                                  MMFRejectKind reject_kind)
{
    if (!adaptive_threshold_seeded) return false;
    if (status == MMFStatus::Helped) return false;
    if (trusted_recovery_advanced) return false;
    if (reject_kind == MMFRejectKind::ForceOnlyBelowEndpoint) return false;
    // Path-certificate rejects restore the band CI without changing residual.
    // Pure-locking them freezes MMF after a single orthogonal min-mode (Baker
    // 02: alignment~0 under thr, then pure_lock+rejected_seed for 100 outers).
    // Keep the rejected-seed geometry guard; do not hard-lock the lease.
    if (reject_kind == MMFRejectKind::UncertifiedPath) return false;
    // Recovery portfolio exhausted after true-PES scoring: soft-block + seed
    // geometry + exhausted_recovery gate; pure-lock freezes re-lease above thr
    // (Baker 05: 4 uncertified phases → pure_lock forever).
    if (reject_kind == MMFRejectKind::RecoveryPortfolioExhausted) return false;
    // Pure restore-reject cycles without force progress enter the hard lock.
    return !force_improved;
}

bool isRecoveryPortfolioExhaustedReject(bool recovery_selection_exhausted,
                                        int accepted_candidates)
{
    return recovery_selection_exhausted && accepted_candidates == 0;
}

bool isMmfRecoveryPortfolioExhausted(bool found_saddle_mode, int selected_phase,
                                     int accepted_candidates)
{
    return !found_saddle_mode ||
           (selected_phase < 0 && accepted_candidates == 0);
}

bool shouldAcquireMmfMinModeProbe(bool found_saddle_mode, int selected_phase,
                                  int accepted_candidates,
                                  int negative_curvature_candidates,
                                  int force_improving_candidates,
                                  int out_of_trust_candidates)
{
    if (out_of_trust_candidates > 0 && force_improving_candidates == 0) {
        return false;
    }
    return found_saddle_mode && selected_phase < 0 &&
           accepted_candidates == 0 && negative_curvature_candidates > 0 &&
           force_improving_candidates == 0;
}

bool shouldHoldMmfForExpectedImprovement(bool wait_for_true_sample,
                                         Eigen::Index ntrain,
                                         Eigen::Index ntrain_at_hold)
{
    return wait_for_true_sample && ntrain <= ntrain_at_hold;
}

double mmfMinModeProbeStep(double recovery_disp_cap, double seed_kick,
                           double max_burst_displacement)
{
    double step = std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(recovery_disp_cap) && recovery_disp_cap > 0.0) {
        step = 0.5 * recovery_disp_cap;
    }
    if (std::isfinite(seed_kick) && seed_kick > 0.0) {
        const double floor = 2.0 * seed_kick;
        step = std::isfinite(step) ? std::max(step, floor) : floor;
    }
    if (std::isfinite(max_burst_displacement) && max_burst_displacement > 0.0) {
        step = std::isfinite(step) ? std::min(step, max_burst_displacement)
                                   : max_burst_displacement;
    }
    return (std::isfinite(step) && step > 0.0) ? step : 0.1;
}

Eigen::VectorXd minModeProbePosition(const Eigen::VectorXd& seed,
                                     const Eigen::VectorXd& mode, double step)
{
    if (seed.size() == 0 || mode.size() != seed.size() || !seed.allFinite() ||
        !mode.allFinite() || !std::isfinite(step) || !(step > 0.0)) {
        return {};
    }
    const double norm = mode.norm();
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        return {};
    }
    const Eigen::VectorXd probed = seed + step * (mode / norm);
    if (!probed.allFinite()) return {};
    return probed;
}

bool isTruePesRecoverySaddleEnergyCertified(double true_energy,
                                            double reactant_energy,
                                            double product_energy)
{
    return isTruePesSaddleEnergyCandidate(true_energy, reactant_energy,
                                          product_energy);
}

bool isTruePesRecoverySaddleCertified(double true_energy, double recovery_force,
                                      double force_tolerance,
                                      double reactant_energy,
                                      double product_energy)
{
    return std::isfinite(recovery_force) && recovery_force >= 0.0 &&
           std::isfinite(force_tolerance) && force_tolerance > 0.0 &&
           recovery_force < force_tolerance &&
           isTruePesRecoverySaddleEnergyCertified(true_energy, reactant_energy,
                                                  product_energy);
}

bool isMmfAdaptiveThresholdSeeded(double current_threshold)
{
    return std::isfinite(current_threshold) && current_threshold > 0.0;
}

bool shouldLeaseAfterPureRejectProgress(bool pure_reject_lock,
                                        bool improved_under_backoff,
                                        bool improved_since_pure_reject)
{
    // Pure-lock re-entry is global: reopen under the adaptive threshold or
    // when the residual drops below the pure-reject force recorded for the
    // handoff. Climbing-image hops must not re-arm restore/reject cycles at
    // wall-scale residuals.
    return pure_reject_lock &&
           (improved_under_backoff || improved_since_pure_reject);
}

bool shouldLeaseAfterExhaustedQuietStall(
    bool pure_reject_lock, bool exhausted_recovery_reject_applies,
    bool oie_quiet_handoff_stalled, bool oie_acquisition_quiet,
    bool current_chain_certificate, bool current_saddle_stencil_certificate,
    bool ci_posterior_confident, bool ci_is_energy_maximum)
{
    // Exhausted recovery hard-blocks ordinary certified handoff so a failed
    // recovery portfolio does not immediately re-fire. Quiet-stall after that
    // block is a different certificate: OIE has already spent a quiet budget
    // without residual progress, so MMF is the only remaining action.
    // pure_reject_lock is optional: RecoveryPortfolioExhausted deliberately
    // skips pure-lock, and quiet-stall must still re-open the lease.
    (void)pure_reject_lock;
    return exhausted_recovery_reject_applies && oie_quiet_handoff_stalled &&
           oie_acquisition_quiet && current_chain_certificate &&
           current_saddle_stencil_certificate && ci_posterior_confident &&
           ci_is_energy_maximum;
}

bool shouldBlockRejectedSeedReplay(bool rejected_seed_replay,
                                   bool trap_detected,
                                   bool improved_since_pure_reject,
                                   bool exhausted_quiet_stall_lease)
{
    return rejected_seed_replay && !trap_detected &&
           !improved_since_pure_reject && !exhausted_quiet_stall_lease;
}

bool shouldSkipMmfAfterSpentMinModeProbe(bool min_mode_probe_spent,
                                         bool rejected_seed_replay,
                                         bool rejected_seed_position_matches)
{
    return min_mode_probe_spent &&
           (rejected_seed_replay || rejected_seed_position_matches);
}

PureLockHopState pureLockStateAfterCiHop(PureLockHopState state)
{
    if (!state.force_improving_recovery_active) {
        // Pure restore-reject pure-lock remains global across CI hops.
        return state;
    }
    // FI post residual is image-local: drop pure-lock and thr-void stall on
    // hop.
    state.pure_reject_lock = false;
    state.pure_reject_force = std::numeric_limits<double>::quiet_NaN();
    state.force_improving_recovery_active = false;
    return state;
}

double resolveMmfSeedDisplacement(double configured_displacement,
                                  bool force_improving_recovery_active,
                                  bool trusted_recovery_active)
{
    if (!std::isfinite(configured_displacement) ||
        force_improving_recovery_active || trusted_recovery_active) {
        return 0.0;
    }
    return configured_displacement;
}

bool shouldImmediateRereleaseAfterFi(bool force_improving_recovery_active,
                                     double post_force,
                                     double current_threshold,
                                     double force_tolerance)
{
    if (!force_improving_recovery_active) return false;
    if (!isMmfAdaptiveThresholdSeeded(current_threshold)) return false;
    if (!std::isfinite(post_force) || !(post_force > 0.0)) return false;
    if (!std::isfinite(force_tolerance) || !(force_tolerance > 0.0)) {
        return false;
    }
    // Still above NEB convergence, but inside the adaptive near-saddle bar.
    return post_force > force_tolerance && post_force <= current_threshold;
}

bool shouldImmediateRereleaseAfterOciRecovery(
    bool force_improving_recovery_active, bool trusted_recovery_active,
    double post_force, double current_threshold, double force_tolerance,
    bool current_saddle_stencil_certificate)
{
    // A true-PES saddle certificate renews an existing recovery lease by
    // measured residual descent. The adaptive threshold admits new leases; it
    // does not revoke a certified local recovery while that recovery is making
    // progress above the convergence tolerance.
    if (force_improving_recovery_active && trusted_recovery_active &&
        current_saddle_stencil_certificate && std::isfinite(post_force) &&
        std::isfinite(force_tolerance) && force_tolerance > 0.0) {
        return post_force > force_tolerance;
    }
    if (!shouldImmediateRereleaseAfterFi(force_improving_recovery_active,
                                         post_force, current_threshold,
                                         force_tolerance)) {
        return false;
    }
    if (!trusted_recovery_active) return true;
    return current_saddle_stencil_certificate ||
           isConvergenceScaleForce(post_force, force_tolerance);
}

bool shouldImmediateRereleaseAfterOciRecovery(
    const MMFRunResult& burst, double current_threshold, double force_tolerance,
    bool current_saddle_stencil_certificate)
{
    if (burst.requires_outer_path_refresh) return false;
    // A lower-energy saddle remains an accepted outer-loop observation, but
    // only measured force progress supports another local MMF step without a
    // GP refit.
    return shouldImmediateRereleaseAfterOciRecovery(
        burst.force_improving_recovery_advanced,
        burst.trusted_recovery_advanced, burst.newForce, current_threshold,
        force_tolerance,
        current_saddle_stencil_certificate || burst.recovery_saddle_certified);
}

bool mmfAttemptConsumedAfterRecovery(bool mmf_attempted,
                                     bool trusted_recovery_advanced,
                                     bool requires_outer_path_refresh)
{
    return mmf_attempted &&
           !(trusted_recovery_advanced && requires_outer_path_refresh);
}

bool shouldPreserveFiRecoveryGateAfterRetry(
    bool force_improving_recovery_active, double pre_force,
    double current_threshold, double force_tolerance,
    bool recovery_selection_exhausted)
{
    if (!force_improving_recovery_active) return false;
    // An exhausted scored portfolio needs new OIE information before another
    // local recovery lease can evaluate a different proposal.
    if (recovery_selection_exhausted) return false;
    if (!isMmfAdaptiveThresholdSeeded(current_threshold)) return false;
    if (!std::isfinite(pre_force) || !(pre_force > 0.0)) return false;
    if (!std::isfinite(force_tolerance) || !(force_tolerance > 0.0)) {
        return false;
    }
    return pre_force > force_tolerance && pre_force <= current_threshold;
}

bool shouldPreserveTrustedRecoveryGateAfterRetry(
    bool trusted_recovery_active, MMFStatus status, bool force_improved,
    bool trusted_recovery_advanced, bool rejected_helped_handback,
    MMFRejectKind reject_kind, bool recovery_selection_exhausted)
{
    if (!trusted_recovery_active) return false;
    if (status == MMFStatus::Helped) return false;
    if (recovery_selection_exhausted) return false;
    if (rejected_helped_handback &&
        reject_kind != MMFRejectKind::ForceOnlyBelowEndpoint) {
        return false;
    }
    if (force_improved || trusted_recovery_advanced) return false;
    return true;
}

bool shouldRecordRejectedSeedForRecoveryGate(
    bool preserve_fi_recovery_gate, bool preserve_trusted_recovery_gate)
{
    return preserve_trusted_recovery_gate && !preserve_fi_recovery_gate;
}

double trustedRetryRejectForceAfterRetry(
    bool preserve_trusted_recovery_gate,
    double existing_trusted_retry_reject_force, double retry_reject_force)
{
    if (!preserve_trusted_recovery_gate) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (std::isfinite(existing_trusted_retry_reject_force) &&
        existing_trusted_retry_reject_force > 0.0) {
        return existing_trusted_retry_reject_force;
    }
    return retry_reject_force;
}

bool shouldHarvestAcceptedRecoveryObservation(bool trusted_recovery_advanced)
{
    return trusted_recovery_advanced;
}

bool shouldKeepTrustedRecoveryGateAfterAdvance(bool trusted_recovery_advanced,
                                               bool force_improved)
{
    return trusted_recovery_advanced && force_improved;
}

bool shouldPromoteCurrentCiHandoffMismatchToTrap(int handoff_outer_iter,
                                                 int hook_outer_iter,
                                                 double gp_force,
                                                 double oracle_force,
                                                 double handoff_threshold)
{
    if (handoff_outer_iter < 0 || hook_outer_iter < 0) return false;
    if (!(handoff_outer_iter < hook_outer_iter)) return false;
    return shouldFlagMmfHandoffTrap(gp_force, oracle_force, handoff_threshold);
}

bool shouldRefreshCurrentCiHandoffPrediction(bool pending_request,
                                             int pending_ci,
                                             bool current_request,
                                             int current_ci) noexcept
{
    return !current_request || !pending_request || pending_ci != current_ci;
}

bool isBandInformationExhaustedForMmf(double max_chain_energy_variance,
                                      double likelihood_noise_variance,
                                      double posterior_variance_threshold,
                                      double inner_unc_relative)
{
    (void)posterior_variance_threshold;
    (void)inner_unc_relative;
    if (!std::isfinite(max_chain_energy_variance) ||
        max_chain_energy_variance < 0.0) {
        return false;
    }
    // The likelihood floor is the no-information certificate for MMF handoff.
    return std::isfinite(likelihood_noise_variance) &&
           likelihood_noise_variance > 0.0 &&
           max_chain_energy_variance <= likelihood_noise_variance;
}

bool isOieAcquisitionQuietForMmf(double max_chain_energy_variance,
                                 double posterior_variance_threshold)
{
    if (!std::isfinite(max_chain_energy_variance) ||
        max_chain_energy_variance < 0.0) {
        return false;
    }
    return std::isfinite(posterior_variance_threshold) &&
           posterior_variance_threshold > 0.0 &&
           max_chain_energy_variance <= posterior_variance_threshold;
}

bool hasCurrentOciSaddleStencilCertificate(const ActiveLearningSession& session,
                                           const NEBPath& path, int ci_idx)
{
    return ci_idx > 0 && ci_idx < path.numImages() - 1 &&
           selectOciHandoffCertificateOracleTargets(ci_idx, path, session)
               .empty();
}

bool isOracleTransitionFocalHandoff(int configured_focal_image,
                                    int ci_image_idx,
                                    bool current_chain_certificate,
                                    bool current_saddle_stencil_certificate)
{
    return configured_focal_image > 0 &&
           configured_focal_image == ci_image_idx &&
           current_chain_certificate && current_saddle_stencil_certificate;
}

bool isOciMmfHandoffDataReady(bool band_acquisition_quiet,
                              bool current_saddle_stencil_certificate,
                              bool ci_posterior_confident,
                              bool ci_is_energy_maximum)
{
    // A quiet band certifies the handoff through its measured local
    // stencil. A posterior-confident energy maximum fires WITHOUT the
    // stencil pre-condition: a band that keeps taking drift-bounded
    // steps re-stales the stencil every outer, so demanding it starves
    // the finisher exactly when the CI grinds just above tolerance; the
    // burst measures its own seed first thing and the accept path
    // carries the saddle certificates.
    return (band_acquisition_quiet && current_saddle_stencil_certificate) ||
           (ci_posterior_confident && ci_is_energy_maximum);
}

bool isForceImprovingRecoveryStalledHandoff(
    bool force_improving_recovery_active, bool ci_posterior_confident,
    bool current_chain_certificate, bool oie_acquisition_quiet,
    bool oie_quiet_handoff_stalled)
{
    (void)ci_posterior_confident;
    return force_improving_recovery_active && current_chain_certificate &&
           oie_acquisition_quiet && oie_quiet_handoff_stalled;
}

bool isTrustedRecoveryStalledHandoff(bool trusted_recovery_active,
                                     bool ci_posterior_confident,
                                     bool current_chain_certificate,
                                     bool ci_is_energy_maximum,
                                     bool oie_acquisition_quiet,
                                     bool oie_quiet_handoff_stalled)
{
    (void)ci_posterior_confident;
    return trusted_recovery_active && current_chain_certificate &&
           ci_is_energy_maximum && oie_acquisition_quiet &&
           oie_quiet_handoff_stalled;
}

bool shouldUseTrustedRecoveryStalledHandoff(
    bool trusted_retry_progress_pending, bool trusted_recovery_stalled_handoff)
{
    (void)trusted_retry_progress_pending;
    return trusted_recovery_stalled_handoff;
}

bool isTrustedRecoveryProgressHandoff(
    bool trusted_recovery_active, double trusted_retry_reject_force,
    double conv_force, double current_threshold, bool ci_posterior_confident,
    bool ci_is_energy_maximum, bool rejected_seed_replay,
    bool current_chain_certificate, bool oie_quiet_handoff_stalled,
    bool oie_acquisition_quiet)
{
    (void)current_threshold;
    (void)ci_posterior_confident;
    (void)oie_quiet_handoff_stalled;
    return trusted_recovery_active && ci_is_energy_maximum &&
           !rejected_seed_replay && current_chain_certificate &&
           oie_acquisition_quiet && std::isfinite(trusted_retry_reject_force) &&
           trusted_retry_reject_force > 0.0 && std::isfinite(conv_force) &&
           conv_force > 0.0 && conv_force < trusted_retry_reject_force;
}

bool isCurrentChainCertifiedHandoff(bool trusted_retry_progress_pending,
                                    bool current_chain_certificate,
                                    bool rejected_seed_replay,
                                    bool ci_posterior_confident,
                                    bool ci_is_energy_maximum,
                                    bool oie_acquisition_quiet,
                                    bool exhausted_recovery_reject_active)
{
    if (exhausted_recovery_reject_active) return false;
    return !trusted_retry_progress_pending && current_chain_certificate &&
           !rejected_seed_replay && ci_posterior_confident &&
           ci_is_energy_maximum && oie_acquisition_quiet;
}

bool exhaustedRecoveryRejectAppliesToCi(bool exhausted_recovery_reject_active,
                                        long reject_climbing_image,
                                        long climbing_image)
{
    if (!exhausted_recovery_reject_active) return false;
    return reject_climbing_image < 0 || climbing_image < 0 ||
           reject_climbing_image == climbing_image;
}

bool shouldRequestCurrentCiOracleForExhaustedRecovery(
    bool exhausted_recovery_reject_active, long reject_climbing_image,
    long climbing_image)
{
    return exhaustedRecoveryRejectAppliesToCi(exhausted_recovery_reject_active,
                                              reject_climbing_image,
                                              climbing_image);
}

bool isRefreshedExhaustedRecoveryHandoff(
    bool exhausted_recovery_reject_applies, bool current_chain_certificate,
    bool current_saddle_stencil_certificate, bool rejected_seed_replay,
    bool rejected_seed_position_matches, bool ci_posterior_confident,
    bool ci_is_energy_maximum)
{
    return exhausted_recovery_reject_applies && current_chain_certificate &&
           current_saddle_stencil_certificate && !rejected_seed_replay &&
           !rejected_seed_position_matches && ci_posterior_confident &&
           ci_is_energy_maximum;
}

bool activeMmfRecoveryOwnsClimbingImage(bool force_improving_recovery_active,
                                        bool trusted_recovery_active)
{
    return force_improving_recovery_active || trusted_recovery_active;
}

int activeOieRecoveryOwnerImage(int recorded_owner_image, int current_ci_image,
                                bool force_improving_recovery_active,
                                bool trusted_recovery_active)
{
    if (!activeMmfRecoveryOwnsClimbingImage(force_improving_recovery_active,
                                            trusted_recovery_active)) {
        return -1;
    }
    if (recorded_owner_image > 0) return recorded_owner_image;
    return current_ci_image > 0 ? current_ci_image : -1;
}

bool shouldHoldOieFixedImage(bool force_improving_recovery_active,
                             bool trusted_recovery_active)
{
    return shouldHoldOieFixedImage(force_improving_recovery_active,
                                   trusted_recovery_active,
                                   /*rejected_recovery_seed=*/false);
}

bool shouldHoldOieFixedImage(bool force_improving_recovery_active,
                             bool trusted_recovery_active,
                             bool rejected_recovery_seed)
{
    return force_improving_recovery_active ||
           (trusted_recovery_active && !rejected_recovery_seed);
}

bool shouldRequestOieRecoveryModelGrowth(bool force_improving_recovery_active,
                                         bool trusted_recovery_active,
                                         bool rejected_recovery_seed,
                                         MmfInformationGate info_gate)
{
    const bool action_uncertifiable =
        info_gate == MmfInformationGate::AwaitingFirstTrainingGrowth;
    return shouldHoldOieFixedImage(force_improving_recovery_active,
                                   trusted_recovery_active,
                                   rejected_recovery_seed) &&
           action_uncertifiable;
}

bool shouldSuppressMmfRecoveryRetry(bool force_improving_recovery_active,
                                    bool trusted_recovery_active,
                                    MmfInformationGate info_gate)
{
    return activeMmfRecoveryOwnsClimbingImage(force_improving_recovery_active,
                                              trusted_recovery_active) &&
           shouldSuppressMmfUntilTrainingGrows(info_gate);
}

bool shouldReleaseOieRecoveryForCertifiedHandover(
    bool active_recovery, int recovery_owner_image, int candidate_image,
    bool candidate_posterior_confident, bool candidate_chain_certificate,
    bool candidate_saddle_stencil_certificate)
{
    return active_recovery && recovery_owner_image > 0 && candidate_image > 0 &&
           candidate_image != recovery_owner_image &&
           candidate_posterior_confident && candidate_chain_certificate &&
           candidate_saddle_stencil_certificate;
}

bool shouldReleaseOieExhaustedRecoveryForCertifiedHandover(
    bool exhausted_recovery_reject_active, int rejected_image,
    int candidate_image, bool candidate_posterior_confident,
    bool candidate_chain_certificate, bool candidate_saddle_stencil_certificate)
{
    return exhausted_recovery_reject_active && rejected_image > 0 &&
           candidate_image > 0 && candidate_image != rejected_image &&
           candidate_posterior_confident && candidate_chain_certificate &&
           candidate_saddle_stencil_certificate;
}

bool shouldReleaseOieRecoveryForInvalidatedOwner(
    bool active_recovery, int recovery_owner_image, int retry_image,
    bool recovery_model_growth_ready, bool band_force_converged,
    bool owner_chain_certificate, bool owner_saddle_stencil_certificate,
    bool owner_posterior_confident, bool owner_is_energy_maximum)
{
    const bool owner_identity_matches =
        recovery_owner_image > 0 && recovery_owner_image == retry_image;
    const bool owner_certificate =
        owner_chain_certificate && owner_saddle_stencil_certificate &&
        owner_posterior_confident && owner_is_energy_maximum;
    return active_recovery && owner_identity_matches &&
           recovery_model_growth_ready && band_force_converged &&
           !owner_certificate;
}

bool shouldAdvanceOieRecoveryInformationGate(bool active_recovery,
                                             int recovery_owner_image,
                                             int retry_image)
{
    return !active_recovery ||
           (recovery_owner_image > 0 && recovery_owner_image == retry_image);
}

OieFixedImageLease makeOieRecoveryFixedImageLease(
    int ci_image_idx, bool force_improving_recovery_active,
    bool trusted_recovery_active, bool rejected_recovery_seed,
    MmfInformationGate info_gate, bool recovery_retry_blocked)
{
    if (ci_image_idx <= 0 ||
        !shouldHoldOieFixedImage(force_improving_recovery_active,
                                 trusted_recovery_active,
                                 rejected_recovery_seed)) {
        return {};
    }
    const bool model_growth_required = shouldRequestOieRecoveryModelGrowth(
        force_improving_recovery_active, trusted_recovery_active,
        rejected_recovery_seed, info_gate);
    const bool allow_replaceable_acquisition =
        !model_growth_required &&
        (info_gate == MmfInformationGate::AwaitingActionChange ||
         recovery_retry_blocked);
    return {ci_image_idx, model_growth_required, model_growth_required,
            allow_replaceable_acquisition};
}

OieFixedImageLease makeOieExhaustedRecoveryFixedImageLease(
    int ci_image_idx, bool exhausted_recovery_reject_active,
    long reject_climbing_image)
{
    if (ci_image_idx <= 0 || !exhaustedRecoveryRejectAppliesToCi(
                                 exhausted_recovery_reject_active,
                                 reject_climbing_image, ci_image_idx)) {
        return {};
    }
    return {ci_image_idx,
            /*retain_climbing_marker=*/true,
            /*model_growth_required=*/false,
            /*allow_replaceable_acquisition=*/true};
}

OieFixedImageLease makeOieExhaustedRecoveryEvidenceLease(
    int ci_image_idx, bool exhausted_recovery_reject_active,
    long reject_climbing_image, int candidate_image)
{
    OieFixedImageLease lease = makeOieExhaustedRecoveryFixedImageLease(
        ci_image_idx, exhausted_recovery_reject_active, reject_climbing_image);
    if (lease.image_index > 0 && candidate_image == lease.image_index) {
        lease.model_growth_required = true;
        lease.allow_replaceable_acquisition = false;
    }
    return lease;
}

bool isOieRecoveryOwnerModelGrowthReady(
    bool model_growth_requested, const MmfSurrogateFingerprint& surrogate_now,
    const MmfSurrogateFingerprint& surrogate_at_request)
{
    return model_growth_requested &&
           mmfSurrogateChanged(surrogate_now, surrogate_at_request);
}

bool isOieRecoveryModelGrowthCertified(int recovery_owner_image,
                                       int retry_image,
                                       bool recovery_model_growth_ready,
                                       bool current_chain_certificate,
                                       bool current_saddle_stencil_certificate,
                                       bool recovery_owner_is_energy_maximum)
{
    return recovery_owner_image > 0 && recovery_owner_image == retry_image &&
           recovery_model_growth_ready && current_chain_certificate &&
           current_saddle_stencil_certificate &&
           recovery_owner_is_energy_maximum;
}

bool isOieExhaustedRecoveryModelGrowthCertified(
    int recovery_owner_image, int retry_image, bool recovery_model_growth_ready,
    bool current_chain_certificate, bool current_saddle_stencil_certificate,
    bool recovery_owner_is_energy_maximum, bool rejected_seed_replay)
{
    return !rejected_seed_replay &&
           isOieRecoveryModelGrowthCertified(
               recovery_owner_image, retry_image, recovery_model_growth_ready,
               current_chain_certificate, current_saddle_stencil_certificate,
               recovery_owner_is_energy_maximum);
}

bool shouldUseSurfaceUpdatedTrapRetryForCurrentCiOracle(
    bool trap_surface_updated, bool trusted_recovery_active,
    double trusted_retry_reject_force, double conv_force,
    double current_threshold)
{
    if (!trap_surface_updated) return false;
    if (!trusted_recovery_active) return true;
    const bool trusted_retry_progress_pending =
        std::isfinite(trusted_retry_reject_force) &&
        trusted_retry_reject_force > 0.0;
    if (!trusted_retry_progress_pending) return false;
    return std::isfinite(conv_force) && conv_force > 0.0 &&
           std::isfinite(current_threshold) && current_threshold > 0.0 &&
           conv_force <= current_threshold;
}

bool shouldRetireTrustedRetryAfterProgress(bool trusted_recovery_active,
                                           double trusted_retry_reject_force,
                                           double conv_force,
                                           double current_threshold)
{
    return trusted_recovery_active &&
           std::isfinite(trusted_retry_reject_force) &&
           trusted_retry_reject_force > 0.0 && std::isfinite(conv_force) &&
           conv_force > 0.0 && conv_force < trusted_retry_reject_force &&
           std::isfinite(current_threshold) && current_threshold > 0.0 &&
           conv_force <= current_threshold;
}

bool shouldTriggerMmf(const OCINEBConfig& cfg, double convForce, bool ci_active,
                      long climbingImage, long numImages,
                      bool ci_posterior_confident, double current_threshold,
                      bool trap_detected, bool trap_backoff_active,
                      bool trap_surface_updated, MmfInformationGate info_gate,
                      bool ci_is_energy_maximum,
                      bool band_information_exhausted,
                      bool oie_acquisition_quiet, bool oie_acquisition_stalled,
                      bool certified_recovery_stalled_handoff,
                      bool certified_handoff)
{
    if (!cfg.use_mmf || !ci_active) return false;
    if (climbingImage <= 0 || climbingImage > numImages) return false;
    if (!std::isfinite(convForce)) return false;
    // Lease floor is the NEB force criterion only. Model-noise-raised
    // resolveOciForceTolerance governs dimer acceptance / outer NEB
    // convergence, not whether MMF may still refine a CI whose residual
    // sits in (conv_tol, noise_rms]. Raising the lease floor with oracle
    // force/energy noise freezes MMF while the band stays hot (Baker 02:
    // F_CI~0.135 under thr with handoff_ready, 100+ gate-skips, bar~2.25).
    const double force_tolerance = mmfLeaseForceTolerance(cfg);
    if (!(std::isfinite(force_tolerance) && force_tolerance > 0.0 &&
          convForce > force_tolerance)) {
        return false;
    }
    // Trap: GP fixed point vs true force — lease when surface was updated,
    // else first trap attempt. No residual-scale magic; thr/lease policy
    // lives in the adaptive bar and recovery acceptance, not here.
    if (trap_detected && (!trap_backoff_active || trap_surface_updated)) {
        return true;
    }
    // A certified handoff, including a granted fixed-point lease, is
    // decided before the information gate. The gate waits for training
    // growth after a restore/reject and must not drop that grant.
    if (certified_handoff) return true;
    // After restore/reject: wait until OIE grows training past pre-burst
    // snapshot (force-accuracy TPE informs the posterior).
    if (shouldSuppressMmfUntilTrainingGrows(info_gate)) {
        return false;
    }
    // Exhaustion and recovery-stall void the adaptive bar once the
    // information gate is open.
    if (band_information_exhausted) return true;
    if (certified_recovery_stalled_handoff) return true;
    // Confidence lease requires a seeded near-saddle threshold, so
    // wall-scale residuals cannot enter MMF only by posterior confidence.
    if (!(std::isfinite(current_threshold) && current_threshold > 0.0)) {
        return false;
    }
    if (convForce > current_threshold) {
        return false;
    }
    // Posterior handover certificate: CI minimizes Bayes risk for "band
    // maximum" (pairwise Gaussian energy differences, risk < 1/2 and best).
    if (ci_posterior_confident) return true;
    // Soft OIE-quiet alone does not lease. It still participates in session
    // handoff bookkeeping for force records and stall flags.
    (void)ci_is_energy_maximum;
    (void)trap_backoff_active;
    (void)oie_acquisition_quiet;
    (void)oie_acquisition_stalled;
    return false;
}

double resolveDimerVarianceTauRelative(const GPNEBConfig& neb_config,
                                       const OCINEBConfig& oci_config)
{
    (void)neb_config;
    if (std::isfinite(oci_config.dimer_variance_tau_rel)) {
        return std::max(0.0, oci_config.dimer_variance_tau_rel);
    }
    return 0.0;
}

bool shouldInstallOciMmfHook(const GPNEBConfig& neb_config,
                             const OCINEBConfig& oci_config)
{
    (void)neb_config;
    // MMF (the minimum-mode-following dimer that makes this OCI-NEB rather
    // than plain CI-NEB) must run whether or not a GP surrogate is present.
    // The no-GP path (Standard/AIE) runs a standalone AtomicDimer on the
    // true potential; eOn's reference OCINEB has no GP at all. Gating this on
    // gp_setup left the no-GP path as plain CI-NEB (dimer never fired), which
    // climbs to a higher saddle than the eOn reference.
    if (!oci_config.use_mmf) return false;
    return true;
}

MmfHandoffPolicy resolveMmfHandoffPolicy(MmfHandoffPolicy configured,
                                         NEBMode mode)
{
    if (configured != MmfHandoffPolicy::Auto) return configured;
    if (mode == NEBMode::GP_OIE || mode == NEBMode::GP_AIE) {
        return MmfHandoffPolicy::GpBandFallback;
    }
    return MmfHandoffPolicy::ClassicalAdaptive;
}

bool shouldUseHssvdAnalyticDimerCurvature(const GPNEBConfig& neb_config)
{
    return shouldUseHssvdAnalyticDimerCurvature(neb_config, true);
}

bool shouldUseHssvdAnalyticDimerCurvature(const GPNEBConfig& neb_config,
                                          bool has_spectral_posterior)
{
    return neb_config.dimer_analytic_curvature.value_or(
        has_spectral_posterior && (neb_config.use_hssvd_solver ||
                                   neb_config.hyperparameter_objective ==
                                       gpr::HyperparameterObjectiveMode::LOO));
}

double resolveOciForceTolerance(const OCINEBConfig& oci_config)
{
    const bool has_base = std::isfinite(oci_config.force_tolerance) &&
                          oci_config.force_tolerance > 0.0;
    double tol = oci_config.force_tolerance;
    if (oci_config.effective_force_tolerance) {
        const double live_tol = oci_config.effective_force_tolerance();
        if (std::isfinite(live_tol) && live_tol > 0.0 &&
            (!has_base || live_tol > tol)) {
            tol = live_tol;
        }
    }
    return tol;
}

double mmfLeaseForceTolerance(const OCINEBConfig& oci_config)
{
    // Base NEB / OCI force criterion only. Does not follow the live
    // model-noise provider used by resolveOciForceTolerance.
    if (std::isfinite(oci_config.force_tolerance) &&
        oci_config.force_tolerance > 0.0) {
        return oci_config.force_tolerance;
    }
    return resolveOciForceTolerance(oci_config);
}

class ScopedImageState {
public:
    ScopedImageState(NEBPath& path, int image_idx)
        : path_(path),
          image_idx_(image_idx),
          positions_(path.image(image_idx).positions),
          energy_(path.image(image_idx).energy),
          gradient_(path.image(image_idx).gradient),
          evaluated_(path.image(image_idx).evaluated)
    {
    }

    ScopedImageState(const ScopedImageState&) = delete;
    ScopedImageState& operator=(const ScopedImageState&) = delete;
    ScopedImageState(ScopedImageState&&) = delete;
    ScopedImageState& operator=(ScopedImageState&&) = delete;

    ~ScopedImageState()
    {
        path_.image(image_idx_).positions = positions_;
        path_.image(image_idx_).energy = energy_;
        path_.image(image_idx_).gradient = gradient_;
        path_.image(image_idx_).evaluated = evaluated_;
        path_.computeNEBForces();
    }

private:
    NEBPath& path_;
    int image_idx_;
    Eigen::VectorXd positions_;
    double energy_;
    Eigen::VectorXd gradient_;
    bool evaluated_;
};

}  // namespace detail

namespace {

/// Build a row-major (1, D) gpr::Coord from an Eigen::VectorXd.
gpr::Coord flatToCoord1xD(const Eigen::VectorXd& v)
{
    gpr::Coord c(1, v.size());
    for (Eigen::Index j = 0; j < v.size(); ++j)
        c(0, j) = v(j);
    return c;
}

Eigen::VectorXd coordToFlat(const gpr::Coord& c)
{
    if (c.rows() != 1) return {};
    Eigen::VectorXd v(c.cols());
    for (Eigen::Index j = 0; j < c.cols(); ++j)
        v(j) = c(0, j);
    return v;
}

struct OciMmfHandoffTrapState {
    int outer_iter = -1;
    int ci_image_idx = -1;
    double gp_force = std::numeric_limits<double>::infinity();
    double threshold = std::numeric_limits<double>::quiet_NaN();
    bool requested_current_ci = false;
};

/// Earth-mover distance between two flat configurations. The dimer
/// burst climbs along the NEB tangent when it runs away, so the
/// alignment check stays satisfied -- but the run-away travels far,
/// which an EMD displacement bound catches.
double emdDistance(const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                   const gpr::AtomsConfiguration& atoms_config)
{
    if (a.size() != b.size() || a.size() == 0) {
        return std::numeric_limits<double>::infinity();
    }
    gpr::Coord ca = flatToCoord1xD(a);
    gpr::Coord cb = flatToCoord1xD(b);
    gpr::FieldMatrixd dist;
    aux::Distance distance;
    distance.dist_emd(ca, cb, atoms_config, dist);
    if (dist.size() == 0) return std::numeric_limits<double>::infinity();
    return dist(0, 0);
}

}  // namespace

namespace detail {

/// Construct InputParameters for one MMF burst on a CI image. The
/// GP setup owns AtomicDimer defaults; OCINEB supplies the
/// burst-level force criterion and iteration budget.
gpr::InputParameters buildDimerParameters(const GPNEBConfig& neb_config,
                                          const OCINEBConfig& oci_config,
                                          gpr::AtomsConfiguration& tmp,
                                          bool use_analytic_hssvd)
{
    gpr::InputParameters parameters;
    if (neb_config.gp_setup) {
        neb_config.gp_setup(parameters, tmp);
    } else {
        // No-GP (Standard/AIE) validation path: gp_setup is unset, so apply
        // the canonical AtomicDimer defaults directly (the same bounded-nugget
        // GP/dimer parameters gprd uses). The dimer still builds its own
        // surrogate; running it against the true potential here "eats" the GP
        // speedup, so this is a parity-validation path only -- the production
        // GP-OIE path inherits the local image NEB GP via attachExternalGP.
        gpr::CanonicalDimerDefaultOptions dd;
        gpr::applyCanonicalReadconDimerDefaults(parameters, dd);
        parameters.gp_sigma2.value = 1e-5;
        parameters.jitter_sigma2.value = 1e-4;
        parameters.sigma2.value = 1e-7;
        parameters.magnSigma2.value = 0.0;
        parameters.constSigma2.value = 0.0;
        parameters.prior_mu.value = 0;
        parameters.prior_nu.value = 20;
        parameters.prior_s2.value = 1;
        parameters.optimization_alg.value = "SCG_opt";
        parameters.max_iter.value = 400;
        parameters.tolerance_func.value = 1e-3;
        parameters.tolerance_sol.value = 1e-3;
        parameters.lambda_limit.value = 1e16;
        parameters.lambda.value = 100.0;
        parameters.check_derivative.value = "false";
    }

    // A GP setup that only configures the kernel leaves the dimer's own
    // parameters at their zero defaults; a zero translation step makes
    // every relaxation phase a period-one cycle at the seed. Fill what the
    // setup did not set from the canonical gprd defaults.
    {
        gpr::InputParameters canonical;
        gpr::CanonicalDimerDefaultOptions dd;
        gpr::applyCanonicalReadconDimerDefaults(canonical, dd);
        if (!(parameters.dimer_sep.value > 0.0))
            parameters.dimer_sep.value = canonical.dimer_sep.value;
        if (!(parameters.param_trans.value[0] > 0.0))
            parameters.param_trans.value[0] = canonical.param_trans.value[0];
        if (!(parameters.param_trans.value[1] > 0.0))
            parameters.param_trans.value[1] = canonical.param_trans.value[1];
        if (parameters.method_rot.value.empty() ||
            parameters.method_rot.value == "none")
            parameters.method_rot.value = canonical.method_rot.value;
        if (parameters.method_trans.value.empty() ||
            parameters.method_trans.value == "none")
            parameters.method_trans.value = canonical.method_trans.value;
        if (parameters.rot_opt.value.empty() ||
            parameters.rot_opt.value == "none")
            parameters.rot_opt.value = canonical.rot_opt.value;
        if (!(parameters.T_anglerot_init.value > 0.0))
            parameters.T_anglerot_init.value = canonical.T_anglerot_init.value;
        if (!(parameters.T_anglerot_gp.value > 0.0))
            parameters.T_anglerot_gp.value = canonical.T_anglerot_gp.value;
        if (!(parameters.divisor_T_dimer_gp.value > 0.0))
            parameters.divisor_T_dimer_gp.value =
                canonical.divisor_T_dimer_gp.value;
        if (!(parameters.disp_max.value > 0.0))
            parameters.disp_max.value = canonical.disp_max.value;
        if (!(parameters.ratio_at_limit.value > 0.0))
            parameters.ratio_at_limit.value = canonical.ratio_at_limit.value;
        if (parameters.num_iter_initrot.value <= 0)
            parameters.num_iter_initrot.value =
                canonical.num_iter_initrot.value;
        if (!(parameters.dist_sp.value[0] > 0.0))
            parameters.dist_sp.value[0] = canonical.dist_sp.value[0];
    }
    parameters.T_dimer.value = resolveOciForceTolerance(oci_config);
    if (neb_config.convergence_force_norm || neb_config.n_atoms > 0) {
        parameters.convergence_force_norm.value = static_cast<int>(
            neb_config.convergence_force_norm.value_or(
                ConvergenceNormType::MAX_FORCE_ON_ATOM));
    }
    parameters.num_iter_rot_gp.value = oci_config.dimer_max_rot_iter;
    parameters.num_bigiter.value = oci_config.dimer_max_phases;
    parameters.num_iter.value = oci_config.dimer_max_inner_iter;
    parameters.eval_image1.value = oci_config.dimer_eval_image1 ? 1 : 0;
    if (use_analytic_hssvd) {
        // Analytic HS-SVD curvature replaces the GP rotation phases, but
        // the burst keeps its accurate-evaluation initial rotations: the
        // attached band GP's analytic min-mode at the burst seed can point
        // off the true saddle mode, and a first translation along a wrong
        // mode lands at high force and hands back every burst identically.
        // The rotation phase corrects the mode against accurate
        // evaluations before the first translation commits.
        parameters.num_iter_rot_gp.value = 0;
    }
    return parameters;
}

gpr::InputParameters buildDimerParameters(const GPNEBConfig& neb_config,
                                          const OCINEBConfig& oci_config,
                                          gpr::AtomsConfiguration& tmp)
{
    return buildDimerParameters(
        neb_config, oci_config, tmp,
        shouldUseHssvdAnalyticDimerCurvature(neb_config));
}

MmfPosteriorActionFingerprint probeMmfPosteriorAction(
    ActiveLearningSession& session, int image_idx, bool dimer_use_global_gp,
    const Eigen::VectorXd& seed, const Eigen::VectorXd& seed_gradient,
    const Eigen::VectorXd& initial_mode, const GPNEBConfig& neb_config,
    const OCINEBConfig& oci_config)
{
    MmfPosteriorActionFingerprint result;
    const int owner = session.mmfModelOwner(image_idx, dimer_use_global_gp);
    result.surrogate = session.surrogateFingerprint(owner);
    if (seed.size() == 0 || seed.size() != seed_gradient.size() ||
        seed.size() != initial_mode.size() || !seed.allFinite() ||
        !seed_gradient.allFinite() || !initial_mode.allFinite() ||
        !(initial_mode.norm() > 0.0)) {
        return result;
    }

    ActiveLearningSession::ModelLease model =
        owner >= 0 ? session.acquireImageModel(owner)
                   : session.acquireGlobalModel();
    gpr::Observation middle_point;
    middle_point.R = flatToCoord1xD(seed);
    middle_point.G = flatToCoord1xD(seed_gradient);
    gpr::Coord orientation = flatToCoord1xD(initial_mode.normalized());

    gpr::AtomsConfiguration parameter_atoms;
    const bool use_analytic_hssvd = shouldUseHssvdAnalyticDimerCurvature(
        neb_config, model.gp().hasReusableHssvdPosterior());
    gpr::InputParameters parameters = buildDimerParameters(
        neb_config, oci_config, parameter_atoms, use_analytic_hssvd);
    atmd::AtomicDimer dimer;
    if (neb_config.training_policy != nullptr)
        dimer.setTrainingPolicy(neb_config.training_policy);
    dimer.setProjectRigidModesForConvergence(true);
    // The band index certificate decides the saddle claim.
    dimer.setForceStopCertificateStep(0.0);
    dimer.attachExternalGP(&model.gp());
    dimer.initialize(parameters, model.observations(), middle_point,
                     orientation, session.atoms_config);
    dimer.setWallClockLimit(neb_config.wall_clock_limit);
    dimer.setKappaDimer(oci_config.dimer_kappa_beta);
    dimer.setUseHssvdAnalyticCurvature(use_analytic_hssvd);
    dimer.setHssvdModeSelectionPolicy(
        atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative);
    dimer.setAlignmentAbortTol(oci_config.alignment_cos_tol);
    dimer.setPreserveInitialAlignmentReference(true);
    atmd::AtomicDimer::VarianceGateConfig variance_gate =
        dimer.getVarianceGateConfig();
    variance_gate.accept_tau = oci_config.dimer_variance_tau_abs;
    variance_gate.accept_tau_relative =
        resolveDimerVarianceTauRelative(neb_config, oci_config);
    variance_gate.imspe_soft_threshold = oci_config.dimer_imspe_soft_threshold;
    variance_gate.imspe_history_size =
        std::max(1, oci_config.dimer_imspe_history_size);
    dimer.setVarianceGateConfig(variance_gate);

    result.action =
        dimer.previewFirstSurrogateAction(middle_point, orientation);
    result.surrogate = session.surrogateFingerprint(owner);
    return result;
}

}  // namespace detail

namespace {

bool isRank0()
{
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank == 0;
    }
#endif
    return true;
}

const char* mmfInformationGateName(detail::MmfInformationGate gate)
{
    switch (gate) {
        case detail::MmfInformationGate::Open:
            return "open";
        case detail::MmfInformationGate::AwaitingFirstTrainingGrowth:
            return "awaiting_first_growth";
        case detail::MmfInformationGate::AwaitingActionChange:
            return "awaiting_action_change";
    }
    return "unknown";
}

const char* mmfSurrogateOwnerName(
    const detail::MmfSurrogateFingerprint& surrogate)
{
    return surrogate.owner >= 0 ? "image" : "global";
}

}  // namespace

namespace detail {

bool shouldRetainMmfObservation(const Eigen::VectorXd& positions,
                                const Eigen::VectorXd& anchor,
                                const gpr::AtomsConfiguration& atoms_config,
                                double max_displacement)
{
    if (positions.size() != anchor.size() || positions.size() == 0) {
        return false;
    }
    if (!(max_displacement > 0.0)) return true;
    const double displacement = emdDistance(positions, anchor, atoms_config);
    return std::isfinite(displacement) && displacement <= max_displacement;
}

bool shouldCommitMmfObservation(const Eigen::VectorXd& positions,
                                const Eigen::VectorXd& anchor,
                                const gpr::AtomsConfiguration& atoms_config,
                                double max_displacement)
{
    return shouldRetainMmfObservation(positions, anchor, atoms_config,
                                      max_displacement);
}

bool shouldHarvestRejectedMmfObservation(
    bool helped, bool trusted_recovery_advanced,
    const Eigen::VectorXd& positions, const Eigen::VectorXd& anchor,
    const gpr::AtomsConfiguration& atoms_config, double max_displacement)
{
    return !helped && !trusted_recovery_advanced &&
           shouldCommitMmfObservation(positions, anchor, atoms_config,
                                      max_displacement);
}

}  // namespace detail

OCINEBController::OCINEBController(OCINEBConfig cfg) : cfg_(std::move(cfg)) { }

double OCINEBController::forceTolerance() const
{
    return detail::resolveOciForceTolerance(cfg_);
}

std::optional<Eigen::VectorXd> OCINEBController::initialModeForPath(
    const NEBPath& path, int ci_image_idx) const
{
    if (ci_image_idx <= 0 || ci_image_idx >= path.numImages() - 1) {
        return std::nullopt;
    }
    Eigen::VectorXd mode;
    if (cfg_.initial_orient.size() > 0) {
        mode = cfg_.initial_orient;
    } else if (has_cached_mode_ && cached_mode_.size() > 0) {
        mode = cached_mode_;
    } else {
        mode = path.tangentAt(ci_image_idx);
    }
    const double norm = mode.norm();
    if (mode.size() != path.image(ci_image_idx).positions.size() ||
        !mode.allFinite() || !(std::isfinite(norm) && norm >= 1e-8)) {
        return std::nullopt;
    }
    mode /= norm;
    return mode;
}

bool OCINEBController::rejectedMmfSeedPositionMatches(
    const Eigen::VectorXd& ci_position,
    const gpr::AtomsConfiguration* atoms_config, long climbingImage) const
{
    if (mmf_reject_ci_position_.size() == 0 ||
        mmf_reject_ci_position_.size() != ci_position.size()) {
        return false;
    }
    if ((mmf_reject_ci_position_.array() == ci_position.array()).all()) {
        return true;
    }
    const bool same_reject_marker = climbingImage < 0 ||
                                    mmf_reject_climbing_image_ < 0 ||
                                    climbingImage == mmf_reject_climbing_image_;
    if (!same_reject_marker) {
        return false;
    }
    if (atoms_config == nullptr || !(cfg_.max_burst_displacement > 0.0)) {
        return false;
    }
    // Still inside the burst trust ball of the same rejected seed marker:
    // EMD metric, same scale as observation commit / recovery trust.
    return detail::shouldRetainMmfObservation(
        ci_position, mmf_reject_ci_position_, *atoms_config,
        cfg_.max_burst_displacement);
}

bool OCINEBController::rejectedMmfSeedReplay(
    const Eigen::VectorXd& ci_position,
    detail::MmfSurrogateFingerprint surrogate, long climbingImage,
    const gpr::AtomsConfiguration* atoms_config) const
{
    if (!rejectedMmfSeedPositionMatches(ci_position, atoms_config,
                                        climbingImage)) {
        return false;
    }
    return !detail::mmfSurrogateChanged(surrogate,
                                        mmf_surrogate_at_last_reject_);
}

bool OCINEBController::rejectedMmfSeedReplay(
    const Eigen::VectorXd& ci_position,
    const detail::MmfPosteriorActionFingerprint& action, long climbingImage,
    const gpr::AtomsConfiguration* atoms_config) const
{
    if (!rejectedMmfSeedPositionMatches(ci_position, atoms_config,
                                        climbingImage)) {
        return false;
    }
    return !detail::mmfPosteriorActionChanged(action,
                                              mmf_action_at_last_reject_);
}

void OCINEBController::saveAdaptiveState(long climbingImage)
{
    if (climbingImage < 0) return;
    CiAdaptiveState& state = ci_adaptive_state_[climbingImage];
    state.current_threshold = current_threshold_;
    state.baseline_force = baseline_force_;
    state.trap_backoff_active = trap_backoff_active_;
    state.trap_surface_updated = trap_surface_updated_;
    state.has_cached_mode = has_cached_mode_;
    state.mmf_attempted = mmf_attempted_;
    state.soft_quiet_blocked_after_reject = soft_quiet_blocked_after_reject_;
    state.uncertified_hook_reject_active = uncertified_hook_reject_active_;
    state.oie_quiet_handoff_stalled = oie_quiet_handoff_stalled_;
    state.exhausted_recovery_reject_active = exhausted_recovery_reject_active_;
    state.best_oie_quiet_handoff_force = best_oie_quiet_handoff_force_;
    state.trusted_retry_reject_force = trusted_retry_reject_force_;
    state.cached_mode = cached_mode_;
}

void OCINEBController::loadAdaptiveState(long climbingImage)
{
    const auto it = ci_adaptive_state_.find(climbingImage);
    if (it == ci_adaptive_state_.end()) {
        current_threshold_ = -1.0;
        baseline_force_ = -1.0;
        trap_backoff_active_ = false;
        trap_surface_updated_ = false;
        soft_quiet_blocked_after_reject_ = false;
        uncertified_hook_reject_active_ = false;
        oie_quiet_handoff_stalled_ = false;
        exhausted_recovery_reject_active_ = false;
        best_oie_quiet_handoff_force_ =
            std::numeric_limits<double>::quiet_NaN();
        trusted_retry_reject_force_ = std::numeric_limits<double>::quiet_NaN();
        has_cached_mode_ = false;
        mmf_attempted_ = false;
        cached_mode_.resize(0);
        return;
    }
    current_threshold_ = it->second.current_threshold;
    baseline_force_ = it->second.baseline_force;
    trap_backoff_active_ = it->second.trap_backoff_active;
    trap_surface_updated_ = it->second.trap_surface_updated;
    soft_quiet_blocked_after_reject_ =
        it->second.soft_quiet_blocked_after_reject;
    uncertified_hook_reject_active_ = it->second.uncertified_hook_reject_active;
    oie_quiet_handoff_stalled_ = it->second.oie_quiet_handoff_stalled;
    exhausted_recovery_reject_active_ =
        it->second.exhausted_recovery_reject_active;
    best_oie_quiet_handoff_force_ = it->second.best_oie_quiet_handoff_force;
    trusted_retry_reject_force_ = it->second.trusted_retry_reject_force;
    has_cached_mode_ = it->second.has_cached_mode;
    mmf_attempted_ = it->second.mmf_attempted;
    cached_mode_ = it->second.cached_mode;
}

void OCINEBController::initBaseline(double baseline_force)
{
    baseline_force_ = baseline_force;
    // Adaptive seed only: trigger_factor * baseline. No tol-multiple cap.
    current_threshold_ = baseline_force_ * cfg_.trigger_factor;
}

void OCINEBController::recordMmfHandoffForce(double handoff_force,
                                             bool handoff_data_ready)
{
    if (!std::isfinite(handoff_force) || handoff_force <= 0.0) {
        oie_quiet_handoff_stalled_ = false;
        return;
    }
    if (handoff_data_ready) {
        oie_quiet_handoff_stalled_ =
            std::isfinite(best_oie_quiet_handoff_force_) &&
            handoff_force >= best_oie_quiet_handoff_force_;
        if (!std::isfinite(best_oie_quiet_handoff_force_) ||
            handoff_force < best_oie_quiet_handoff_force_) {
            best_oie_quiet_handoff_force_ = handoff_force;
        }
    } else {
        oie_quiet_handoff_stalled_ = false;
        best_oie_quiet_handoff_force_ =
            std::numeric_limits<double>::quiet_NaN();
    }
    retireTrustedRetryIfProgressed(handoff_force);
    if (baselineSet()) {
        // eOn adaptive: baseline is fixed at first seed until a burst updates
        // the threshold via success/backoff. Do not chase every lower residual.
        return;
    }
    // Seed only from a handoff-ready geometry: either the whole band is quiet
    // or the current saddle stencil is exactly measured. The adaptive force
    // bar still governs the MMF lease.
    if (!handoff_data_ready) {
        return;
    }
    // Seed only when the resulting adaptive threshold remains above the
    // convergence force. A smaller bar cannot lease MMF before NEB convergence.
    if (!std::isfinite(cfg_.trigger_factor) || cfg_.trigger_factor <= 0.0) {
        return;
    }
    const double force_tolerance = forceTolerance();
    if (std::isfinite(force_tolerance) && force_tolerance > 0.0) {
        const double minimum_seed_force = force_tolerance / cfg_.trigger_factor;
        if (handoff_force <= minimum_seed_force) {
            return;
        }
    }
    initBaseline(handoff_force);
}

void OCINEBController::retireTrustedRetryIfProgressed(double handoff_force)
{
    if (!detail::shouldRetireTrustedRetryAfterProgress(
            trusted_recovery_active_, trusted_retry_reject_force_,
            handoff_force, current_threshold_)) {
        return;
    }
    trusted_retry_reject_force_ = std::numeric_limits<double>::quiet_NaN();
    trap_surface_updated_ = false;
}

bool OCINEBController::shouldPrepareMmfHandoff(
    bool trap_detected, bool band_information_exhausted,
    bool current_chain_certificate) const
{
    const bool trap_retry_ready =
        trap_detected && (!trap_backoff_active_ || trap_surface_updated_);
    const bool certified_band_information_exhausted =
        band_information_exhausted && current_chain_certificate;
    return cfg_.handoff_policy != MmfHandoffPolicy::GpBandFallback ||
           mmf_attempted_ || trap_retry_ready ||
           certified_band_information_exhausted;
}

bool OCINEBController::shouldTrigger(
    double convForce, bool ci_active, long climbingImage, long numImages,
    bool ci_posterior_confident, bool trap_detected, std::size_t ntrain_now,
    bool ci_is_energy_maximum, bool band_information_exhausted,
    bool oie_acquisition_quiet, bool rejected_seed_replay,
    bool current_chain_certificate, bool current_saddle_stencil_certificate,
    bool rejected_seed_position_matches, bool stagnation_handoff) const
{
    // The band walk has stopped. Lease the dimer when the residual is
    // still above the force tolerance. The adaptive bar is for a walk
    // that is still descending; it does not apply to this handoff.
    if (stagnation_handoff) {
        return detail::shouldTriggerMmf(
            cfg_, convForce, ci_active, climbingImage, numImages,
            /*ci_posterior_confident=*/true, /*current_threshold=*/0.0,
            /*trap_detected=*/false, /*trap_backoff_active=*/false,
            /*trap_surface_updated=*/false, mmf_info_gate_,
            /*ci_is_energy_maximum=*/true,
            /*band_information_exhausted=*/false,
            /*oie_acquisition_quiet=*/false, /*oie_acquisition_stalled=*/false,
            /*certified_recovery_stalled_handoff=*/false,
            /*certified_handoff=*/true);
    }
    if (detail::shouldHoldMmfForExpectedImprovement(
            mmf_wait_for_true_sample_, static_cast<Eigen::Index>(ntrain_now),
            mmf_wait_ntrain_)) {
        return false;
    }
    if (detail::shouldSuppressMmfRecoveryRetry(force_improving_recovery_active_,
                                               trusted_recovery_active_,
                                               mmf_info_gate_)) {
        return false;
    }
    const bool certified_band_information_exhausted =
        band_information_exhausted && current_chain_certificate;
    const bool reject_gate_applies_to_ci =
        mmf_reject_climbing_image_ < 0 ||
        climbingImage == mmf_reject_climbing_image_;
    const bool exhausted_recovery_reject_applies =
        detail::exhaustedRecoveryRejectAppliesToCi(
            exhausted_recovery_reject_active_, mmf_reject_climbing_image_,
            climbingImage);
    const bool improved_under_backoff =
        std::isfinite(current_threshold_) && current_threshold_ > 0.0 &&
        std::isfinite(convForce) && convForce <= current_threshold_;
    // Residual strictly below pure-reject handoff force. The tracked force
    // ratchets with live residuals so geometric progress can reopen the gate
    // without pinning re-entry to an initial handoff scale.
    const bool improved_since_pure_reject =
        pure_reject_lock_ && std::isfinite(pure_reject_force_) &&
        pure_reject_force_ > 0.0 && std::isfinite(convForce) &&
        convForce < pure_reject_force_;
    const bool pure_reject_residual_progress =
        detail::shouldLeaseAfterPureRejectProgress(pure_reject_lock_,
                                                   improved_under_backoff,
                                                   improved_since_pure_reject);
    const bool exhausted_quiet_stall_lease =
        detail::shouldLeaseAfterExhaustedQuietStall(
            pure_reject_lock_, exhausted_recovery_reject_applies,
            oie_quiet_handoff_stalled_, oie_acquisition_quiet,
            current_chain_certificate, current_saddle_stencil_certificate,
            ci_posterior_confident, ci_is_energy_maximum);
    // Rejected-seed replay blocks re-fire of the identical geometry. Under-thr
    // residual alone is not enough to re-lease the same seed: Baker 02 burned
    // ~30 Helped path-cert rejects at F_CI~0.135 on one geometry. Progress
    // below pure_reject_force, or a trap, is the only reopen without a move.
    const bool rejected_seed_geometry_replay =
        rejected_seed_replay || rejected_seed_position_matches;
    if (detail::shouldSkipMmfAfterSpentMinModeProbe(
            min_mode_probe_spent_, rejected_seed_replay,
            rejected_seed_position_matches)) {
        return false;
    }
    if (detail::shouldBlockRejectedSeedReplay(
            rejected_seed_geometry_replay, trap_detected,
            improved_since_pure_reject, exhausted_quiet_stall_lease)) {
        return false;
    }
    const bool trusted_retry_progress_pending =
        trusted_recovery_active_ &&
        std::isfinite(trusted_retry_reject_force_) &&
        trusted_retry_reject_force_ > 0.0;
    const bool force_recovery_stalled_handoff =
        detail::isForceImprovingRecoveryStalledHandoff(
            force_improving_recovery_active_, ci_posterior_confident,
            current_chain_certificate, oie_acquisition_quiet,
            oie_quiet_handoff_stalled_);
    const bool trusted_recovery_stalled_signal =
        detail::isTrustedRecoveryStalledHandoff(
            trusted_recovery_active_, ci_posterior_confident,
            current_chain_certificate, ci_is_energy_maximum,
            oie_acquisition_quiet, oie_quiet_handoff_stalled_);
    const bool trusted_recovery_stalled_handoff =
        detail::shouldUseTrustedRecoveryStalledHandoff(
            trusted_retry_progress_pending, trusted_recovery_stalled_signal);
    const bool recovery_stalled_handoff =
        force_recovery_stalled_handoff || trusted_recovery_stalled_handoff;
    const bool trusted_recovery_progress_handoff =
        detail::isTrustedRecoveryProgressHandoff(
            trusted_recovery_active_, trusted_retry_reject_force_, convForce,
            current_threshold_, ci_posterior_confident, ci_is_energy_maximum,
            rejected_seed_replay, current_chain_certificate,
            oie_quiet_handoff_stalled_, oie_acquisition_quiet);
    const bool refreshed_exhausted_recovery_handoff =
        detail::isRefreshedExhaustedRecoveryHandoff(
            exhausted_recovery_reject_applies, current_chain_certificate,
            current_saddle_stencil_certificate, rejected_seed_replay,
            rejected_seed_replay || rejected_seed_position_matches,
            ci_posterior_confident, ci_is_energy_maximum);
    const bool stale_rejected_seed_handoff =
        !exhausted_recovery_reject_applies && !trusted_retry_progress_pending &&
        soft_quiet_blocked_after_reject_ && !rejected_seed_replay &&
        current_chain_certificate && ci_posterior_confident &&
        ci_is_energy_maximum && oie_acquisition_quiet &&
        oie_quiet_handoff_stalled_;
    // A first exact CI row seeds the adaptive scale but does not void it.
    // Certificate-based bar bypass resolves a stalled or recovery handoff;
    // ordinary first contact continues reducing the force residual.
    const bool certificate_bar_bypass_state =
        oie_quiet_handoff_stalled_ || pure_reject_lock_ ||
        soft_quiet_blocked_after_reject_ || force_improving_recovery_active_ ||
        trusted_recovery_active_;
    const bool current_chain_certified_handoff =
        certificate_bar_bypass_state &&
        detail::isCurrentChainCertifiedHandoff(
            trusted_retry_progress_pending, current_chain_certificate,
            rejected_seed_replay, ci_posterior_confident, ci_is_energy_maximum,
            oie_acquisition_quiet, exhausted_recovery_reject_applies);
    const bool current_chain_under_threshold_handoff =
        !trusted_retry_progress_pending && current_chain_certificate &&
        !rejected_seed_replay && oie_acquisition_quiet &&
        std::isfinite(convForce) && convForce > 0.0 &&
        std::isfinite(current_threshold_) && current_threshold_ > 0.0 &&
        convForce <= current_threshold_;
    // An unattempted exact true-PES saddle stencil gives MMF every local row
    // it consumes. Bayes confidence and the energy-maximum certificate bind
    // that stencil to the active saddle, so the band-scale force bar does not
    // withhold the local second-order refinement.
    const bool exact_saddle_stencil_handoff =
        !mmf_attempted_ && current_saddle_stencil_certificate &&
        current_chain_certificate && !rejected_seed_replay &&
        ci_posterior_confident && ci_is_energy_maximum;
    const bool certified_handoff =
        stale_rejected_seed_handoff || current_chain_certified_handoff ||
        current_chain_under_threshold_handoff || exact_saddle_stencil_handoff ||
        refreshed_exhausted_recovery_handoff || recovery_stalled_handoff ||
        trusted_recovery_progress_handoff;
    bool soft_quiet = oie_acquisition_quiet;
    if (soft_quiet && soft_quiet_blocked_after_reject_ &&
        reject_gate_applies_to_ci) {
        soft_quiet = improved_under_backoff || recovery_stalled_handoff ||
                     certified_handoff;
    }
    const bool soft_quiet_stalled = soft_quiet && oie_quiet_handoff_stalled_;
    const bool trap_retry_ready =
        trap_detected && (!trap_backoff_active_ || trap_surface_updated_);
    // An exact local stencil proves that MMF has current data, but it does not
    // prove that the GP band has settled onto the connecting path. GP-assisted
    // modes retain the first lease while TPE can still improve the band. A
    // measured trap or likelihood-floor exhaustion transfers ownership
    // without a system-specific force threshold. Repeated stored CI forces do
    // not certify a fixed band while TPE can still move other images.
    if (!shouldPrepareMmfHandoff(trap_detected, band_information_exhausted,
                                 current_chain_certificate)) {
        return false;
    }
    // Pure restore-reject lock is global until residual progress,
    // recovery-stall handoff, quiet-stall after exhausted recovery, or
    // certified noise-floor exhaustion. Soft-quiet and rejected-seed state
    // remain CI-scoped below.
    // Recovery-stall still leases: force-improving recovery locks at the post
    // force, so quiet-stall is the intended re-entry when OIE stops dropping.
    if (pure_reject_lock_ && !pure_reject_residual_progress &&
        !certified_band_information_exhausted && !recovery_stalled_handoff &&
        !certified_handoff && !exhausted_quiet_stall_lease &&
        !trap_retry_ready) {
        return false;
    }
    // After a non-Helped burst, soft quiet and confidence reopen under the
    // adaptive threshold, after pure-reject residual progress, or via a
    // certified/exhausted handoff.
    if (soft_quiet_blocked_after_reject_ && reject_gate_applies_to_ci &&
        !improved_under_backoff && !trap_detected &&
        !certified_band_information_exhausted && !recovery_stalled_handoff &&
        !certified_handoff && !exhausted_quiet_stall_lease &&
        !pure_reject_residual_progress) {
        return false;
    }
    // Pure-lock residual progress voids the adaptive thr when the CI is also
    // the Bayes peak (confidence required). thr often ratchets below the live
    // CI residual after recovery backoff (Baker 05: F~1.17, thr~0.77 after
    // pure-lock at 1.55). Exhausted quiet-stall is a certified handoff: voids
    // the bar so MMF can fire while residual sits above thr (Baker 03).
    const double trigger_threshold =
        (!baselineSet() && ci_posterior_confident) ? 0.0 : current_threshold_;
    const bool pure_reject_residual_handoff =
        pure_reject_residual_progress && ci_posterior_confident;
    // Stall leases and pure-reject progress still wait out a closed
    // information gate. Certified handoff does not: it is the argument
    // shouldTriggerMmf decides before that gate.
    const bool lease_after_information_gate =
        recovery_stalled_handoff || exhausted_quiet_stall_lease ||
        pure_reject_residual_handoff || pending_min_mode_probe_lease_;
    const bool certified_handoff_beats_gate =
        stale_rejected_seed_handoff || current_chain_certified_handoff ||
        current_chain_under_threshold_handoff || exact_saddle_stencil_handoff ||
        refreshed_exhausted_recovery_handoff ||
        trusted_recovery_progress_handoff;
    return detail::shouldTriggerMmf(
        cfg_, convForce, ci_active, climbingImage, numImages,
        ci_posterior_confident, trigger_threshold, trap_detected,
        trap_backoff_active_, trap_surface_updated_, mmf_info_gate_,
        ci_is_energy_maximum, certified_band_information_exhausted, soft_quiet,
        soft_quiet_stalled, lease_after_information_gate,
        certified_handoff_beats_gate);
}

void OCINEBController::recordMmfPosteriorUpdate()
{
    trap_surface_updated_ = true;
}

void OCINEBController::noteMmfRejectSurrogateSnapshot(
    detail::MmfSurrogateFingerprint surrogate)
{
    detail::MmfPosteriorActionFingerprint action;
    action.surrogate = surrogate;
    noteMmfRejectActionSnapshot(std::move(action));
}

void OCINEBController::noteMmfRejectActionSnapshot(
    detail::MmfPosteriorActionFingerprint action)
{
    using Gate = detail::MmfInformationGate;
    mmf_info_gate_ = action.action.valid ? Gate::AwaitingActionChange
                                         : Gate::AwaitingFirstTrainingGrowth;
    mmf_surrogate_at_last_reject_ = action.surrogate;
    mmf_action_at_last_reject_ = std::move(action);
}

void OCINEBController::noteMmfSurrogateChange(
    detail::MmfSurrogateFingerprint surrogate)
{
    const bool changed_since_reject =
        detail::mmfSurrogateChanged(surrogate, mmf_surrogate_at_last_reject_);
    const bool was_waiting = mmf_info_gate_ != detail::MmfInformationGate::Open;
    if (was_waiting && changed_since_reject) {
        mmf_info_gate_ = detail::MmfInformationGate::Open;
        uncertified_hook_reject_active_ = false;
        trap_surface_updated_ = true;
        for (auto& [_, state]: ci_adaptive_state_) {
            if (state.trap_backoff_active) {
                state.trap_surface_updated = true;
            }
        }
    }
}

void OCINEBController::noteMmfActionChange(
    detail::MmfPosteriorActionFingerprint action)
{
    const bool changed_since_reject =
        detail::mmfPosteriorActionChanged(action, mmf_action_at_last_reject_);
    if (changed_since_reject) {
        min_mode_probe_spent_ = false;
    }
    const bool was_waiting = mmf_info_gate_ != detail::MmfInformationGate::Open;
    if (was_waiting && changed_since_reject) {
        mmf_info_gate_ = detail::MmfInformationGate::Open;
    }
    if (mmf_info_gate_ == detail::MmfInformationGate::Open) {
        uncertified_hook_reject_active_ = false;
    }
    if (was_waiting && changed_since_reject &&
        mmf_info_gate_ == detail::MmfInformationGate::Open) {
        trap_surface_updated_ = true;
        for (auto& [_, state]: ci_adaptive_state_) {
            if (state.trap_backoff_active) {
                state.trap_surface_updated = true;
            }
        }
    }
}

detail::MmfPosteriorActionFingerprint OCINEBController::previewMmfAction(
    ActiveLearningSession& session, const NEBPath& path, int ci_image_idx,
    const GPNEBConfig& neb_config) const
{
    detail::MmfPosteriorActionFingerprint result;
    const int owner =
        session.mmfModelOwner(ci_image_idx, neb_config.dimer_use_global_gp);
    result.surrogate = session.surrogateFingerprint(owner);
    if (!neb_config.gp_setup) return result;

    const std::optional<Eigen::VectorXd> initial_mode =
        initialModeForPath(path, ci_image_idx);
    if (!initial_mode) return result;
    Eigen::VectorXd seed = path.image(ci_image_idx).positions;
    const double seed_displacement = detail::resolveMmfSeedDisplacement(
        cfg_.perturb_along_tangent, force_improving_recovery_active_,
        trusted_recovery_active_);
    if (seed_displacement != 0.0) {
        seed += seed_displacement * *initial_mode;
    }

    Eigen::VectorXd seed_gradient;
    const int observation_index =
        detail::findPositionIndex(session.training_obs, seed);
    if (observation_index >= 0 &&
        observation_index < session.training_obs.G.rows() &&
        session.training_obs.G.cols() == seed.size() &&
        session.training_obs.G.row(observation_index).allFinite()) {
        seed_gradient =
            session.training_obs.G.row(observation_index).transpose();
    } else if (detail::positionsCoincide(seed,
                                         path.image(ci_image_idx).positions) &&
               path.image(ci_image_idx).gradient.size() == seed.size() &&
               path.image(ci_image_idx).gradient.allFinite()) {
        seed_gradient = path.image(ci_image_idx).gradient;
    } else {
        ActiveLearningSession::ModelLease model =
            owner >= 0 ? session.acquireImageModel(owner)
                       : session.acquireGlobalModel();
        gpr::Observation predicted;
        predicted.R = flatToCoord1xD(seed);
        model.gp().calculatePotentialDispatched(predicted);
        if (predicted.G.rows() != 1 || predicted.G.cols() != seed.size() ||
            !predicted.G.allFinite()) {
            result.surrogate = session.surrogateFingerprint(owner);
            return result;
        }
        seed_gradient = predicted.G.row(0).transpose();
    }

    return detail::probeMmfPosteriorAction(
        session, ci_image_idx, neb_config.dimer_use_global_gp, seed,
        seed_gradient, *initial_mode, neb_config, cfg_);
}

void OCINEBController::releaseRecoveryOwnerForCertifiedHandover(
    const Eigen::VectorXd& owner_position, long owner_image)
{
    if (!detail::activeMmfRecoveryOwnsClimbingImage(
            force_improving_recovery_active_, trusted_recovery_active_)) {
        return;
    }
    if (force_improving_recovery_active_) {
        pure_reject_lock_ = false;
        pure_reject_force_ = std::numeric_limits<double>::quiet_NaN();
    }
    force_improving_recovery_active_ = false;
    trusted_recovery_active_ = false;
    recovery_owner_image_ = -1;
    trusted_retry_reject_force_ = std::numeric_limits<double>::quiet_NaN();
    trap_surface_updated_ = false;
    mmf_info_gate_ = detail::MmfInformationGate::Open;
    mmf_surrogate_at_last_reject_ = {};
    mmf_action_at_last_reject_ = {};
    exhausted_recovery_reject_active_ = true;
    noteMmfRejectCiPosition(owner_position, owner_image);
}

void OCINEBController::releaseExhaustedRecoveryForCertifiedHandover()
{
    if (!exhausted_recovery_reject_active_) return;
    exhausted_recovery_reject_active_ = false;
    soft_quiet_blocked_after_reject_ = false;
    pure_reject_lock_ = false;
    pure_reject_force_ = std::numeric_limits<double>::quiet_NaN();
    trap_backoff_active_ = false;
    trap_surface_updated_ = false;
    uncertified_hook_reject_active_ = false;
    oie_quiet_handoff_stalled_ = false;
    best_oie_quiet_handoff_force_ = std::numeric_limits<double>::quiet_NaN();
    mmf_info_gate_ = detail::MmfInformationGate::Open;
    mmf_surrogate_at_last_reject_ = {};
    mmf_action_at_last_reject_ = {};
    mmf_reject_ci_position_.resize(0);
    mmf_reject_climbing_image_ = -1;
}

void OCINEBController::recordUncertifiedMmfHookReject(
    double convForce, const Eigen::VectorXd& ci_position,
    detail::MmfSurrogateFingerprint surrogate, long climbingImage)
{
    detail::MmfPosteriorActionFingerprint action;
    action.surrogate = surrogate;
    recordUncertifiedMmfHookReject(convForce, ci_position, std::move(action),
                                   climbingImage);
}

void OCINEBController::recordUncertifiedMmfHookReject(
    double convForce, const Eigen::VectorXd& ci_position,
    detail::MmfPosteriorActionFingerprint action, long climbingImage)
{
    if (baselineSet()) {
        updateThresholdBackoff(convForce);
    } else {
        trap_backoff_active_ = true;
        trap_surface_updated_ = false;
        soft_quiet_blocked_after_reject_ = true;
    }
    force_improving_recovery_active_ = false;
    trusted_recovery_active_ = false;
    recovery_owner_image_ = -1;
    noteMmfRejectActionSnapshot(std::move(action));
    noteMmfRejectCiPosition(ci_position, climbingImage);
    uncertified_hook_reject_active_ = true;
    // Hook-rejected Helped restores the CI (side saddle / below-endpoint): a
    // pure restore. Without pure-lock Baker 08 re-fired the same Helped→hook
    // reject loop.
    if (detail::isMmfAdaptiveThresholdSeeded(current_threshold_) &&
        std::isfinite(convForce) && convForce > 0.0) {
        pure_reject_lock_ = true;
        pure_reject_force_ = convForce;
    }
}

bool OCINEBController::wantsCurrentCiOracle(
    double convForce, bool ci_active, long climbingImage, long numImages,
    int outerIter, bool ci_posterior_confident, bool trap_detected,
    std::size_t ntrain_now, bool ci_is_energy_maximum)
{
    if (!cfg_.use_mmf || !ci_active) return false;
    updateStabilityForOuter(climbingImage, outerIter);
    const bool valid_climbing_image =
        climbingImage > 0 && climbingImage <= numImages;
    const bool active_recovery_needs_oracle =
        detail::activeMmfRecoveryOwnsClimbingImage(
            force_improving_recovery_active_, trusted_recovery_active_);
    const bool exhausted_recovery_needs_oracle =
        detail::shouldRequestCurrentCiOracleForExhaustedRecovery(
            exhausted_recovery_reject_active_, mmf_reject_climbing_image_,
            climbingImage);
    if (valid_climbing_image &&
        (active_recovery_needs_oracle || exhausted_recovery_needs_oracle)) {
        return true;
    }
    const bool trap_retry_needs_oracle =
        detail::shouldUseSurfaceUpdatedTrapRetryForCurrentCiOracle(
            trap_surface_updated_, trusted_recovery_active_,
            trusted_retry_reject_force_, convForce, current_threshold_);
    const bool effective_trap = trap_detected || trap_retry_needs_oracle;
    if (!shouldPrepareMmfHandoff(effective_trap)) return false;
    // An unseeded confident saddle requests the exact local data needed to
    // decide whether the dimer can consume this geometry. The request builds
    // a certificate; it does not itself lease an MMF burst.
    if (!baselineSet()) {
        const double force_tolerance = forceTolerance();
        return climbingImage > 0 && climbingImage <= numImages &&
               ci_posterior_confident && ci_is_energy_maximum &&
               std::isfinite(convForce) && std::isfinite(force_tolerance) &&
               force_tolerance > 0.0 && convForce > force_tolerance;
    }
    return shouldTrigger(convForce, ci_active, climbingImage, numImages,
                         ci_posterior_confident, effective_trap, ntrain_now,
                         ci_is_energy_maximum);
}

void OCINEBController::updateStability(long climbingImage)
{
    if (climbingImage == previousClimbingImage_) return;
    if (previousClimbingImage_ < 0) {
        previousClimbingImage_ = climbingImage;
        saveAdaptiveState(climbingImage);
        return;
    }
    // The climbing image moved: persist the outgoing image's adaptive
    // trigger state and restore the incoming one.
    saveAdaptiveState(previousClimbingImage_);
    previousClimbingImage_ = climbingImage;
    loadAdaptiveState(climbingImage);
    // FI pure-lock post residual is image-local; pure-restore stays global.
    const detail::PureLockHopState hop = detail::pureLockStateAfterCiHop(
        {pure_reject_lock_, pure_reject_force_,
         force_improving_recovery_active_, trusted_recovery_active_});
    pure_reject_lock_ = hop.pure_reject_lock;
    pure_reject_force_ = hop.pure_reject_force;
    force_improving_recovery_active_ = hop.force_improving_recovery_active;
    trusted_recovery_active_ = hop.trusted_recovery_active;
    if (!detail::activeMmfRecoveryOwnsClimbingImage(
            force_improving_recovery_active_, trusted_recovery_active_)) {
        recovery_owner_image_ = -1;
    }
}

void OCINEBController::updateStabilityForOuter(long climbingImage,
                                               int outerIter)
{
    if (outerIter == lastStabilityOuter_ &&
        climbingImage == lastStabilityClimbingImage_) {
        return;
    }
    updateStability(climbingImage);
    lastStabilityOuter_ = outerIter;
    lastStabilityClimbingImage_ = climbingImage;
}

void OCINEBController::updateThresholdSuccess(double convForce, double newForce)
{
    const double max_threshold = baseline_force_ * cfg_.trigger_factor;
    current_threshold_ =
        detail::successThresholdAfterMmf(convForce, newForce, max_threshold);
    trap_backoff_active_ = false;
    trap_surface_updated_ = false;
    uncertified_hook_reject_active_ = false;
    soft_quiet_blocked_after_reject_ = false;
    pure_reject_lock_ = false;
    force_improving_recovery_active_ = false;
    trusted_recovery_active_ = false;
    recovery_owner_image_ = -1;
    exhausted_recovery_reject_active_ = false;
    oie_quiet_handoff_stalled_ = false;
    best_oie_quiet_handoff_force_ = std::numeric_limits<double>::quiet_NaN();
    mmf_info_gate_ = detail::MmfInformationGate::Open;
    mmf_surrogate_at_last_reject_ = {};
    mmf_action_at_last_reject_ = {};
}

void OCINEBController::updateThresholdBackoff(double convForce)
{
    const double max_threshold = baseline_force_ * cfg_.trigger_factor;
    // Geometric-mean bar for recovery phase selection only (eOn adaptive).
    current_threshold_ = detail::rejectedMmfBackoffThreshold(
        convForce, forceTolerance(), max_threshold);
    trap_backoff_active_ = true;
    trap_surface_updated_ = false;
    uncertified_hook_reject_active_ = false;
    soft_quiet_blocked_after_reject_ = true;
    force_improving_recovery_active_ = false;
    recovery_owner_image_ = -1;
    exhausted_recovery_reject_active_ = false;
    oie_quiet_handoff_stalled_ = false;
    best_oie_quiet_handoff_force_ = std::numeric_limits<double>::quiet_NaN();
    // The surrogate snapshot is set by the caller; gate transitions compare
    // the exact model lease MMF would consume.
}

void detail::configureBurstDimerSecant(atmd::AtomicDimer& dimer,
                                       const optim::SecantHessianConfig& band)
{
    auto dimer_secant = band;
    dimer_secant.quadratic_prior_mean = false;
    dimer.setSecantHessianConfig(dimer_secant);
    dimer.setSecantOrientationSeed(false);
}

std::vector<StagedDimerObservation> detail::stageDimerObservationUpdates(
    const gpr::Observation& initial, const gpr::Coord& positions,
    const gpr::FieldMatrixd& energies, const gpr::Coord& gradients,
    double energy_origin)
{
    std::vector<StagedDimerObservation> staged;
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        // Coalescing a measured neighbour replaces a retained row in place.
        // Compare in the dimer's energy coordinates to avoid introducing a
        // round trip through the absolute energy origin for unchanged rows.
        const bool unchanged =
            row < initial.R.rows() &&
            (initial.R.row(row).array() == positions.row(row).array()).all() &&
            initial.E(row, 0) - energy_origin == energies(row, 0) &&
            (initial.G.row(row).array() == gradients.row(row).array()).all();
        if (unchanged) continue;
        staged.push_back({positions.row(row).transpose(),
                          energies(row, 0) + energy_origin,
                          gradients.row(row).transpose()});
    }
    return staged;
}

void OCINEBController::runBurstUnderSessionModelLease(
    int ci_image_idx, NEBOracle& oracle, const GPNEBConfig& neb_config,
    ActiveLearningSession& session, const Eigen::VectorXd& initialMode,
    const gpr::Observation& middle_point, atmd::AtomicDimer& dimer,
    bool per_image_ready, MMFRunResult& result,
    std::vector<StagedDimerObservation>& staged_dimer_observations)
{
    ActiveLearningSession::ModelLease model = [&]() {
        if (per_image_ready) {
            return session.acquireImageModel(ci_image_idx);
        }
        return session.acquireGlobalModel();
    }();
    auto restore_model = model.scopedParameterRestore();

    gpr::Observation init_observations = model.observations();
    gpr::Coord init_orient_coord = flatToCoord1xD(initialMode);

    gpr::AtomsConfiguration tmp;
    const bool use_analytic_hssvd =
        detail::shouldUseHssvdAnalyticDimerCurvature(
            neb_config, model.gp().hasReusableHssvdPosterior());
    gpr::InputParameters parameters =
        detail::buildDimerParameters(neb_config, cfg_, tmp, use_analytic_hssvd);

    // The lease owns the attached GP handle for the full dimer
    // execution. AtomicDimer may refit theta against its burst
    // observations; the scoped restorer reinstalls the entry theta
    // and refactorizes over the harvested training rows.
    dimer.attachExternalGP(&model.gp());
    dimer.initialize(parameters, init_observations, middle_point,
                     init_orient_coord, session.atoms_config);
    dimer.setKappaDimer(cfg_.dimer_kappa_beta);
    dimer.setUseHssvdAnalyticCurvature(use_analytic_hssvd);
    dimer.setHssvdModeSelectionPolicy(
        atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative);
    ++mmf_bursts_fired_;
    mmf_attempted_ = true;
    // OCI-NEB uses certificate-governed termination. The dimer axis stays
    // aligned with the tangent that seeds the burst; a positive explicit
    // phase budget remains an operator override.
    dimer.setAlignmentAbortTol(cfg_.alignment_cos_tol);
    dimer.setPreserveInitialAlignmentReference(true);
    // Posterior-variance acceptance gate + IMSPE soft-skip. The
    // variance gate is the primary control on dimer oracle traffic:
    // a dimer outer phase only queries the true potential where the
    // GP posterior variance exceeds dimer_variance_tau_rel times the
    // physical signal variance, output_scale^2 * magnSigma2 (or the
    // absolute cap dimer_variance_tau_abs).
    // Without it every dimer outer phase fires an oracle call up to
    // the phase budget. The IMSPE soft-skip is an optional second
    // filter: candidates that pass the variance gate are scored over
    // the dimer's EMD-filtered recent-query ring buffer and low
    // scores suppress the call. EMD dedup remains the safety net for
    // genuinely redundant samples.
    {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.accept_tau = cfg_.dimer_variance_tau_abs;
        vg.accept_tau_relative =
            detail::resolveDimerVarianceTauRelative(neb_config, cfg_);
        vg.imspe_soft_threshold = cfg_.dimer_imspe_soft_threshold;
        vg.imspe_history_size = std::max(1, cfg_.dimer_imspe_history_size);
        dimer.setVarianceGateConfig(vg);
    }
#ifdef USE_READCON_DB
    dimer.setObservationArchive(session.observationArchive());
#endif
    pot::PotentialWrapper potential = makePotentialWrapperFromOracle(oracle);
    detail::configureBurstDimerSecant(dimer, neb_config.secant_hessian);
    const gpr::optim::SecantCurvatureCounts replayed_secants =
        dimer.secantLedger();
    dimer.execute(potential);
    gpr::optim::SecantCurvatureCounts fresh_secants = dimer.secantLedger();
    fresh_secants.pairs_accepted -= replayed_secants.pairs_accepted;
    fresh_secants.pairs_rejected -= replayed_secants.pairs_rejected;
    fresh_secants.hvp_calls -= replayed_secants.hvp_calls;
    fresh_secants.consistency_rejections -=
        replayed_secants.consistency_rejections;
    session.addSecantCounts(fresh_secants);

    result.oracle_calls += static_cast<int>(dimer.getTotalForceCalls());
    mmf_iterations_used_ += static_cast<long>(dimer.getIterations());

    // Stage appended measurements and replacements of retained rows.
    // The controller's acceptance and locality rules select which rows
    // condition the band; the observation archive retains every acquisition.
    // Restoring the energy origin preserves absolute oracle energies.
    {
        gpr::Coord& dimer_R =
            dimer.getMidPointCoordForAllObservationPointsRef();
        gpr::FieldMatrixd& dimer_E =
            dimer.getEnergyForAllObservationPointsRef();
        gpr::Coord& dimer_G = dimer.getGradientForAllObservationPointsRef();
        const gpr::FieldMatrixd e_zero = dimer.getEnergyZeroLevel();
        const double e0 = (e_zero.size() > 0) ? e_zero(0, 0) : 0.0;
        staged_dimer_observations = detail::stageDimerObservationUpdates(
            init_observations, dimer_R, dimer_E, dimer_G, e0);
    }

    restore_model.restore();
}

void OCINEBController::runBurstOnTruePotential(
    NEBOracle& oracle, const GPNEBConfig& neb_config,
    ActiveLearningSession& session, bool trap_detected,
    const Eigen::VectorXd& initialMode, const gpr::Observation& middle_point,
    atmd::AtomicDimer& dimer, double pre_neb_force, bool has_gp,
    MMFRunResult& result,
    std::vector<StagedDimerObservation>& staged_dimer_observations)
{
    // No GP surrogate (Standard / AIE): run a standalone dimer directly
    // on the true potential, as gprd does -- no session model lease, no
    // external GP attach, no observation staging. AtomicDimer builds its
    // own internal surrogate from the oracle evaluations it makes around
    // the climbing image, and the result handling below reads the dimer
    // trajectory exactly as in the GP path.
    gpr::Observation empty_obs;
    gpr::Coord init_orient_coord = flatToCoord1xD(initialMode);
    gpr::AtomsConfiguration tmp;
    gpr::InputParameters parameters =
        detail::buildDimerParameters(neb_config, cfg_, tmp);
    // The fresh dimer's own likelihood must carry the same model-noise
    // floor the session GP uses: its rows come from the same oracle,
    // whose reported energy uncertainty (running median) IS the data
    // noise. A default 1e-5 likelihood against near-duplicate dimer
    // steps makes the local fit near-singular and its min-mode
    // curvature garbage (observed -253 to -1.2e11 on the rejected
    // bursts of 01/03/25), so every recovery phase rejects.
    const double* energy_noise_rms =
        detail::oracleEnergyNoiseRmsPtr(neb_config);
    if (energy_noise_rms != nullptr) {
        const double rms = *energy_noise_rms;
        if (std::isfinite(rms) && rms > 0.0) {
            parameters.gp_sigma2.value =
                std::max(parameters.gp_sigma2.value, rms * rms);
        }
    }
    dimer.setKappaDimer(cfg_.dimer_kappa_beta);
    dimer.setSelfOwnedModelProfile(neb_config.model_profile);
    dimer.setSelfOwnedUseZblPriorMean(neb_config.use_zbl_prior_mean);
    dimer.setSelfOwnedUseFfPriorMean(neb_config.use_ff_prior_mean);
    dimer.initialize(parameters, empty_obs, middle_point, init_orient_coord,
                     session.atoms_config);
    if (energy_noise_rms != nullptr) {
        const double rms = *energy_noise_rms;
        if (std::isfinite(rms) && rms > 0.0) {
            dimer.setLikelihoodNoiseFloorSigma2(rms * rms);
        }
    }
    dimer.setUseHssvdAnalyticCurvature(
        detail::shouldUseHssvdAnalyticDimerCurvature(neb_config));
    dimer.setHssvdModeSelectionPolicy(
        atmd::HssvdModeSelectionPolicy::ReferenceConnectedNegative);
    ++mmf_bursts_fired_;
    mmf_attempted_ = true;
    dimer.setAlignmentAbortTol(cfg_.alignment_cos_tol);
    dimer.setPreserveInitialAlignmentReference(true);
    // Relax the band-tangent leash near the saddle ONLY where the chain
    // tangent is an unreliable saddle-mode seed: the GP is over-confident-
    // but-inaccurate at the CI (trap_detected), or the CI has reached the
    // adaptive acceptance threshold. Far from the saddle, or on a confident
    // band, the leash stays in force so the burst cannot wander onto a
    // wrong saddle (the failure mode if the leash is relaxed
    // unconditionally).
    const bool near_threshold =
        std::isfinite(current_threshold_) && current_threshold_ > 0.0 &&
        pre_neb_force > 0.0 && pre_neb_force <= current_threshold_;
    dimer.setLeashRelaxWhenClose(trap_detected || near_threshold);
    {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.accept_tau = cfg_.dimer_variance_tau_abs;
        vg.accept_tau_relative =
            detail::resolveDimerVarianceTauRelative(neb_config, cfg_);
        vg.imspe_soft_threshold = cfg_.dimer_imspe_soft_threshold;
        vg.imspe_history_size = std::max(1, cfg_.dimer_imspe_history_size);
        dimer.setVarianceGateConfig(vg);
    }
#ifdef USE_READCON_DB
    dimer.setObservationArchive(session.observationArchive());
#endif
    pot::PotentialWrapper potential = makePotentialWrapperFromOracle(oracle);
    detail::configureBurstDimerSecant(dimer, neb_config.secant_hessian);
    dimer.execute(potential);
    session.addSecantCounts(dimer.secantCounts());
    result.oracle_calls += static_cast<int>(dimer.getTotalForceCalls());
    mmf_iterations_used_ += static_cast<long>(dimer.getIterations());

    // When a session GP exists (the trapped-CI route), stage EVERY fresh
    // dimer row (the burst started from empty_obs, so all rows are new
    // oracle evaluations) back into the active set so the global band GP
    // sharpens around the saddle the fresh local fit just located. In the
    // genuine no-GP modes (Standard/AIE) has_gp is false, nothing is staged
    // and the commit loop below is a no-op.
    if (has_gp) {
        gpr::Coord& dimer_R =
            dimer.getMidPointCoordForAllObservationPointsRef();
        gpr::FieldMatrixd& dimer_E =
            dimer.getEnergyForAllObservationPointsRef();
        gpr::Coord& dimer_G = dimer.getGradientForAllObservationPointsRef();
        const gpr::FieldMatrixd e_zero = dimer.getEnergyZeroLevel();
        const double e0 = (e_zero.size() > 0) ? e_zero(0, 0) : 0.0;
        staged_dimer_observations = detail::stageDimerObservationUpdates(
            empty_obs, dimer_R, dimer_E, dimer_G, e0);
    }
}

void OCINEBController::recordBurstOutcome(
    NEBPath& path, int ci_image_idx, const GPNEBConfig& neb_config,
    ActiveLearningSession& session, const Eigen::VectorXd& savedPositions,
    bool adaptive_threshold_seeded, bool force_improved,
    double threshold_pre_force, double threshold_post_force,
    MMFRunResult& result)
{
    if (result.status == MMFStatus::Helped) {
        updateThresholdSuccess(threshold_pre_force, threshold_post_force);
        pure_reject_force_ = std::numeric_limits<double>::quiet_NaN();
        trusted_retry_reject_force_ = std::numeric_limits<double>::quiet_NaN();
    } else if (force_improved || result.trusted_recovery_advanced) {
        // Accepted recovery without Helped advances the chain but does not
        // certify the saddle. Keep the adaptive bar fixed and avoid recording
        // the saved CI as a restore-reject seed.
        result.force_improving_recovery_advanced = force_improved;
        mmf_reject_ci_position_.resize(0);
        mmf_reject_climbing_image_ = -1;
        exhausted_recovery_reject_active_ = false;
        trusted_retry_reject_force_ = std::numeric_limits<double>::quiet_NaN();
        const double problem_force_tol = forceTolerance();
        const bool residual_at_problem_tol =
            std::isfinite(threshold_post_force) && threshold_post_force > 0.0 &&
            std::isfinite(problem_force_tol) && problem_force_tol > 0.0 &&
            threshold_post_force <= problem_force_tol;
        // When residual is still above problem force criterion, do not arm
        // pure_lock / force_improving suppress / soft_quiet. Baker 02 stopped
        // at non-descent handback F=0.056 (above force_pass 0.05) then froze
        // MMF on pure_lock+awaiting_action_change with no recovery growth.
        // Leave the gate open so a Helped completion can finish under tol.
        if (residual_at_problem_tol) {
            soft_quiet_blocked_after_reject_ = true;
            force_improving_recovery_active_ = force_improved;
            trusted_recovery_active_ =
                detail::shouldKeepTrustedRecoveryGateAfterAdvance(
                    result.trusted_recovery_advanced, force_improved);
            recovery_owner_image_ =
                detail::activeMmfRecoveryOwnsClimbingImage(
                    force_improving_recovery_active_, trusted_recovery_active_)
                    ? ci_image_idx
                    : -1;
            if (force_improved && adaptive_threshold_seeded) {
                pure_reject_lock_ = true;
                pure_reject_force_ = threshold_post_force;
            } else {
                pure_reject_lock_ = false;
                pure_reject_force_ = std::numeric_limits<double>::quiet_NaN();
            }
        } else {
            soft_quiet_blocked_after_reject_ = false;
            force_improving_recovery_active_ = false;
            trusted_recovery_active_ = false;
            recovery_owner_image_ = -1;
            pure_reject_lock_ = false;
            pure_reject_force_ = std::numeric_limits<double>::quiet_NaN();
            mmf_info_gate_ = detail::MmfInformationGate::Open;
        }
        noteMmfRejectActionSnapshot(
            previewMmfAction(session, path, ci_image_idx, neb_config));
    } else {
        const bool preserve_fi_recovery_gate =
            detail::shouldPreserveFiRecoveryGateAfterRetry(
                force_improving_recovery_active_, threshold_pre_force,
                current_threshold_, forceTolerance(),
                result.recovery_selection_exhausted);
        const bool preserve_trusted_recovery_gate =
            detail::shouldPreserveTrustedRecoveryGateAfterRetry(
                trusted_recovery_active_, result.status, force_improved,
                result.trusted_recovery_advanced,
                result.rejected_helped_handback, result.reject_kind,
                result.recovery_selection_exhausted);
        if (!preserve_fi_recovery_gate && !preserve_trusted_recovery_gate) {
            updateThresholdBackoff(threshold_pre_force);
            exhausted_recovery_reject_active_ =
                result.recovery_selection_exhausted;
        }
        if (preserve_fi_recovery_gate || preserve_trusted_recovery_gate) {
            if (detail::shouldRecordRejectedSeedForRecoveryGate(
                    preserve_fi_recovery_gate,
                    preserve_trusted_recovery_gate)) {
                noteMmfRejectCiPosition(savedPositions, ci_image_idx);
            } else {
                mmf_reject_ci_position_.resize(0);
                mmf_reject_climbing_image_ = -1;
            }
            soft_quiet_blocked_after_reject_ = true;
            force_improving_recovery_active_ = preserve_fi_recovery_gate;
            trusted_recovery_active_ = preserve_trusted_recovery_gate;
            if (recovery_owner_image_ < 1) {
                recovery_owner_image_ = ci_image_idx;
            }
            exhausted_recovery_reject_active_ = false;
            pure_reject_lock_ = preserve_fi_recovery_gate;
            trusted_retry_reject_force_ =
                detail::trustedRetryRejectForceAfterRetry(
                    preserve_trusted_recovery_gate, trusted_retry_reject_force_,
                    threshold_pre_force);
        } else {
            noteMmfRejectCiPosition(savedPositions, ci_image_idx);
            trusted_recovery_active_ = false;
            recovery_owner_image_ = -1;
            exhausted_recovery_reject_active_ =
                result.recovery_selection_exhausted;
            trusted_retry_reject_force_ =
                std::numeric_limits<double>::quiet_NaN();
            pure_reject_lock_ = detail::shouldPureLockAfterMmfReject(
                result.status, force_improved, result.trusted_recovery_advanced,
                adaptive_threshold_seeded, result.reject_kind);
        }
        if (pure_reject_lock_) {
            // Pure-lock reopen needs residual strictly below the handoff
            // force. Never raise pure_reject_force_ with the live residual:
            // ratcheting it to the current force makes
            // convForce < pure_reject_force_ impossible and freezes MMF
            // forever on period-2 residual thrash (Baker 03 pure_lock).
            if (std::isfinite(threshold_pre_force) &&
                threshold_pre_force > 0.0 &&
                (!std::isfinite(pure_reject_force_) ||
                 threshold_pre_force < pure_reject_force_)) {
                pure_reject_force_ = threshold_pre_force;
            }
        } else {
            pure_reject_force_ = std::numeric_limits<double>::quiet_NaN();
        }
        // The retry baseline includes every retained row from this burst.
        // Only a changed first dimer action reopens the information gate.
        noteMmfRejectActionSnapshot(
            previewMmfAction(session, path, ci_image_idx, neb_config));
        if (result.mode_probe_acquired) {
            // A consumed probe blocks repeated action at the rejected seed.
            // A different seed or posterior action retires this evidence.
            noteMmfMinModeProbeConsumed();
        }
    }
}

MMFRunResult OCINEBController::run(NEBPath& path, int ci_image_idx,
                                   NEBOracle& oracle,
                                   const GPNEBConfig& neb_config,
                                   ActiveLearningSession& session,
                                   bool trap_detected)
{
    MMFRunResult result;
    pending_min_mode_probe_lease_ = false;
    const Eigen::Index ntrain_now = session.training_obs.R.rows();
    if (mmf_wait_for_true_sample_ && ntrain_now > mmf_wait_ntrain_) {
        mmf_wait_for_true_sample_ = false;
    }
    if (!rejectedMmfSeedPositionMatches(path.image(ci_image_idx).positions,
                                        &session.atoms_config,
                                        static_cast<long>(ci_image_idx))) {
        min_mode_probe_spent_ = false;
    }
    trap_surface_updated_ = false;
    std::vector<StagedDimerObservation> staged_dimer_observations;

    // Save pre-MMF position so PositiveCurvature can restore it.
    Eigen::VectorXd savedPositions = path.image(ci_image_idx).positions;
    // Seed CI energy (absolute PES). The band placed the climbing image near
    // the true saddle, which sits strictly above both endpoints. A burst that
    // force-converges along a poorly-aligned min-mode can translate the CI down
    // a negative-curvature SHOULDER whose energy dips below this seed (and
    // below a band endpoint), which the GPNEB true-PES saddle-energy
    // certificate then correctly rejects -- the run grinds to the iteration
    // cap. Used below to refuse committing such a downhill, un-angle-certified
    // Helped geometry.
    const bool savedCiEnergyValid =
        path.image(ci_image_idx).evaluated &&
        std::isfinite(path.image(ci_image_idx).energy);
    const double savedCiEnergy = path.image(ci_image_idx).energy;

    // Optional operator-specified burst-displacement guard. The default is
    // certificate-driven: saddle energy, force, curvature, and adjacent-path
    // checks decide whether a Helped handback is admissible. Recovery phases
    // derive their trust ball from adjacent path spacing when no operator cap
    // is configured.
    const double burst_disp_cap = cfg_.max_burst_displacement;

    const auto local_spacing_to = [&](int image_idx) -> double {
        if (image_idx < 0 || image_idx >= path.numImages()) {
            return std::numeric_limits<double>::infinity();
        }
        const Eigen::VectorXd& neighbor_positions =
            path.image(image_idx).positions;
        if (neighbor_positions.size() != savedPositions.size() ||
            neighbor_positions.size() == 0) {
            return std::numeric_limits<double>::infinity();
        }
        return emdDistance(savedPositions, neighbor_positions,
                           session.atoms_config);
    };
    const double recovery_disp_cap =
        detail::effectiveMmfRecoveryDisplacementCap(
            burst_disp_cap, local_spacing_to(ci_image_idx - 1),
            local_spacing_to(ci_image_idx + 1));

    path.computeNEBForces();
    const double pre_neb_force = path.nebForceMagnitude(ci_image_idx);
    const double pre_force = path.saddleForce(ci_image_idx);
    result.previousForce = pre_force;

    // ---- Build initial mode (configured -> cached -> path tangent) ----
    const std::optional<Eigen::VectorXd> initial_mode =
        initialModeForPath(path, ci_image_idx);
    if (!initial_mode) {
        result.status = MMFStatus::Skipped;
        result.newForce = pre_force;
        result.alignment = 0.0;
        return result;
    }
    const Eigen::VectorXd initialMode = *initial_mode;

    if (!neb_config.rgsaddle_library.empty())
        optim::setBofillRgsaddleLibrary(neb_config.rgsaddle_library.c_str());
    if (cfg_.rg_minmode_dimer) {
        RgsaddleClient dest;
        if (dest.load()) {
            const Eigen::Index dof = savedPositions.size();
            const int64_t n_atoms = dof / 3;
            RgMinMode minmode;
            if (n_atoms >= 1 && dof == 3 * n_atoms &&
                minmode.bind(dest, n_atoms, savedPositions.data(),
                             initialMode.data(), cfg_.force_tolerance,
                             RgMinMode::kOciBurstKind,
                             rgsaddleForceGate(path.convergenceForceNorm(dof)),
                             std::max(1, cfg_.dimer_max_rot_iter), 1e-3)) {
                GprRgsaddleUser surface_user;
                surface_user.gp = &session.gp;
                gpr_rgsaddle_report_t rg_report{};
                const long rg_cap = cfg_.max_steps > 0 ? cfg_.max_steps : 16;
                bool rg_ok = false;
                for (long s = 0; s < rg_cap; ++s) {
                    if (!minmode.step(&gprRgsaddleSurface, &surface_user,
                                      rg_report)) {
                        break;
                    }
                    rg_ok = true;
                    if (rg_report.max_force <= cfg_.force_tolerance) {
                        break;
                    }
                }
                Eigen::VectorXd rg_pos(dof);
                if (rg_ok && minmode.position(rg_pos.data()) &&
                    rg_pos.allFinite() && std::isfinite(rg_report.curvature) &&
                    rg_report.curvature < 0.0) {
                    const double rg_restore_energy =
                        path.image(ci_image_idx).energy;
                    const Eigen::VectorXd rg_restore_gradient =
                        path.image(ci_image_idx).gradient;
                    const bool rg_restore_evaluated =
                        path.image(ci_image_idx).evaluated;
                    bool rg_oracle_counted = false;
                    try {
                        const auto measured =
                            detail::evaluateOieOraclePosition(rg_pos, oracle);
                        result.oracle_calls += 1;
                        rg_oracle_counted = true;
                        const double rg_energy = measured.first;
                        const Eigen::VectorXd& rg_gradient = measured.second;
                        if (std::isfinite(rg_energy) &&
                            rg_gradient.size() == rg_pos.size() &&
                            rg_gradient.allFinite()) {
                            path.image(ci_image_idx).positions = rg_pos;
                            path.image(ci_image_idx).energy = rg_energy;
                            path.image(ci_image_idx).gradient = rg_gradient;
                            path.image(ci_image_idx).evaluated = true;
                            path.computeNEBForces();
                            result.status = MMFStatus::Helped;
                            result.newForce = path.forceMagnitude(rg_gradient);
                            result.final_mode_curvature = rg_report.curvature;
                            const Eigen::VectorXd rg_tangent =
                                path.tangentAt(ci_image_idx);
                            const double rg_tangent_norm = rg_tangent.norm();
                            result.alignment =
                                (std::isfinite(rg_tangent_norm) &&
                                 rg_tangent_norm > 0.0)
                                    ? std::abs(initialMode.dot(rg_tangent /
                                                               rg_tangent_norm))
                                    : 0.0;
                            result.shouldResetOptimizer = true;
                            return result;
                        }
                    } catch (const OracleSessionRestartRequested&) {
                        throw;
                    } catch (const std::runtime_error&) {
                        path.image(ci_image_idx).positions = savedPositions;
                        path.image(ci_image_idx).energy = rg_restore_energy;
                        path.image(ci_image_idx).gradient = rg_restore_gradient;
                        path.image(ci_image_idx).evaluated =
                            rg_restore_evaluated;
                        if (!rg_oracle_counted) result.oracle_calls += 1;
                    }
                }
            }
        }
    }

    // ---- Kick CI position along the mode ----
    Eigen::VectorXd ci_pos = savedPositions;
    const double seed_displacement = detail::resolveMmfSeedDisplacement(
        cfg_.perturb_along_tangent, force_improving_recovery_active_,
        trusted_recovery_active_);
    if (seed_displacement != 0.0) {
        ci_pos += seed_displacement * initialMode;
    }

    // ---- Construct dimer ----
    //
    // We pass ~middle_point~ with R only (no E/G). The dimer's
    // ~evaluateAccurateEnergyAndForceAtMidPoint~ then takes the
    // ~middle_point_init.E.size() == 0~ branch, which (i) calls the
    // oracle once at this position, (ii) sets ~E_zero_level~ to that
    // energy, (iii) cuts off ~all_obs.E~ relative to ~E_zero_level~
    // *without* clobbering ~all_obs~, and (iv) appends the kicked
    // middle point as a fresh row. The alternative (pre-seed E here
    // and let the dimer take the else-branch) blows away
    // ~init_observations~ in the dimer's first step, which would
    // erase every NEB training point from the shared GP's view.
    gpr::Observation middle_point;
    middle_point.R = flatToCoord1xD(ci_pos);

    // Pick the GP the dimer will run against. Prefer the CI image's
    // *per-image* GP -- the dimer's burst lives entirely in the CI
    // image's neighbourhood, so its trajectory + harvested rows are
    // legitimate data for image ~ci_image_idx~'s local surrogate but
    // would re-anchor a global theta to the clustered burst region.
    // The MMF gate in gpNEB ensures the CI image has enough direct
    // active-learning samples before this hook fires, so the
    // per-image attach is the common path. Fall back to the global GP
    // only if the per-image surrogate is missing.
    // The global band GP inherits the full distributed dataset and runs on the
    // distributed (ScaLAPACK) backend; the per-image GP is ~5x slower
    // (per-image Eigen-Cholesky maintenance + unstable theta on the clustered
    // burst rows). The burst's scopedParameterRestore reinstalls the entry
    // theta afterward, so the only stated reason for the per-image route
    // (re-anchoring the global theta on burst rows) is already protected. Route
    // to the global GP by default; per-image stays an explicit opt-in.
    const int dimer_model_owner =
        session.mmfModelOwner(ci_image_idx, neb_config.dimer_use_global_gp);
    const bool per_image_ready = dimer_model_owner >= 0;

    atmd::AtomicDimer dimer;
    if (neb_config.training_policy != nullptr)
        dimer.setTrainingPolicy(neb_config.training_policy);
    dimer.setWallClockLimit(neb_config.wall_clock_limit);
    dimer.setProjectRigidModesForConvergence(true);
    // The band index certificate decides the saddle claim.
    dimer.setForceStopCertificateStep(0.0);
    const bool has_gp = static_cast<bool>(neb_config.gp_setup);
    // The burst leases the SESSION GP by default: it is warm on the band's
    // accumulated rows around the CI, so the dimer runs on the surrogate and
    // pays the oracle only for validation. Bootstrapping a fresh local
    // surrogate re-learns the neighbourhood from new oracle rows on EVERY
    // burst (~28 calls each; Baker 01 spent 449 of its 642 calls inside 16
    // bursts, 70 percent of the budget, versus the ~35-call budget of a
    // whole standalone GP-dimer search). Escalate to the fresh fit on
    // EVIDENCE, not prediction: (a) trap_detected marks the session GP as
    // over-confident-but-inaccurate at the CI, and (b) a rejected burst with
    // the same seed and unchanged surrogate information means the leased
    // curvature already sent the dimer down a wrong or unproductive mode --
    // that retry pays the fresh bootstrap. Boards with lease-always
    // lost the systems whose rescue WAS the sharp from-scratch curvature
    // (eboard3: 23/25 flipped to failure) while fresh-always burned 70
    // percent of the call budget; the failure-triggered escalation takes
    // each regime where the evidence points.
    detail::MmfPosteriorActionFingerprint dimer_action;
    dimer_action.surrogate = session.surrogateFingerprint(dimer_model_owner);
    if (rejectedMmfSeedPositionMatches(savedPositions, &session.atoms_config,
                                       static_cast<long>(ci_image_idx))) {
        dimer_action =
            previewMmfAction(session, path, ci_image_idx, neb_config);
    }
    const bool reject_latched_here = rejectedMmfSeedReplay(
        savedPositions, dimer_action, static_cast<long>(ci_image_idx),
        &session.atoms_config);
    const bool lease_session_gp =
        has_gp && !trap_detected && !reject_latched_here;
    Eigen::VectorXd curvature_seed = initialMode;
    // A dimer whose oracle failed past its consecutive-failure bound (or at
    // its start) ends the climbing-image refinement, not the band: the
    // burst is reported failed, the climbing image keeps its measured
    // state, and convergence rests on the band's own certificates.
    try {
        if (neb_config.secant_hessian.seed_curvature) {
            const auto* secant = session.imageSecantHessian(ci_image_idx);
            const optim::SecantSeed seed =
                secant != nullptr
                    ? optim::secantSeedDirection(*secant, initialMode)
                    : optim::SecantSeed{};
            if (seed.status == optim::SecantSeedStatus::Seeded)
                curvature_seed = seed.direction;
            else
                std::cout << "[secant-seed] climbing-image burst keeps its "
                             "mode: "
                          << optim::secantSeedStatusName(seed.status) << "\n";
        }
        if (lease_session_gp) {
            runBurstUnderSessionModelLease(ci_image_idx, oracle, neb_config,
                                           session, curvature_seed,
                                           middle_point, dimer, per_image_ready,
                                           result, staged_dimer_observations);
        } else {
            runBurstOnTruePotential(oracle, neb_config, session, trap_detected,
                                    curvature_seed, middle_point, dimer,
                                    pre_neb_force, has_gp, result,
                                    staged_dimer_observations);
        }
    } catch (const OracleSessionRestartRequested&) {
        throw;
    } catch (const std::runtime_error& error) {
        std::cout << "[ocineb] climbing-image dimer stopped by oracle "
                     "failures: "
                  << error.what() << "; refinement failed, band kept"
                  << std::endl;
        result.oracle_calls += static_cast<int>(dimer.getTotalForceCalls());
        result.status = MMFStatus::Skipped;
        result.newForce = pre_force;
        result.convergedAfterMMF = false;
        result.refinement_failed = true;
        path.image(ci_image_idx).positions = savedPositions;
        path.computeNEBForces();
        return result;
    }

    // ---- Recovery configuration from the dimer trajectory history --
    // OCI-NEB (Goswami et al.): a burst that converged to the saddle
    // writes that converged configuration back and caches its mode.
    // A burst that did NOT converge -- the alignment criterion aborted
    // it, or it exhausted the N_mmf step budget -- advances the
    // climbing image to the configuration with the most negative
    // curvature found anywhere along the dimer trajectory, recovered
    // from the per-phase history. A trajectory that never found a
    // negative-curvature mode never approached a saddle: restore.
    Eigen::VectorXd dimer_final_pos = dimer.getFinalCoordOfMidPoint();
    gpr::Coord final_orient_coord = dimer.getFinalOrientation();
    const Eigen::VectorXd finalMode =
        final_orient_coord.cols() > 0
            ? coordToFlat(final_orient_coord).normalized()
            : Eigen::VectorXd();
    Eigen::VectorXd currentTangent = path.tangentAt(ci_image_idx).normalized();
    result.alignment =
        (finalMode.size() == currentTangent.size() && finalMode.size() > 0)
            ? std::abs(finalMode.dot(currentTangent))
            : 0.0;

    const gpr::FieldMatrixd e_zero = dimer.getEnergyZeroLevel();
    const double e0 = (e_zero.size() > 0) ? e_zero(0, 0) : 0.0;

    // Scan the dimer trajectory for the most-negative-curvature phase.
    const std::vector<atmd::AtomicDimer::DimerPhaseRecord>& history =
        dimer.getPhaseHistory();
    int best_phase = -1;
    double best_curv = std::numeric_limits<double>::infinity();
    for (int h = 0; h < static_cast<int>(history.size()); ++h) {
        if (std::isfinite(history[h].curvature) &&
            history[h].curvature < best_curv) {
            best_curv = history[h].curvature;
            best_phase = h;
        }
    }
    const bool found_saddle_mode = (best_phase >= 0 && best_curv < 0.0);
    const bool hit_step_budget =
        cfg_.max_steps > 0 &&
        dimer.getIterations() >= static_cast<gpr::Index_t>(cfg_.max_steps);

    const double helped_emd_disp =
        (dimer.getConverged() &&
         dimer_final_pos.size() == savedPositions.size())
            ? emdDistance(dimer_final_pos, savedPositions, session.atoms_config)
            : std::numeric_limits<double>::infinity();
    const bool dimerAngleCertified =
        found_saddle_mode && dimer.isMinModeAngleCertified();
    const bool helpedPathCertified = detail::forceOnlyHelpedPathCertified(
        dimerAngleCertified, result.alignment, cfg_.alignment_cos_tol);
    // The EMD displacement cap is an anti-run-away heuristic for modes that
    // drag the CI off the path. Angle-certified saddles may exceed the local
    // displacement guard; force-only Helped remains localized.
    const bool helped_ran_away =
        detail::shouldRejectUncertifiedHelpedDisplacement(
            dimer.getConverged(), dimerAngleCertified, helped_emd_disp,
            burst_disp_cap);

    const gpr::Observation& final_midpoint = dimer.finalMidpoint();
    if (final_midpoint.E.rows() < 1 || final_midpoint.E.cols() < 1) {
        path.image(ci_image_idx).positions = savedPositions;
        path.computeNEBForces();
        result.status = MMFStatus::Skipped;
        result.newForce = pre_force;
        result.alignment = 0.0;
        result.convergedAfterMMF = false;
        return result;
    }
    const double dimerFinalEnergy = final_midpoint.E(0, 0) + e0;
    result.final_rotation_omega = dimer.getFinalRotationAngle();
    // NEB force at the dimer endpoint (chain objective), same metric as
    // force-improving recovery. Used to override the energy-basin guard.
    const double helped_neb_force = [&]() -> double {
        if (!(dimer.getConverged() &&
              dimer_final_pos.size() == savedPositions.size() &&
              dimer_final_pos.size() > 0)) {
            return std::numeric_limits<double>::infinity();
        }
        const Eigen::VectorXd g_final = dimer.getFinalGradientAtMidPoint();
        detail::ScopedImageState restore(path, ci_image_idx);
        path.image(ci_image_idx).positions = dimer_final_pos;
        path.image(ci_image_idx).energy = dimerFinalEnergy;
        path.image(ci_image_idx).gradient = g_final;
        path.image(ci_image_idx).evaluated = true;
        path.computeNEBForces();
        return path.nebForceMagnitude(ci_image_idx);
    }();
    const bool helped_force_improves = std::isfinite(helped_neb_force) &&
                                       std::isfinite(pre_neb_force) &&
                                       helped_neb_force < pre_neb_force;
    // Basin guard. The dimer force-converged but lacks a path-local saddle
    // certificate, or it translated the climbing image to a geometry whose
    // absolute energy fell below the seed CI energy without force progress.
    // Both are wrong-direction descents off poorly-aligned modes onto
    // negative-curvature shoulders. Restore the band-placed CI so the burst
    // can re-trigger with a fresh mode. Strict energy inequality (no
    // tolerance) keeps a flat saddle that converges at the seed energy
    // acceptable.
    //
    // Endpoint floor for force-only Helped: even force-improving handbacks are
    // refused when the dimer energy sits below either path endpoint.
    // Seed-relative descent may still force-improve on ridges above both
    // endpoints.
    const bool helped_descended_below_seed = savedCiEnergyValid &&
                                             std::isfinite(dimerFinalEnergy) &&
                                             dimerFinalEnergy < savedCiEnergy;
    const bool helped_below_endpoints =
        detail::shouldRejectForceOnlyHelpedBelowEndpoints(
            dimer.getConverged(), dimerAngleCertified, dimerFinalEnergy,
            path.image(0).energy, path.image(path.numImages() - 1).energy);
    // Apply the caller's optional energy limit with the same oracle-noise
    // allowance as the main search.
    const double ceiling_slack =
        (neb_config.oracle_energy_noise_rms &&
         std::isfinite(*neb_config.oracle_energy_noise_rms) &&
         *neb_config.oracle_energy_noise_rms > 0.0)
            ? *neb_config.oracle_energy_noise_rms
            : 0.0;
    const bool helped_above_ceiling =
        std::isfinite(session.path_energy_ceiling) &&
        std::isfinite(dimerFinalEnergy) &&
        dimerFinalEnergy > session.path_energy_ceiling + ceiling_slack;
    const bool helped_wrong_mode =
        !helpedPathCertified || helped_above_ceiling ||
        (!dimerAngleCertified &&
         (helped_below_endpoints ||
          (helped_descended_below_seed && !helped_force_improves)));
    const bool search_recovery_portfolio =
        detail::shouldSearchMmfRecoveryPortfolio(
            dimer.getConverged(), helped_ran_away, helpedPathCertified,
            found_saddle_mode);
    // The recovery portfolio retains measured evidence from uncertified path
    // modes; the basin and displacement guards reject invalid handbacks.

    // A true midpoint force under the final tolerance is the result, the
    // way Sella returns the geometry of the evaluation that crossed fmax.
    // Path-angle evidence is not another force call. A runaway or a point
    // above the energy ceiling is not that candidate.
    const double dimer_true_force = dimer.getFinalForceNormForConvergence();
    const bool dimer_force_under_tolerance =
        dimer.getConverged() && std::isfinite(dimer_true_force) &&
        dimer_true_force < forceTolerance();
    const bool helped_basin_reject =
        helped_below_endpoints ||
        (!dimerAngleCertified && helped_descended_below_seed &&
         !helped_force_improves);
    if (dimer.getConverged() && !helped_ran_away && !helped_above_ceiling &&
        !helped_basin_reject &&
        (dimer_force_under_tolerance || !helped_wrong_mode)) {
        // Helped: the dimer reached the saddle-force criterion and certified
        // the saddle on its min-mode angle or path-local mode power. Write the
        // converged configuration back and cache the mode.
        const Eigen::VectorXd g_final = dimer.getFinalGradientAtMidPoint();
        const bool helped_commit_finite =
            std::isfinite(dimerFinalEnergy) && dimer_final_pos.allFinite() &&
            g_final.size() == dimer_final_pos.size() && g_final.allFinite();
        const double helped_commit_force =
            helped_commit_finite ? path.forceMagnitude(g_final)
                                 : std::numeric_limits<double>::infinity();
        if (!helped_commit_finite || !std::isfinite(helped_commit_force)) {
            path.image(ci_image_idx).positions = savedPositions;
            path.image(ci_image_idx).evaluated = true;
            has_cached_mode_ = false;
            result.status = MMFStatus::Skipped;
            result.newForce = pre_force;
            result.min_mode_angle_certified = false;
            result.rejected_helped_handback = true;
            result.reject_kind = MMFRejectKind::UncertifiedPath;
        } else {
            if (finalMode.size() == dimer_final_pos.size() &&
                finalMode.allFinite()) {
                cached_mode_ = finalMode;
                has_cached_mode_ = true;
            } else {
                has_cached_mode_ = false;
            }
            path.image(ci_image_idx).positions = dimer_final_pos;
            path.image(ci_image_idx).energy = dimerFinalEnergy;
            path.image(ci_image_idx).gradient = g_final;
            path.image(ci_image_idx).evaluated = true;
            result.newForce = helped_commit_force;
            result.status = MMFStatus::Helped;
            // Angle/curvature saddle certificate. The dimer converged to a
            // negative-curvature mode whose axis is rotation-aligned with the
            // true lowest-curvature eigenvector (omega within the dimer's own
            // rotation tolerance). found_saddle_mode is the burst-history
            // negative-curvature check; isMinModeAngleCertified() couples it
            // with the converged omega + curvature. This lets a flat / late
            // saddle whose force lingers in (conv_tol, 2 conv_tol) be accepted
            // on the geometry of the saddle, not on a force gate the band
            // recompute never clears.
            result.min_mode_angle_certified = dimerAngleCertified;
            result.final_mode_curvature = dimer.getLatestModeCurvature();
            helpedModeCurvatureSlot() = result.final_mode_curvature;
            if (isRank0()) {
                std::cout << "[ocineb] burst @ outer hook: Helped, dimer "
                          << "converged to saddle (force " << pre_force
                          << " -> " << result.newForce
                          << ", omega=" << result.final_rotation_omega
                          << ", curv=" << result.final_mode_curvature
                          << ", angle_certified="
                          << (result.min_mode_angle_certified ? 1 : 0) << ")"
                          << std::endl;
            }
        }
    } else if (dimer.getConverged() && !helped_ran_away &&
               !search_recovery_portfolio &&
               (helped_wrong_mode || helped_basin_reject)) {
        // Force-converged on a poorly-aligned min-mode: side saddle below an
        // endpoint, or seed-relative descent without force progress. Reject
        // and restore the band-placed CI; do not certify convergence or
        // collapse thr via Helped success.
        path.image(ci_image_idx).positions = savedPositions;
        path.image(ci_image_idx).evaluated = true;
        has_cached_mode_ = false;
        result.status = MMFStatus::Skipped;
        result.newForce = pre_force;
        result.min_mode_angle_certified = false;
        result.rejected_helped_handback = true;
        if (!helpedPathCertified) {
            result.reject_kind = MMFRejectKind::UncertifiedPath;
        } else if (helped_below_endpoints) {
            result.reject_kind = MMFRejectKind::ForceOnlyBelowEndpoint;
        } else {
            result.reject_kind = MMFRejectKind::SeedEnergyDescent;
        }
        if (isRank0()) {
            if (!helpedPathCertified) {
                std::cout << "[ocineb] burst @ outer hook: Helped rejected "
                          << "(force-only lacks path certificate: alignment="
                          << result.alignment
                          << ", tol=" << cfg_.alignment_cos_tol
                          << ", omega=" << result.final_rotation_omega
                          << "), restored CI position" << std::endl;
            } else if (helped_below_endpoints) {
                std::cout << "[ocineb] burst @ outer hook: Helped rejected "
                          << "("
                          << detail::forceOnlyHelpedBelowEndpointDiagnostic(
                                 dimerFinalEnergy, path.image(0).energy,
                                 path.image(path.numImages() - 1).energy)
                          << ", omega=" << result.final_rotation_omega
                          << "), restored CI position" << std::endl;
            } else {
                std::cout
                    << "[ocineb] burst @ outer hook: Helped rejected "
                    << "(unaligned min-mode descended below seed CI energy: "
                    << dimerFinalEnergy << " < " << savedCiEnergy
                    << ", omega=" << result.final_rotation_omega
                    << "), restored CI position" << std::endl;
            }
        }
    } else if (dimer.getConverged() && helped_ran_away) {
        // The dimer reported convergence but translated the CI past the
        // EMD displacement bound: it followed a spurious downhill mode
        // of the per-image GP off the reaction path. A run-away climbs
        // along the NEB tangent, so the alignment check stays satisfied
        // -- only the EMD bound catches it. Reject and restore.
        path.image(ci_image_idx).positions = savedPositions;
        path.image(ci_image_idx).evaluated = true;
        has_cached_mode_ = false;
        result.status = MMFStatus::Skipped;
        result.newForce = pre_force;
        result.rejected_helped_handback = true;
        result.reject_kind = MMFRejectKind::Displacement;
        if (isRank0()) {
            std::cout << "[ocineb] burst @ outer hook: Helped rejected "
                      << "(EMD displacement " << helped_emd_disp << " > cap "
                      << burst_disp_cap
                      << ", angle_certified=" << (dimerAngleCertified ? 1 : 0)
                      << ", omega=" << result.final_rotation_omega
                      << "), restored CI position" << std::endl;
        }
    } else if (!found_saddle_mode) {
        // PositiveCurvature: no negative-curvature mode anywhere along
        // the trajectory -- the CI never approached a saddle. The scan has
        // no phase that can support another local recovery retry.
        path.image(ci_image_idx).positions = savedPositions;
        path.image(ci_image_idx).evaluated = true;
        has_cached_mode_ = false;
        result.status = MMFStatus::PositiveCurvature;
        result.newForce = pre_force;
        result.recovery_selection_exhausted =
            detail::isMmfRecoveryPortfolioExhausted(
                /*found_saddle_mode=*/false, /*selected_phase=*/-1,
                /*accepted_candidates=*/0);
        result.reject_kind = MMFRejectKind::RecoveryPortfolioExhausted;
        if (isRank0()) {
            std::cout << "[ocineb] burst @ outer hook: PositiveCurvature "
                      << "(no negative mode along trajectory, min curv = "
                      << best_curv << "), restored CI position" << std::endl;
        }
    } else {
        // Alignment failure, path-uncertified force convergence, or
        // step-budget exhaustion recovers through the negative-curvature
        // phase with the strongest accepted true-PES evidence. A recovery
        // handback advances the chain without declaring terminal convergence.
        std::vector<detail::MmfRecoveryCandidate> recovery_candidates;
        recovery_candidates.reserve(history.size());
        // Cache true-oracle (E, G) per accepted phase for handback commit.
        std::vector<Eigen::VectorXd> true_phase_grad(history.size());
        std::vector<double> true_phase_energy(
            static_cast<std::size_t>(history.size()),
            std::numeric_limits<double>::quiet_NaN());
        int reused_oracle_phases = 0;
        int oracle_phase_queries = 0;
        const double reactant_E = path.image(0).energy;
        const double product_E = path.image(path.numImages() - 1).energy;
        for (int h = 0; h < static_cast<int>(history.size()); ++h) {
            const auto& phase = history[h];
            if (!std::isfinite(phase.curvature) || !(phase.curvature < 0.0)) {
                continue;
            }
            const Eigen::VectorXd phase_pos = coordToFlat(phase.position);
            if (phase_pos.size() != savedPositions.size() ||
                phase_pos.size() == 0 || !phase_pos.allFinite()) {
                continue;
            }
            const double phase_disp =
                emdDistance(phase_pos, savedPositions, session.atoms_config);
            // True-PES evaluation: proposal from dimer trajectory, certificate
            // from the oracle. Replaces dimer-internal phase energy/gradient
            // for recovery scoring and optional handback.
            const detail::MmfRecoveryPhaseEvidence recorded_evidence =
                detail::recordedMmfRecoveryPhaseEvidence(phase, e0,
                                                         phase_pos.size());
            double true_E = recorded_evidence.energy;
            Eigen::VectorXd true_G = recorded_evidence.gradient;
            bool true_pes_evidence_certified =
                recorded_evidence.oracle_certified;
            if (recorded_evidence.oracle_certified) {
                ++reused_oracle_phases;
            } else {
                try {
                    const auto true_eval =
                        detail::evaluateOieOraclePosition(phase_pos, oracle);
                    true_E = true_eval.first;
                    true_G = true_eval.second;
                    true_pes_evidence_certified = true;
                    ++result.oracle_calls;
                    ++oracle_phase_queries;
                } catch (const OracleSessionRestartRequested&) {
                    throw;
                } catch (...) {
                    // Preserve the phase as an uncertified fallback when the
                    // recovery oracle cannot provide its true-PES evidence.
                    true_E = phase.energy + e0;
                    true_G = coordToFlat(phase.gradient);
                }
            }
            if (!std::isfinite(true_E) || true_G.size() != phase_pos.size() ||
                !true_G.allFinite()) {
                true_E = phase.energy + e0;
                true_G = coordToFlat(phase.gradient);
                true_pes_evidence_certified = false;
            }
            if (!std::isfinite(true_E) || true_G.size() != phase_pos.size() ||
                !true_G.allFinite()) {
                continue;
            }
            true_phase_energy[static_cast<std::size_t>(h)] = true_E;
            true_phase_grad[static_cast<std::size_t>(h)] = true_G;
            const double phase_neb_force = [&]() {
                detail::ScopedImageState restore(path, ci_image_idx);
                path.image(ci_image_idx).positions = phase_pos;
                path.image(ci_image_idx).energy = true_E;
                path.image(ci_image_idx).gradient = true_G;
                path.image(ci_image_idx).evaluated = true;
                path.computeNEBForces();
                return path.nebForceMagnitude(ci_image_idx);
            }();
            const double phase_raw_force =
                true_G.size() > 0 ? path.forceMagnitude(true_G)
                                  : std::numeric_limits<double>::infinity();
            // Best residual at the phase (min of NEB and raw). Baseline is
            // max(pre_neb, pre_raw); a phase that improves either metric can
            // beat that bar. NEB-only scoring rejected Baker 05 recoveries
            // when raw improved but NEB did not (or the reverse).
            double phase_recovery_force =
                std::numeric_limits<double>::infinity();
            if (std::isfinite(phase_neb_force) && phase_neb_force > 0.0) {
                phase_recovery_force = phase_neb_force;
            }
            if (std::isfinite(phase_raw_force) && phase_raw_force > 0.0) {
                phase_recovery_force =
                    std::isfinite(phase_recovery_force)
                        ? std::min(phase_recovery_force, phase_raw_force)
                        : phase_raw_force;
            }
            const bool phase_saddle_certified =
                true_pes_evidence_certified &&
                detail::isTruePesRecoverySaddleCertified(
                    true_E, phase_raw_force, forceTolerance(), reactant_E,
                    product_E);
            const bool phase_path_mode_certified =
                detail::forceOnlyHelpedPathCertified(
                    /*helped_angle_certified=*/false, phase.reference_alignment,
                    cfg_.alignment_cos_tol);
            recovery_candidates.push_back(
                {/*phase=*/h,
                 /*curvature=*/phase.curvature,
                 /*recovery_force=*/phase_recovery_force,
                 /*displacement=*/phase_disp,
                 /*saddle_energy=*/true_E,
                 /*saddle_certified=*/phase_saddle_certified,
                 /*path_mode_certified=*/phase_path_mode_certified,
                 /*measured_descent_certified=*/
                 phase.measured_descent_certified});
        }
        const double recovery_baseline =
            detail::mmfRecoveryForceBaseline(pre_neb_force, pre_force);
        const double recovery_reference_energy =
            savedCiEnergyValid ? savedCiEnergy
                               : std::numeric_limits<double>::quiet_NaN();
        detail::MmfRecoverySelectionStats recovery_selection_stats;
        int recovery_phase = detail::chooseMmfRecoveryPhase(
            recovery_candidates, recovery_baseline, recovery_disp_cap,
            current_threshold_, cfg_.keep_force_improving_burst,
            recovery_reference_energy, reactant_E, product_E,
            &recovery_selection_stats,
            /*allow_directional_out_of_trust_recovery=*/true);
        if (detail::shouldAcquireMmfMinModeProbe(
                /*found_saddle_mode=*/true, recovery_phase,
                recovery_selection_stats.accepted_candidates,
                recovery_selection_stats.negative_curvature_candidates,
                recovery_selection_stats.force_improving_candidates,
                recovery_selection_stats.out_of_trust_candidates)) {
            const Eigen::VectorXd& probe_mode =
                (finalMode.size() == savedPositions.size() &&
                 finalMode.allFinite())
                    ? finalMode
                    : initialMode;
            const double probe_step = detail::mmfMinModeProbeStep(
                recovery_disp_cap, seed_displacement,
                cfg_.max_burst_displacement);
            Eigen::VectorXd probe_pos;
            if (probe_mode.size() == savedPositions.size() &&
                probe_mode.allFinite()) {
                probe_pos = detail::minModeProbePosition(
                    savedPositions, probe_mode, probe_step);
            }
            if (probe_pos.size() == savedPositions.size() &&
                probe_pos.allFinite() &&
                !detail::hasPosition(session.training_obs, probe_pos)) {
                const double probe_restore_energy =
                    path.image(ci_image_idx).energy;
                const Eigen::VectorXd probe_restore_gradient =
                    path.image(ci_image_idx).gradient;
                try {
                    const auto true_eval =
                        detail::evaluateOieOraclePosition(probe_pos, oracle);
                    const double probe_E = true_eval.first;
                    const Eigen::VectorXd& probe_G = true_eval.second;
                    ++result.oracle_calls;
                    if (std::isfinite(probe_E) &&
                        probe_G.size() == probe_pos.size() &&
                        probe_G.allFinite()) {
                        session.appendCurrentChainObservation(
                            ci_image_idx, probe_pos, probe_E, probe_G);
                        result.mode_probe_acquired = true;
                        const double probe_disp = emdDistance(
                            probe_pos, savedPositions, session.atoms_config);
                        const double probe_neb_force = [&]() {
                            detail::ScopedImageState restore(path,
                                                             ci_image_idx);
                            path.image(ci_image_idx).positions = probe_pos;
                            path.image(ci_image_idx).energy = probe_E;
                            path.image(ci_image_idx).gradient = probe_G;
                            path.image(ci_image_idx).evaluated = true;
                            path.computeNEBForces();
                            return path.nebForceMagnitude(ci_image_idx);
                        }();
                        const double probe_raw =
                            probe_G.size() > 0
                                ? path.forceMagnitude(probe_G)
                                : std::numeric_limits<double>::infinity();
                        double probe_recovery_force =
                            std::numeric_limits<double>::infinity();
                        if (std::isfinite(probe_neb_force) &&
                            probe_neb_force > 0.0) {
                            probe_recovery_force = probe_neb_force;
                        }
                        if (std::isfinite(probe_raw) && probe_raw > 0.0) {
                            probe_recovery_force =
                                std::isfinite(probe_recovery_force)
                                    ? std::min(probe_recovery_force, probe_raw)
                                    : probe_raw;
                        }
                        const bool probe_saddle_certified =
                            detail::isTruePesRecoverySaddleCertified(
                                probe_E, probe_raw, forceTolerance(),
                                reactant_E, product_E);
                        const bool accept_probe =
                            detail::shouldAcceptMmfRecovery(
                                recovery_baseline, probe_recovery_force,
                                probe_disp, recovery_disp_cap,
                                current_threshold_,
                                cfg_.keep_force_improving_burst,
                                recovery_reference_energy, probe_E, reactant_E,
                                product_E, probe_saddle_certified,
                                /*candidate_path_mode_certified=*/false,
                                /*candidate_measured_descent_certified=*/
                                true);
                        if (isRank0()) {
                            std::cout << "[ocineb] burst @ outer hook: "
                                         "min-mode true-PES probe "
                                      << "step=" << probe_step
                                      << " disp=" << probe_disp
                                      << " force=" << probe_recovery_force
                                      << " accepted=" << (accept_probe ? 1 : 0)
                                      << std::endl;
                        }
                        if (accept_probe) {
                            path.image(ci_image_idx).positions = probe_pos;
                            path.image(ci_image_idx).energy = probe_E;
                            path.image(ci_image_idx).gradient = probe_G;
                            path.image(ci_image_idx).evaluated = true;
                            path.computeNEBForces();
                            result.newForce = probe_raw;
                            result.trusted_recovery_advanced = true;
                            result.force_improving_recovery_advanced =
                                probe_recovery_force < recovery_baseline;
                            result.recovery_saddle_certified =
                                probe_saddle_certified;
                            result.requires_outer_path_refresh = true;
                            result.recovery_selection_exhausted = false;
                            result.reject_kind = MMFRejectKind::None;
                        }
                    }
                } catch (const OracleSessionRestartRequested&) {
                    throw;
                } catch (...) {
                    path.image(ci_image_idx).positions = savedPositions;
                    path.image(ci_image_idx).energy = probe_restore_energy;
                    path.image(ci_image_idx).gradient = probe_restore_gradient;
                    path.image(ci_image_idx).evaluated = true;
                }
            }
        }
        has_cached_mode_ = false;
        result.status =
            hit_step_budget ? MMFStatus::MaxIterations : MMFStatus::Skipped;
        if (recovery_phase < 0 && result.trusted_recovery_advanced &&
            result.mode_probe_acquired) {
            if (isRank0()) {
                std::cout << "[ocineb] burst @ outer hook: min-mode probe "
                             "advanced CI (force "
                          << pre_force << " -> " << result.newForce << ")\n";
            }
        } else if (recovery_phase < 0) {
            if (recovery_selection_stats.out_of_trust_candidates > 0 &&
                recovery_selection_stats.accepted_candidates == 0) {
                // Mode walk left the trust ball. Hold MMF until EI (or
                // another true oracle) adds a row. A GP recovery trial
                // that only moves the climbing image does not count.
                mmf_wait_for_true_sample_ = true;
                mmf_wait_ntrain_ = session.training_obs.R.rows();
            }
            result.recovery_selection_exhausted =
                detail::isMmfRecoveryPortfolioExhausted(
                    /*found_saddle_mode=*/true, recovery_phase,
                    recovery_selection_stats.accepted_candidates);
            if (result.recovery_selection_exhausted) {
                result.reject_kind = MMFRejectKind::RecoveryPortfolioExhausted;
            }
            path.image(ci_image_idx).positions = savedPositions;
            path.image(ci_image_idx).evaluated = true;
            result.newForce = pre_force;
            if (isRank0()) {
                std::cout
                    << "[ocineb] burst @ outer hook: recovery rejected "
                    << "(min curv = " << best_curv << ", candidates="
                    << recovery_selection_stats.negative_curvature_candidates
                    << ", invalid="
                    << recovery_selection_stats.invalid_candidates
                    << ", force_improving="
                    << recovery_selection_stats.force_improving_candidates
                    << ", out_of_trust="
                    << recovery_selection_stats.out_of_trust_candidates
                    << ", directional_out_of_trust="
                    << recovery_selection_stats
                           .directional_out_of_trust_candidates
                    << ", threshold_rejected="
                    << recovery_selection_stats.threshold_rejected_candidates
                    << ", no_trust_threshold="
                    << recovery_selection_stats
                           .no_trust_threshold_rejected_candidates
                    << ", certified_lower_energy="
                    << recovery_selection_stats
                           .certified_lower_energy_candidates
                    << ", uncertified_lower_energy="
                    << recovery_selection_stats
                           .uncertified_lower_energy_candidates
                    << ", uncertified_energy_descent="
                    << recovery_selection_stats
                           .uncertified_energy_descent_candidates
                    << ", accepted="
                    << recovery_selection_stats.accepted_candidates
                    << ", oracle_phase_queries=" << oracle_phase_queries
                    << ", reused_oracle_phases=" << reused_oracle_phases
                    << "), restored "
                    << "CI position" << std::endl;
            }
        } else {
            const atmd::AtomicDimer::DimerPhaseRecord& best =
                history[recovery_phase];
            const Eigen::VectorXd best_pos = coordToFlat(best.position);
            // Prefer true-oracle gradient when available for the selected
            // phase.
            Eigen::VectorXd best_grad =
                (recovery_phase >= 0 &&
                 recovery_phase < static_cast<int>(true_phase_grad.size()) &&
                 true_phase_grad[static_cast<std::size_t>(recovery_phase)]
                         .size() == best_pos.size())
                    ? true_phase_grad[static_cast<std::size_t>(recovery_phase)]
                    : coordToFlat(best.gradient);
            const double best_true_E =
                (recovery_phase >= 0 &&
                 recovery_phase < static_cast<int>(true_phase_energy.size()) &&
                 std::isfinite(true_phase_energy[static_cast<std::size_t>(
                     recovery_phase)]))
                    ? true_phase_energy[static_cast<std::size_t>(
                          recovery_phase)]
                    : best.energy + e0;
            const auto selected_candidate = std::find_if(
                recovery_candidates.begin(), recovery_candidates.end(),
                [recovery_phase](const detail::MmfRecoveryCandidate& c) {
                    return c.phase == recovery_phase;
                });
            const double recovery_neb_force =
                selected_candidate != recovery_candidates.end()
                    ? selected_candidate->recovery_force
                    : std::numeric_limits<double>::infinity();
            const double recovery_saddle_energy =
                selected_candidate != recovery_candidates.end()
                    ? selected_candidate->saddle_energy
                    : std::numeric_limits<double>::infinity();
            const double recovery_displacement =
                selected_candidate != recovery_candidates.end()
                    ? selected_candidate->displacement
                    : std::numeric_limits<double>::infinity();
            const double best_force =
                (best_grad.size() > 0)
                    ? path.forceMagnitude(best_grad)
                    : std::numeric_limits<double>::infinity();
            const bool reject_uncertified_handback =
                !(selected_candidate != recovery_candidates.end() &&
                  selected_candidate->path_mode_certified &&
                  selected_candidate->measured_descent_certified) &&
                detail::shouldRejectUncertifiedMmfRecoveryHandback(
                    best_force, recovery_displacement, recovery_disp_cap,
                    forceTolerance());
            const bool recovery_handback_finite =
                best_pos.size() == savedPositions.size() &&
                best_pos.allFinite() && std::isfinite(best_true_E) &&
                best_grad.size() == best_pos.size() && best_grad.allFinite() &&
                std::isfinite(best_force) && best_force >= 0.0;
            const bool keep_accepted_probe =
                result.mode_probe_acquired && result.trusted_recovery_advanced;
            if (reject_uncertified_handback || !recovery_handback_finite) {
                if (!keep_accepted_probe) {
                    path.image(ci_image_idx).positions = savedPositions;
                    path.image(ci_image_idx).evaluated = true;
                    result.newForce = pre_force;
                    if (isRank0() && reject_uncertified_handback) {
                        std::cout << "[ocineb] burst @ outer hook: recovery "
                                  << "rejected (EMD displacement "
                                  << recovery_displacement << " > cap "
                                  << recovery_disp_cap << ", raw force "
                                  << best_force << " within convergence band), "
                                  << "restored CI position" << std::endl;
                    }
                }
            } else {
                path.image(ci_image_idx).positions = best_pos;
                path.image(ci_image_idx).energy = best_true_E;
                path.image(ci_image_idx).gradient = best_grad;
                path.image(ci_image_idx).evaluated = true;
                result.newForce = best_force;
                result.trusted_recovery_advanced = true;
                // Curvature + force saddle certificate for a burst that
                // exhausted its phase/step budget without the dimer declaring
                // full convergence (the common 08/20 path: the dimer finds a
                // clear negative-curvature mode and drives the chain NEB force
                // down, but a flat / late saddle keeps the raw force in the
                // (conv_tol, 2 conv_tol) band so getConverged() never fires).
                // Recovery must not set min_mode_angle_certified from
                // curvature + force alone (no rotation omega): that
                // pseudo-angle let Baker 17 accept a high false ridge while
                // Helped angle-primary exit fired. Force + negative curvature
                // (final_mode_curvature) is the recovery acceptance path;
                // true omega cert remains Helped-only
                // (isMinModeAngleCertified).
                result.min_mode_angle_certified = false;
                result.final_mode_curvature = best.curvature;
                const bool recovery_saddle_certified =
                    selected_candidate != recovery_candidates.end() &&
                    selected_candidate->saddle_certified;
                result.recovery_saddle_certified = recovery_saddle_certified;
                result.requires_outer_path_refresh = !recovery_saddle_certified;
                result.certified_lower_saddle_advanced =
                    recovery_saddle_certified &&
                    detail::isLowerValidSaddleEnergy(recovery_reference_energy,
                                                     recovery_saddle_energy,
                                                     reactant_E, product_E);
                if (isRank0()) {
                    std::cout
                        << "[ocineb] burst @ outer hook: "
                        << detail::trustedRecoveryAdvanceDiagnostic(
                               dimer.getRelaxationTerminationReason(),
                               recovery_phase, history.size(), best.curvature,
                               recovery_baseline, recovery_neb_force, pre_force,
                               best_force, recovery_reference_energy,
                               recovery_saddle_energy, reactant_E, product_E,
                               recovery_saddle_certified)
                        << std::endl;
                }
            }
        }
    }

    const auto training_revision_before = session.trainingRevision();
    // Accurate dimer rows remain useful even when their geometry is rejected.
    // Helped commits its trajectory, trusted recovery certifies the accepted
    // chain row, and restore-reject commits only rows inside the local-spacing
    // trust ball.
    const bool harvest_helped_trajectory = result.status == MMFStatus::Helped;
    if (harvest_helped_trajectory) {
        for (std::size_t si = 0; si < staged_dimer_observations.size(); ++si) {
            const StagedDimerObservation& staged =
                staged_dimer_observations[si];
            const bool is_final =
                staged.positions.size() == dimer_final_pos.size() &&
                (staged.positions.array() == dimer_final_pos.array()).all();
            if (!is_final && !detail::shouldCommitMmfObservation(
                                 staged.positions, savedPositions,
                                 session.atoms_config, burst_disp_cap)) {
                continue;
            }
            session.appendObservation(ci_image_idx, staged.positions,
                                      staged.energy, staged.gradient,
                                      ObservationRetention::AlreadyRecorded,
                                      optim::SecantAccounting::AlreadyCounted);
        }
    } else if (detail::shouldHarvestAcceptedRecoveryObservation(
                   result.trusted_recovery_advanced)) {
        const auto& accepted = path.image(ci_image_idx);
        detail::appendAcceptedMmfRecoveryObservation(session, ci_image_idx,
                                                     accepted);
    } else {
        for (const StagedDimerObservation& staged: staged_dimer_observations) {
            if (!detail::shouldHarvestRejectedMmfObservation(
                    harvest_helped_trajectory, result.trusted_recovery_advanced,
                    staged.positions, savedPositions, session.atoms_config,
                    recovery_disp_cap)) {
                continue;
            }
            session.appendObservation(ci_image_idx, staged.positions,
                                      staged.energy, staged.gradient,
                                      ObservationRetention::AlreadyRecorded,
                                      optim::SecantAccounting::AlreadyCounted);
        }
    }
    if (session.trainingRevision() != training_revision_before) {
        (void)session.refitGPIfTrainingChanged(/*reinit_seeds=*/false);
        recordMmfPosteriorUpdate();
    }

    if (isRank0()) {
        std::cout << "[ocineb] burst: status="
                  << static_cast<int>(result.status) << " force " << pre_force
                  << " -> " << result.newForce
                  << " alignment=" << result.alignment
                  << " threshold=" << current_threshold_
                  << " oracle+=" << result.oracle_calls << std::endl;
    }

    // ---- Adaptive threshold update ----
    path.computeNEBForces();
    const double post_neb_force = path.nebForceMagnitude(ci_image_idx);
    const double threshold_pre_force =
        detail::mmfThresholdForce(pre_neb_force, pre_force);
    const double threshold_post_force =
        detail::mmfThresholdForce(post_neb_force, result.newForce);
    // Only a true Helped (dimer force-converged and accepted) clears the
    // soft-quiet reject block. Partial force progress tightens the adaptive
    // bar while keeping the rejected-position and training-growth guards.
    const bool force_improved = std::isfinite(threshold_post_force) &&
                                std::isfinite(threshold_pre_force) &&
                                threshold_post_force < threshold_pre_force &&
                                result.status != MMFStatus::PositiveCurvature;
    const bool adaptive_threshold_seeded =
        detail::isMmfAdaptiveThresholdSeeded(current_threshold_);
    recordBurstOutcome(path, ci_image_idx, neb_config, session, savedPositions,
                       adaptive_threshold_seeded, force_improved,
                       threshold_pre_force, threshold_post_force, result);

    mmf_attempted_ = detail::mmfAttemptConsumedAfterRecovery(
        mmf_attempted_, result.trusted_recovery_advanced,
        result.requires_outer_path_refresh);

    // ---- Final convergence + reset-optimizer decision ----
    // Second-order evidence is required: a low force holds at ANY stationary
    // point (shoulders, minima), so force alone must not accept the burst.
    // Angle-certified or path-certified Helped is a saddle. Recovery uses
    // force certification plus negative curvature; unpath-certified Helped is
    // restored before it can terminate.
    const bool force_certified = detail::mmfForceCertifiedForConvergence(
        result.newForce, threshold_post_force, forceTolerance());
    const bool helped_angle_certified =
        result.status == MMFStatus::Helped && result.min_mode_angle_certified;
    const bool helped_path_certified =
        result.status == MMFStatus::Helped &&
        detail::forceOnlyHelpedPathCertified(
            helped_angle_certified, result.alignment, cfg_.alignment_cos_tol);
    // Classical no-GP OCINEB measurements on this exact oracle refute
    // the earlier locality gate here: the far-walked certified saddles
    // it blocked (Baker 19 at 0.456 vs classical 0.4506, Baker 16 at
    // 0.281 vs classical 0.280, Baker 17 at 1.3025 vs classical 1.3026)
    // were the CLASSICAL answers; the band's own hump was the artifact.
    // A certified true-force saddle above both endpoints terminates
    // (the pass-candidate check in the hook guards the one genuine
    // failure ever observed, a below-endpoint side saddle on 08).
    result.convergedAfterMMF =
        (dimer_force_under_tolerance && result.status == MMFStatus::Helped &&
         (helped_angle_certified || helped_path_certified) &&
         std::isfinite(result.final_mode_curvature) &&
         !(result.final_mode_curvature > 0.0)) ||
        detail::mmfBurstConvergedAfterAcceptance(
            result.status, force_certified, helped_angle_certified,
            result.final_mode_curvature, helped_path_certified);
    result.shouldResetOptimizer =
        !path.image(ci_image_idx).positions.isApprox(savedPositions);

    // The dimer model lease restores the entry theta and refactorizes
    // the attached global or per-image model over the harvested rows.
    // The session's active-owner marker matches the singleton factor
    // consumed by prediction dispatch.

    return result;
}

// One OCI-NEB outer iteration: the body of the outer_iter_hook installed
// below. It is a free function rather than 570 lines of lambda because its
// captures are its parameters -- the hook captures explicitly, so the
// interface is exactly this list.
void runOciNebOuterIteration(
    const std::shared_ptr<OCINEBController>& controller, NEBOracle& oracle,
    const GPNEBConfig& neb_config, int& total_oracle_calls, int& bursts_fired,
    int& dimer_saddle_image_idx,
    const std::shared_ptr<OciMmfHandoffTrapState>& handoff_trap_state,
    const GPNEBConfig::OuterIterHook& caller_hook, NEBPath& path,
    int ci_image_idx, int outer_iter, ActiveLearningSession& sess,
    bool& converged, bool trap_detected)
{
    if (caller_hook)
        caller_hook(path, ci_image_idx, outer_iter, sess, converged,
                    trap_detected);
    path.computeNEBForces();
    const double conv_force = path.nebForceMagnitude(ci_image_idx);
    // The adaptive MMF branch compares the band convergence force
    // against its learned threshold. An exact current saddle stencil
    // is a separate handoff proof because the dimer consumes that
    // local true-PES geometry directly.
    double band_conv_force = conv_force;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        band_conv_force = std::max(band_conv_force, path.nebForceMagnitude(i));
    }

    // Track stability (mirrors eOn).
    controller->updateStabilityForOuter(static_cast<long>(ci_image_idx),
                                        outer_iter);

    const std::size_t ntrain_now =
        static_cast<std::size_t>(sess.training_obs.R.rows());
    const auto diagnostics_before_growth = controller->diagnostics();
    const bool active_recovery = detail::activeMmfRecoveryOwnsClimbingImage(
        diagnostics_before_growth.force_improving_recovery_active,
        diagnostics_before_growth.trusted_recovery_active);
    const bool exhausted_recovery_applies =
        detail::exhaustedRecoveryRejectAppliesToCi(
            diagnostics_before_growth.exhausted_recovery_reject_active,
            diagnostics_before_growth.mmf_reject_climbing_image, ci_image_idx);
    const int active_recovery_owner = detail::activeOieRecoveryOwnerImage(
        diagnostics_before_growth.recovery_owner_image, ci_image_idx,
        diagnostics_before_growth.force_improving_recovery_active,
        diagnostics_before_growth.trusted_recovery_active);
    const int recovery_owner = active_recovery_owner > 0 ? active_recovery_owner
                               : exhausted_recovery_applies ? ci_image_idx
                                                            : -1;
    const int candidate_image =
        path.highestEnergyImageIndexPreferring(ci_image_idx);
    const int recovery_model_image =
        recovery_owner > 0 ? recovery_owner : ci_image_idx;
    const detail::MmfSurrogateFingerprint mmf_surrogate_now =
        sess.mmfSurrogateFingerprint(recovery_model_image,
                                     neb_config.dimer_use_global_gp);
    detail::MmfPosteriorActionFingerprint mmf_action_now;
    mmf_action_now.surrogate = mmf_surrogate_now;
    const bool rejected_position_matches =
        controller->rejectedMmfSeedPositionMatches(
            path.image(ci_image_idx).positions, &sess.atoms_config,
            static_cast<long>(ci_image_idx));
    if (diagnostics_before_growth.info_gate !=
            detail::MmfInformationGate::Open ||
        rejected_position_matches) {
        mmf_action_now =
            controller->previewMmfAction(sess, path, ci_image_idx, neb_config);
    }
    const bool rejected_seed_replay = controller->rejectedMmfSeedReplay(
        path.image(ci_image_idx).positions, mmf_action_now,
        static_cast<long>(ci_image_idx), &sess.atoms_config);
    const bool exhausted_owner_model_growth_requested =
        exhausted_recovery_applies && candidate_image == recovery_owner;
    const bool recovery_model_growth_requested =
        detail::shouldRequestOieRecoveryModelGrowth(
            diagnostics_before_growth.force_improving_recovery_active,
            diagnostics_before_growth.trusted_recovery_active,
            rejected_seed_replay, diagnostics_before_growth.info_gate) ||
        exhausted_owner_model_growth_requested;
    const bool recovery_model_growth_ready =
        detail::isOieRecoveryOwnerModelGrowthReady(
            recovery_model_growth_requested, mmf_surrogate_now,
            diagnostics_before_growth.mmf_surrogate_at_last_reject);
    // Noise-floor exhaustion voids adaptive threshold; soft OIE-quiet
    // (chain var under the active OIE posterior scale) leases MMF
    // while keeping the near-saddle force bound.
    const double chain_var = sess.last_max_chain_energy_variance;
    const double noise_floor = sess.gp.getSigma2();
    const double signal_variance = sess.gp.physicalSignalVariance();
    const double posterior_threshold =
        detail::effectivePosteriorVarianceThreshold(
            neb_config, std::optional<double>{signal_variance});
    const bool band_information_exhausted =
        detail::isBandInformationExhaustedForMmf(chain_var, noise_floor,
                                                 posterior_threshold,
                                                 neb_config.inner_unc_relative);
    const bool band_acquisition_quiet =
        detail::isOieAcquisitionQuietForMmf(chain_var, posterior_threshold);
    const bool ci_is_energy_max =
        path.highestEnergyImageIndex() == ci_image_idx;
    const bool ci_posterior_confident =
        detail::ciPosteriorConfident(path, ci_image_idx, neb_config.ucb_kappa);
    const bool current_chain_certificate = sess.hasCurrentChainCertificate(
        ci_image_idx, path.image(ci_image_idx).positions);
    const bool current_saddle_stencil_certificate =
        detail::hasCurrentOciSaddleStencilCertificate(sess, path, ci_image_idx);
    const bool candidate_posterior_confident =
        candidate_image > 0 && detail::ciPosteriorConfident(
                                   path, candidate_image, neb_config.ucb_kappa);
    const bool candidate_chain_certificate =
        candidate_image > 0 &&
        sess.hasCurrentChainCertificate(candidate_image,
                                        path.image(candidate_image).positions);
    const bool candidate_saddle_stencil_certificate =
        candidate_image > 0 && detail::hasCurrentOciSaddleStencilCertificate(
                                   sess, path, candidate_image);
    const bool band_force_converged =
        std::isfinite(band_conv_force) &&
        band_conv_force < detail::effectiveModelNoiseTolerance(neb_config);
    const bool release_exhausted_recovery =
        detail::shouldReleaseOieExhaustedRecoveryForCertifiedHandover(
            diagnostics_before_growth.exhausted_recovery_reject_active,
            diagnostics_before_growth.mmf_reject_climbing_image,
            candidate_image, candidate_posterior_confident,
            candidate_chain_certificate, candidate_saddle_stencil_certificate);
    if (release_exhausted_recovery) {
        controller->releaseExhaustedRecoveryForCertifiedHandover();
        if (neb_config.verbose && isRank0()) {
            std::cout << "[ocineb] exhausted-recovery-handover outer="
                      << outer_iter << " owner="
                      << diagnostics_before_growth.mmf_reject_climbing_image
                      << " candidate=" << candidate_image
                      << " candidate_confident="
                      << candidate_posterior_confident
                      << " candidate_chain_cert=" << candidate_chain_certificate
                      << " candidate_stencil_cert="
                      << candidate_saddle_stencil_certificate << std::endl;
        }
        return;
    }
    const bool release_recovery_owner =
        detail::shouldReleaseOieRecoveryForCertifiedHandover(
            active_recovery, recovery_owner, candidate_image,
            candidate_posterior_confident, candidate_chain_certificate,
            candidate_saddle_stencil_certificate);
    if (release_recovery_owner) {
        controller->releaseRecoveryOwnerForCertifiedHandover(
            path.image(recovery_owner).positions,
            static_cast<long>(recovery_owner));
        if (neb_config.verbose && isRank0()) {
            std::cout << "[ocineb] recovery-handover outer=" << outer_iter
                      << " owner=" << recovery_owner
                      << " candidate=" << candidate_image
                      << " candidate_confident="
                      << candidate_posterior_confident
                      << " band_force_cert=" << band_force_converged
                      << " candidate_chain_cert=" << candidate_chain_certificate
                      << " candidate_stencil_cert="
                      << candidate_saddle_stencil_certificate
                      << " mmf_surrogate_owner=" << mmf_surrogate_now.owner
                      << " mmf_surrogate_revision="
                      << mmf_surrogate_now.revision << std::endl;
        }
        return;
    }
    const bool release_invalidated_owner =
        detail::shouldReleaseOieRecoveryForInvalidatedOwner(
            active_recovery, recovery_owner, ci_image_idx,
            recovery_model_growth_ready, band_force_converged,
            current_chain_certificate, current_saddle_stencil_certificate,
            ci_posterior_confident, ci_is_energy_max);
    if (release_invalidated_owner) {
        controller->releaseRecoveryOwnerForCertifiedHandover(
            path.image(recovery_owner).positions,
            static_cast<long>(recovery_owner));
        if (neb_config.verbose && isRank0()) {
            std::cout << "[ocineb] recovery-owner-invalidated outer="
                      << outer_iter << " owner=" << recovery_owner
                      << " retry=" << ci_image_idx
                      << " band_force_cert=" << band_force_converged
                      << " owner_chain_cert=" << current_chain_certificate
                      << " owner_stencil_cert="
                      << current_saddle_stencil_certificate
                      << " owner_confident=" << ci_posterior_confident
                      << " owner_energy_max=" << ci_is_energy_max
                      << " mmf_surrogate_owner=" << mmf_surrogate_now.owner
                      << " mmf_surrogate_revision="
                      << mmf_surrogate_now.revision << std::endl;
        }
        return;
    }
    const bool retry_matches_recovery_owner =
        detail::shouldAdvanceOieRecoveryInformationGate(
            active_recovery, recovery_owner, ci_image_idx);
    if (!retry_matches_recovery_owner) {
        if (neb_config.verbose && isRank0()) {
            std::cout << "[ocineb] recovery-owner-wait outer=" << outer_iter
                      << " owner=" << recovery_owner
                      << " retry=" << ci_image_idx
                      << " candidate=" << candidate_image
                      << " candidate_confident="
                      << candidate_posterior_confident
                      << " candidate_chain_cert=" << candidate_chain_certificate
                      << " candidate_stencil_cert="
                      << candidate_saddle_stencil_certificate << std::endl;
        }
        return;
    }
    controller->noteMmfActionChange(std::move(mmf_action_now));
    const bool certified_active_recovery_model_growth =
        active_recovery &&
        detail::isOieRecoveryModelGrowthCertified(
            recovery_owner, ci_image_idx, recovery_model_growth_ready,
            current_chain_certificate, current_saddle_stencil_certificate,
            ci_is_energy_max);
    const bool certified_exhausted_recovery_model_growth =
        exhausted_owner_model_growth_requested &&
        detail::isOieExhaustedRecoveryModelGrowthCertified(
            recovery_owner, ci_image_idx, recovery_model_growth_ready,
            current_chain_certificate, current_saddle_stencil_certificate,
            ci_is_energy_max, rejected_seed_replay);
    const bool certified_recovery_model_growth =
        certified_active_recovery_model_growth ||
        certified_exhausted_recovery_model_growth;
    const bool transition_focal_handoff =
        detail::isOracleTransitionFocalHandoff(
            neb_config.oracle_transition_focal_image, ci_image_idx,
            current_chain_certificate, current_saddle_stencil_certificate);
    const bool handoff_ci_posterior_confident = ci_posterior_confident ||
                                                transition_focal_handoff ||
                                                certified_recovery_model_growth;
    const bool handoff_ci_is_energy_max = ci_is_energy_max ||
                                          transition_focal_handoff ||
                                          certified_recovery_model_growth;
    const bool handoff_data_ready = detail::isOciMmfHandoffDataReady(
        band_acquisition_quiet, current_saddle_stencil_certificate,
        handoff_ci_posterior_confident, handoff_ci_is_energy_max);
    if (band_information_exhausted) {
        controller->openInformationGateAtNoiseFloor(
            path.image(ci_image_idx).positions, mmf_surrogate_now,
            static_cast<long>(ci_image_idx));
    }
    // Adaptive handoff trap: GP residual under the MMF bar while the
    // true CI force remains above it (same predicate as
    // GPNEB::detail::shouldFlagMmfHandoffTrap). The pick callback and
    // outer hook can observe the same climbing image under different
    // outer bookkeeping, so CI identity is the stable match key.
    const bool adaptive_handoff_trap =
        handoff_trap_state && handoff_trap_state->requested_current_ci &&
        handoff_trap_state->ci_image_idx == ci_image_idx &&
        detail::shouldPromoteCurrentCiHandoffMismatchToTrap(
            handoff_trap_state->outer_iter, outer_iter,
            handoff_trap_state->gp_force, conv_force,
            handoff_trap_state->threshold);
    const bool effective_trap = trap_detected || adaptive_handoff_trap ||
                                certified_recovery_model_growth;

    // Lease residual: when handoff data is ready (quiet band or exact
    // saddle stencil + confident energy-max CI), use the CI force —
    // that is the residual the dimer acts on. Otherwise keep the
    // band-max force so early non-ready bands do not fire MMF on a
    // soft CI while the rest of the path is still hot (Baker 01).
    // Baker 05 needed the CI residual under thr with handoff_ready
    // while band F stayed ~6 and starved every lease.
    const bool stagnation_handoff = sess.stagnation_handoff;
    // Keep the grant until the dimer lease is taken or the certified
    // handoff declines. Clearing it before shouldTrigger lets a closed
    // information gate spend the fixed-point grant without a lease.
    // A stopped climb leases on its own residual. The band-max stand-in
    // is only for a walk that is still descending and not yet ready.
    const double lease_force = (handoff_data_ready || stagnation_handoff)
                                   ? conv_force
                                   : band_conv_force;
    // Quiet-stall tracks the residual MMF would lease on. Band-max
    // thrash can keep "improving" while the CI residual is flat above
    // thr (Baker 05), so stall must not use band_force once handoff is
    // ready. Threshold seed still uses band scale when unset so thr is
    // not pinned to a soft CI on first contact.
    const double quiet_track_force =
        controller->baselineSet() ? lease_force : band_conv_force;
    controller->recordMmfHandoffForce(quiet_track_force, handoff_data_ready);
    if (stagnation_handoff && neb_config.verbose && isRank0()) {
        std::cout << "[band] stagnation-handoff outer=" << outer_iter
                  << " image=" << ci_image_idx << " F=" << lease_force
                  << std::endl;
    }
    const bool trigger =
        (handoff_data_ready || stagnation_handoff) &&
        controller->shouldTrigger(
            lease_force, /*ci_active=*/true, static_cast<long>(ci_image_idx),
            static_cast<long>(path.numImages() - 2),
            handoff_ci_posterior_confident, effective_trap, ntrain_now,
            handoff_ci_is_energy_max, band_information_exhausted,
            band_acquisition_quiet, rejected_seed_replay,
            current_chain_certificate, current_saddle_stencil_certificate,
            rejected_position_matches, stagnation_handoff);
    if (stagnation_handoff && !trigger) {
        // Certified handoff declined: residual already at the force
        // tolerance, MMF off, or no climbing image. A closed information
        // gate is not a decline.
        sess.stagnation_handoff = false;
    }
    if (!trigger) {
        if (neb_config.verbose && isRank0()) {
            const auto diagnostics = controller->diagnostics();
            const bool exhausted_recovery_gate =
                detail::exhaustedRecoveryRejectAppliesToCi(
                    diagnostics.exhausted_recovery_reject_active,
                    diagnostics.mmf_reject_climbing_image,
                    static_cast<long>(ci_image_idx));
            std::cout
                << "[ocineb] gate-skip outer=" << outer_iter
                << " ci=" << ci_image_idx << " force=" << conv_force
                << " band_force=" << band_conv_force
                << " threshold=" << diagnostics.current_threshold
                << " baseline=" << diagnostics.baseline_force
                << " pure_lock=" << diagnostics.pure_reject_lock
                << " soft_block=" << diagnostics.soft_quiet_blocked_after_reject
                << " quiet_stalled=" << diagnostics.oie_quiet_handoff_stalled
                << " force_recovery="
                << diagnostics.force_improving_recovery_active
                << " trusted_recovery=" << diagnostics.trusted_recovery_active
                << " recovery_owner=" << diagnostics.recovery_owner_image
                << " exhausted_recovery_reject="
                << diagnostics.exhausted_recovery_reject_active
                << " exhausted_recovery_gate=" << exhausted_recovery_gate
                << " trusted_retry_force="
                << diagnostics.trusted_retry_reject_force
                << " uncert_hook=" << diagnostics.uncertified_hook_reject_active
                << " info_gate="
                << mmfInformationGateName(diagnostics.info_gate)
                << " mmf_surrogate=" << mmfSurrogateOwnerName(mmf_surrogate_now)
                << " reject_ci=" << diagnostics.mmf_reject_climbing_image
                << " rejected_seed=" << rejected_seed_replay
                << " rejected_position=" << rejected_position_matches
                << " current_cert=" << current_chain_certificate
                << " local_stencil=" << current_saddle_stencil_certificate
                << " handoff_ready=" << handoff_data_ready
                << " quiet=" << band_acquisition_quiet
                << " band_quiet=" << band_acquisition_quiet
                << " exhausted=" << band_information_exhausted
                << " confident=" << ci_posterior_confident
                << " transition_focal=" << transition_focal_handoff
                << " recovery_growth_requested="
                << recovery_model_growth_requested
                << " recovery_growth_ready=" << recovery_model_growth_ready
                << " recovery_growth_certified="
                << certified_recovery_model_growth << " trap=" << effective_trap
                << " adaptive_trap=" << adaptive_handoff_trap
                << " gp_handoff_force="
                << (handoff_trap_state
                        ? handoff_trap_state->gp_force
                        : std::numeric_limits<double>::infinity())
                << " gp_handoff_threshold="
                << (handoff_trap_state
                        ? handoff_trap_state->threshold
                        : std::numeric_limits<double>::quiet_NaN())
                << " energy_max=" << ci_is_energy_max
                << " ntrain=" << ntrain_now
                << " mmf_surrogate_owner=" << mmf_surrogate_now.owner
                << " mmf_surrogate_revision=" << mmf_surrogate_now.revision
                << " reject_mmf_surrogate_owner="
                << diagnostics.mmf_surrogate_at_last_reject.owner
                << " reject_mmf_surrogate_revision="
                << diagnostics.mmf_surrogate_at_last_reject.revision
                << " chain_var=" << chain_var << " noise_floor=" << noise_floor
                << " posterior_threshold=" << posterior_threshold << std::endl;
        }
        return;
    }
    if (neb_config.verbose && isRank0()) {
        const auto diagnostics = controller->diagnostics();
        const bool exhausted_recovery_gate =
            detail::exhaustedRecoveryRejectAppliesToCi(
                diagnostics.exhausted_recovery_reject_active,
                diagnostics.mmf_reject_climbing_image,
                static_cast<long>(ci_image_idx));
        std::cout
            << "[ocineb] gate-fire outer=" << outer_iter
            << " ci=" << ci_image_idx << " force=" << conv_force
            << " band_force=" << band_conv_force
            << " threshold=" << diagnostics.current_threshold
            << " baseline=" << diagnostics.baseline_force
            << " pure_lock=" << diagnostics.pure_reject_lock
            << " soft_block=" << diagnostics.soft_quiet_blocked_after_reject
            << " quiet_stalled=" << diagnostics.oie_quiet_handoff_stalled
            << " force_recovery=" << diagnostics.force_improving_recovery_active
            << " trusted_recovery=" << diagnostics.trusted_recovery_active
            << " recovery_owner=" << diagnostics.recovery_owner_image
            << " exhausted_recovery_reject="
            << diagnostics.exhausted_recovery_reject_active
            << " exhausted_recovery_gate=" << exhausted_recovery_gate
            << " trusted_retry_force=" << diagnostics.trusted_retry_reject_force
            << " uncert_hook=" << diagnostics.uncertified_hook_reject_active
            << " info_gate=" << mmfInformationGateName(diagnostics.info_gate)
            << " mmf_surrogate=" << mmfSurrogateOwnerName(mmf_surrogate_now)
            << " reject_ci=" << diagnostics.mmf_reject_climbing_image
            << " rejected_seed=" << rejected_seed_replay
            << " rejected_position=" << rejected_position_matches
            << " current_cert=" << current_chain_certificate
            << " local_stencil=" << current_saddle_stencil_certificate
            << " handoff_ready=" << handoff_data_ready
            << " quiet=" << band_acquisition_quiet
            << " band_quiet=" << band_acquisition_quiet
            << " exhausted=" << band_information_exhausted
            << " confident=" << ci_posterior_confident
            << " transition_focal=" << transition_focal_handoff
            << " recovery_growth_requested=" << recovery_model_growth_requested
            << " recovery_growth_ready=" << recovery_model_growth_ready
            << " recovery_growth_certified=" << certified_recovery_model_growth
            << " trap=" << effective_trap
            << " adaptive_trap=" << adaptive_handoff_trap
            << " gp_handoff_force="
            << (handoff_trap_state ? handoff_trap_state->gp_force
                                   : std::numeric_limits<double>::infinity())
            << " gp_handoff_threshold="
            << (handoff_trap_state ? handoff_trap_state->threshold
                                   : std::numeric_limits<double>::quiet_NaN())
            << " energy_max=" << ci_is_energy_max << " ntrain=" << ntrain_now
            << " mmf_surrogate_owner=" << mmf_surrogate_now.owner
            << " mmf_surrogate_revision=" << mmf_surrogate_now.revision
            << " reject_mmf_surrogate_owner="
            << diagnostics.mmf_surrogate_at_last_reject.owner
            << " reject_mmf_surrogate_revision="
            << diagnostics.mmf_surrogate_at_last_reject.revision
            << " chain_var=" << chain_var << " noise_floor=" << noise_floor
            << " posterior_threshold=" << posterior_threshold << std::endl;
    }

    if (handoff_trap_state) {
        handoff_trap_state->requested_current_ci = false;
    }
    detail::OracleNoiseUpdatePause noise_pause(
        neb_config.oracle_noise_updates_enabled);
    if (stagnation_handoff) sess.stagnation_handoff = false;
    auto burst = controller->run(path, ci_image_idx, oracle, neb_config, sess,
                                 effective_trap);
    gpr::PhaseTimers::notePeak("after_burst");
    total_oracle_calls += burst.oracle_calls;
    ++bursts_fired;
    (void)detail::publishOracleSessionPathCheckpoint(neb_config, path,
                                                     ci_image_idx);
    const auto observe_oracle_outcome =
        [&neb_config, ci_image_idx](const MMFRunResult& current) {
            if (!neb_config.oracle_optimization_outcome) return;
            NEBOracleOptimizationOutcome outcome;
            outcome.image_index = ci_image_idx;
            outcome.force_before = current.previousForce;
            outcome.force_after = current.newForce;
            outcome.comparable_true_pes_forces =
                std::isfinite(current.previousForce) &&
                std::isfinite(current.newForce);
            outcome.certified_lower_saddle =
                current.certified_lower_saddle_advanced;
            outcome.converged = current.convergedAfterMMF;
            neb_config.oracle_optimization_outcome(outcome);
        };
    observe_oracle_outcome(burst);
    // FI recovery can land under thr without Helped. Non-trusted FI
    // retains the same CI while each burst makes measured progress.
    // Trusted recovery additionally requires a fresh exact saddle
    // stencil, which each accepted true-PES row can renew.
    const double rerelease_force_tolerance =
        detail::effectiveModelNoiseTolerance(neb_config);
    burst = detail::continueImmediateOciRecovery(
        burst, rerelease_force_tolerance,
        [controller] { return controller->diagnostics().current_threshold; },
        [&sess, &path, ci_image_idx] {
            return detail::hasCurrentOciSaddleStencilCertificate(sess, path,
                                                                 ci_image_idx);
        },
        neb_config.oracle_session_restart_requested,
        [&](const MMFRunResult& accepted, double threshold) {
            if (neb_config.verbose && isRank0()) {
                std::cout << "[ocineb] immediate recovery re-lease outer="
                          << outer_iter << " ci=" << ci_image_idx
                          << " force=" << accepted.newForce
                          << " thr=" << threshold
                          << " tol=" << rerelease_force_tolerance
                          << " trusted=" << accepted.trusted_recovery_advanced
                          << " force_progress="
                          << accepted.force_improving_recovery_advanced
                          << " lower_saddle_progress="
                          << accepted.certified_lower_saddle_advanced
                          << " saddle_cert="
                          << accepted.recovery_saddle_certified << std::endl;
            }
            auto next = controller->run(path, ci_image_idx, oracle, neb_config,
                                        sess, effective_trap);
            total_oracle_calls += next.oracle_calls;
            ++bursts_fired;
            (void)detail::publishOracleSessionPathCheckpoint(neb_config, path,
                                                             ci_image_idx);
            observe_oracle_outcome(next);
            return next;
        });
    if (burst.convergedAfterMMF) {
        dimer_saddle_image_idx = ci_image_idx;
        converged = true;
    }
}

OCINEBResult runOCINEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                       const Eigen::VectorXd& final_state, int n_images,
                       const GPNEBConfig& neb_config,
                       const OCINEBConfig& oci_config_in,
                       ActiveLearningSession& session)
{
    detail::ScopedOracleNoiseSync oracle_noise_sync_scope(
        neb_config.oracle_noise_sync);
    OCINEBResult result;

    if (!detail::shouldInstallOciMmfHook(neb_config, oci_config_in)) {
        if (neb_config.training_policy != nullptr &&
            neb_config.training_search_kind == policy::SearchKind::Neb) {
            GPNEBConfig tagged = neb_config;
            tagged.training_search_kind = policy::SearchKind::OciNeb;
            result.neb_result =
                gpNEB(oracle, initial, final_state, n_images, tagged, &session);
        } else {
            result.neb_result = gpNEB(oracle, initial, final_state, n_images,
                                      neb_config, &session);
        }
        result.barrier_energy = result.neb_result.barrier_energy;
        // No saddle is max_energy_image -1. Leave ci_final_position empty,
        // the same as a run that returned no path.
        if (result.neb_result.path) {
            const int image = result.neb_result.max_energy_image;
            if (image >= 0 && image < result.neb_result.path->numImages()) {
                result.ci_final_position =
                    result.neb_result.path->image(image).positions;
            }
        }
        return result;
    }

    // Wire force_tolerance to neb conv_tol if caller did not set
    // it. Mirrors eOn: force_tolerance is the NEB's convergence
    // criterion, NOT a separate MMF setting.
    OCINEBConfig oci_config = oci_config_in;
    oci_config.handoff_policy = detail::resolveMmfHandoffPolicy(
        oci_config.handoff_policy, neb_config.mode);
    // Unified convergence: the dimer-refined climbing image is accepted under
    // the SAME force criterion as the NEB band, so the OCI dimer always
    // inherits the NEB conv_tol rather than carrying a separate MMF tolerance.
    // (Avoids the two-criterion mismatch where the band converges at conv_tol
    // but the dimer chases a different threshold.)
    oci_config.force_tolerance = neb_config.conv_tol;
    auto caller_force_tolerance_provider =
        std::move(oci_config.effective_force_tolerance);
    oci_config.effective_force_tolerance =
        [&neb_config, caller_force_tolerance_provider =
                          std::move(caller_force_tolerance_provider)]() {
            double tol = detail::effectiveModelNoiseTolerance(neb_config);
            if (caller_force_tolerance_provider) {
                const double caller_tol = caller_force_tolerance_provider();
                if (std::isfinite(caller_tol) && caller_tol > tol) {
                    tol = caller_tol;
                }
            }
            return tol;
        };

    auto controller = std::make_shared<OCINEBController>(oci_config);
    auto handoff_trap_state = std::make_shared<OciMmfHandoffTrapState>();
    int total_oracle_calls = 0;
    int bursts_fired = 0;
    int dimer_saddle_image_idx = -1;

    GPNEBConfig neb_cfg_with_hook = neb_config;
    if (neb_cfg_with_hook.training_search_kind == policy::SearchKind::Neb)
        neb_cfg_with_hook.training_search_kind = policy::SearchKind::OciNeb;
    neb_cfg_with_hook.current_ci_oracle_priority =
        [controller, handoff_trap_state, kappa = neb_config.ucb_kappa](
            const NEBPath& path, int ci_image_idx, int outer_iter,
            double ci_force) {
            const bool ci_is_energy_max =
                path.highestEnergyImageIndex() == ci_image_idx;
            const bool wants_current_ci = controller->wantsCurrentCiOracle(
                ci_force, /*ci_active=*/true, static_cast<long>(ci_image_idx),
                static_cast<long>(path.numImages() - 2), outer_iter,
                detail::ciPosteriorConfident(path, ci_image_idx, kappa),
                /*trap_detected=*/false, /*ntrain_now=*/0, ci_is_energy_max);
            if (detail::shouldRefreshCurrentCiHandoffPrediction(
                    handoff_trap_state->requested_current_ci,
                    handoff_trap_state->ci_image_idx, wants_current_ci,
                    ci_image_idx)) {
                handoff_trap_state->outer_iter = outer_iter;
                handoff_trap_state->ci_image_idx = ci_image_idx;
                handoff_trap_state->gp_force = ci_force;
                handoff_trap_state->threshold = controller->threshold();
                handoff_trap_state->requested_current_ci = wants_current_ci;
            }
            return wants_current_ci;
        };
    neb_cfg_with_hook.oie_inner_handoff_priority =
        [controller, kappa = neb_config.ucb_kappa,
         dimer_use_global_gp = neb_config.dimer_use_global_gp,
         inner_unc_relative = neb_config.inner_unc_relative](
            const NEBPath& path, int ci_image_idx, int outer_iter,
            double ci_force, double max_chain_energy_variance,
            double posterior_variance_threshold, bool current_chain_certificate,
            bool planned_current_chain_or_ci,
            const ActiveLearningSession* sess) {
            (void)outer_iter;
            (void)ci_force;
            if (!(ci_image_idx > 0 && ci_image_idx < path.numImages() - 1)) {
                return false;
            }
            const bool band_information_exhausted =
                sess != nullptr &&
                detail::isBandInformationExhaustedForMmf(
                    max_chain_energy_variance, sess->gp.getSigma2(),
                    posterior_variance_threshold, inner_unc_relative);
            if (!controller->shouldPrepareMmfHandoff(
                    /*trap_detected=*/false, band_information_exhausted,
                    current_chain_certificate)) {
                return false;
            }
            const auto diagnostics = controller->diagnostics();
            const detail::MmfSurrogateFingerprint surrogate =
                sess != nullptr ? sess->mmfSurrogateFingerprint(
                                      ci_image_idx, dimer_use_global_gp)
                                : detail::MmfSurrogateFingerprint::global(0);
            detail::MmfPosteriorActionFingerprint action;
            action.surrogate = surrogate;
            const bool rejected_seed_replay = controller->rejectedMmfSeedReplay(
                path.image(ci_image_idx).positions, action,
                static_cast<long>(ci_image_idx),
                sess != nullptr ? &sess->atoms_config : nullptr);
            const bool trusted_retry_progress_pending =
                diagnostics.trusted_recovery_active &&
                std::isfinite(diagnostics.trusted_retry_reject_force) &&
                diagnostics.trusted_retry_reject_force > 0.0;
            const bool band_acquisition_quiet =
                detail::isOieAcquisitionQuietForMmf(
                    max_chain_energy_variance, posterior_variance_threshold);
            const bool current_saddle_stencil_certificate =
                sess != nullptr &&
                detail::hasCurrentOciSaddleStencilCertificate(*sess, path,
                                                              ci_image_idx);
            const bool ci_posterior_confident =
                detail::ciPosteriorConfident(path, ci_image_idx, kappa);
            const bool ci_is_energy_maximum =
                path.highestEnergyImageIndex() == ci_image_idx;
            detail::OieInnerHandoffPrecheck state;
            state.handoff_data_ready = detail::isOciMmfHandoffDataReady(
                band_acquisition_quiet, current_saddle_stencil_certificate,
                ci_posterior_confident, ci_is_energy_maximum);
            state.current_chain_certificate = current_chain_certificate;
            state.current_saddle_stencil_certificate =
                current_saddle_stencil_certificate;
            state.soft_quiet_blocked_after_reject =
                diagnostics.soft_quiet_blocked_after_reject;
            state.trusted_recovery_active = diagnostics.trusted_recovery_active;
            state.trusted_retry_progress_pending =
                trusted_retry_progress_pending;
            state.oie_quiet_handoff_stalled =
                diagnostics.oie_quiet_handoff_stalled;
            state.rejected_seed_replay = rejected_seed_replay;
            state.planned_current_chain_or_ci = planned_current_chain_or_ci;
            state.ci_force = ci_force;
            state.handoff_force_threshold = diagnostics.current_threshold;
            return detail::shouldBypassOieInnerForHandoff(
                state, /*accepted_inner_steps=*/0);
        };
    auto caller_oie_fixed_image = neb_config.oie_fixed_image;
    auto caller_oie_fixed_image_lease = neb_config.oie_fixed_image_lease;
    neb_cfg_with_hook.oie_fixed_image_lease = [controller,
                                               caller_oie_fixed_image,
                                               caller_oie_fixed_image_lease](
                                                  const NEBPath& path,
                                                  int ci_image_idx,
                                                  int outer_iter) {
        const auto diagnostics_before_stability = controller->diagnostics();
        const int owner_before_stability = detail::activeOieRecoveryOwnerImage(
            diagnostics_before_stability.recovery_owner_image, ci_image_idx,
            diagnostics_before_stability.force_improving_recovery_active,
            diagnostics_before_stability.trusted_recovery_active);
        controller->updateStabilityForOuter(
            static_cast<long>(owner_before_stability > 0
                                  ? owner_before_stability
                                  : ci_image_idx),
            outer_iter);
        const auto diagnostics = controller->diagnostics();
        const int recovery_owner = detail::activeOieRecoveryOwnerImage(
            diagnostics.recovery_owner_image, ci_image_idx,
            diagnostics.force_improving_recovery_active,
            diagnostics.trusted_recovery_active);
        const bool rejected_recovery_seed =
            diagnostics.trusted_recovery_active &&
            diagnostics.mmf_reject_climbing_image == recovery_owner;
        const OieFixedImageLease recovery_lease =
            detail::makeOieRecoveryFixedImageLease(
                recovery_owner, diagnostics.force_improving_recovery_active,
                diagnostics.trusted_recovery_active, rejected_recovery_seed,
                diagnostics.info_gate,
                diagnostics.pure_reject_lock ||
                    diagnostics.soft_quiet_blocked_after_reject);
        if (recovery_lease.image_index > 0) {
            return recovery_lease;
        }
        const OieFixedImageLease exhausted_recovery_lease =
            detail::makeOieExhaustedRecoveryEvidenceLease(
                ci_image_idx, diagnostics.exhausted_recovery_reject_active,
                diagnostics.mmf_reject_climbing_image,
                path.highestEnergyImageIndexPreferring(ci_image_idx));
        if (exhausted_recovery_lease.image_index > 0) {
            return exhausted_recovery_lease;
        }
        if (caller_oie_fixed_image_lease) {
            return caller_oie_fixed_image_lease(path, ci_image_idx, outer_iter);
        }
        OieFixedImageLease caller_lease;
        if (caller_oie_fixed_image) {
            caller_lease.image_index =
                caller_oie_fixed_image(path, ci_image_idx, outer_iter);
        }
        return caller_lease;
    };
    auto caller_hook_reject = neb_config.outer_iter_hook_reject;
    neb_cfg_with_hook.outer_iter_hook_reject =
        [controller, caller_hook_reject, &neb_config](
            const NEBPath& path, int ci_image_idx, int outer_iter,
            ActiveLearningSession& sess) {
            if (caller_hook_reject) {
                caller_hook_reject(path, ci_image_idx, outer_iter, sess);
            }
            if (!(ci_image_idx > 0 && ci_image_idx < path.numImages() - 1)) {
                return;
            }
            const double ci_force = path.nebForceMagnitude(ci_image_idx);
            detail::MmfPosteriorActionFingerprint action =
                controller->previewMmfAction(sess, path, ci_image_idx,
                                             neb_config);
            controller->recordUncertifiedMmfHookReject(
                ci_force, path.image(ci_image_idx).positions, std::move(action),
                static_cast<long>(ci_image_idx));
        };
    // Preserve a caller-installed hook (e.g. gprn's --midrun-realign
    // chain re-alignment): it runs first, then the MMF controller sees
    // the updated path.
    auto caller_hook = neb_config.outer_iter_hook;
    neb_cfg_with_hook.outer_iter_hook =
        [controller, &oracle, &neb_config, &total_oracle_calls, &bursts_fired,
         &dimer_saddle_image_idx, handoff_trap_state, caller_hook](
            NEBPath& path, int ci_image_idx, int outer_iter,
            ActiveLearningSession& sess, bool& converged, bool trap_detected) {
            runOciNebOuterIteration(controller, oracle, neb_config,
                                    total_oracle_calls, bursts_fired,
                                    dimer_saddle_image_idx, handoff_trap_state,
                                    caller_hook, path, ci_image_idx, outer_iter,
                                    sess, converged, trap_detected);
        };

    result.neb_result = gpNEB(oracle, initial, final_state, n_images,
                              neb_cfg_with_hook, &session);
    const bool dimer_summary_applied = detail::applyDimerSaddleSummary(
        result.neb_result, dimer_saddle_image_idx);
    (void)dimer_summary_applied;
    result.barrier_energy = result.neb_result.barrier_energy;
    result.dimer_ran = (bursts_fired > 0);
    result.dimer_oracle_calls = total_oracle_calls;
    result.mmf_bursts = bursts_fired;
    result.dimer_converged = result.neb_result.converged;

    // No saddle is max_energy_image -1. Leave ci_final_position empty,
    // the same as a run that returned no path.
    if (result.neb_result.path) {
        const int image = result.neb_result.max_energy_image;
        if (image >= 0 && image < result.neb_result.path->numImages()) {
            result.ci_final_position =
                result.neb_result.path->image(image).positions;
        }
    }
    return result;
}

IndexEscapeResult runIndexEscapeGpDimer(
    const OCINEBConfig& oci_config, const GPNEBConfig& neb_config,
    ActiveLearningSession& session, NEBOracle& oracle,
    const Eigen::VectorXd& x_seed, double e_seed, const Eigen::VectorXd& g_seed,
    const Eigen::VectorXd& mode_seed, double energy_ceiling)
{
    IndexEscapeResult out;
    if (x_seed.size() == 0 || g_seed.size() != x_seed.size() ||
        mode_seed.size() != x_seed.size() || !std::isfinite(e_seed))
        return out;
    const auto seed_norm = neb_config.convergence_force_norm.value_or(
        gpr::defaultForceNorm(g_seed.size()));
    // The seed row was appended by the caller; the surrogate (and its
    // HS-SVD basis) must cover it before the dimer reads curvature there.
    (void)session.refitGPIfTrainingChanged(/*reinit_seeds=*/false);
    ActiveLearningSession::ModelLease model = session.acquireGlobalModel();
    auto restore_model = model.scopedParameterRestore();
    {
        // The surrogate at its own newest row: a residual above the
        // tolerance here means the search cannot converge on this model
        // (it reports convergence where the oracle disagrees).
        gpr::Observation probe;
        probe.R = flatToCoord1xD(x_seed);
        model.gp().calculatePotentialDispatched(probe);
        double resid = std::numeric_limits<double>::quiet_NaN();
        double e_gp = std::numeric_limits<double>::quiet_NaN();
        if (probe.G.rows() > 0 && probe.G.cols() == x_seed.size()) {
            Eigen::VectorXd g_gp(x_seed.size());
            for (Eigen::Index j = 0; j < x_seed.size(); ++j)
                g_gp(j) = probe.G(0, j);
            resid = gpr::forceNorm(g_gp - g_seed, seed_norm);
        }
        if (probe.E.size() > 0) e_gp = probe.E(0, 0);
        // The dimer predicts the midpoint and image 1 in one two-row batch;
        // compare that batch's row 0 with the single-row prediction.
        double batch_resid = std::numeric_limits<double>::quiet_NaN();
        {
            gpr::Observation batch;
            batch.R.resize(2, x_seed.size());
            batch.R.row(0) = x_seed.transpose();
            Eigen::VectorXd shifted = x_seed;
            Eigen::VectorXd dir = mode_seed;
            if (dir.norm() > 0.0) shifted += 0.01 * dir.normalized();
            batch.R.row(1) = shifted.transpose();
            model.gp().calculatePotentialDispatched(batch);
            if (batch.G.rows() > 1 && batch.G.cols() == x_seed.size()) {
                Eigen::VectorXd g0(x_seed.size());
                for (Eigen::Index j = 0; j < x_seed.size(); ++j)
                    g0(j) = batch.G(0, j);
                batch_resid = gpr::forceNorm(g0 - g_seed, seed_norm);
            }
        }
        gpr::Observation vprobe;
        vprobe.R = flatToCoord1xD(x_seed);
        vprobe.E.resize(1, 1);
        vprobe.G.resize(1, x_seed.size());
        model.gp().calculateVarianceDispatched(vprobe);
        std::cout << "[ocineb] index escape seed: rows="
                  << model.observations().E.rows()
                  << " gp_force_residual=" << resid
                  << " batch_row0_force_residual=" << batch_resid
                  << " gp_energy_error=" << (e_gp - e_seed)
                  << " energy_variance="
                  << (vprobe.E.size() > 0
                          ? vprobe.E(0, 0)
                          : std::numeric_limits<double>::quiet_NaN())
                  << " sigma2=" << model.gp().getSigma2()
                  << " true_force=" << gpr::forceNorm(g_seed, seed_norm)
                  << " ceiling=" << energy_ceiling << std::endl;
    }

    gpr::Observation init_observations = model.observations();
    gpr::Observation middle_point;
    middle_point.R = flatToCoord1xD(x_seed);
    middle_point.E.resize(1, 1);
    middle_point.E(0, 0) = e_seed;
    middle_point.G = flatToCoord1xD(g_seed);

    gpr::AtomsConfiguration tmp;
    const bool use_analytic_hssvd =
        detail::shouldUseHssvdAnalyticDimerCurvature(
            neb_config, model.gp().hasReusableHssvdPosterior());
    gpr::InputParameters parameters = detail::buildDimerParameters(
        neb_config, oci_config, tmp, use_analytic_hssvd);
    // The standalone search takes gprd's phase budget, not the burst's
    // condition-driven one: the burst stops on its path-leash contract,
    // the escape stops on true-force convergence.
    if (parameters.num_bigiter.value <= 0) {
        gpr::InputParameters canonical;
        gpr::CanonicalDimerDefaultOptions dd;
        gpr::applyCanonicalReadconDimerDefaults(canonical, dd);
        parameters.num_bigiter.value = canonical.num_bigiter.value;
    }

    atmd::AtomicDimer dimer;
    if (neb_config.training_policy != nullptr)
        dimer.setTrainingPolicy(neb_config.training_policy);
    dimer.setProjectRigidModesForConvergence(true);
    // The band index certificate decides the saddle claim.
    dimer.setForceStopCertificateStep(0.0);
    dimer.attachExternalGP(&model.gp());
    dimer.setWallClockLimit(neb_config.wall_clock_limit);
    Eigen::VectorXd orient = mode_seed;
    if (orient.norm() > 0.0) orient.normalize();
    dimer.initialize(parameters, init_observations, middle_point,
                     flatToCoord1xD(orient), session.atoms_config);
    dimer.setKappaDimer(oci_config.dimer_kappa_beta);
    dimer.setUseHssvdAnalyticCurvature(use_analytic_hssvd);
    dimer.setHssvdModeSelectionPolicy(
        atmd::HssvdModeSelectionPolicy::LowestCurvature);
    dimer.setPreserveInitialAlignmentReference(false);
    dimer.setAlignmentAbortTol(0.0);
    dimer.setAbortOnDegenerateProbes(true);
    dimer.setMeasuredEnergyCeiling(energy_ceiling);
    dimer.setAbortOnInteratomicCollapse(true);
    dimer.setRejectHigherIndexSurrogateConvergence(true);
    {
        atmd::AtomicDimer::VarianceGateConfig vg =
            dimer.getVarianceGateConfig();
        vg.accept_tau = oci_config.dimer_variance_tau_abs;
        vg.accept_tau_relative =
            detail::resolveDimerVarianceTauRelative(neb_config, oci_config);
        vg.imspe_soft_threshold = oci_config.dimer_imspe_soft_threshold;
        vg.imspe_history_size =
            std::max(1, oci_config.dimer_imspe_history_size);
        dimer.setVarianceGateConfig(vg);
    }
#ifdef USE_READCON_DB
    dimer.setObservationArchive(session.observationArchive());
#endif
    pot::PotentialWrapper potential = makePotentialWrapperFromOracle(oracle);
    detail::configureBurstDimerSecant(dimer, neb_config.secant_hessian);
    const gpr::optim::SecantCurvatureCounts replayed_secants =
        dimer.secantLedger();
    dimer.execute(potential);
    gpr::optim::SecantCurvatureCounts fresh_secants = dimer.secantLedger();
    fresh_secants.pairs_accepted -= replayed_secants.pairs_accepted;
    fresh_secants.pairs_rejected -= replayed_secants.pairs_rejected;
    fresh_secants.hvp_calls -= replayed_secants.hvp_calls;
    fresh_secants.consistency_rejections -=
        replayed_secants.consistency_rejections;
    session.addSecantCounts(fresh_secants);

    out.oracle_calls = static_cast<int>(dimer.getTotalForceCalls());
    out.phases = static_cast<int>(dimer.getPhaseHistory().size());
    const gpr::FieldMatrixd e_zero = dimer.getEnergyZeroLevel();
    const double e0 = (e_zero.size() > 0) ? e_zero(0, 0) : 0.0;
    std::vector<StagedDimerObservation> staged_rows;
    {
        gpr::Coord& dimer_R =
            dimer.getMidPointCoordForAllObservationPointsRef();
        gpr::FieldMatrixd& dimer_E =
            dimer.getEnergyForAllObservationPointsRef();
        gpr::Coord& dimer_G = dimer.getGradientForAllObservationPointsRef();
        staged_rows = detail::stageDimerObservationUpdates(
            init_observations, dimer_R, dimer_E, dimer_G, e0);
    }
    out.converged = dimer.getConverged();
    out.wall_clock_limit =
        dimer.getRelaxationTerminationReason() ==
        atmd::DimerRelaxationTerminationReason::WallClockLimit;
    out.force = dimer.getFinalForceNormForConvergence();
    out.curvature = dimer.getFinalCurvature();
    out.positions = dimer.getFinalCoordOfMidPoint();
    out.gradient = dimer.getFinalGradientAtMidPoint();
    out.energy = dimer.getFinalEnergy() + e0;
    // Admit rows after the lease restore. A repeated geometry rewrites
    // a prefix row, and restoring the active posterior then aborts.
    restore_model.restore();
    const auto training_revision_before = session.trainingRevision();
    for (const StagedDimerObservation& staged: staged_rows) {
        session.appendObservation(staged.positions, staged.energy,
                                  staged.gradient,
                                  ObservationRetention::AlreadyRecorded,
                                  optim::SecantAccounting::AlreadyCounted);
    }
    if (session.trainingRevision() != training_revision_before)
        session.conditionGPOnTrainingData();
    return out;
}

OCINEBResult runOCINEBRefined(NEBOracle oracle, const Eigen::VectorXd& initial,
                              const Eigen::VectorXd& final_state, int n_images,
                              GPNEBConfig neb_config,
                              const OCINEBConfig& oci_config,
                              ActiveLearningSession& session)
{
    detail::ScopedOracleNoiseSync oracle_noise_sync_scope(
        neb_config.oracle_noise_sync);
    const int max_refinements = std::max(0, neb_config.band_refinement_max);

    // Give the first (coarsest) attempt a wall budget so a band that grinds
    // without converging at the requested resolution yields to refinement
    // instead of consuming the whole cell. 17_claisen is the case: it does not
    // converge at 8 images in any budget but converges at 16, and each coarse
    // outer is expensive, so the yield must be wall-based, not outer-count
    // based.
    const double saved_attempt_wall = neb_config.attempt_wall_seconds;
    if (max_refinements > 0 && neb_config.first_attempt_wall_seconds > 0.0) {
        neb_config.attempt_wall_seconds =
            (saved_attempt_wall > 0.0)
                ? std::min(saved_attempt_wall,
                           neb_config.first_attempt_wall_seconds)
                : neb_config.first_attempt_wall_seconds;
    }

    OCINEBResult result = runOCINEB(oracle, initial, final_state, n_images,
                                    neb_config, oci_config, session);
    neb_config.attempt_wall_seconds = saved_attempt_wall;

    const double band_scale = neb_config.band_certificate_force_scale;
    int active_n_images = n_images;
    for (int refinement = 0; refinement < max_refinements; ++refinement) {
        if (result.neb_result.stop_reason == GPNEBStopReason::WallClockLimit)
            break;
        const bool converged = result.dimer_ran ? result.dimer_converged
                                                : result.neb_result.converged;
        // band_scale > 0 keeps the measured tier; a non-positive scale
        // selects the derived chord-discretization certificate, which has no
        // free constant beyond the band's own convergence tolerance.
        const bool discretization_holds =
            result.neb_result.path == nullptr ||
            (band_scale > 0.0
                 ? detail::bandPathCertificateHolds(*result.neb_result.path,
                                                    band_scale)
                 : detail::bandDiscretizationCertificateHolds(
                       *result.neb_result.path, neb_config.conv_tol,
                       neb_config.band_leak_bound));
        // The climbing image must top every segment midpoint on the
        // surrogate; a ridge hidden between two images fails here, and
        // h-refinement at the ridge is its remedy. The chord-discretization
        // report (leak, residual) is recorded for the verdict but drives a
        // refinement pass only when the caller bounds the leak or selected
        // the measured band tier: a pass costs a coarse search over again
        // (04_ch3o: 62 calls to the converged climbing image, then 137
        // more over four passes that left the band under-resolved).
        bool midpoint_holds = true;
        double midpoint_excess = 0.0;
        double midpoint_raw_excess = 0.0;
        int midpoint_segment = -1;
        Eigen::VectorXd midpoint_worst_position;
        if (neb_config.band_midpoint_certificate && result.neb_result.path) {
            int midpoint_calls = 0;
            const auto mid = certifyBandMidpointsMeasured(
                session, *result.neb_result.path, neb_config.conv_tol, oracle,
                result.neb_result.path->numImages() - 1, &midpoint_calls);
            result.neb_result.oracle_calls += midpoint_calls;
            result.neb_result.oracle_calls_outer += midpoint_calls;
            midpoint_holds = mid.evaluated && mid.holds;
            midpoint_excess = mid.excess;
            midpoint_raw_excess = mid.raw_excess;
            midpoint_segment = mid.worst_segment;
            midpoint_worst_position = mid.measured_position.size() > 0
                                          ? mid.measured_position
                                          : mid.worst_position;
        }
        const bool refine_for_discretization =
            !discretization_holds &&
            (band_scale > 0.0 || neb_config.band_leak_bound);
        std::cout << "[ocineb] attempt " << (refinement + 1)
                  << " converged=" << (converged ? 1 : 0) << " status="
                  << static_cast<int>(result.neb_result.convergence_status)
                  << " midpoint=" << (midpoint_holds ? 1 : 0)
                  << " midpoint_excess=" << midpoint_excess
                  << " midpoint_raw=" << midpoint_raw_excess
                  << " midpoint_segment=" << midpoint_segment
                  << " discretization=" << (discretization_holds ? 1 : 0)
                  << " refine_for_discretization="
                  << (refine_for_discretization ? 1 : 0)
                  << " calls=" << result.neb_result.oracle_calls << std::endl;
        if (converged && midpoint_holds && !refine_for_discretization) break;

        // Local h-refinement at the ridge when a coarse band exists (the
        // certificate reads the two climbing-image neighbours, so those two
        // segments are halved and the spacing is held); a whole-band
        // doubling only when there is no band to refine.
        bool local_refined = false;
        // Refinement changes the image neighborhoods, while the fitted GP
        // and every measured row belong to the same session. GPNEB resets
        // per-image models when it installs the refined path size.
        // Warm-start the refined band from the converged coarse band: the
        // polyline is resampled at the doubled image count with new images
        // placed in proportion to the coarse rest lengths (the chord-leak
        // equidistribution measured on the coarse band), so the refinement
        // starts where its parent ended instead of from a fresh
        // interpolation that must be relaxed again over a training set of
        // hundreds of rows (elbBKH 03_hcn: 45 calls coarse, then 700 rows
        // and the hour on the re-interpolated refinement).
        // A measured midpoint above the climbing image is a true-surface
        // point the band's discretisation missed: by the mountain-pass
        // argument the pass lies in that segment. The point becomes an
        // image of the restarted band, which then climbs from it, instead
        // of a resample by rest lengths that spreads the images along the
        // same chord and can miss the segment again (dacp2: the same
        // midpoint measured 0.9 eV above the climbing image four times).
        if (!midpoint_holds && midpoint_segment >= 0 &&
            result.neb_result.path &&
            result.neb_result.path->numImages() >= 3 &&
            midpoint_worst_position.size() ==
                result.neb_result.path->image(0).positions.size()) {
            const NEBPath& coarse = *result.neb_result.path;
            const int n = coarse.numImages();
            const Eigen::Index dof = midpoint_worst_position.size();
            EigenMatrix refined(n + 1, dof);
            int row = 0;
            for (int k = 0; k < n; ++k) {
                refined.row(row++) = coarse.image(k).positions.transpose();
                if (k == midpoint_segment)
                    refined.row(row++) = midpoint_worst_position.transpose();
            }
            if (row == n + 1) {
                neb_config.initial_path = refined;
                neb_config.has_initial_path = true;
                neb_config.initial_rest_lengths.clear();
                active_n_images = n - 1;
                local_refined = true;
                std::cout << "[ocineb] midpoint of segment " << midpoint_segment
                          << " inserted as an image; the band restarts from "
                          << n + 1 << " images" << std::endl;
            }
        }
        if (!local_refined && result.neb_result.path &&
            result.neb_result.path->numImages() >= 3) {
            const NEBPath& coarse = *result.neb_result.path;
            // Where the band needs images is where the chord leak is
            // measured: the equidistribution of the leak over the converged
            // band gives the segment rest lengths, and the image count grows
            // by the O(h^2) law so that the measured leak at the ridge comes
            // down to the tolerance in one step (at most a tripling).
            const auto leak_report =
                detail::bandDiscretizationCertificateReport(
                    coarse, neb_config.conv_tol, neb_config.band_leak_bound);
            const double ratio =
                (neb_config.band_leak_bound &&
                 std::isfinite(leak_report.leak_max) &&
                 neb_config.conv_tol > 0.0)
                    ? leak_report.leak_max / neb_config.conv_tol
                    : 1.0;
            const double factor =
                std::clamp(std::sqrt(std::max(ratio, 1.0)), 1.0, 3.0);
            const int n_interior = coarse.numImages() - 2;
            const int n_new_interior = std::max(
                n_interior + 2, static_cast<int>(std::ceil(
                                    static_cast<double>(n_interior) * factor)));
            const std::vector<double> rest =
                detail::chordLeakSpringRestLengths(coarse, neb_config.conv_tol);
            const EigenMatrix refined = detail::resamplePathByRestLengths(
                coarse, n_new_interior + 2, rest);
            if (refined.rows() == n_new_interior + 2) {
                neb_config.initial_path = refined;
                neb_config.has_initial_path = true;
                std::vector<double> chord(
                    static_cast<std::size_t>(n_new_interior + 1));
                bool lengths_ok = true;
                for (int k = 0; k + 1 < refined.rows(); ++k) {
                    // Same chord resamplePathByRestLengths steps along.
                    const double length =
                        bandChordDisplacement(coarse,
                                              refined.row(k).transpose(),
                                              refined.row(k + 1).transpose())
                            .norm();
                    if (!(length > 0.0) || !std::isfinite(length))
                        lengths_ok = false;
                    chord[static_cast<std::size_t>(k)] = length;
                }
                neb_config.initial_rest_lengths =
                    (neb_config.hold_refined_spacing && lengths_ok)
                        ? std::move(chord)
                        : std::vector<double>{};
                active_n_images = n_new_interior;
                local_refined = true;
            }
        }
        if (!local_refined) active_n_images *= 2;
        session.ensureSingletonForGlobal();
        struct CoarseCounts {
            int oracle_calls, endpoints, initial, outer, validation;
            int outer_iterations, refits, refreshes, dimer_calls, refinements;
        } coarse{result.neb_result.oracle_calls,
                 result.neb_result.oracle_calls_endpoints,
                 result.neb_result.oracle_calls_initial,
                 result.neb_result.oracle_calls_outer,
                 result.neb_result.oracle_calls_validation,
                 result.neb_result.outer_iterations,
                 result.neb_result.hyperparameter_refits,
                 result.neb_result.fixed_theta_refreshes,
                 result.dimer_oracle_calls,
                 result.refinements};
        result = runOCINEB(oracle, initial, final_state, active_n_images,
                           neb_config, oci_config, session);
        // The coarse attempt's oracle calls and iterations are part of
        // this search: fold them into the refined result so the ledger
        // reports them as band work rather than as an unexplained
        // remainder.
        result.neb_result.oracle_calls += coarse.oracle_calls;
        result.neb_result.oracle_calls_endpoints += coarse.endpoints;
        result.neb_result.oracle_calls_initial += coarse.initial;
        result.neb_result.oracle_calls_outer += coarse.outer;
        result.neb_result.oracle_calls_validation += coarse.validation;
        result.neb_result.outer_iterations += coarse.outer_iterations;
        result.neb_result.hyperparameter_refits += coarse.refits;
        result.neb_result.fixed_theta_refreshes += coarse.refreshes;
        result.dimer_oracle_calls += coarse.dimer_calls;
        result.refinements = coarse.refinements + 1;
    }

    if (result.neb_result.stop_reason == GPNEBStopReason::WallClockLimit)
        return result;
    certifyOCINEBResult(result, oracle, initial, final_state, active_n_images,
                        neb_config, oci_config, session);
    if (result.neb_result.stop_reason == GPNEBStopReason::WallClockLimit)
        return result;
    const bool claims =
        result.dimer_ran ? result.dimer_converged : result.neb_result.converged;
    // A deferred force stop belongs to the saddle. Another true stencil
    // here is the band measurement the hand-off just declined.
    if (neb_config.force_stop_certificate && claims && result.neb_result.path &&
        !result.neb_result.index_refused && !result.neb_result.index_checked &&
        !result.neb_result.force_stop_hand_off) {
        const int image = result.neb_result.max_energy_image;
        NEBPath& path = *result.neb_result.path;
        if (image > 0 && image < path.numImages() - 1) {
            const double move = neb_config.lbfgs_max_move > 0.0
                                    ? neb_config.lbfgs_max_move
                                    : neb_config.ci_stencil_step;
            const int budget =
                vibrationalIndexOuterBudget(neb_config, path.numImages());
            const auto decision = decideVibrationalIndex(
                path.image(image).positions, path.image(image).gradient,
                &session.atoms_config, &session.gp,
                path.image(image).posterior_variance,
                indexGateVarianceThreshold(session.gp.getSigma2()), move,
                gpr::optim::stencilStepOrDefault(neb_config.ci_stencil_step),
                &oracle, &neb_config.batch_oracle,
                neb_config.oracle_batch_chunk, neb_config.vibrational_stencil);
            applyVibrationalIndexDecision(result.neb_result, decision, budget);
            if (result.neb_result.index_continue) {
                GPNEBConfig warm = neb_config;
                warm.has_initial_path = true;
                warm.initial_path.resize(path.numImages(),
                                         path.image(0).positions.size());
                for (int i = 0; i < path.numImages(); ++i)
                    warm.initial_path.row(i) =
                        path.image(i).positions.transpose();
                warm.initial_rest_lengths.clear();
                warm.outer_budget_per_image = false;
                warm.band_refinement_max = 0;
                warm.max_outer_iter =
                    std::max(1, budget - result.neb_result.outer_iterations);
                const int kept_calls = result.neb_result.oracle_calls;
                const int kept_endpoints =
                    result.neb_result.oracle_calls_endpoints;
                const int kept_initial = result.neb_result.oracle_calls_initial;
                const int kept_outer = result.neb_result.oracle_calls_outer;
                const int kept_validation =
                    result.neb_result.oracle_calls_validation;
                const int kept_outers = result.neb_result.outer_iterations;
                const int kept_dimer = result.dimer_oracle_calls;
                const int kept_refits = result.neb_result.hyperparameter_refits;
                const int kept_refreshes =
                    result.neb_result.fixed_theta_refreshes;
                auto resumed =
                    runOCINEB(oracle, initial, final_state, active_n_images,
                              warm, oci_config, session);
                resumed.neb_result.oracle_calls += kept_calls;
                if (kept_endpoints + kept_initial + kept_outer +
                        kept_validation ==
                    kept_calls) {
                    resumed.neb_result.oracle_calls_endpoints += kept_endpoints;
                    resumed.neb_result.oracle_calls_initial += kept_initial;
                    resumed.neb_result.oracle_calls_outer += kept_outer;
                    resumed.neb_result.oracle_calls_validation +=
                        kept_validation;
                } else {
                    resumed.neb_result.oracle_calls_outer += kept_calls;
                }
                resumed.neb_result.outer_iterations += kept_outers;
                resumed.neb_result.hyperparameter_refits += kept_refits;
                resumed.neb_result.fixed_theta_refreshes += kept_refreshes;
                resumed.dimer_oracle_calls += kept_dimer;
                resumed.neb_result.index_gate_true_calls +=
                    result.neb_result.index_gate_true_calls;
                result = std::move(resumed);
            }
            result.dimer_converged =
                result.neb_result.converged && result.dimer_ran
                    ? result.dimer_converged
                    : result.neb_result.converged;
            if (result.neb_result.index_refused) result.dimer_converged = false;
        }
    }
    return result;
}

void certifyOCINEBResult(OCINEBResult& result, NEBOracle oracle,
                         const Eigen::VectorXd& initial,
                         const Eigen::VectorXd& final_state,
                         int active_n_images, const GPNEBConfig& neb_config,
                         const OCINEBConfig& oci_config,
                         ActiveLearningSession& session)
{
    const auto markWallClockStop = [&]() {
        result.neb_result.converged = false;
        result.neb_result.convergence_status =
            GPNEBConvergenceStatus::NotConverged;
        result.neb_result.stop_reason = GPNEBStopReason::WallClockLimit;
        result.dimer_converged = false;
    };
    if (gpr::collectiveWallClockLimitReached(neb_config.wall_clock_limit)) {
        markWallClockStop();
        return;
    }
    const double band_scale = neb_config.band_certificate_force_scale;
    // Index-1 certificate on the converged climbing image. A stationary
    // point of any index is a fixed point of the CI-NEB force, so the band
    // certificate alone accepts higher-index saddles; measure the two
    // lowest curvatures on the oracle and, on failure, warm-start the band
    // with the image displaced along the offending mode. Each attempt can
    // remove at most one negative direction, so 3N attempts bound the loop.
    auto record_band_certificate = [&]() {
        if (!result.neb_result.path) return;
        const auto report = detail::bandDiscretizationCertificateReport(
            *result.neb_result.path, neb_config.conv_tol,
            neb_config.band_leak_bound);
        result.band_certificate_evaluated = report.evaluated;
        result.band_certificate_holds =
            band_scale > 0.0 ? detail::bandPathCertificateHolds(
                                   *result.neb_result.path, band_scale)
                             : report.holds;
        result.band_certificate_leak = report.leak_max;
        result.band_certificate_residual = report.residual_max;
        result.band_midpoint_evaluated = false;
        result.band_midpoint_holds = false;
        result.band_midpoint_excess = 0.0;
        result.band_midpoint_segment = -1;
        if (!neb_config.band_midpoint_certificate) return;
        int midpoint_calls = 0;
        BandMidpointCertificate mid;
        try {
            mid = certifyBandMidpointsMeasured(
                session, *result.neb_result.path, neb_config.conv_tol, oracle,
                result.neb_result.path->numImages() - 1, &midpoint_calls);
        } catch (const OracleSessionRestartRequested&) {
            throw;
        } catch (const gpr::WallClockLimitReached&) {
            markWallClockStop();
            return;
        } catch (const std::exception& error) {
            // A refused midpoint leaves the certificate unevaluated.
            std::cout << "[ocineb] band midpoint certificate refused by the "
                         "oracle: "
                      << error.what() << std::endl;
        }
        result.neb_result.oracle_calls += midpoint_calls;
        result.neb_result.oracle_calls_outer += midpoint_calls;
        result.band_midpoint_evaluated = mid.evaluated;
        result.band_midpoint_holds = mid.holds;
        result.band_midpoint_excess = mid.excess;
        result.band_midpoint_segment = mid.worst_segment;
    };
    record_band_certificate();
    if (result.neb_result.stop_reason == GPNEBStopReason::WallClockLimit)
        return;
    if (neb_config.ci_index_certificate && neb_config.climbing_image) {
        const int max_attempts = std::max(1, 3 * neb_config.n_atoms);
        int certificate_calls = 0;
        Eigen::VectorXd previous_escape;
        auto publish_climbing_saddle = [&](const NEBPath& band,
                                           int image_index) {
            if (image_index <= 0 || image_index >= band.numImages() - 1) return;
            const auto& saddle = band.image(image_index);
            const auto& reactant = band.image(0);
            const auto& product = band.image(band.numImages() - 1);
            if (saddle.evaluated && std::isfinite(saddle.energy) &&
                std::isfinite(reactant.energy) &&
                std::isfinite(product.energy)) {
                if (!std::isfinite(result.neb_result.ci_barrier_energy)) {
                    result.neb_result.ci_barrier_energy =
                        result.neb_result.barrier_energy;
                    result.neb_result.ci_reverse_barrier_energy =
                        result.neb_result.reverse_barrier_energy;
                }
                result.neb_result.barrier_energy =
                    saddle.energy - reactant.energy;
                result.neb_result.reverse_barrier_energy =
                    saddle.energy - product.energy;
                result.barrier_energy = result.neb_result.barrier_energy;
            }
            result.ci_final_position = saddle.positions;
            result.neb_result.max_energy_image = image_index;
        };
        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            // A Hessian index is local to the stationary image. Band
            // resolution cannot withhold the measurements that identify an
            // invalid stationary point and supply its escape direction.
            const bool converged = result.dimer_ran
                                       ? result.dimer_converged
                                       : result.neb_result.converged;
            if (!converged || !result.neb_result.path) break;
            NEBPath& path = *result.neb_result.path;
            const int ci = result.neb_result.max_energy_image;
            if (ci <= 0 || ci >= path.numImages() - 1) break;
            auto& image = path.image(ci);
            if (!image.evaluated ||
                image.gradient.size() != image.positions.size())
                break;
            ClimbingImageIndexCertificate cert;
            try {
                cert = certifyClimbingImageIndex(
                    oracle, session, image.positions, image.energy,
                    image.gradient,
                    gpr::optim::stencilStepOrDefault(
                        neb_config.ci_stencil_step),
                    neb_config.lbfgs_max_move, neb_config.conv_tol,
                    &neb_config.batch_oracle, neb_config.oracle_batch_chunk);
            } catch (const OracleSessionRestartRequested&) {
                throw;
            } catch (const gpr::WallClockLimitReached&) {
                result.ci_index_oracle_calls = certificate_calls;
                markWallClockStop();
                return;
            } catch (const std::exception& error) {
                // A refused stencil leaves the index unmeasured; the
                // image is not certified.
                std::cout << "[ocineb] index certificate refused by the "
                             "oracle: "
                          << error.what() << std::endl;
                result.ci_index_evaluated = false;
                result.ci_index_certified = false;
                result.ci_index_attempts = attempt + 1;
                break;
            }
            gpr::PhaseTimers::notePeak("after_certificate");
            certificate_calls += cert.oracle_calls;
            result.ci_index_evaluated = cert.evaluated;
            result.ci_index_certified = cert.certified;
            result.ci_index_attempts = attempt + 1;
            // Certificate calls plus the calls of every earlier attempt: the
            // driver's ledger records them (recordPolish) next to the final
            // run's own breakdown, so the provider count reconciles.
            result.ci_index_oracle_calls = certificate_calls;
            result.ci_index_curvature1 = cert.oracle_curvature1;
            result.ci_index_curvature2 = cert.oracle_curvature2;
            result.ci_index_verified = cert.verified;
            result.ci_index_residual1 = cert.residual1;
            result.ci_index_residual2 = cert.residual2;
            if (auto* tracker = gpr::track::activeRun()) {
                // The oracle's verdict on the climbing image's index: the
                // two lowest curvatures with the resolution of the
                // measurement, the modes, and the point that was probed.
                gpr::track::JsonRecord record;
                record.add("attempt", static_cast<long>(attempt + 1))
                    .add("evaluated", cert.evaluated)
                    .add("verified", cert.verified)
                    .add("certified", cert.certified)
                    .add("reason", cert.reason)
                    .add("oracle_calls", static_cast<long>(cert.oracle_calls))
                    .add("rounds", static_cast<long>(cert.rounds))
                    .add("surrogate_lambda1", cert.surrogate_lambda1)
                    .add("surrogate_lambda2", cert.surrogate_lambda2)
                    .add("oracle_curvature1", cert.oracle_curvature1)
                    .add("oracle_curvature2", cert.oracle_curvature2)
                    .add("residual1", cert.residual1)
                    .add("residual2", cert.residual2)
                    .add("energy", image.energy)
                    .add("positions", image.positions)
                    .add("gradient", image.gradient)
                    .add("mode1", cert.mode1)
                    .add("mode2", cert.mode2);
                tracker->appendRecord("certificate/index", record);
                const long step = static_cast<long>(attempt + 1);
                tracker->logMetric("certificate.oracle_curvature1",
                                   cert.oracle_curvature1, step);
                tracker->logMetric("certificate.oracle_curvature2",
                                   cert.oracle_curvature2, step);
                tracker->logMetric("certificate.surrogate_lambda1",
                                   cert.surrogate_lambda1, step);
                tracker->logMetric("certificate.surrogate_lambda2",
                                   cert.surrogate_lambda2, step);
                tracker->logMetric("certificate.residual1", cert.residual1,
                                   step);
                tracker->logMetric("certificate.residual2", cert.residual2,
                                   step);
                tracker->logMetric("certificate.oracle_calls",
                                   static_cast<double>(cert.oracle_calls),
                                   step);
                tracker->logMetric("certificate.certified",
                                   cert.certified ? 1.0 : 0.0, step);
                tracker->logMetric("certificate.verified",
                                   cert.verified ? 1.0 : 0.0, step);
                tracker->flush();
            }
            if (!cert.evaluated || !cert.verified || cert.certified) break;
            if (std::isfinite(cert.polish_force_target)) {
                // The point's index is two but the stationary point's is
                // undetermined: converge the image to the certificate's
                // force target on the surrogate and certify again.
                SaddlePolishResult polished;
                try {
                    polished = polishSaddleOnSurrogate(
                        oracle, session, image.positions, image.energy,
                        image.gradient, cert.polish_force_target,
                        std::max(1, neb_config.n_atoms),
                        neb_config.lbfgs_max_move,
                        gpr::optim::stencilStepOrDefault(
                            neb_config.ci_stencil_step));
                } catch (const OracleSessionRestartRequested&) {
                    throw;
                } catch (const gpr::WallClockLimitReached&) {
                    result.ci_index_oracle_calls = certificate_calls;
                    markWallClockStop();
                    return;
                } catch (const std::exception& error) {
                    std::cout << "[ocineb] index certificate polish refused "
                                 "by the oracle: "
                              << error.what() << std::endl;
                    break;
                }
                certificate_calls += polished.oracle_calls;
                std::cout << "[ocineb] index certificate polish: force "
                          << polished.initial_max_atom_force << " -> "
                          << polished.final_max_atom_force << " (target "
                          << cert.polish_force_target << ") in "
                          << polished.steps << " steps, "
                          << polished.oracle_calls << " calls" << std::endl;
                if (polished.steps == 0 || !std::isfinite(polished.energy) ||
                    polished.positions.size() != image.positions.size() ||
                    !polished.positions.allFinite() ||
                    polished.gradient.size() != image.positions.size() ||
                    !polished.gradient.allFinite())
                    break;
                image.positions = polished.positions;
                image.energy = polished.energy;
                image.gradient = polished.gradient;
                image.evaluated = true;
                path.computeNEBForces();
                publish_climbing_saddle(path, ci);
                continue;
            }
            if (cert.displaced_positions.size() != image.positions.size())
                break;
            // A higher-index point can descend along another unstable mode;
            // a minimum requires an uphill escape. The dimer uses the shared
            // measured rows and the lowest mode, and its result undergoes
            // the same independent index certificate. A failed recovery or
            // midpoint certificate restarts the band from the measured seed.
            const double e_refused = image.energy;
            double e_d = std::numeric_limits<double>::quiet_NaN();
            Eigen::VectorXd g_d;
            ++certificate_calls;
            try {
                std::tie(e_d, g_d) = detail::evaluateOieOraclePosition(
                    cert.displaced_positions, oracle);
            } catch (const OracleSessionRestartRequested&) {
                throw;
            } catch (const gpr::WallClockLimitReached&) {
                result.ci_index_oracle_calls = certificate_calls;
                markWallClockStop();
                return;
            } catch (const std::exception& error) {
                // The escape geometry was refused: the certificate stays
                // failed and the band keeps its measured climbing image.
                std::cout << "[ocineb] index escape refused by the oracle: "
                          << error.what() << std::endl;
                break;
            }
            if (!std::isfinite(e_d) || g_d.size() != image.positions.size() ||
                !g_d.allFinite() ||
                cert.displaced_positions.size() != image.positions.size() ||
                !cert.displaced_positions.allFinite())
                break;
            session.appendObservation(cert.displaced_positions, e_d, g_d);
            image.positions = cert.displaced_positions;
            image.energy = e_d;
            image.gradient = g_d;
            image.evaluated = true;
            path.computeNEBForces();
            publish_climbing_saddle(path, ci);
            const Eigen::VectorXd escape_mode =
                cert.mode1.size() == image.positions.size()
                    ? cert.mode1
                    : path.tangentAt(ci);
            IndexEscapeResult esc;
            try {
                esc = runIndexEscapeGpDimer(
                    oci_config, neb_config, session, oracle,
                    cert.displaced_positions, e_d, g_d, escape_mode,
                    cert.escapeEnergyCeiling(e_refused));
            } catch (const OracleSessionRestartRequested&) {
                throw;
            } catch (const std::runtime_error& error) {
                // The escape dimer stopped on oracle failures: the escape
                // is unconverged and the certificate stays failed.
                std::cout << "[ocineb] index escape dimer stopped by oracle "
                             "failures: "
                          << error.what() << std::endl;
            }
            certificate_calls += esc.oracle_calls;
            std::cout << "[ocineb] index escape (gprd): converged="
                      << (esc.converged ? 1 : 0) << " force=" << esc.force
                      << " curvature=" << esc.curvature
                      << " phases=" << esc.phases
                      << " calls=" << esc.oracle_calls
                      << " energy=" << esc.energy << std::endl;
            if (esc.wall_clock_limit) {
                result.ci_index_oracle_calls = certificate_calls;
                markWallClockStop();
                return;
            }
            if (esc.converged &&
                esc.positions.size() == image.positions.size() &&
                esc.positions.allFinite() &&
                esc.gradient.size() == image.positions.size() &&
                esc.gradient.allFinite() && std::isfinite(esc.energy)) {
                // An escape that converges where the previous one did has
                // no other saddle to offer: the refused point is where the
                // dimer's own certificate stands, and another attempt buys
                // the same stencil again (12_ethane: eleven rounds at one
                // point until the wall).
                if (previous_escape.size() == esc.positions.size() &&
                    (esc.positions - previous_escape).norm() <=
                        1e-8 * (1.0 + previous_escape.norm())) {
                    std::cout << "[ocineb] index escape returned to its "
                                 "previous point; no further attempt."
                              << std::endl;
                    break;
                }
                previous_escape = esc.positions;
                image.positions = esc.positions;
                image.energy = esc.energy;
                image.gradient = esc.gradient;
                image.evaluated = true;
                path.computeNEBForces();
                publish_climbing_saddle(path, ci);
                record_band_certificate();
                if (!result.band_midpoint_evaluated ||
                    result.band_midpoint_holds)
                    continue;
                std::cout << "[ocineb] index escape: band midpoint "
                             "certificate fails around the dimer saddle "
                             "(excess="
                          << result.band_midpoint_excess
                          << " segment=" << result.band_midpoint_segment
                          << "); relaxing the band from it" << std::endl;
            }
            // Warm start from the converged band with the climbing image
            // moved off the higher-index point (as far as the dimer got).
            GPNEBConfig warm = neb_config;
            warm.has_initial_path = true;
            warm.initial_path.resize(path.numImages(), image.positions.size());
            for (int i = 0; i < path.numImages(); ++i)
                warm.initial_path.row(i) = path.image(i).positions.transpose();
            certificate_calls += result.neb_result.oracle_calls;
            certificate_calls += result.dimer_oracle_calls;
            result = runOCINEB(oracle, initial, final_state, active_n_images,
                               warm, oci_config, session);
            result.ci_index_evaluated = cert.evaluated;
            result.ci_index_certified = false;
            result.ci_index_attempts = attempt + 1;
            result.ci_index_oracle_calls = certificate_calls;
            result.ci_index_curvature1 = cert.oracle_curvature1;
            result.ci_index_curvature2 = cert.oracle_curvature2;
            result.ci_index_verified = cert.verified;
            result.ci_index_residual1 = cert.residual1;
            result.ci_index_residual2 = cert.residual2;
        }
        result.ci_index_oracle_calls = certificate_calls;
    }
    record_band_certificate();
    const bool index_required =
        neb_config.ci_index_certificate && neb_config.climbing_image;
    const bool index_holds = !index_required || (result.ci_index_evaluated &&
                                                 result.ci_index_verified &&
                                                 result.ci_index_certified);
    const bool discretization_required =
        band_scale > 0.0 || neb_config.band_leak_bound;
    const bool discretization_holds = !discretization_required ||
                                      !result.band_certificate_evaluated ||
                                      result.band_certificate_holds;
    const bool midpoint_holds =
        !neb_config.band_midpoint_certificate ||
        (result.band_midpoint_evaluated && result.band_midpoint_holds);
    if (!index_holds || !discretization_holds || !midpoint_holds) {
        result.neb_result.withdrawConvergence();
        result.dimer_converged = false;
    }
}

int reduceOracleProviderCalls(int local_calls)
{
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        if (nprocs > 1) {
            int global_calls = 0;
            MPI_Allreduce(&local_calls, &global_calls, 1, MPI_INT, MPI_SUM,
                          MPI_COMM_WORLD);
            return global_calls;
        }
    }
#endif
    return local_calls;
}

}  // namespace neb
}  // namespace gpr
