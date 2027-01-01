// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * AtomicDimer.h
 *
 *  Created on: 23 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_GPR_H_
#define GPR_GPR_H_

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iosfwd>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../data_types/Field.h"
#include "../managers/io/LogManager.h"
#include "../structures/Structures.h"
#include "auxiliary/ProblemSetUp.h"
#include "covariance_functions/ConstantCF.h"
#include "covariance_functions/SexpatCF.h"
#include "gpr/Enums.h"
#include "gpr/PublicLayout.h"
#include "gpr/policy/TrainingPolicy.h"
#include "ml/GaussianProcessRegression.h"
#include "ml/ScaleFreeTrustRegion.h"
#include "ml/TrustRadius.h"
#include "neb/ObservationArchive.h"
#include "neb/RgSellaSaddle.h"
#include "neb/RgsaddleClient.h"
#include "optimization/CoordinateResolution.h"
#include "optimization/RgminStep.h"
#include "optimization/SecantCurvature.h"
#include "optimization/StencilIndex.h"
#include "optimization/VibrationalStencil.h"
#include "potentials/PotentialWrapper.h"

namespace readcon_db {
class Corpus;
}

namespace gpr {
namespace tests {
class AtomicDimerTest;
class MeasuredRefinementTerminalTest;
class PolicyCacheTest;
}  // namespace tests
}  // namespace gpr

namespace atmd {

[[nodiscard]] bool shouldLogDimerFinalState(gpr::Index_t debug_level) noexcept;

/// One-line paper-campaign fields. Independent of debug_level so
/// run_one.sh can parse saddle energy and convergence on every cell.
void writeDimerCampaignSummary(std::ostream& os, double energy, bool converged,
                               double energy_zero = 0.0);

enum class HssvdModeSelectionPolicy : std::uint8_t {
    LowestCurvature = 0,
    ReferenceConnectedNegative = 1,
};

/// Select an HS-SVD eigenmode. Reference-connected selection follows the
/// negative-curvature mode with greatest overlap to the supplied mode; when
/// no negative mode exists it returns the lowest-curvature mode.
[[nodiscard]] Eigen::Index selectHssvdModeIndex(
    const Eigen::VectorXd& eigenvalues, const Eigen::MatrixXd& eigenvectors,
    const Eigen::VectorXd& reference, HssvdModeSelectionPolicy policy) noexcept;

/// Reference-connected OCI mode tracking uses the immutable path axis at each
/// rotation phase. Other dimer policies continue from the current orientation.
[[nodiscard]] const gpr::Coord& selectHssvdModeReference(
    const gpr::Coord& initial_reference, const gpr::Coord& current_orientation,
    HssvdModeSelectionPolicy policy, bool preserve_initial_reference) noexcept;

/// Nonpositive phase limits leave termination to the dimer's convergence,
/// cycle, curvature, trust, and alignment certificates. Positive limits are
/// explicit caller budgets.
[[nodiscard]] inline bool dimerPhaseBudgetAllows(gpr::Index_t phase,
                                                 gpr::Index_t limit) noexcept
{
    return limit <= 0 || phase < limit;
}

/// A search that is not a burst stops once this many consecutive probes added
/// no distinct observation: the structural image-1 recovery has had many
/// chances, and the outer loop would otherwise repeat the same rejected
/// observation until the caller kills it.
inline constexpr gpr::Index_t kMaxStalledDegenerateProbes = 30;

[[nodiscard]] inline bool dimerSearchStalled(
    gpr::Index_t consecutive_degenerate_probes) noexcept
{
    return consecutive_degenerate_probes >= kMaxStalledDegenerateProbes;
}

/// Kind of repeated-state terminal certificate for condition-driven dimer
/// inner relaxation. No iteration count or fitted tolerance is involved:
/// the map either returns to the current geometry (period-one) or to the
/// preceding geometry (period-two) at coordinate resolution.
enum class DimerRelaxationCycleKind : std::uint8_t {
    None = 0,
    PeriodOne = 1,
    PeriodTwo = 2,
};

/// Decision produced by ~certifyDimerRelaxationCycle~. When ~terminate~ is
/// true the inner relaxation must stop and expose the retained geometry to
/// the outer oracle/refit loop via the stored stop point.
struct DimerRelaxationCycleCertificate {
    bool terminate = false;
    DimerRelaxationCycleKind kind = DimerRelaxationCycleKind::None;
    /// True: retain the current geometry. False (period-two only): retain
    /// the preceding cycle member, which coincides with the proposal.
    bool retain_current = true;
};

/// Numerical geometry identity for cycle detection and measured-force rescue.
[[nodiscard]] inline bool dimerGeometriesCoincide(const gpr::Coord& a,
                                                  const gpr::Coord& b) noexcept
{
    return gpr::optim::coordinatesCoincideAtRoundoff(a, b);
}

/// A final-stencil refusal repeats a complete index-zero expansion when it
/// lies within one dimer separation of that expansion's midpoint and its own
/// measured curvature is not resolvably negative: the forward differences of
/// both carry that much truncation, so a new expansion measures the same
/// Hessian.
[[nodiscard]] inline bool refusalRepeatsIndexZeroExpansion(
    const gpr::Coord& midpoint, const gpr::Coord& expansion_midpoint,
    double curvature, double curvature_resolution, double separation) noexcept
{
    return midpoint.size() > 0 &&
           expansion_midpoint.rows() == midpoint.rows() &&
           expansion_midpoint.cols() == midpoint.cols() &&
           std::isfinite(curvature) && std::isfinite(curvature_resolution) &&
           curvature >= -std::abs(curvature_resolution) &&
           std::isfinite(separation) && separation > 0.0 &&
           (midpoint - expansion_midpoint).norm() < separation;
}

/// Terminal certificate for a condition-driven dimer relaxation step.
/// ~proposed~ is the map image of ~current~. ~preceding~ is the geometry
/// accepted on the previous inner step (null/empty on the first step).
/// ~force_*~ are surrogate force scales (max abs component) used only to
/// choose the lower-force member of a period-two cycle; ties keep current.
[[nodiscard]] inline DimerRelaxationCycleCertificate
certifyDimerRelaxationCycle(const gpr::Coord& current,
                            const gpr::Coord& proposed,
                            const gpr::Coord* preceding, double force_current,
                            double force_preceding) noexcept
{
    DimerRelaxationCycleCertificate cert;
    if (dimerGeometriesCoincide(proposed, current)) {
        cert.terminate = true;
        cert.kind = DimerRelaxationCycleKind::PeriodOne;
        cert.retain_current = true;
        return cert;
    }
    if (preceding != nullptr && preceding->size() != 0 &&
        dimerGeometriesCoincide(proposed, *preceding)) {
        cert.terminate = true;
        cert.kind = DimerRelaxationCycleKind::PeriodTwo;
        // Strict < keeps the current member on equal force (stable choice).
        cert.retain_current = !(force_preceding < force_current);
        return cert;
    }
    return cert;
}

/// The surrogate trust-region step repeated. Its displacement and curvature
/// agree to the HS-SVD singular-value cutoff (``sqrt(eps)``), so another
/// inner iteration applies the same proposal. The geometry need not yet
/// coincide: a limited step can translate for several iterations before a
/// coordinate cycle closes, and each of those iterations rebuilds the same
/// posterior.
[[nodiscard]] inline bool repeatedProjectedTrustStep(
    const gpr::Coord& step, double curvature, const gpr::Coord& previous_step,
    double previous_curvature) noexcept
{
    if (step.rows() != previous_step.rows() ||
        step.cols() != previous_step.cols() || step.size() == 0 ||
        !step.allFinite() || !previous_step.allFinite() ||
        !std::isfinite(curvature) || !std::isfinite(previous_curvature))
        return false;
    const double step_norm = step.norm();
    const double previous_norm = previous_step.norm();
    if (!(step_norm > 0.0) || !(previous_norm > 0.0)) return false;
    // The same cutoff the stable basis uses to separate singular values.
    // A step inside it is not a new direction of that basis.
    const double cutoff = std::sqrt(std::numeric_limits<double>::epsilon());
    const double scale =
        std::max({1.0, step_norm, previous_norm, std::abs(curvature),
                  std::abs(previous_curvature)});
    return std::abs(curvature - previous_curvature) <= cutoff * scale &&
           (step - previous_step).norm() <= cutoff * scale;
}

/// A point of the surrogate walk with the mode followed there.
struct DimerWalkPoint {
    gpr::Coord positions;
    gpr::Coord orientation;
    double force = std::numeric_limits<double>::infinity();
    double curvature = std::numeric_limits<double>::quiet_NaN();
};

/// Finds a surrogate walk that circulates.
///
/// A fixed surrogate can hold the walk for ever. Where a further curvature
/// passes through zero, the walk follows another mode on each side, and the
/// steps of both sides lead back to that surface. Every geometry and every
/// step is new there, so the two certificates above do not hold. Levitt and
/// Ortner describe such cycles of saddle searches (SIAM J. Numer. Anal. 55,
/// 2204-2227, 2017).
///
/// The second half of the walk is judged after 128, 256, 512, ... steps. It
/// led nowhere when its path is many times the distance between its ends and
/// its last quarter found no lower force than the quarter before. A walk that
/// goes somewhere covers hardly more path than distance, and a walk that
/// converges lowers the force. The path of a bounded walk outgrows every
/// distance, so a cycle is found whatever its period is.
class DimerWalkRecurrence {
public:
    /// Steps of the first half that is judged.
    static constexpr gpr::Index_t kShortestHalf = 64;
    /// Path of a half that led nowhere, in distances between its ends.
    static constexpr double kPathPerDistance = 16.0;
    /// Least part of the force that a converging walk loses in a quarter.
    static constexpr double kForceDecrease = 0.01;

    /// Takes the point the walk has reached. True when the walk circulates;
    /// lowest() is then the point of the last quarter with the lowest force.
    /// A repeated call at the same positions is no step.
    [[nodiscard]] bool circulates(const gpr::Coord& positions,
                                  const gpr::Coord& orientation, double force,
                                  double curvature)
    {
        if (latest_.size() == 0) {
            latest_ = positions;
            return false;
        }
        const double step = (positions - latest_).norm();
        if (!(step > 0.0)) return false;
        latest_ = positions;
        ++steps_;
        if (steps_ > half_) {
            path_ += step;
            if (steps_ <= half_ + half_ / 2)
                earlier_force_ = std::min(earlier_force_, force);
            else if (lowest_.positions.size() == 0 || force < lowest_.force)
                lowest_ = {positions, orientation, force, curvature};
            if (steps_ < 2 * half_) return false;
            distance_ = (positions - middle_).norm();
            if (path_ >= kPathPerDistance * distance_ &&
                !(lowest_.force < (1.0 - kForceDecrease) * earlier_force_))
                return true;
            half_ = steps_;
        }
        if (steps_ == half_) {
            middle_ = positions;
            path_ = 0.0;
            earlier_force_ = std::numeric_limits<double>::infinity();
            lowest_ = {};
        }
        return false;
    }

    [[nodiscard]] const DimerWalkPoint& lowest() const noexcept
    {
        return lowest_;
    }
    /// Path of the judged half.
    [[nodiscard]] double path() const noexcept
    {
        return path_;
    }
    /// Distance between the ends of the judged half.
    [[nodiscard]] double distance() const noexcept
    {
        return distance_;
    }

private:
    gpr::Index_t steps_ = 0;
    gpr::Index_t half_ = kShortestHalf;
    gpr::Coord latest_;
    gpr::Coord middle_;
    double path_ = 0.0;
    double distance_ = 0.0;
    double earlier_force_ = std::numeric_limits<double>::infinity();
    DimerWalkPoint lowest_;
};

/// A trusted negative-curvature MMF proposal must reduce the translated-force
/// residual. Non-finite residuals terminate in every curvature regime. The
/// strict comparison supplies condition-driven terminality without an
/// iteration count or a fitted progress tolerance.
[[nodiscard]] inline bool shouldTerminateDimerRelaxationForLostProgress(
    double curvature, double current_residual,
    double proposed_residual) noexcept
{
    if (!std::isfinite(current_residual) || !std::isfinite(proposed_residual)) {
        return true;
    }
    return curvature < 0.0 && !(proposed_residual < current_residual);
}

/// A trusted negative-curvature MMF step follows a translated-force root.
/// Backtracking keeps each surrogate proposal on a strict residual descent
/// path; coordinate resolution bounds the search when no descent point exists.
[[nodiscard]] inline bool shouldBacktrackDimerRelaxationForResidualDecrease(
    double curvature, double current_residual) noexcept
{
    return curvature < 0.0 && std::isfinite(current_residual);
}

struct DimerRelaxationBacktrackResult {
    bool accepted = false;
    gpr::Coord positions;
    double residual = std::numeric_limits<double>::infinity();
    int evaluations = 0;
};

enum class DimerResidualGlobalizationAction {
    AcceptTrial,
    AcceptBacktrackedTrial,
    OracleTrustedTrial,
};

enum class DimerProposalGlobalizationAction {
    AcceptTrustedTrial,
    SearchLocalResidualDescent,
    OracleTrustedTrial,
};

/// Resolve a surrogate action against the larger of its live force signal and
/// the final convergence scale. This is the denominator of the dimensionless
/// posterior action ratio tr(Sigma_F) / max(||F||^2, tau^2).
[[nodiscard]] inline double dimerPosteriorActionForceScale(
    double current_residual, double force_tolerance) noexcept
{
    if (!(std::isfinite(current_residual) && current_residual >= 0.0) ||
        !(std::isfinite(force_tolerance) && force_tolerance > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::max(current_residual, force_tolerance);
}

/// The posterior force is resolved when its variance is below the squared
/// action scale. A non-finite variance is not resolved.
[[nodiscard]] inline bool posteriorForceResolved(double proposed_force_variance,
                                                 double action_scale) noexcept
{
    if (!(std::isfinite(proposed_force_variance) &&
          proposed_force_variance >= 0.0))
        return false;
    if (!(std::isfinite(action_scale) && action_scale > 0.0)) return false;
    return proposed_force_variance < action_scale * action_scale;
}

/// A clip onto the measured-trial radius is an oracle only while the
/// clipped point is still unresolved. A resolved clip is already inside
/// the model, so the surrogate keeps the bounded step.
[[nodiscard]] inline bool measuredRadiusClipRequestsOracle(
    bool clipped, double proposed_force_variance, double action_scale) noexcept
{
    return clipped &&
           !posteriorForceResolved(proposed_force_variance, action_scale);
}

/// A lost-progress rule measures the trial so the next fit can move.
/// When the posterior force is already resolved, that measurement repeats
/// a force the model has, and the surrogate walk continues instead.
[[nodiscard]] inline DimerResidualGlobalizationAction
resolvedPointKeepsTheSurrogateWalk(DimerResidualGlobalizationAction action,
                                   double proposed_force_variance,
                                   double action_scale) noexcept
{
    if (action == DimerResidualGlobalizationAction::OracleTrustedTrial &&
        posteriorForceResolved(proposed_force_variance, action_scale))
        return DimerResidualGlobalizationAction::AcceptTrial;
    return action;
}

/// Displacement on which the curvature changes the force by one posterior
/// standard deviation. A shorter step is inside the noise of the model.
[[nodiscard]] inline double posteriorResolvedStep(double force_sigma,
                                                  double curvature) noexcept
{
    if (!(std::isfinite(force_sigma) && force_sigma > 0.0)) return 0.0;
    if (!(std::isfinite(curvature) && curvature != 0.0)) return 0.0;
    return force_sigma / std::abs(curvature);
}

/// Radius after a rejected trial.
///
/// The rho = 0 shrink is undone toward the posterior resolution when that
/// resolution lies inside the failed step, by the fraction of the posterior
/// the force-change error used (``force_sigma / prediction_error``, at most
/// one). When the resolution lies beyond the step, the failed displacement
/// is still inside one posterior standard deviation of curvature, so the
/// shrink is undone all the way when three posterior facts hold together:
/// the measured force increase is at most one standard deviation, the
/// curvature's own force change over the step covers that increase
/// (``|curvature| * displacement >= force_increase``), and the step did not
/// leave a larger residual on a transverse mode than on the modes it moved.
/// A transverse residual the radius did not bound is not a reason to put
/// the radius back, and a worsening the curvature does not cover is not
/// either.
[[nodiscard]] inline double rejectedTrialRadius(
    double shrunk, double displacement, double force_sigma, double curvature,
    double prediction_error,
    double force_increase = std::numeric_limits<double>::quiet_NaN(),
    bool transverse_residual_exceeds_step = false) noexcept
{
    if (!(std::isfinite(shrunk) && shrunk >= 0.0)) return shrunk;
    if (!(std::isfinite(displacement) && displacement > shrunk)) return shrunk;
    if (!(std::isfinite(prediction_error) && prediction_error >= 0.0 &&
          std::isfinite(force_sigma) && force_sigma > 0.0))
        return shrunk;
    const double resolved = posteriorResolvedStep(force_sigma, curvature);
    if (resolved > displacement && !transverse_residual_exceeds_step &&
        std::isfinite(force_increase) && force_increase >= 0.0 &&
        force_increase <= force_sigma &&
        std::abs(curvature) * displacement >= force_increase)
        return displacement;
    if (!(resolved > shrunk && resolved <= displacement)) return shrunk;
    const double agreed = prediction_error > 0.0
                              ? std::min(1.0, force_sigma / prediction_error)
                              : 1.0;
    return shrunk + (resolved - shrunk) * agreed;
}

[[nodiscard]] inline double modelAgreementTrustDistance(
    double configured, double length_scale, double force_error,
    double force_scale, double energy_error, double energy_scale) noexcept
{
    if (!(std::isfinite(configured) && configured > 0.0)) return configured;
    if (!(std::isfinite(length_scale) && length_scale > 0.0)) return configured;
    const auto within = [](double error, double scale) noexcept {
        return std::isfinite(scale) && scale > 0.0 && std::isfinite(error) &&
               error >= 0.0 && error <= scale;
    };
    if (!within(force_error, force_scale) ||
        !within(energy_error, energy_scale))
        return configured;
    return std::max(configured, length_scale);
}

enum class DimerOracleProgressAction {
    ContinueBurst,
    RestoreBestAndHandBack,
};

enum class DimerRelaxationTerminationReason {
    Unspecified,
    ForceConverged,
    MeasuredNonDescent,
    DegenerateProbe,
    /// The final oracle stencil refused a midpoint within one dimer
    /// separation of a complete measured expansion that resolved no
    /// negative curvature; getMeasuredIndexZeroHessian() holds that Hessian.
    MeasuredIndexZero,
    UninformativeRotation,
    AlignmentLoss,
    PhaseBudget,
    InteratomicCollapse,
    /// execute() rejected the atom configuration before any search step.
    InvalidAtomsConfiguration,
    /// The caller's oracle-call budget was spent.
    OracleBudget,
    /// The search parameters cannot define a dimer (non-positive separation).
    InvalidParameters,
    /// The true force fell under tolerance, but the Cartesian index
    /// stencil at that midpoint did not measure exactly one negative mode,
    /// or could not be completed. Not a saddle; unconverged.
    UncertifiedForceStop,
    /// The shared monotonic wall-clock deadline was reached.
    WallClockLimit,
    /// The oracle measured a second negative curvature where a phase of a
    /// burst starts that keeps the axis of a path. The burst returns its best
    /// measured midpoint; the path relaxes every direction across its tangent.
    MeasuredHigherOrder,
};

/// Thrown before an oracle call that the caller's budget no longer covers.
/// execute() catches it and stops with OracleBudget, unconverged. Not a
/// std::runtime_error, so handlers for failed evaluations cannot absorb it.
class OracleBudgetExhausted : public std::exception {
public:
    explicit OracleBudgetExhausted(std::string message)
        : message_(std::move(message))
    {
    }
    [[nodiscard]] const char* what() const noexcept override
    {
        return message_.c_str();
    }

private:
    std::string message_;
};

/// Outcome of the first GP-surrogate relaxation action. The certificate
/// records its decisions, mode, and physical trial geometry.
enum class DimerSurrogateActionTermination : std::uint8_t {
    Uncertifiable = 0,
    Continue,
    ForceConverged,
    GeometryCycle,
    InteratomicTrustBoundary,
    IterationBudget,
    MeasuredTrustBoundary,
};

struct DimerSurrogateActionCertificate {
    DimerSurrogateActionTermination termination =
        DimerSurrogateActionTermination::Uncertifiable;
    DimerProposalGlobalizationAction proposal_action =
        DimerProposalGlobalizationAction::OracleTrustedTrial;
    DimerResidualGlobalizationAction residual_action =
        DimerResidualGlobalizationAction::OracleTrustedTrial;
    gpr::Coord mode;
    /// Cartesian geometry retained or proposed by this action.
    gpr::Coord trial_positions;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    double rotation_tolerance = std::numeric_limits<double>::quiet_NaN();
    ConvergenceNormType force_norm = ConvergenceNormType::L2_NORM;
    bool valid = false;
};

/// A path-leashed recovery burst accepts only strict progress measured on the
/// true PES. Standalone searches and surrogate-filled phases keep exploring.
[[nodiscard]] DimerOracleProgressAction selectDimerOracleProgressAction(
    bool path_leashed_recovery, bool oracle_certified, double best_oracle_force,
    double trial_oracle_force) noexcept;

/// A worsening measured trial needs another fit when its force prediction
/// error exceeds the accepted center's force scale or convergence floor.
/// The trial cannot enlarge its own error budget by reversing the force.
/// Accurate uphill steps remain admissible during escape from a minimum.
[[nodiscard]] inline bool dimerOracleTrialNeedsRefit(
    double reference_force, double trial_force, double measured_change,
    double prediction_error, double force_tolerance) noexcept
{
    if (!(std::isfinite(reference_force) && reference_force >= 0.0 &&
          trial_force > reference_force))
        return false;
    if (!(std::isfinite(trial_force) && std::isfinite(measured_change) &&
          measured_change >= 0.0 && std::isfinite(prediction_error) &&
          prediction_error >= 0.0 && std::isfinite(force_tolerance) &&
          force_tolerance > 0.0))
        return true;
    return prediction_error >
           dimerPosteriorActionForceScale(reference_force, force_tolerance);
}

/// Use posterior force resolution as the global trust certificate and reserve
/// monotone residual line search for the local minimum-mode root basin.
[[nodiscard]] inline DimerProposalGlobalizationAction
selectDimerProposalGlobalizationAction(
    double curvature, double current_residual, double force_tolerance,
    double proposed_force_variance,
    double posterior_action_force_scale) noexcept
{
    if (!std::isfinite(curvature) || !std::isfinite(current_residual) ||
        !(std::isfinite(force_tolerance) && force_tolerance > 0.0) ||
        !(std::isfinite(proposed_force_variance) &&
          proposed_force_variance >= 0.0) ||
        !(std::isfinite(posterior_action_force_scale) &&
          posterior_action_force_scale > 0.0)) {
        return DimerProposalGlobalizationAction::OracleTrustedTrial;
    }
    const double proposed_force_std = std::sqrt(proposed_force_variance);
    // Far from the force basin the GP walk is the point of the
    // surrogate. Measure only when the residual is within a few
    // tolerances of convergence, or the variance is non-finite.
    const bool near_force_basin = current_residual <= 2.0 * force_tolerance;
    if (!std::isfinite(proposed_force_std) ||
        (near_force_basin &&
         proposed_force_std >= posterior_action_force_scale)) {
        return DimerProposalGlobalizationAction::OracleTrustedTrial;
    }
    if (curvature < 0.0 && current_residual <= force_tolerance) {
        return DimerProposalGlobalizationAction::SearchLocalResidualDescent;
    }
    return DimerProposalGlobalizationAction::AcceptTrustedTrial;
}

[[nodiscard]] inline DimerProposalGlobalizationAction
selectDimerProposalGlobalizationAction(double curvature,
                                       double current_residual,
                                       double force_tolerance,
                                       double proposed_force_variance) noexcept
{
    return selectDimerProposalGlobalizationAction(
        curvature, current_residual, force_tolerance, proposed_force_variance,
        force_tolerance);
}

/// Select how a trust-bounded dimer translation proceeds after residual
/// globalization. A stalled negative-curvature trial is measured rather than
/// rejected at the source geometry or followed by further surrogate steps.
[[nodiscard]] inline DimerResidualGlobalizationAction
selectDimerResidualGlobalizationAction(double curvature,
                                       double current_residual,
                                       bool backtrack_accepted) noexcept
{
    if (!std::isfinite(curvature) || !std::isfinite(current_residual)) {
        return DimerResidualGlobalizationAction::OracleTrustedTrial;
    }
    if (curvature >= 0.0) {
        return DimerResidualGlobalizationAction::AcceptTrial;
    }
    return backtrack_accepted
               ? DimerResidualGlobalizationAction::AcceptBacktrackedTrial
               : DimerResidualGlobalizationAction::OracleTrustedTrial;
}

/// Posterior resolution certifies global surrogate motion. Once the translated
/// force enters its local convergence basin, residual globalization supplies
/// the stronger root-finding certificate. An unresolved proposal is measured.
[[nodiscard]] inline DimerResidualGlobalizationAction
selectDimerPosteriorResidualGlobalizationAction(
    DimerProposalGlobalizationAction proposal_action, double curvature,
    double current_residual, bool backtrack_accepted) noexcept
{
    if (proposal_action ==
        DimerProposalGlobalizationAction::AcceptTrustedTrial) {
        return DimerResidualGlobalizationAction::AcceptTrial;
    }
    if (proposal_action ==
        DimerProposalGlobalizationAction::OracleTrustedTrial) {
        return DimerResidualGlobalizationAction::OracleTrustedTrial;
    }
    return selectDimerResidualGlobalizationAction(curvature, current_residual,
                                                  backtrack_accepted);
}

/// Search the trusted proposal segment for strict residual descent. Midpoint
/// contraction ends when a decreasing point is found or the candidate
/// coincides with the source geometry at coordinate resolution.
[[nodiscard]] inline DimerRelaxationBacktrackResult
backtrackDimerRelaxationForResidualDecrease(
    const gpr::Coord& current, const gpr::Coord& proposed,
    double current_residual,
    const std::function<double(const gpr::Coord&)>& evaluate_residual)
{
    DimerRelaxationBacktrackResult result;
    if (current.rows() != proposed.rows() ||
        current.cols() != proposed.cols() || current.size() == 0 ||
        !current.allFinite() || !proposed.allFinite() ||
        !std::isfinite(current_residual) || !evaluate_residual) {
        return result;
    }

    gpr::Coord candidate = proposed;
    while (!dimerGeometriesCoincide(current, candidate)) {
        result.residual = evaluate_residual(candidate);
        ++result.evaluations;
        if (std::isfinite(result.residual) &&
            result.residual < current_residual) {
            result.accepted = true;
            result.positions = std::move(candidate);
            return result;
        }
        candidate = current + 0.5 * (candidate - current);
    }
    return result;
}

struct DimerSaddleMeritBacktrackResult {
    bool accepted = false;
    std::size_t evaluations = 0;
    gpr::Coord positions;
    double change = std::numeric_limits<double>::infinity();
};

/// Local saddle merit of Gould, Ortner and Packwood (2016):
/// F(x+s)-F(x) = E(x+s)-E(x)-2(g.v)(s.v)-lambda(s.v)^2.
/// Its gradient at x is the reflected dimer gradient. Armijo contraction
/// permits transverse descent without requiring the force norm to decrease.
[[nodiscard]] inline DimerSaddleMeritBacktrackResult backtrackDimerSaddleMerit(
    const gpr::Coord& current, const gpr::Coord& proposed,
    const gpr::Coord& gradient, const gpr::Coord& orientation, double curvature,
    const std::function<double(const gpr::Coord&)>& energy_change)
{
    DimerSaddleMeritBacktrackResult result;
    if (current.rows() != 1 || proposed.rows() != 1 || gradient.rows() != 1 ||
        orientation.rows() != 1 || current.cols() == 0 ||
        proposed.cols() != current.cols() ||
        gradient.cols() != current.cols() ||
        orientation.cols() != current.cols() || !current.allFinite() ||
        !proposed.allFinite() || !gradient.allFinite() ||
        !orientation.allFinite() || !std::isfinite(curvature) ||
        !(curvature < 0.0) || !energy_change)
        return result;
    const double norm = orientation.norm();
    if (!(norm > 0.0) || !std::isfinite(norm)) return result;
    const Eigen::RowVectorXd axis = orientation.row(0) / norm;
    const double parallel_gradient = gradient.row(0).dot(axis);
    const Eigen::RowVectorXd reflected_gradient =
        gradient.row(0) - 2.0 * parallel_gradient * axis;
    const double slope = reflected_gradient.dot((proposed - current).row(0));
    if (!(slope < 0.0) || !std::isfinite(slope)) return result;

    gpr::Coord candidate = proposed;
    while (!dimerGeometriesCoincide(current, candidate)) {
        const Eigen::RowVectorXd step = (candidate - current).row(0);
        const double parallel_step = step.dot(axis);
        result.change = energy_change(candidate) -
                        2.0 * parallel_gradient * parallel_step -
                        curvature * parallel_step * parallel_step;
        ++result.evaluations;
        // A quarter of the predicted linear decrease leaves a strict
        // descent margin and admits a quadratic Newton step.
        if (std::isfinite(result.change) &&
            result.change <= 0.25 * reflected_gradient.dot(step)) {
            result.accepted = true;
            result.positions = std::move(candidate);
            return result;
        }
        candidate = current + 0.5 * (candidate - current);
    }
    return result;
}

/// Consecutive trial geometries at which the oracle may fail (raise, or
/// return a non-finite energy or force) before the dimer search stops with
/// an error. Each failure is a rejected trial: no training row, a shorter
/// next step.
inline constexpr int kMaxConsecutiveOracleFailures = 8;

/**
 * @brief Atomic dimer
 */
class AtomicDimer {
public:
    /**
     * @brief Default constructor.
     */
    AtomicDimer();
    virtual ~AtomicDimer();

    friend class gpr::tests::AtomicDimerTest;
    friend class gpr::tests::MeasuredRefinementTerminalTest;
    friend class gpr::tests::PolicyCacheTest;
    friend gpr::PublicLayoutBytes gpr::libraryPublicLayout();
    friend gpr::PublicLayoutBytes gpr::consumerPublicLayout();

    /* *********************************** */
    /* *** Initializers and executers **** */
    /* *********************************** */
    /**
     * @brief Initilalize with initial data.
     *
     * @param parameters Structure of parameters from the input file
     * @param initial_data Initial observation (energy, gradients, positions)
     * @param middle_point Initial observation at the middle point (energy,
     * gradients, positions)
     * @param initial_orientation Initial orientation of the dimer
     * @param init_atom_config Structure with initial configuration of atoms
     */
    void initialize(const gpr::InputParameters& parameters,
                    const gpr::Observation& initial_data,
                    const gpr::Observation& middle_point,
                    const gpr::Coord& initial_orientation,
                    const gpr::AtomsConfiguration& init_atom_config);

    /**
     * @brief Set configuration of the atoms.
     *
     * @param _atoms_config A reference configuration
     */
    inline void setAtomsConfiguration(
        const gpr::AtomsConfiguration& _atoms_config);

    /**
     * @brief This function uses the atomic GP-dimer method to converge to a
     * saddle point, starting from somewhere inside the convergence area.
     *
     * The relaxation of the dimer on the approximated energy surface
     * is done according to a dimer method, where a rotation step rotates
     * the dimer (a pair of images) towards its minimum energy orientation
     * to find the lowest curvature mode of the potential energy and
     * translation step moves the dimer towards the saddle point by
     * inverting the force component in the direction of the dimer.
     * After each relaxation phase, the energy and gradient are acquired at
     * the middle point of the dimer, and the GP hyperparameters are
     * reoptimized.
     *
     * @param general_potential Reference to a class of general potential or to
     * the object of \e Matter class (in a case of coupling with EON)
     */
    void execute(pot::PotentialWrapper& general_potential);
    /// Replace the true-force secant and drop its history.
    void setSecantHessianConfig(const gpr::optim::SecantHessianConfig& config);
    /// A caller that already seeded the orientation from a secant of its own
    /// turns this off, so the dimer's secant, replayed from whatever rows it
    /// was handed, does not replace that seed. The Hessian seeds are kept.
    void setSecantOrientationSeed(bool enabled) noexcept
    {
        secant_orientation_seed_ = enabled;
    }
    [[nodiscard]] const gpr::optim::SecantHessian& secantHessian()
        const noexcept
    {
        return secant_hessian_;
    }
    [[nodiscard]] gpr::optim::SecantCurvatureCounts secantCounts() const;
    /// Pair, probe and rejection counts, without the GP's quadratic-mean uses.
    [[nodiscard]] gpr::optim::SecantCurvatureCounts secantLedger()
        const noexcept
    {
        return secant_counts_;
    }
    /// Set a wall-clock cap measured from this call. Non-positive disables.
    void setMaxWallSeconds(double seconds)
    {
        setWallClockLimit(seconds > 0.0 && std::isfinite(seconds)
                              ? std::make_shared<gpr::WallClockLimit>(seconds)
                              : nullptr);
    }
    /// Share an enclosing deadline (used by OCI-NEB and deterministic tests).
    void setWallClockLimit(std::shared_ptr<const gpr::WallClockLimit> limit)
    {
        wall_clock_limit_ = std::move(limit);
        if (gpr_model != nullptr)
            gpr_model->setWallClockLimit(wall_clock_limit_);
    }
    /// Bound on the configurations the GP is conditioned on (0 for none).
    /// Above it FPS-EMD keeps the latest configurations and then the
    /// farthest in EMD, down to seven eighths of the bound: the dense joint
    /// covariance grows with the square of the rows, and a 37-atom dimer
    /// reached 227 configurations (25000 rows, 5 GB per matrix) on its
    /// soft-mode walk. Unbounded unless the driver sets it: a dimer
    /// embedded in OCI-NEB starts from a copy of the session rows and hands
    /// new rows back by position, which an interior removal would misalign.
    void setMaxObservations(gpr::Index_t max_observations) noexcept
    {
        max_observations_ = max_observations > 0 ? max_observations : 0;
    }
    [[nodiscard]] gpr::Index_t maxObservations() const noexcept
    {
        return max_observations_;
    }
    /// Not owned. The pointer must outlive execute(). Null is the engine.
    void setTrainingPolicy(const gpr::policy::TrainingPolicy* policy);
    /// Keeps a Python adapter alive for execute(), which releases the GIL.
    void setTrainingPolicy(
        std::shared_ptr<const gpr::policy::TrainingPolicy> policy);
    [[nodiscard]] bool wallClockLimitReached() const
    {
        return wall_clock_limit_ && wall_clock_limit_->reached();
    }
    /// Mark a deadline raised by certificate/refinement work outside execute().
    /// Restores the latest measured midpoint when one is available.
    void stopForWallClockLimit();
    /// One Cartesian stencil after the force loop has stopped, then a
    /// min-mode escape when that stencil is higher-order. `calls` counts
    /// those evaluations, which go through the search's counted and
    /// budgeted oracle path. True only when a measured stencil certifies a
    /// first-order saddle; an unmeasured stop is uncertified.
    bool certifyStoppedForce(pot::PotentialWrapper& potential, double step,
                             int& calls);
    /// Displacement of the index stencil execute() measures at a force stop
    /// before it reports convergence. Defaults to defaultStencilStep(). Zero,
    /// or setExternalTerminalCertificate(true), hands the certificate to the
    /// caller: execute() then reports the force stop, and the caller must
    /// certify it before claiming a saddle.
    void setForceStopCertificateStep(double step) noexcept
    {
        force_stop_certificate_step_ = step;
    }
    /// Full measures every coordinate of the force-stop stencil.
    /// Vibrational measures vibrationalStencilDirections. Both displace
    /// every coordinate of a lone atom.
    void setVibrationalStencil(gpr::optim::VibrationalStencil mode) noexcept
    {
        vibrational_stencil_ = mode;
    }
    [[nodiscard]] gpr::optim::VibrationalStencil vibrationalStencil()
        const noexcept
    {
        return vibrational_stencil_;
    }
    [[nodiscard]] double forceStopCertificateStep() const noexcept
    {
        return force_stop_certificate_step_;
    }
    /// Whether the last execute() certified its force stop as index one.
    [[nodiscard]] bool getForceStopCertified() const noexcept
    {
        return force_stop_certified_;
    }
    /// Oracle evaluations the last execute() spent on its force-stop
    /// certificate, including escapes. They are part of getNumEvaluations().
    [[nodiscard]] int getForceStopCertificateCalls() const noexcept
    {
        return force_stop_certificate_calls_;
    }

    /**
     * @brief Whether the atoms configuration holds the moving-atom set that
     * execute() needs.
     *
     * execute() returns without searching when this is false; callers that
     * bind the dimer to another language use it to report that as an error.
     */
    [[nodiscard]] bool hasValidAtomsConfiguration()
    {
        return isAtomsConfigurationCorrect();
    }

    /* *********************************** */
    /* ************* Getters ************* */
    /* *********************************** */

    /**
     * @brief Min-mode rotational angle omega (radians) at the converged
     * midpoint, or NaN if no converged phase recorded it. A small omega means
     * the dimer axis is aligned with the true lowest-curvature eigenvector, so
     * the caller can certify a flat saddle on angle + negative curvature rather
     * than force alone.
     */
    double getFinalRotationAngle() const noexcept
    {
        return final_rotation_omega_;
    }

    /**
     * @brief Latest min-mode curvature from a dimer rotation.
     * The force-stop stencil records the returned curvature separately in
     * getFinalCurvature().
     */
    double getLatestModeCurvature() const noexcept
    {
        return latest_mode_curvature_;
    }

    /// Midpoint recorded at the end of execute().
    const gpr::Observation& finalMidpoint() const noexcept
    {
        return middle_point_final;
    }

    /**
     * @brief True iff the converged min-mode is angle-certified: a converged
     * phase recorded a finite rotation omega within the dimer's own true-PES
     * rotation tolerance (stop_citeria_dimer.angle_rotation) AND the converged
     * curvature is negative (a real saddle direction). Uses the tolerance the
     * dimer already rotated to -- no new constant.
     */
    bool isMinModeAngleCertified() const noexcept
    {
        return final_converged_ && measuredModeIsCertified();
    }
    /// Measured eigen-residual of the terminal mode in the convergence
    /// force norm: the gradient difference across the dimer after removing
    /// its component along the mode. Infinite until a converged phase records
    /// it.
    double getFinalRotationResidual() const noexcept
    {
        return final_rotation_residual_;
    }
    /// The recorded terminal mode has negative curvature and either its
    /// rotation angle is within the angle tolerance or the measured
    /// rotation sequence at its midpoint stopped lowering the residual.
    bool measuredModeIsCertified() const noexcept;
    /// A resolved negative direction suffices for handback when the caller
    /// certifies the complete Hessian. Standalone searches require the
    /// measured mode's rotation certificate.
    bool terminalModeIsReady() const noexcept;
    /// Refine the measured mode curvature with a second image at twice the
    /// dimer separation when the single forward difference is within the
    /// surrogate's disagreement with it; one oracle call.
    void refineMeasuredModeCurvature(const gpr::Observation& midpoint,
                                     const gpr::Coord& orientation,
                                     pot::PotentialWrapper& potential,
                                     double surrogate_curvature);

    /**
     * @brief Return the final gradient dE/dR at the middle point.
     *
     * The dimer stores gradients, so this is the negative of the force.
     */
    [[nodiscard]] inline Eigen::VectorXd getFinalGradientAtMidPoint() const;

    /**
     * @brief Deprecated alias of getFinalGradientAtMidPoint().
     *
     * Despite the name it returns the gradient, not the force. Kept so
     * existing callers keep their values; use the gradient name, or negate
     * the result for the force.
     */
    [[deprecated(
        "returns the gradient; use "
        "getFinalGradientAtMidPoint()")]] [[nodiscard]] inline Eigen::VectorXd
    getFinalForceAtMidPoint() const;

    /**
     * @brief Return final force in the configured convergence norm.
     */
    [[nodiscard]] inline double getFinalForceNormForConvergence() const;

    /**
     * @brief Return final coordinates of the middle point.
     */
    [[nodiscard]] inline Eigen::VectorXd getFinalCoordOfMidPoint() const;
    /// From a converged midpoint the complete stencil shows to be a
    /// higher-order saddle: retain the measured rows along its weak
    /// negative mode, refit, and run the order-one search on the surrogate
    /// from the stencil Hessian (Cartesian, eV/A^2), started one stencil
    /// separation along `kick` on the side the surrogate ranks lower. The
    /// returned point is measured, and the next execute starts from it.
    bool restartFromHigherOrderPoint(const Eigen::MatrixXd& cartesian_hessian,
                                     const Eigen::VectorXd& kick,
                                     const gpr::Observation& measured_rows,
                                     pot::PotentialWrapper& potential);
    /// From a converged midpoint whose complete stencil shows a soft
    /// second negative mode (a weak mode resolved by the refinement, or a
    /// coarse curvature within twice the resolution): the force along it
    /// stays below the convergence threshold over displacements far longer
    /// than a dimer step, so a force-driven search stops anywhere on that
    /// ridge. Starting from the measured `cartesian_hessian` (eV/A^2),
    /// partitioned rational-function steps on the oracle maximize along the
    /// lowest mode and minimize along all others, with a Bofill update of a
    /// mass-weighted model from each measured gradient, rigid motion
    /// projected at the current geometry, and a Cartesian trust radius
    /// that starts at the translation limit. For a free molecule the model
    /// is formed in Cartesian displacements and in internal coordinates
    /// (gpr::optim::QuadraticFrame); both predict every trial, and the one
    /// whose gradient comes nearer to the measured one judges the trial and
    /// proposes the next step, so a walk down a torsion turns the fragment.
    /// The internal frame carries the Hessian and the followed mode to an
    /// accepted point unless the gradient there proves the Cartesian one
    /// (gpr::optim::carryingFrame). The two-sided defect of the
    /// modelled energy change over the clamped step, beyond the energy a
    /// force at the convergence threshold makes over the step in the
    /// configured norm, scores each step under the scale-free trust-region
    /// thresholds: a low score rejects the step and halves the radius, a
    /// high score after a clamped step restores it. The translation limit
    /// bounds the whole step on an inferred model. With `complete_stencil`,
    /// for a Hessian measured on every coordinate, it bounds the largest
    /// atomic displacement of the step, so the radius may reach the length at
    /// which the most displaced atom moves by the limit.
    /// After a rejected step, and before an index-one model ends the walk,
    /// the model's two lowest modes,
    /// and every further mode whose curvature lies within `resolution` (eV/(A^2
    /// amu), the empirical resolution of the measurement that produced the
    /// Hessian) of zero, are measured by one Hessian action each at the dimer
    /// separation. With a positive `resolution` the walk was seeded by a
    /// complete stencil and ends at one, so an index-one model is then tested
    /// by the stencil's own four-point difference along the two steering modes
    /// (eight calls), and by central differences along what the second mode of
    /// the model completed with those actions has outside them (two calls per
    /// direction, at most an eighth of the stencil's;
    /// gpr::optim::searchSecondNegativeMode): a second curvature that is
    /// negative beyond its truncation error keeps the walk going. The walk
    /// takes the dimer's outer-iteration limit and oracle budget. It stops
    /// once the measured model has index one and the force is inside the
    /// tolerance, when the radius falls below coordinate resolution, or at
    /// the saddle energy floor; the floor and a walk without a step return
    /// false and leave the midpoint to the order-one restart, every other
    /// end hands the end point to the next search. A trial whose force
    /// the GP posterior resolves to the tolerance takes the posterior mean;
    /// every other trial is one oracle call and joins the training set. The
    /// mode probes stay out of it, and the next execute starts from the end
    /// point along the model's lowest mode.
    bool refineSaddleFromMeasuredHessian(
        const Eigen::MatrixXd& cartesian_hessian,
        pot::PotentialWrapper& potential, double resolution = 0.0);
    /// Return the exact raw oracle endpoint in packed moving coordinates
    /// when an index-one refinement ends strictly inside the force tolerance.
    /// This measurement carries no physical-frame or terminal certificate;
    /// the two-argument overload retains the same walk and handoff behavior.
    bool refineSaddleFromMeasuredHessian(
        const Eigen::MatrixXd& cartesian_hessian,
        pot::PotentialWrapper& potential, gpr::Observation* raw_candidate,
        double resolution = 0.0, bool complete_stencil = false);
    /// Commit the same endpoint under the caller's complete first-order
    /// certificate and mass-weighted physical frame. The caller establishes
    /// matching oracle, cell, atom order and complete allowed coordinate space.
    /// The frame may be nonorthonormal; its mass-weighted Gram matrix selects
    /// the mode, which is reported as a Cartesian unit direction and Rayleigh
    /// curvature. This performs no evaluation,
    /// archive write, training admission or posterior fit. Raw energies are
    /// absolute and must roundtrip exactly through the retained energy gauge;
    /// the retained endpoint remains unconditioned in the GP. With initialized
    /// MPI this is collective: one rank's refusal prevents every rank's commit.
    bool commitExternallyCertifiedRefinement(
        const gpr::Observation& raw_center,
        const Eigen::MatrixXd& certified_cartesian_hessian,
        const Eigen::MatrixXd& certified_mass_weighted_basis,
        bool first_order_certificate);
    /// Retained measurements require conditioning before a posterior can
    /// represent the current observed data. The raw model accessor exposes
    /// its existing fitted state independently of the measured final point.
    [[nodiscard]] bool hasUnconditionedObservations() const noexcept
    {
        return curvature_requires_full_refit_ ||
               !hasOptimizedCurrentObservedData();
    }
    /// The complete stencil cannot certify the weak modes of the converged
    /// midpoint positive. The curvature of the softest weak mode changes
    /// along the flat valley it spans; the search continues from the point
    /// `length` along the unit Cartesian `direction`, signed so that the
    /// curvature rises. The refinement rows become training rows, the moved
    /// point is measured, and the next execute starts from it. A supplied
    /// Cartesian Hessian carries a measured negative subspace into fresh
    /// index probes before the search returns for a complete stencil.
    bool restartAlongWeakMode(const Eigen::VectorXd& direction, double length,
                              const gpr::Observation& measured_rows,
                              pot::PotentialWrapper& potential);
    bool restartAlongWeakMode(const Eigen::VectorXd& direction, double length,
                              const gpr::Observation& measured_rows,
                              pot::PotentialWrapper& potential,
                              const Eigen::MatrixXd& cartesian_hessian);

    /**
     * @brief Return the total number of force calls
     */
    [[nodiscard]] inline gpr::Index_t getTotalForceCalls() const;

    /// Measure an all-moving Cartesian probe batch, one geometry per row.
    /// Every rank participates; the root supplies the positions and each
    /// point has one owner. Scalar engine calls preserve pointwise values.
    /// A batch that exceeds the remaining oracle budget makes no calls.
    /// Successful raw rows retain absolute energies and physical gradients
    /// in the archive without entering the GP training set. Refusal or an
    /// owner failure clears raw; every attempted point is still counted.
    bool measureCurvatureProbes(const gpr::Coord& positions,
                                pot::PotentialWrapper& potential,
                                gpr::Observation& raw);

    /**
     * @brief Return the total number of force calls
     */
    [[nodiscard]] inline gpr::Index_t getTotalGPRForceCalls() const;

    /**
     * @brief Return the total number of cycles
     *
     * This is essentially the number of relaxation phases
     */
    [[nodiscard]] inline gpr::Index_t getIterations() const;

    /**
     * @brief Return final energy.
     */
    [[nodiscard]] inline double getFinalEnergy() const;

    /**
     * @brief Return final curvature.
     */
    [[nodiscard]] inline double getFinalCurvature() const;

    /**
     * @brief Return true when the final force convergence criterion is met.
     */
    [[nodiscard]] inline bool getConverged() const;
    /// The bound of one translation step in Cartesian length (Angstrom).
    [[nodiscard]] double getMaxStepLength() const
    {
        return transition_param.max_step_length;
    }
    /// Force norm below which the dimer search is converged.
    [[nodiscard]] double getConvergenceForce() const noexcept
    {
        return stop_citeria_dimer.force;
    }
    /// Replace the configured true-PES force criterion and the live stop.
    void setConvergenceForce(double force)
    {
        if (!(std::isfinite(force) && force > 0.0)) return;
        configured_force_criterion_ = force;
        stop_citeria_dimer.force = force;
    }
    /// `gradient` in the norm the convergence test applies at `positions`.
    [[nodiscard]] double convergenceForceNorm(
        const Eigen::Ref<const Eigen::RowVectorXd>& positions,
        const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const
    {
        return forceNormForConvergence(positions, gradient);
    }

    /**
     * @brief Return final orientation of the dimer.
     */
    [[nodiscard]] inline const gpr::Coord& getFinalOrientation() const;

    /**
     * @brief One entry of the dimer trajectory history -- the
     *        midpoint configuration and dimer curvature estimate at
     *        the end of one relaxation phase.
     *
     * The OCI-NEB recovery mechanism (Goswami et al.) scans this
     * history for negative-curvature candidate configurations when a
     * burst terminates without converging to the saddle (alignment,
     * measured-progress, or explicit-budget handback).
     */
    struct DimerPhaseRecord {
        gpr::Coord position;  ///< midpoint coordinates (1 x D)
        gpr::Coord gradient;  ///< midpoint gradient (1 x D)
        double energy = 0.0;  ///< energy relative to E_zero_level
        /// Dimer curvature estimate of this phase. NaN when the oracle failed
        /// at its trial and the last accepted midpoint stands here instead.
        double curvature = 0.0;
        double reference_alignment = std::numeric_limits<double>::quiet_NaN();
        /// Energy and gradient come from the accurate potential rather than the
        /// dimer surrogate, so downstream recovery can reuse their certificate.
        bool oracle_certified = false;
        /// The true-PES force strictly improves the preceding accepted center.
        bool measured_descent_certified = false;
    };

    /**
     * @brief Return the per-phase dimer trajectory history.
     */
    [[nodiscard]] const std::vector<DimerPhaseRecord>& getPhaseHistory()
        const noexcept
    {
        return phase_history_;
    }

    [[nodiscard]] DimerRelaxationTerminationReason
    getRelaxationTerminationReason() const noexcept
    {
        return relaxation_termination_reason_;
    }

    /// Cartesian Hessian of the complete measured expansion at the midpoint
    /// a MeasuredIndexZero relaxation stopped on, rigid directions zero.
    /// Empty after any other termination.
    [[nodiscard]] Eigen::MatrixXd getMeasuredIndexZeroHessian() const
    {
        if (relaxation_termination_reason_ !=
            DimerRelaxationTerminationReason::MeasuredIndexZero)
            return {};
        return measured_index_zero_hessian_;
    }

    /// Empirical resolution in the mass-weighted physical space of the walk
    /// (eV/(A^2 amu));
    /// zero after any other termination.
    [[nodiscard]] double getMeasuredIndexZeroResolution() const
    {
        if (relaxation_termination_reason_ !=
            DimerRelaxationTerminationReason::MeasuredIndexZero)
            return 0.0;
        return measured_index_zero_resolution_;
    }

    /// Hessian of the fitted posterior mean at the final midpoint, on all
    /// 3N Cartesian coordinates (eV/A^2), symmetrized; empty without a
    /// fitted model or a midpoint. No oracle call: the surrogate's own
    /// curvature, which proposes where a measurement should look.
    [[nodiscard]] Eigen::MatrixXd gpMeanHessianAtMidpoint();

    /// Evaluate exactly one GP-surrogate relaxation action without invoking the
    /// accurate potential. The initialized dimer parameters, model, observation
    /// set, force norm, and trust/globalization policy are all reused.
    [[nodiscard]] DimerSurrogateActionCertificate previewFirstSurrogateAction(
        const gpr::Observation& oracle_middle_point,
        const gpr::Coord& initial_orientation);

    [[nodiscard]] const DimerSurrogateActionCertificate&
    getFirstSurrogateActionCertificate() const noexcept
    {
        return first_surrogate_action_;
    }

    /**
     * @brief Return gpr::Coordinates of all observed points.
     */
    inline gpr::Coord& getMidPointCoordForAllObservationPointsRef();

    /**
     * @brief Return energies for all observed points.
     */
    inline gpr::FieldMatrixd& getEnergyForAllObservationPointsRef();

    /**
     * @brief Return gradients for all observed points.
     */
    inline gpr::Coord& getGradientForAllObservationPointsRef();

    /**
     * @brief Get GPR model.
     */
    inline gpr::GaussianProcessRegression* getGPRModel();

    /// Retain an imported kernel's parameters and absolute energy origin.
    void preserveSeedKernel() noexcept
    {
        preserve_seed_kernel_ = true;
    }

    /**
     * @brief Attach an externally-owned GPR model. Must be called BEFORE
     * ~initialize~. The dimer will use this GP for all predict, refit,
     * Cholesky and variance calls, and will NOT call its
     * ~initialize(parameters, atoms_config)~ entry (the external owner
     * has already done that). The dimer takes no ownership: the GP is
     * not deleted in the destructor. Use case: ~OCINEBController~ shares
     * the long-lived ~ActiveLearningSession::gp~ across NEB outer iters
     * and MMF bursts so the singleton ~DistributedState~ distributed
     * factor stays coherent across phases.
     *
     * Idempotent: passing nullptr restores the legacy self-owned path
     * (which ~initialize~ will then lazily allocate).
     */
    void attachExternalGP(gpr::GaussianProcessRegression* external_gp) noexcept;

    /**
     * @brief Number of accurate (general-potential) observations the
     * dimer accumulated during ~execute~. Equals
     * ~all_obs.E.rows() - N_obs_init~. The caller can pair this with
     * ~getMidPointCoordForAllObservationPointsRef~ /
     * ~getEnergyForAllObservationPointsRef~ /
     * ~getGradientForAllObservationPointsRef~ to harvest the new rows
     * back into a shared ~session.training_obs~ buffer. Energies are
     * relative to ~getEnergyZeroLevel()~ as documented above.
     */
    [[nodiscard]] inline gpr::Index_t getNumNewObservations() const
    {
        const gpr::Index_t n_total =
            static_cast<gpr::Index_t>(all_obs.E.rows());
        return (n_total > N_obs_init) ? (n_total - N_obs_init) : 0;
    }

    /**
     * @brief Index of the first row in ~all_obs~ that the dimer
     * appended during ~execute~. Pair with
     * ~getNumNewObservations~ for harvest bookkeeping.
     */
    [[nodiscard]] inline gpr::Index_t getInitialObservationCount() const
    {
        return N_obs_init;
    }

    /**
     * @brief Internal E_zero_level used by the dimer's
     * cutOffEnergy bookkeeping. The energies returned by
     * ~getEnergyForAllObservationPointsRef~ and ~getFinalEnergy~
     * are *relative to* this value, not absolute PES energies.
     * Add E_zero_level back to recover the absolute energy.
     *
     * Required by the OCINEB controller when harvesting the
     * dimer's all_obs into a shared training_obs that the NEB
     * expects to hold absolute PES energies.
     */
    [[nodiscard]] inline gpr::FieldMatrixd getEnergyZeroLevel() const
    {
        return E_zero_level;
    }

    /**
     * @brief Call for a potential defined in a \e Matter object.
     *
     * @param cell_dimensions Dimensions of the cell in EON 9 element format
     * @param mid_point The point on which to obtain the potential
     * @param potential The potential wrapper used for the evaluation
     */
    void callGeneralPotentialFromEON(
        const gpr::vector3_reg (&cell_dimensions)[3],
        gpr::Observation& mid_point, pot::PotentialWrapper& potential);

    /**
     * @brief Final convergence test for force.
     *
     * Compares forceNormForConvergence of the midpoint gradient to
     * stop_criteria (T_dimer). The default norm is L2 of the full
     * gradient vector (ConvergenceNormType::L2_NORM). Linf and
     * per-atom max are selectable; they are not the default.
     *
     * @param middle_point The current mid-point of the configuration
     * @param stop_criteria The final convergence threshold
     * @returns \e true if final convergence is reached
     */
    bool isFinalConvergenceReached(const gpr::Observation& middle_point,
                                   const double stop_criteria);

    /**
     * @brief Rotational convergence test
     *
     * @param orient Current dimer orientation
     * @param middle_point Current midpoint observation, including its gradient
     * @returns \e true if rotational convergence is reached
     */
    bool isRotationalConvergenceReached(const gpr::Coord& orient,
                                        gpr::Observation& middle_point);

    /**
     * @brief GP-stencil rotational convergence test.
     *
     * Evaluates the same finite-dimer angle equation used by the rotation
     * optimizer on an approximate midpoint/image-1 stencil.
     */
    bool isApproximateRotationalConvergenceReached(
        const gpr::Coord& orient, const gpr::Observation& approx_obs,
        const double stop_criteria);

    /**
     * @brief Rotate the dimer.
     */
    bool rotateDimer(const double stop_criteria, gpr::Coord& orient,
                     gpr::LBFGSInfo& rot_info, gpr::Observation& middle_point,
                     gpr::Observation& approx_obs);

    /**
     * @brief Translate the dimer.
     */
    void translateDimer(const gpr::Observation& middle_point,
                        const gpr::Coord& orient,
                        const gpr::Observation& approx_obs,
                        const double curvature, gpr::LBFGSInfo& trans_info,
                        gpr::Coord& R_new);

    // NOTE: public for eOn subproject access; make private when API stabilizes
    /**
     * @brief Update active frozen atoms.
     * @return True if new atoms are activated
     */
    bool updateActiveFrozenAtoms(const gpr::Coord& R_new,
                                 gpr::LBFGSInfo& rot_info,
                                 gpr::LBFGSInfo& trans_info);

    // NOTE: public for eOn subproject access; make private when API stabilizes
    /**
     * Configuration of atoms
     */
    gpr::AtomsConfiguration atoms_config;

private:
    /// Record the measured directional mode and apply its configured tolerance.
    bool recordMeasuredModeCertificate(const gpr::Observation& midpoint,
                                       const gpr::Coord& orientation,
                                       const gpr::Observation& endpoint);
    bool recordAnalyticModeCertificate(const gpr::Observation& midpoint,
                                       const gpr::Coord& orientation,
                                       const Eigen::VectorXd& hv);
    /// Resolve a GP higher-index hint using measured forces. False requests
    /// another fit and relaxation from the returned measured recovery point.
    bool resolveAdditionalNegativeMode(const gpr::Observation& midpoint,
                                       const gpr::Coord& orientation,
                                       pot::PotentialWrapper& potential,
                                       gpr::Observation& recovery,
                                       gpr::Coord* measured_mode = nullptr,
                                       bool complete_stencil_follows = false);
    /// True when image 1 is an appended oracle row, not a GP endpoint.
    [[nodiscard]] bool image1CarriesOracleGradient() const;
    /// Measured descent along a negative mode. Halving stops at
    /// separation*1e-3. True only when a downhill trial is retained.
    bool descendMeasuredNegativeMode(const gpr::Observation& midpoint,
                                     const Eigen::VectorXd& escape,
                                     double separation, double step,
                                     pot::PotentialWrapper& potential,
                                     gpr::Observation& recovery);
    /// Rows the hyperparameter optimizer may select from: the search's own
    /// rows and the seed rows within its footprint. Empty selects all rows.
    std::vector<bool> hyperparameterRowPool();
    /// Condition uncertainty on the search's current observation footprint.
    void updateVarianceSubsetFootprint(const std::vector<bool>& pool,
                                       bool preserve_support = false);
    /// Keep the fitted kernel when every measured row of the pending refit
    /// batch lies within the posterior force uncertainty; conditions the
    /// posterior on all rows at fixed hyperparameters and reports whether a
    /// hyperparameter fit is still required.
    bool retainFittedKernelForConsistentRows();
    /// Posterior standard deviation of the directional curvature along
    /// ~direction~ at ~R~, measured across the dimer separation.
    double directionalCurvatureUncertainty(const gpr::Coord& R,
                                           const Eigen::VectorXd& direction);
    /// Resolve the transverse uncertainty needed by a contour Hessian action.
    void prepareIndexOneProjection(const gpr::Coord& R);
    /// Correct a surrogate Hessian action by the clamped pairs of the
    /// nearest index-one matrix recorded by the last spectrum.
    void applyIndexOneProjection(const Eigen::VectorXd& direction,
                                 Eigen::VectorXd& action) const;
    /// Measure every surrogate negative direction beyond the lowest at the
    /// phase start and condition the posterior on the pairs whose measured
    /// curvature is nonnegative.
    void resolveSurrogateNegativeModesBeforePhase(
        const gpr::Observation& midpoint, const gpr::Coord& orientation,
        pot::PotentialWrapper& potential);
    /// Resolve the terminal mode using measured forces at a fixed midpoint.
    bool refineMeasuredMode(const gpr::Observation& midpoint,
                            gpr::Coord& orientation,
                            pot::PotentialWrapper& potential);
    void resetTranslationHistory(gpr::LBFGSInfo& history);

    /**
     * @brief Clears all internal data.
     */
    void clear();

    bool isAtomsConfigurationCorrect();

    /**
     * @brief Evaluate accurate energy and force at middle point of the dimer.
     */
    void evaluateAccurateEnergyAndForceAtMidPoint(
        gpr::Observation& middle_point,
        pot::PotentialWrapper& general_potential);

    /**
     * @brief Evaluate accurate energy and force at image 1 of the dimer.
     *
     * @param obs Image-1 observation to evaluate and possibly append.
     * @param general_potential Physical potential used for the evaluation.
     * @param apply_emd_dedup When true (the default, used for the
     * per-phase midpoint oracle), the freshly oracled row is appended
     * to ~all_obs~ only if it is EMD-distinct from every existing
     * observation; a near-duplicate is rejected and counts toward the
     * degenerate-probe handback. When false, the row is always
     * appended -- used for the structural image-1 companion probe,
     * which sits exactly ~dimer_sep~ from the midpoint by construction
     * and so is a legitimate finite-difference sample rather than a
     * re-probe of the same region.
     *
     * @return True if the freshly oracled row was appended to
     * ~all_obs~; false if it was rejected as an EMD near-duplicate of
     * an existing observation (see ~emd_dedup_threshold_~). A rejected
     * probe contributes no conditioning information to the GP, so the
     * caller treats a run of rejections as a "GP has nothing new to
     * learn here" handback signal.
     */
    bool evaluateAccurateEnergyAndForce(
        gpr::Observation& obs, pot::PotentialWrapper& general_potential,
        bool apply_emd_dedup = true);

    struct AccurateObservationResult {
        bool measured;
        bool appended;
    };

    /// Curvature measurements remain in the archive without growing the
    /// training covariance by every rotation or index-stencil probe.
    bool evaluateAccurateProbe(gpr::Observation& obs,
                               pot::PotentialWrapper& general_potential);
    bool evaluateAccurateProbe(gpr::Observation& obs,
                               pot::PotentialWrapper& general_potential,
                               gpr::Observation* raw_observation);
    bool acquireAccurateProbe(gpr::Observation& obs,
                              pot::PotentialWrapper& general_potential,
                              Eigen::Index batch_chunk, std::string& failure);
    /// Evaluate an exact analytic energy Hessian-vector product H(pos) * dir
    /// on the moving-atom subspace through `potential.hvp(...)`, counting one
    /// oracle call and keeping all MPI ranks synchronized.
    bool evaluateAccurateHvp(const Eigen::VectorXd& moving_pos,
                             const Eigen::VectorXd& moving_dir,
                             pot::PotentialWrapper& potential,
                             Eigen::VectorXd& hv_out);

    /// Retain an already measured structural endpoint without a new call.
    void retainStructuralObservation(const gpr::Observation& obs);

    /// Measurement success is independent of training-set admission.
    AccurateObservationResult evaluateAccurateObservation(
        gpr::Observation& obs, pot::PotentialWrapper& general_potential,
        bool apply_emd_dedup = true);

    enum class DimerOracleProbeRole { Midpoint, StructuralImage1 };

    /// Variance-gated acquisition helper: checks whether the GPR
    /// posterior energy variance at obs.R is below variance_accept_tau_
    /// and the predictive force variance is below the dimer force
    /// convergence scale. On acceptance, installs the GPR mean
    /// prediction into obs (skipping the accurate potential evaluation).
    /// Returns true on skip, false otherwise. The caller is responsible
    /// for invoking the accurate potential when this returns false.
    bool maybeSkipAccurateViaVariance(
        gpr::Observation& obs,
        DimerOracleProbeRole role = DimerOracleProbeRole::Midpoint);

    gpr::Coord lowestModeFromGradientJacobian(
        const gpr::FieldMatrixd& gradient_jacobian, const gpr::Coord& R) const;
    enum class SurrogateSpectrumRequest {
        ModeOnly,
        Spectrum,
        ContourProjection
    };
    std::pair<gpr::Coord, double> estimateLowestModeAndCurvatureFromGP(
        const gpr::Coord& R, const gpr::Coord* seed_orient = nullptr,
        SurrogateSpectrumRequest request =
            SurrogateSpectrumRequest::ContourProjection);
    gpr::Coord estimateLowestModeFromGP(
        const gpr::Coord& R, const gpr::Coord* seed_orient = nullptr);

    void optimizeGPRModel();
    void refitGPRModel(bool reinitialize, const gpr::Observation& witness,
                       const gpr::Coord& mode,
                       bool measured_trial_rejected = false);
    /// Re-impose the caller-supplied likelihood noise floor after a
    /// hyperparameter refit (see setLikelihoodNoiseFloorSigma2).
    void applyLikelihoodNoiseFloorAfterRefit();
    void refreshGPRModelFixedTheta();
    /// True while a contradiction of the given evidence would refit the
    /// hyperparameters to the values the last such refit returned.
    [[nodiscard]] bool contradictionRefitWouldBeFutile(
        double evidence_nats) const;
    /// After a hyperparameter fit: remember whether a contradiction-driven
    /// fit left the hyperparameters where they were.
    void recordContradictionRefitOutcome(const Eigen::VectorXd& theta_before,
                                         double noise_before);
    bool refreshGPRModelFixedThetaIfObjectiveStationary();
    void calculateApproximatePotential(gpr::Observation& obs);
    void calculateApproximateVariance(gpr::Observation& obs);
    void logPhaseTimingSummary(double elapsed_seconds);

    void updateLocation(const gpr::Coord orient, const gpr::Coord& middle_point,
                        gpr::Coord& new_point);

    /**
     * @brief Limit translation of the atom.
     *
     * This function limits the move if any atom-wise step length is larger than
     * 99% of 0.5*(1-'ratio_at_limit') times the minimum inter-atomic distance.
     */
    bool limitTranslation(const gpr::Coord& R, gpr::LBFGSInfo& trans_info,
                          gpr::Coord& R_new, bool* measured_boundary = nullptr);
    /// Enforce atom-wise displacement and contact bounds without a GP radius.
    bool limitTranslationGeometry(const gpr::Coord& R,
                                  gpr::LBFGSInfo& trans_info,
                                  gpr::Coord& R_new);
    /// Sella MaxInternalStep + Gauss-Newton retraction onto the
    /// linearized internals of ~R~. Resets ~R_new~ to ~R~ and returns
    /// false when retraction fails.
    bool retractTranslation(const gpr::Coord& R, gpr::Coord& R_new,
                            bool* measured_boundary = nullptr);
    /// Apply the internal-coordinate retraction without a GP radius.
    bool retractTranslationGeometry(const gpr::Coord& R, gpr::Coord& R_new);

    struct InterAtomicTrustDistance {
        double distance = std::numeric_limits<double>::infinity();
        double threshold = 0.0;
    };

    [[nodiscard]] double shortestKernelLengthScale() const noexcept;
    void recordPredictedMeasuredAgreement(const gpr::Observation& predicted,
                                          const gpr::Observation& measured);
    [[nodiscard]] InterAtomicTrustDistance evaluateInterAtomicTrustDistance(
        const gpr::Coord& R_new, const gpr::Coord& R_all) const;
    [[nodiscard]] bool projectInterAtomicTrustBoundary(
        const gpr::Coord& R_current, const gpr::Coord& R_trial,
        const gpr::Coord& R_all, gpr::Coord& R_projected) const;

    /**
     * @brief Return \e true if the inter atomic distance is too big.
     *
     * @param R_new New position of the middle point
     * @param R_all Old position of the middle point
     * @param num_es1 Number of estimations (not used)
     */
    bool isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                     const gpr::Coord& R_all,
                                     gpr::Index_t& num_es1);

    /**
     * @brief Return total number of evaluations passed.
     */
    gpr::Index_t getNumEvaluations();

    /**
     * @brief Check if the iteration limit reached and print warning.
     * @param iter_counter Current iteration counter
     * @param iter_limit Iteration limit
     * @param message Message to be printed
     */
    void checkIfMaxIterReachedAndPrintWarning(const gpr::Index_t iter_counter,
                                              const gpr::Index_t iter_limit,
                                              const std::string& message);

    /**
     * @brief Check if the rotational convergence reached.
     *
     * @param orient Orientation of the dimer at the current step
     * @param orient_old Reference orientation of the dimer
     * @param stop_criteria Stop criteria
     * @return True if the convergence reached, false otherwise
     */
    bool checkRotationalConvergence(const gpr::Coord& orient,
                                    const gpr::Coord& orient_old,
                                    const double stop_criteria);
    [[nodiscard]] bool isRotationCurvatureInformative(
        double curvature) const noexcept;
    [[nodiscard]] double exactEmdDuplicateThreshold(
        const gpr::Coord& query) const noexcept;
    /**
     * @brief Define the start path for the relaxation phase
     */
    void defineStartPath(const gpr::Coord& R_latest_conv,
                         const gpr::Coord& orient_latest_conv,
                         const gpr::Coord& orient_init_gpr,
                         const gpr::Index_t outer_iter_idx,
                         gpr::Coord& R_previous, gpr::Coord& orient_previous,
                         gpr::Observation& middle_point, gpr::Coord& orient);

    /**
     * @brief Perfom initial rotations of a dimer.
     *
     * This function corresponds to step 5 from section 3.2: "Minimum mode
     * saddle point searches using Gaussian process regression with
     * inverse-distance covariance function", Olli-Pekka Koistinen, Vilhjalmur
     * Asgeirsson, Aki Vehtari, Hannes J ́onsson
     */
    void performInitialRotations(gpr::Observation& middle_point,
                                 gpr::Coord& orient,
                                 pot::PotentialWrapper& potential);

    /**
     * @brief Perfom GPR iterations.
     *
     * This function corresponds to step 6 from section 3.2: "Minimum mode
     * saddle point searches using Gaussian process regression with
     * inverse-distance covariance function", Olli-Pekka Koistinen, Vilhjalmur
     * Asgeirsson, Aki Vehtari, Hannes J ́onsson
     */
    std::pair<double, gpr::Coord> performGPRIterations(
        gpr::Observation& middle_point, gpr::Coord& orient,
        pot::PotentialWrapper& potential);

    void fitOtgpdModel(bool reseed);
    bool rotateOtgpdDimer(double stop_criteria, gpr::Coord& orient,
                          gpr::LBFGSInfo& rot_info,
                          gpr::Observation& middle_point,
                          gpr::Observation& approx_obs);
    std::pair<double, gpr::Coord> performOtgpdIterations(
        gpr::Observation& middle_point, gpr::Coord& orient,
        pot::PotentialWrapper& potential);
    double performOtgpdRelaxation(double stop_dimer_gp,
                                  gpr::Observation& middle_point,
                                  gpr::Coord& orient, gpr::Coord& R_latest_conv,
                                  gpr::Coord& R_previous,
                                  gpr::Coord& orient_latest_conv,
                                  gpr::Coord& orient_previous,
                                  gpr::Coord& R_new, gpr::Index_t& num_esmax,
                                  gpr::Index_t& num_es1, size_t outer_iter_idx);

    // Returns curvature
    double performRotationAndTranslationWithGPR(
        const double stop_dimer_gp, gpr::Observation& middle_point,
        gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
        gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
        gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
        const size_t& outer_iter_idx, bool& require_midpoint_oracle,
        DimerSurrogateActionCertificate* first_action = nullptr,
        bool stop_after_first_action = false,
        const gpr::Observation* measured_reference = nullptr);

    // Refreshes the mode at the fixed midpoint and returns its curvature.
    double performSurrogateRotation(gpr::Observation& middle_point,
                                    gpr::Observation& approx_obs,
                                    gpr::Coord& orient,
                                    gpr::LBFGSInfo& rot_info);

    // Returns curvature
    double performRotationAndTranslationPure(gpr::Observation& middle_point,
                                             gpr::Observation& approx_obs,
                                             gpr::Coord& orient,
                                             gpr::Coord& R_new,
                                             gpr::LBFGSInfo& rot_info,
                                             gpr::LBFGSInfo& trans_info);

    inline double calculateCurvature(
        const gpr::Coord& orient, const gpr::Observation& approx_obs,
        bool use_hssvd_analytic = false,
        double cached_hssvd_curvature =
            std::numeric_limits<double>::quiet_NaN());

    inline void assignFinalResults(
        const gpr::Observation& middle_point,
        const std::pair<double, gpr::Coord>& eigen_data);

    void writeLatticeData(gpr::Observation& middle_point);

#ifdef WITH_HDF5
    void writeHDF5(const gpr::Observation& middle_point,
                   const std::string& addl_group, const size_t& idx);
#endif

    void markObservedDataChanged() noexcept
    {
        ++all_obs_revision_;
        optimized_all_obs_revision_ = kUnoptimizedObservationRevision;
    }

    void synchronizeObservedData();

    void reseedAttachedModelIfWarmStartInfeasible();
    /// True when training energies stay absolute (no cut by the midpoint
    /// energy): an attached model was fitted on absolute energies, and a
    /// ZBL prior mean is absolute.
    [[nodiscard]] bool keepsAbsoluteEnergies() const noexcept;
    void markGPRModelOptimizedForObservedData() noexcept
    {
        optimized_all_obs_revision_ = all_obs_revision_;
        refit_oracle_batch_.clear();
    }
    [[nodiscard]] bool hasOptimizedCurrentObservedData() const noexcept
    {
        return optimized_all_obs_revision_ == all_obs_revision_;
    }

private:
    static constexpr std::uint64_t kUnoptimizedObservationRevision =
        std::numeric_limits<std::uint64_t>::max();

    /**
     * Dimensions of the computational box.
     */
    gpr::vector3_reg cell_dimensions[3];

    /**
     * Unit vector along the initial direction
     */
    gpr::Coord orient_init;

    /**
     * Initila coordinates, energy and gradient at the middle point
     */
    gpr::Observation middle_point_init;

    /**
     * Coordinates, energy and gradient at the image 1
     */
    gpr::Observation image1;

    gpr::Index_t max_observations_ = 0;
    /**
     * Coordinates, energies and gradients of all observation points (N_obs x D)
     */
    gpr::Observation all_obs;
    /// Paid forces since the fitted model, including rejected training rows.
    gpr::Observation refit_oracle_batch_;
    /// Measured curvature or rotation rejection requires a full posterior
    /// refit.
    bool curvature_requires_full_refit_ = false;
    /// Evidence (nats) of the measured-row contradiction that is sending
    /// the model to a hyperparameter fit; NaN when no contradiction drives
    /// the fit. The fit's outcome decides whether the next contradiction
    /// of the same size refits again.
    double pending_contradiction_evidence_nats_ =
        std::numeric_limits<double>::quiet_NaN();
    /// Evidence of the last contradiction whose refit returned the fitted
    /// hyperparameters unchanged; NaN when the last such refit moved them.
    /// A contradiction the kernel cannot resolve by refitting is a
    /// statement about its calibration, and repeating the fit buys a full
    /// rebuild for the same posterior.
    double futile_refit_evidence_nats_ =
        std::numeric_limits<double>::quiet_NaN();
    /// Likelihood variance of the posterior whose refit left it unchanged.
    double futile_refit_noise_variance_ =
        std::numeric_limits<double>::quiet_NaN();
    /// Oracle calls the last second-mode escape spent following the
    /// measured descent beyond its first accepted displacement.
    std::size_t last_escape_descent_calls_ = 0;
    /// Oracle calls of the last index certificate's stencils; these are
    /// not training rows.
    std::size_t last_certificate_probe_calls_ = 0;
    /// The force criterion the run was configured with, restored at every
    /// search start; a certificate may tighten stop_citeria_dimer.force
    /// for the rest of one search (see resolveAdditionalNegativeMode).
    double configured_force_criterion_ =
        std::numeric_limits<double>::quiet_NaN();
    /// The force the last certificate asked the search to converge to
    /// before deciding a mode's sign; infinity when none.
    double last_certificate_force_target_ =
        std::numeric_limits<double>::infinity();
    std::uint64_t all_obs_revision_ = 0;
    std::uint64_t optimized_all_obs_revision_ = kUnoptimizedObservationRevision;
    // Present in every build. A build without readcon-db leaves the corpus
    // empty; the pointer and string do not depend on USE_READCON_DB.
    gpr::neb::ObservationArchive* observation_archive_ = nullptr;
    std::unique_ptr<readcon_db::Corpus> trace_corpus_;
    std::string trace_con_path_;

    /**
     * Final results
     */
    gpr::Observation middle_point_final;
    double curvature_final;
    gpr::Coord orient_final;
    bool final_converged_ = false;
    double latest_mode_curvature_ = 0.0;
    /// Truncation estimate of the measured mode curvature after a second
    /// separation refined it; zero when the single estimate stood.
    double latest_mode_curvature_resolution_ = 0.0;
    // Rotational angle omega (radians) of the min-mode at the converged
    // midpoint, recorded alongside final_converged_. A small omega certifies
    // that the dimer axis is aligned with the true lowest-curvature eigenvector
    // (the saddle's reaction coordinate), so a flat saddle whose force sits in
    // the (conv_tol, 2 conv_tol) band can be accepted on the angle + negative
    // curvature instead of force alone. NaN until a converged phase records it.
    double final_rotation_omega_ = std::numeric_limits<double>::quiet_NaN();
    double final_rotation_residual_ = std::numeric_limits<double>::infinity();
    // Measured terminal rotation rounds at the current force-converged
    // midpoint; each expansion retains an independent physical direction.
    Eigen::Index measured_rotation_rounds_ = 0;
    // Forward Hessian actions share one midpoint, separation, and physical
    // space. Their Ritz vectors propose rotations; measured endpoints
    // supply the curvature and angle certificates.
    gpr::Observation measured_rotation_reference_;
    double measured_rotation_separation_ = 0.0;
    Eigen::MatrixXd measured_rotation_physical_;
    Eigen::MatrixXd measured_rotation_basis_;
    Eigen::MatrixXd measured_rotation_actions_;
    Eigen::VectorXd last_measured_mode_action_;
    // The measured action has no component outside the retained subspace;
    // its best measured mode is passed to the independent index stencil.
    bool measured_rotation_stationary_ = false;
    // Last measured center handed to a refit; anchors the hyperparameter
    // subset pool of a handed-over archive.
    gpr::Coord hyperparameter_pool_reference_;
    double best_measured_rotation_residual_ =
        std::numeric_limits<double>::infinity();
    double best_measured_rotation_angle_ =
        std::numeric_limits<double>::quiet_NaN();
    double best_measured_rotation_curvature_ =
        std::numeric_limits<double>::quiet_NaN();
    gpr::Coord best_measured_orientation_;
    gpr::Observation best_measured_image1_;

    /**
     * @brief Number of initial observations for counting new evaluations.
     */
    gpr::Index_t N_obs_init = 0;

    /**
     * Zero level of biased potential
     */
    gpr::FieldMatrixd E_zero_level;

    /**
     * GPR model used by the dimer for predict / refit / Cholesky / variance.
     *
     * The dimer either owns its own GP (legacy path: ~owned_gpr_model_~
     * holds the heap allocation, ~gpr_model~ aliases the same pointer)
     * or borrows an externally-owned GP via ~attachExternalGP~
     * (~owned_gpr_model_~ is empty, ~gpr_model~ points at the caller's
     * instance). Either way ~gpr_model~ is the single access point used
     * throughout this translation unit. The destructor releases only
     * the owned variant.
     */
    std::unique_ptr<gpr::GaussianProcessRegression> owned_gpr_model_;
    gpr::GaussianProcessRegression* gpr_model = nullptr;
    bool uses_external_gp_ = false;
    bool preserve_seed_kernel_ = false;

    gpr::StopCriteriaForDimer stop_citeria_dimer;
    gpr::StopCriteriaForDimer stop_citeria_gpr;
    ConvergenceNormType convergence_force_norm = ConvergenceNormType::L2_NORM;
    bool project_rigid_modes_for_convergence_ = false;
    double divisor_stop_criteria_gpr;

    /**
     * Dimer separation (distance from the middle point of the dimer to the two
     * images)
     */
    double dimer_sep;

    /**
     * Maximum number of initial rotations (0 if initial rotations skipped)
     */
    gpr::IterationsLimits max_iter_init_rot;
    bool use_gpr_initial_rotations_ = true;

    gpr::IterationsLimits max_iter_new_pairs;

    gpr::IterationsLimits max_iter_relax_rot;

    bool assume_many_iterations;
    bool evaluate_image1_each_phase_;

    /**
     * Limit for the ratio (< 1) of inter-atomic distances between image and its
     * "nearest" observed data point (the relaxation phase is stopped if
     * 'ratio_at_limit' is reached for any image)
     */
    double ratio_at_limit;

    /**
     * Activation distance for moving+frozen atom pairs (inf if all active)
     */
    double actdist_fro;

    /**
     * Number of outer iterations where the hyperparameter optimization starts
     * from values initialized from the current data range.
     */
    gpr::Index_t num_bigiter_initparam;

    /**
     * Number of outer iterations started from the initial location before
     * switching to the latest converged dimer.
     */
    gpr::Index_t num_bigiter_initloc;

    /**
     * Type of the rotation method
     */
    uint8_t method_rot;

    /**
     * Type of the translation method
     */
    uint8_t method_trans;

    /**
     * Early stopping criteria
     */
    struct early_stopping_t {
        /**
         * @brief The distance metric (e.g., EMD, RMSD) for quantifying the
         * change between two atomic configurations.
         */
        DistanceMetricType _dist_metric;

        /**
         * @brief A fixed distance threshold. This value is used directly when
         * the adaptive threshold mechanism is disabled.
         */
        double _threshold;

        /**
         * @brief A master switch to enable the size-dependent adaptive
         * threshold. If true, the threshold is calculated dynamically using
         * `_adaptive_A` and `_adaptive_floor`. If false, the fixed `_threshold`
         * is used.
         */
        bool _use_adaptive_threshold;

        /**
         * @brief The permissiveness constant for the adaptive threshold.
         *
         * This value controls the overall scale of the threshold, especially
         * for small-to-medium systems, following the relation `thresh ≈ A /
         * sqrt(N)`. A larger 'A' results in a looser (more permissive)
         * threshold. A good starting value for exploratory searches is ~1.3,
         * which yields a threshold of ~0.4 Å for a 10-atom system.
         */
        double _adaptive_A;

        /**
         * @brief The floor value, or minimum threshold, for the adaptive
         * mechanism.
         *
         * This is the most critical parameter for tailoring the check to the
         * specific scientific goal. It prevents the threshold from becoming
         * overly restrictive ("crippling") for very large systems.
         *
         */
        double _adaptive_floor;

        double _adaptive_t_min;
        double _adaptive_delta_explore;
        int _adaptive_half_life;

    } early_params;

    /**
     * Parameters of the translation method.
     */
    gpr::TransitionParameters transition_param;

    /**
     * Legacy pruning fields; the observation-pruning policy was removed
     * from AtomicDimer. These members are kept for input-file compatibility
     * and are not used by any current code path.
     */
    gpr::Index_t start_prune_at;
    gpr::Index_t nprune_vals;

    /**
     * Object for logging
     */
    gpr::io::LogManager log_man;

    /**
     * Just a counter to be returned to EON
     */
    gpr::Index_t totalIterations;

    gpr::Index_t num_of_gen_potential_calls;
    // GPR surrogate call count is read from
    // gpr_model->getNumberOfPotentialCalls()
    Eigen::Index oracle_batch_chunk_ = 0;

    bool profile_phase_timing_ = false;
    bool use_hssvd_analytic_curvature_ = false;
    bool use_sella_internal_ = false;
    /// The inexact-curvature note is one line per search, not one line per
    /// inner rotation.
    bool inexact_curvature_logged_ = false;
    /// Resolve the full GP spectrum and check the lowest transverse mode
    /// with measured forces at each terminal candidate, regardless of its
    /// predicted curvature sign. A negative measured
    /// two-dimensional subspace requests a measured escape and a full refit.
    /// Independent full-Hessian validation determines the saddle index.
    bool want_second_negative_mode_ = false;
    bool external_terminal_certificate_ = false;
    /// A measured higher-order point requires adaptive recovery before
    /// another complete terminal stencil can decide acceptance.
    bool higher_order_restart_ = false;
    void retainMeasuredNegativeSubspace(const Eigen::MatrixXd& hessian,
                                        const gpr::Coord& position);
    /// Order-one search on the fitted surrogate from a measured higher-order
    /// point. Measures and retains a distinct endpoint inside the trust
    /// region; the caller checks physical convergence and saddle index.
    bool escapeByOrderOneSaddleSession(const gpr::Observation& midpoint,
                                       pot::PotentialWrapper& potential,
                                       gpr::Observation& recovery);
    static rgsaddle_status_t orderOneSurface(
        void* user, gpr_rgsaddle_surface_request_t* request);
    static int orderOneHvp(void* user, int64_t n_dof, const double* position,
                           const double* vector, double* action);
    [[nodiscard]] std::vector<std::uint8_t> movingAtomicElements(
        Eigen::Index n_atoms) const;
    bool bindOrderOneSellaSession(
        gpr::neb::RgSellaSaddle& session, gpr::neb::RgsaddleClient& client,
        Eigen::Index n_atoms, const Eigen::VectorXd& start,
        const Eigen::VectorXd& masses, double force_tol,
        const Eigen::VectorXd* mode_seed = nullptr,
        double curvature_seed = std::numeric_limits<double>::quiet_NaN());
    std::optional<double> performSellaInternalRelaxationWithGPR(
        const double stop_dimer_gp, gpr::Observation& middle_point,
        gpr::Coord& orient, gpr::Coord& R_previous, gpr::Coord& orient_previous,
        gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
        const size_t& outer_iter_idx, bool& require_midpoint_oracle,
        DimerSurrogateActionCertificate* action_sink,
        bool stop_after_first_action);
    /// Cartesian Hessian of the last refused midpoint: measured columns
    /// completed by the scaled model. Consumed by the order-one escape.
    Eigen::MatrixXd escape_hessian_;
    /// See setIndexFrequencyResolution.
    double index_frequency_resolution_ = 0.0;
    Eigen::Index last_negative_mode_count_ = -1;
    // Negative eigenpairs of the last surrogate spectrum other than the
    // selected mode: the rank-k correction of the nearest index-one matrix.
    std::vector<std::pair<double, Eigen::VectorXd>> index_one_clamped_modes_;
    /// The projected surrogate Hessian spectrum at the midpoint of the last
    /// full subspace solve: ascending curvatures, Cartesian modes as
    /// columns, and the selected mode. The translation takes its step in
    /// this basis.
    struct SurrogateSpectrum {
        bool valid = false;
        gpr::Coord R;
        Eigen::VectorXd curvatures;
        Eigen::MatrixXd modes;
        Eigen::Index mode_index = -1;
    } surrogate_spectrum_;
    /// The translation step of a first-order saddle search on the
    /// surrogate's quadratic model in the eigenbasis of its projected
    /// Hessian, the selected curvature reversed, bounded by the radius:
    /// the trust-region subproblem solved exactly on its spectrum. False
    /// when no spectrum is recorded at ~R~.
    bool projectedTrustRegionStep(const gpr::Coord& R, const gpr::Coord& F,
                                  double radius, gpr::Coord& R_new);
    /// Rebuild the local translation from the current projected Hessian
    /// when the inverse approximation sends the force residual uphill.
    bool restartLocalTranslation(const gpr::Coord& R,
                                 const gpr::Coord& gradient,
                                 gpr::Coord& orientation, gpr::Coord& R_new,
                                 double& curvature);
    /// Transverse directions whose curvature the oracle measured negative:
    /// the projected step descends along them. Each entry is the Cartesian
    /// direction and its measured curvature.
    std::vector<std::pair<Eigen::VectorXd, double>>
        measured_negative_directions_;
    /// Curvature signs authorize a step only at their measured midpoint.
    gpr::Coord measured_negative_reference_;
    /// The transverse negative surrogate mode the last projected step left
    /// out while it carried more of the residual than the modes the step
    /// acted on; empty when no such request stands.
    Eigen::VectorXd pending_flat_direction_;
    double pending_flat_curvature_ = std::numeric_limits<double>::quiet_NaN();
    /// The last projected step descended along a measured negative
    /// transverse direction, along which the translated force grows by
    /// construction.
    bool last_step_descends_measured_negative_ = false;
    /// Measure the curvature along the pending flat direction with a
    /// central difference across the dimer separation: a negative value
    /// registers the direction for descent, a nonnegative one conditions
    /// the posterior on the pair, which removes the surrogate's claim. True
    /// when the oracle measured the direction negative at this midpoint.
    bool resolveFlatResidualDirection(const gpr::Observation& midpoint,
                                      const gpr::Coord& orientation,
                                      pot::PotentialWrapper& potential);
    // Transverse negative eigenvalues the posterior asserts beyond its own
    // curvature uncertainty; left in the surrogate for the index stencil.
    Eigen::Index last_asserted_negative_modes_ = 0;
    Eigen::VectorXd additional_mode_;
    /// Directions for a fresh measured index stencil at the next geometry.
    /// No curvature sign or oracle value is carried between midpoints.
    Eigen::MatrixXd index_search_directions_;
    double additional_gp_curvature_ = std::numeric_limits<double>::quiet_NaN();
    /// Empirical calibration of the posterior force variance by the last
    /// measured trial: (prediction error)^2 over the variance the walk
    /// stopped on, never below one. The local complement of the model's
    /// leave-one-out calibration, applied to the variance the next walk
    /// stops on.
    double trial_variance_calibration_ = 1.0;
    /// The accepted-center region learned from measured model disagreement.
    /// Its radius survives refits and bounds the whole surrogate phase.
    std::optional<gpr::ScaleFreeTrustRegion> measured_trial_trust_;
    gpr::TrustRadius measured_trial_region_;
    gpr::Coord measured_trial_anchor_;
    bool limitMeasuredTrial(const gpr::Coord& current, gpr::Coord& proposed);
    void setMeasuredTrialAnchor(const gpr::Coord& measured);
    /// Shrinks the accepted-center region after a rejected measured trial
    /// at displacement from the accepted midpoint, and anchors it there,
    /// so the next surrogate phase proposes a shorter step.
    void shrinkMeasuredTrialTrust(double displacement,
                                  const gpr::Coord& accepted);
    /// Oracle failures since the last measured trial.
    int consecutive_oracle_failures_ = 0;
    /// Counts a failed trial evaluation (what names the cause) and throws
    /// std::runtime_error once kMaxConsecutiveOracleFailures is passed.
    void recordOracleTrialFailure(const std::string& what);
    /// The midpoint the final oracle stencil last refused: a refusal at the
    /// same midpoint again is the surrogate's fixed point the oracle
    /// rejects, and no further rows there change it.
    gpr::Coord last_refused_midpoint_;
    /// Complete measured expansion with no resolved negative curvature: the
    /// midpoint it was measured at and its Cartesian Hessian. A refusal
    /// within one dimer separation of that midpoint repeats a measurement
    /// whose forward differences already carry that much truncation.
    gpr::Coord measured_index_zero_midpoint_;
    Eigen::MatrixXd measured_index_zero_hessian_;
    /// Empirical mass-weighted physical curvature resolution (eV/(A^2 amu)).
    double measured_index_zero_resolution_ = 0.0;
    double last_trial_force_variance_ =
        std::numeric_limits<double>::quiet_NaN();
    double model_force_error_ = std::numeric_limits<double>::quiet_NaN();
    double model_force_scale_ = std::numeric_limits<double>::quiet_NaN();
    double model_energy_error_ = std::numeric_limits<double>::quiet_NaN();
    double model_energy_scale_ = std::numeric_limits<double>::quiet_NaN();
    /// UA-Dimer: remove the axial component of the rotational force in the
    /// surrogate's Sigma^{-1} force-variance metric rather than the Euclidean
    /// one (DOI 10.48550/arxiv.2605.24401). Costs one extra variance probe
    /// per rotation, so it is off unless asked for.
    bool uncertainty_aware_rotation_ = false;
    double kappa_dimer_beta_ = 0.0;
    bool kappa_dimer_refining_ = false;
    gpr::neb::RgsaddleClient& saddleClient();
    std::unique_ptr<gpr::neb::RgsaddleClient> kappa_dimer_client_;
    // Owned rgmin translation session. A pointer keeps the public layout
    // stable.
    std::unique_ptr<gpr::optim::RgminStep> rgmin_trans_;
    HssvdModeSelectionPolicy hssvd_mode_selection_policy_ =
        HssvdModeSelectionPolicy::LowestCurvature;
    double accurate_potential_seconds_ = 0.0;
    double gp_optimize_seconds_ = 0.0;
    double gp_predict_seconds_ = 0.0;
    double gp_predict_mean_seconds_ = 0.0;
    double gp_predict_variance_seconds_ = 0.0;
    // Mode timing covers surrogate Hessian preparation and mode extraction.
    double gp_mode_seconds_ = 0.0;
    double gp_fixed_theta_refresh_seconds_ = 0.0;
    gpr::Index_t accurate_potential_calls_ = 0;
    gpr::Index_t gp_optimize_calls_ = 0;
    gpr::Index_t gp_predict_calls_ = 0;
    gpr::Index_t gp_predict_mean_calls_ = 0;
    gpr::Index_t gp_predict_variance_calls_ = 0;
    gpr::Index_t gp_mode_calls_ = 0;

    // Active-frozen-set instrumentation (the CuH2-step failure-mode
    // demonstrator): how many times activateFrozenAtoms grew the active
    // frozen set (each growth forces a full GPR refresh + optimiser-history
    // reset -> the stale-history / bloat stressor) and the latest active
    // frozen-atom count. Logged in the phase-timing summary; zero-cost when
    // profile_phase_timing_ is off.
    gpr::Index_t active_set_change_count_ = 0;
    gpr::Index_t active_frozen_count_ = 0;

    // Variance-gated acquisition: when GPR posterior variance at the
    // query point drops below `config_.accept_tau`, skip the accurate
    // potential evaluation and trust the GP prediction. A zero or
    // negative `accept_tau` disables the gate entirely (preserves the
    // MAP default behaviour). The LAPLACE path provides a calibrated
    // posterior variance that accounts for hyperparameter uncertainty;
    // MAP provides the point-estimate variance.
public:
    struct VarianceGateConfig {
        /// Absolute threshold (in eV^2) below which the posterior
        /// variance at a query triggers a GP-only prediction
        /// (skipping the accurate potential call). <= 0 leaves the
        /// absolute gate disabled and defers to `accept_tau_relative`.
        double accept_tau = 0.0;

        /// Relative threshold expressed as a fraction of the physical
        /// GP signal variance. At gate time the effective absolute
        /// threshold is `accept_tau_relative * output_scale^2 *
        /// magnSigma2(now)`. A unit output scale leaves that product
        /// equal to `accept_tau_relative * magnSigma2(now)`. This
        /// makes the gate system-adaptive: the same relative knob
        /// works on cuh2 (small signal) and PETMAD (larger signal)
        /// without per-fixture tuning. Active only when
        /// `accept_tau <= 0` AND `accept_tau_relative > 0`. A sensible
        /// default for calibrated-variance modes (SVGD/LAPLACE/EB) is
        /// 1e-4 -- posterior standard deviation < 1% of signal
        /// standard deviation triggers the GP-only branch.
        double accept_tau_relative = 0.0;

        /// IMSPE soft-skip threshold. When > 0, after the variance
        /// gate would have fired the oracle (var >= accept_tau), the
        /// dimer additionally computes the force-specific IMSPE score
        ///   S_F(x*) = tr(Sigma_F) - tr(Sigma_F | E(x*), grad E(x*))
        /// over the EMD-filtered recent-query ring buffer. The complete
        /// energy-gradient oracle atom conditions the force target. The oracle
        /// is suppressed (GP-mean used in place) when S(x*) <
        /// imspe_soft_threshold: oracling at x* would not collapse
        /// summed posterior force variance over the dimer's recent novel
        /// exploration neighborhood. The EMD dedup primary gate still
        /// catches genuinely redundant candidates. Default 0 leaves
        /// the soft gate disabled.
        double imspe_soft_threshold = 0.0;

        /// Maximum size of the EMD-filtered query ring buffer used by
        /// the IMSPE soft-skip predicate. Smaller -> faster scoring
        /// but less stable estimates; larger -> better coverage of
        /// the dimer's exploration neighborhood but quadratic K_post
        /// cost. Default 16 balances both on PETMAD-scale problems
        /// where the dimer rarely probes more than a few dozen
        /// distinct geometries inside one burst.
        int imspe_history_size = 16;

        /// Use the GP mean for midpoint candidates inside the EMD
        /// admission reject band instead of paying an accurate oracle
        /// call whose row cannot enter all_obs. The final convergence
        /// certificate still calls the accurate potential when the GP
        /// midpoint satisfies the force threshold.
        bool pre_oracle_emd_near_skip = false;
    };

    void setVarianceGateConfig(const VarianceGateConfig& cfg) noexcept
    {
        variance_gate_ = cfg;
    }
    [[nodiscard]] const VarianceGateConfig& getVarianceGateConfig()
        const noexcept
    {
        return variance_gate_;
    }

    /// Convenience setter for the absolute accept_tau alone; other
    /// fields of the default-constructed VarianceGateConfig are
    /// preserved.
    void setVarianceAcceptTau(double tau) noexcept
    {
        variance_gate_.accept_tau = tau;
    }

#ifdef USE_READCON_DB
    /// Non-owning archive hook, the dimer analogue of the band's:
    /// every accurate evaluation is persisted before training admission,
    /// including repeated, coalesced, and rejected rows. Energies retain
    /// the potential's absolute origin; GP normalization affects only
    /// the active training observations.
    void setObservationArchive(gpr::neb::ObservationArchive* archive) noexcept
    {
        observation_archive_ = archive;
    }

    /// Open a readcon-db Corpus at \p db_path for the dimer trace.
    /// Distinct from ~observation_archive_~ (training ledger).
    void setTraceCorpus(const std::string& db_path);
    [[nodiscard]] readcon_db::Corpus* traceCorpus() const noexcept
    {
        return trace_corpus_.get();
    }
#endif

    /// Record one dimer-trace frame. With a corpus attached, writes a
    /// one-frame CON (energy, frame_index, phase in prebox1) onto the
    /// phase trajectory (1=outer_loop, 2=inner_loop, 3=initial_rotations).
    /// With no corpus, falls through to writeHDF5 when WITH_HDF5.
    void writeTraceFrame(const gpr::Observation& obs, const std::string& phase,
                         size_t idx);

    /// Persist every row of \p obs to the observation archive when one
    /// is attached; a no-op otherwise. Never gates the science path.
    void archiveObservations(const gpr::Observation& obs) noexcept
    {
#ifdef USE_READCON_DB
        if (!observation_archive_) return;
        for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
            if (row >= obs.E.rows() || row >= obs.G.rows()) break;
            const Eigen::VectorXd positions = obs.R.row(row).transpose();
            const Eigen::VectorXd gradient = obs.G.row(row).transpose();
            (void)observation_archive_->append(positions, obs.E(row, 0),
                                               gradient);
        }
#else
        (void)obs;
#endif
    }
    [[nodiscard]] double getVarianceAcceptTau() const noexcept
    {
        return variance_gate_.accept_tau;
    }

    /// Convenience setter for the relative accept_tau alone. The
    /// effective absolute threshold is recomputed on every gate call
    /// from the current physical signal variance, so this setter need
    /// not be re-invoked when SCG re-fits the hyperparameters between
    /// outer iterations.
    void setVarianceAcceptTauRelative(double tau_relative) noexcept
    {
        variance_gate_.accept_tau_relative = tau_relative;
    }
    [[nodiscard]] double getVarianceAcceptTauRelative() const noexcept
    {
        return variance_gate_.accept_tau_relative;
    }
    [[nodiscard]] gpr::Index_t getVarianceSkippedAccurateCalls() const noexcept
    {
        return variance_skipped_accurate_calls_;
    }
    [[nodiscard]] gpr::Index_t getImspeSoftSkippedCalls() const noexcept
    {
        return imspe_soft_skipped_calls_;
    }
    [[nodiscard]] gpr::Index_t getImspeFixedThetaRefreshCalls() const noexcept
    {
        return fixed_theta_refresh_calls_;
    }
    [[nodiscard]] gpr::Index_t getFixedThetaRefreshCalls() const noexcept
    {
        return fixed_theta_refresh_calls_;
    }
    [[nodiscard]] gpr::Index_t getImspeAdmittedNearDuplicateObservations()
        const noexcept
    {
        return imspe_admitted_near_duplicate_observations_;
    }
    /// Number of freshly oracled rows the dimer rejected as EMD
    /// near-duplicates of an existing observation during ~execute~.
    /// A degenerate probe carries no conditioning information; a run
    /// of them is what the early-handback criterion watches.
    [[nodiscard]] gpr::Index_t getDedupRejectedObservations() const noexcept
    {
        return dedup_rejected_observations_;
    }
    /// Alignment-governed termination tolerance alpha_tol. When > 0,
    /// each outer dimer phase computes alpha = abs(dot(d, tau)) between the
    /// current dimer axis and the axis that initialized the burst.
    /// The burst terminates when alpha drops below this tolerance.
    /// <= 0 disables the check.
    void setAlignmentAbortTol(double tol) noexcept
    {
        alignment_abort_tol_ = tol;
    }
    /// Abort the search after ~kMaxConsecutiveDegenerateProbes~ EMD
    /// near-duplicate probes even without an alignment reference. The
    /// burst gets this through its alignment tolerance; a standalone
    /// search (the index-certificate escape) has no reference axis but
    /// the same degenerate-probe loop: the surrogate reports convergence
    /// at a point whose row it already holds, the oracle disagrees, and
    /// every re-measurement coalesces into that row.
    void setAbortOnDegenerateProbes(bool enabled) noexcept
    {
        abort_on_degenerate_probes_ = enabled;
    }
    /// Caller's budget of true potential evaluations. No oracle call is
    /// started that would exceed it; the search then stops with
    /// DimerRelaxationTerminationReason::OracleBudget, unconverged. Zero or
    /// less leaves the search unbounded by calls.
    void setMaxOracleCalls(gpr::Index_t calls) noexcept
    {
        max_oracle_calls_ = calls;
    }
    [[nodiscard]] gpr::Index_t maxOracleCalls() const noexcept
    {
        return max_oracle_calls_;
    }
    /// Wavenumber (cm^-1) below which a mode counts as flat in the
    /// in-search index test: a measured curvature softer than this
    /// displacement's curvature at that wavenumber neither refuses the
    /// midpoint nor is followed. The independent validation reports such
    /// modes as unresolved at the same value.
    void setIndexFrequencyResolution(double wavenumber) noexcept
    {
        index_frequency_resolution_ = wavenumber;
    }
    [[nodiscard]] double indexFrequencyResolution() const noexcept
    {
        return index_frequency_resolution_;
    }
    /// See want_second_negative_mode_.
    void setRejectHigherIndexSurrogateConvergence(bool enabled) noexcept
    {
        want_second_negative_mode_ = enabled;
    }
    [[nodiscard]] bool measuredIndexRecoveryEnabled() const noexcept
    {
        return want_second_negative_mode_ &&
               (!external_terminal_certificate_ || higher_order_restart_);
    }
    /// Hand a force-converged point with a measured negative direction to
    /// the caller's complete-Hessian certificate without rotating its mode.
    /// The caller must resolve the index before accepting the saddle.
    void setExternalTerminalCertificate(bool enabled) noexcept
    {
        external_terminal_certificate_ = enabled;
    }
    [[nodiscard]] Eigen::Index lastNegativeModeCount() const noexcept
    {
        return last_negative_mode_count_;
    }
    /// A converged midpoint whose measured (absolute) energy lies above
    /// ~ceiling~ is not accepted as converged. The escape from a refused
    /// index certificate looks for the saddle downhill of the refused
    /// point along its offending mode, so the saddle it may return lies
    /// below that point; a surrogate overshoot above it during the search
    /// is corrected by its own row and is not an abort. NaN disables.
    void setMeasuredEnergyCeiling(double ceiling) noexcept
    {
        measured_energy_ceiling_ = ceiling;
    }
    /// Absolute energy below which no first-order saddle between the search
    /// endpoints can lie (the higher endpoint energy). A measured
    /// partitioned-RFO refinement that steps below it is abandoned. NaN
    /// disables.
    void setSaddleEnergyFloor(double floor) noexcept
    {
        saddle_energy_floor_ = floor;
    }
    /// Whether the last measured partitioned-RFO refinement ended on an
    /// index-one model inside the force tolerance.
    [[nodiscard]] bool lastRefinementReachedIndexOne() const noexcept
    {
        return last_refinement_reached_index_one_;
    }
    /// Abort the search when a measured midpoint's shortest interatomic
    /// distance drops below ~ratio_at_limit~ times the seed's: the
    /// canonical gprd bound on interatomic distances, applied to the
    /// measured trajectory. A standalone search on a surrogate that does
    /// not hold its rows can slide into a repulsive wall phase after phase
    /// (10_tetrazine: 300 phases to 336 eV/A); the bound ends it at the
    /// first measured collapse.
    void setAbortOnInteratomicCollapse(bool enabled) noexcept
    {
        abort_on_interatomic_collapse_ = enabled;
    }
    /// Keep the caller-supplied dimer axis as the alignment reference when
    /// analytic HS-SVD installs a minimum mode. OCI-NEB enables this because
    /// its supplied axis is the reaction-path tangent: a minimum mode that
    /// rotates away from it belongs to a different channel. Standalone dimer
    /// searches may instead track the first certified HS-SVD mode.
    void setPreserveInitialAlignmentReference(bool enabled) noexcept
    {
        preserve_initial_alignment_reference_ = enabled;
    }
    /// Likelihood noise floor (sigma_n^2, energy units squared) applied
    /// after every internal hyperparameter refit. The dimer's rows come
    /// from the same oracle as the caller's session GP, so its
    /// likelihood must carry the same reported-noise floor; the refit
    /// re-seeds sigma2 from data statistics and would otherwise fit
    /// near-duplicate dimer steps against a vanishing nugget
    /// (near-singular local covariance, garbage min-mode curvature).
    /// NaN or non-positive disables.
    void setLikelihoodNoiseFloorSigma2(double floor_sigma2) noexcept
    {
        likelihood_noise_floor_sigma2_ = floor_sigma2;
    }
    /// @brief Follow the search of the published OTGPD method.
    ///
    /// Selects the OTGPD fit of the owned surrogate and the published
    /// control flow: a refit in every phase, a max-component surrogate stop,
    /// rejection of steps outside the trust region, a restart from the last
    /// surrogate-converged dimer, and every measured midpoint kept. The
    /// search stops on the force and skips certifyExecuteForceStop.
    void setOtgpdSearch(bool enabled);
    [[nodiscard]] bool otgpdSearch() const noexcept
    {
        return otgpd_search_;
    }

    /// Model profile for the SELF-OWNED surrogate built by ~initialize~
    /// from ~empty_obs~. An attached external GP keeps its owner's
    /// profile; the fresh-bootstrap burst must run the same coherent
    /// model family (classic CHEMGP/GPRD_ZBL vs EXTENDED) as the session
    /// it rescues.
    void setSelfOwnedModelProfile(gpr::GPModelProfile profile) noexcept
    {
        self_owned_model_profile_ = profile;
    }
    /// ZBL residual prior mean for the self-owned surrogate; keeps the
    /// fresh-bootstrap burst on the same compression wall as the session
    /// model that hands off to it.
    void setSelfOwnedUseZblPriorMean(bool use) noexcept
    {
        self_owned_use_zbl_prior_mean_ = use;
    }
    void setSelfOwnedUseFfPriorMean(bool use) noexcept
    {
        self_owned_use_ff_prior_mean_ = use;
    }
    [[nodiscard]] double getAlignmentAbortTol() const noexcept
    {
        return alignment_abort_tol_;
    }
    /// When set, the band-tangent alignment-abort leash is suspended once the
    /// dimer is close to its force criterion (largest force component under
    /// twice the dimer convergence force). The controller enables this only for
    /// bursts where the band tangent is an unreliable saddle-mode seed -- the
    /// GP is over-confident-but-inaccurate at the CI, or the CI has reached the
    /// adaptive acceptance threshold. Far from the saddle the leash still
    /// holds, so a burst cannot wander onto a wrong saddle while the force is
    /// large; near the saddle the dimer is free to rotate onto the true local
    /// mode (which legitimately diverges from the coarse chain tangent).
    void setLeashRelaxWhenClose(bool enabled) noexcept
    {
        leash_relax_when_close_ = enabled;
    }
    [[nodiscard]] bool getLeashRelaxWhenClose() const noexcept
    {
        return leash_relax_when_close_;
    }
    void setEvaluateImage1EachPhase(bool enabled) noexcept
    {
        evaluate_image1_each_phase_ = enabled;
    }
    [[nodiscard]] bool getEvaluateImage1EachPhase() const noexcept
    {
        return evaluate_image1_each_phase_;
    }
    void setConvergenceForceNorm(int norm_type) noexcept
    {
        convergence_force_norm = static_cast<ConvergenceNormType>(norm_type);
    }
    void setProjectRigidModesForConvergence(bool enabled) noexcept
    {
        project_rigid_modes_for_convergence_ = enabled;
    }

    /// pot::OracleBatchLayout::chunk of every true-potential call: 0
    /// shares the images out one by one and evaluates a rank's images in
    /// one call, K cuts a call into contiguous chunks of K images.
    void setOracleBatchChunk(Eigen::Index chunk) noexcept
    {
        oracle_batch_chunk_ = chunk < 0 ? 0 : chunk;
    }
    [[nodiscard]] Eigen::Index getOracleBatchChunk() const noexcept
    {
        return oracle_batch_chunk_;
    }

    void setProfilePhaseTiming(bool enabled) noexcept
    {
        profile_phase_timing_ = enabled;
    }
    [[nodiscard]] bool getProfilePhaseTiming() const noexcept
    {
        return profile_phase_timing_;
    }
    void setProfileDimerTimes(bool enabled) noexcept
    {
        setProfilePhaseTiming(enabled);
    }
    [[nodiscard]] bool getProfileDimerTimes() const noexcept
    {
        return getProfilePhaseTiming();
    }
    void setUseHssvdAnalyticCurvature(bool enabled) noexcept
    {
        use_hssvd_analytic_curvature_ = enabled;
    }
    [[nodiscard]] bool getUseHssvdAnalyticCurvature() const noexcept
    {
        return use_hssvd_analytic_curvature_;
    }
    /// @brief Use automatic redundant-internal Sella partitioned-RFO with
    /// analytic GP HVP for surrogate relaxation inside the dimer search.
    void setUseSellaInternal(bool enabled) noexcept
    {
        use_sella_internal_ = enabled;
    }
    /// @brief Return whether automatic internal Sella surrogate relaxation is
    /// enabled.
    [[nodiscard]] bool useSellaInternal() const noexcept
    {
        return use_sella_internal_;
    }
    void setHssvdModeSelectionPolicy(HssvdModeSelectionPolicy policy) noexcept
    {
        hssvd_mode_selection_policy_ = policy;
    }
    // Active-frozen-set instrumentation accessors (CuH2-step demonstrator).
    [[nodiscard]] gpr::Index_t activeSetChangeCount() const noexcept
    {
        return active_set_change_count_;
    }
    [[nodiscard]] gpr::Index_t activeFrozenCount() const noexcept
    {
        return active_frozen_count_;
    }
    void setHdf5TracePath(const std::string& path)
    {
        hdf5_trace_path_ = path;
    }

    /// Enable the UA-Dimer rotational projection
    /// (DOI 10.48550/arxiv.2605.24401).
    void setUncertaintyAwareRotation(bool enabled) noexcept
    {
        uncertainty_aware_rotation_ = enabled;
    }

    /// Exclude molecular rigid rotations from measured orientation searches.
    /// Translations, frozen coordinates and index certification keep their
    /// physical constraints independently of this search-space choice.
    void setProjectMeasuredRotations(bool enabled) noexcept
    {
        project_measured_rotations_ = enabled;
    }

    /// Xiao contour force at nonnegative dimer curvature; the ordinary
    /// dimer force once the curvature along the dimer is negative.
    void setKappaDimer(double beta);
    [[nodiscard]] double kappaDimerBeta() const noexcept
    {
        return kappa_dimer_beta_;
    }

    [[nodiscard]] const std::string& getHdf5TracePath() const noexcept
    {
        return hdf5_trace_path_;
    }
    // The per-iteration dimer trace is a debug artifact; OFF by default so
    // benchmark/production runs never write a shared gpridge_out.h5 that
    // concurrent ranks or successive runs collide on. Setting a path via
    // the CLI enables it.
    void setHdf5TraceEnabled(bool enabled)
    {
        hdf5_trace_enabled_ = enabled;
    }
    [[nodiscard]] bool hdf5TraceEnabled() const noexcept
    {
        return hdf5_trace_enabled_;
    }

private:
    struct LocalPotentialReference {
        const gpr::Observation* measured = nullptr;
        gpr::Observation prediction;
        std::uint64_t factor_epoch = std::numeric_limits<std::uint64_t>::max();
    };
    bool hdf5_trace_enabled_ = false;
    bool project_measured_rotations_ = true;
    std::string hdf5_trace_path_ = "gpridge_out.h5";
    VarianceGateConfig variance_gate_{};
    const gpr::policy::TrainingPolicy* training_policy_ = nullptr;
    std::shared_ptr<const gpr::policy::TrainingPolicy> training_policy_owner_;
    std::uint64_t policy_retained_all_obs_revision_ =
        kUnoptimizedObservationRevision;
    const gpr::policy::TrainingPolicy* policy_retained_owner_ = nullptr;
    bool policy_admission_passthrough_ = false;
    std::vector<DimerPhaseRecord> phase_history_;
    DimerSurrogateActionCertificate first_surrogate_action_;
    DimerRelaxationTerminationReason relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::Unspecified;
    double likelihood_noise_floor_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();
    gpr::GPModelProfile self_owned_model_profile_ =
        gpr::GPModelProfile::EXTENDED;
    bool otgpd_search_ = false;
    bool self_owned_use_zbl_prior_mean_ = false;
    bool self_owned_use_ff_prior_mean_ = false;
    double alignment_abort_tol_ = 0.0;
    bool abort_on_degenerate_probes_ = false;
    gpr::Index_t max_oracle_calls_ = 0;
    std::shared_ptr<const gpr::WallClockLimit> wall_clock_limit_;
    double force_stop_certificate_step_ = gpr::optim::defaultStencilStep();
    gpr::optim::VibrationalStencil vibrational_stencil_ =
        gpr::optim::VibrationalStencil::Full;
    bool force_stop_certified_ = false;
    int force_stop_certificate_calls_ = 0;
    gpr::Observation budget_stop_midpoint_;
    gpr::Coord budget_stop_orientation_;
    bool oracle_budget_unwinds_ = false;
    bool abort_on_interatomic_collapse_ = false;
    bool converged_above_energy_ceiling_ = false;
    double seed_min_interatomic_ = std::numeric_limits<double>::quiet_NaN();
    /// Moving-atom geometry the contact floor is calibrated against: the
    /// dimer's starting midpoint, which the user supplied as ordinary, so an
    /// element floor it violates describes chemical bonding rather than this
    /// potential. Seed observations never calibrate it.
    gpr::Coord contact_reference_geometries_;
    /// Record the seed distance bound and the contact reference geometry
    /// from the starting midpoint.
    void recordContactReferences(const gpr::Observation& middle_point);
    /// Atomic numbers in the contact limiter's coordinate order (moving,
    /// then active frozen); empty when the frame does not resolve them.
    [[nodiscard]] std::vector<int> contactDomainAtomicNumbers(
        Eigen::Index moving_count, Eigen::Index frozen_active_count) const;
    double measured_energy_ceiling_ = std::numeric_limits<double>::quiet_NaN();
    double saddle_energy_floor_ = std::numeric_limits<double>::quiet_NaN();
    bool last_refinement_reached_index_one_ = false;
    bool preserve_initial_alignment_reference_ = false;
    bool leash_relax_when_close_ = false;
    gpr::Index_t variance_skipped_accurate_calls_ = 0;
    gpr::Index_t imspe_soft_skipped_calls_ = 0;
    gpr::Index_t fixed_theta_refresh_calls_ = 0;
    gpr::Index_t imspe_admitted_near_duplicate_observations_ = 0;
    // EMD-filtered ring buffer of recent dimer GP-query points. The
    // IMSPE soft-skip predicate scores a candidate against this set:
    // a low score means oracling the candidate would not collapse
    // summed posterior variance over the dimer's recent novel
    // exploration neighborhood, so the dimer can fall back to the GP
    // mean without losing information.
    Eigen::MatrixXd imspe_query_history_;
    int imspe_query_history_count_ = 0;
    int imspe_query_history_head_ = 0;
    // Returns true if R_query should be soft-skipped. The candidate is
    // judged against the same local IMSPE stencil used by observation
    // admission, keeping oracle scheduling and training-set admission
    // coupled to the same information criterion.
    [[nodiscard]] bool maybeSoftSkipViaImspe(const gpr::Coord& R_query);
    void recordImspeQueryHistory(const gpr::Coord& R_query);
    [[nodiscard]] bool computeImspeAdmissionScore(const gpr::Coord& R_query,
                                                  double& score,
                                                  double& relative_gain,
                                                  bool allow_hssvd_local);
    [[nodiscard]] bool shouldSkipOracleByImspeAdmission(
        const gpr::Coord& R_query);
    [[nodiscard]] bool shouldSkipMidpointOracleByEmdNear(
        const gpr::Observation& obs);
    [[nodiscard]] double forceNormForConvergence(
        const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const;
    [[nodiscard]] double forceNormForConvergence(
        const Eigen::Ref<const Eigen::RowVectorXd>& positions,
        const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const;
    [[nodiscard]] double forceNormForConvergence(
        const gpr::Observation& obs) const;
    [[nodiscard]] double surrogateForceTolerance(
        const gpr::Observation& oracle_middle_point) const;
    [[nodiscard]] double bestObservedForceNorm() const;
    // Reusable scratch observation for the variance probe inside
    // maybeSkipAccurateViaVariance. Keeping it as a member avoids
    // per-call heap allocations for the probe's R / E / G buffers on
    // the hot dimer path.
    gpr::Observation variance_probe_scratch_;

    // EMD near-duplicate rejection at the all_obs entry point.
    //
    // A burst-phase oracle evaluation whose EMD distance
    // (aux::Distance::dist_emd, the same metric the early-stop trust
    // region uses) to its nearest existing observation is below
    // emd_dedup_threshold_ is NOT appended to all_obs: a near-coincident
    // row adds no conditioning information and drives the GP covariance
    // toward rank deficiency, which is what makes per-burst SCG
    // hyperparameter optimisation diverge.
    //
    // The threshold is the dimer finite-difference stencil diameter. A
    // midpoint query inside the stencil is a re-sampling of the local dimer
    // region rather than a distinct training location; the structural
    // image-1 companion bypasses this midpoint filter by construction.
    double emd_dedup_threshold_ = 0.0;
    /// @brief Effective admission threshold.
    ///
    /// The larger of the geometric stencil bound above and
    /// GaussianProcessRegression::informationResolutionFloor. A scale that
    /// is not finite and positive leaves that term unset. Observations
    /// spaced closer than the limit carry no saddle-curvature information
    /// at the prevailing noise level, so admitting them only degrades
    /// conditioning.
    [[nodiscard]] double effectiveEmdDedupThreshold() const;
    /// Smallest pair distance (EMD) between a geometry and the observations,
    /// infinity without one.
    [[nodiscard]] double nearestObservationDistance(const gpr::Coord& R) const;
    [[nodiscard]] double initialRotationStopCriterion() const;
    gpr::Index_t dedup_rejected_observations_ = 0;
    // Consecutive EMD-degenerate (deduped) burst probes. Reset to zero
    // whenever a probe contributes a distinct row. When it reaches
    // kMaxConsecutiveDegenerateProbes the burst is re-probing one region
    // without gathering new data ("GP uncertain / nothing to learn
    // here"); performGPRIterations then aborts the burst early and hands
    // control back to the NEB, alongside the alignment / positive-
    // curvature handback criteria.
    static constexpr gpr::Index_t kMaxConsecutiveDegenerateProbes = 3;
    gpr::Index_t consecutive_degenerate_probes_ = 0;
    /// Position of the last nonterminal convergence certificate (a true
    /// midpoint measurement that missed the force criterion and could not
    /// change the training set). A second certificate at the identical
    /// position is a fixed point of the outer map: the surrogate already
    /// reproduces that row to its noise and cannot move the dimer, so the
    /// search stops instead of spinning to the outer cap (Birkholz 03_hcn:
    /// 300 outers with 11 rows at norm(F) = 0.028).
    Eigen::VectorXd last_nonterminal_certificate_r_;
    bool certificate_fixed_point_ = false;

    // Consecutive burst phases whose GP-surrogate rotation ended without
    // a finite negative-curvature mode. The dimer rotation force is a finite
    // difference of the
    // GP gradient across the dimer separation; it vanishes on a flat or
    // over-smoothed surrogate, so the rotation "converges"
    // (omega < T_anglerot) onto whatever axis it started with without
    // ever rotating. A non-negative GP curvature is the signature of
    // that dead surrogate. Each such phase spends one true image-1
    // evaluation (the AtomicGPDimer interleave) to inject a real
    // curvature sample; the new off-axis gradient observation also
    // steers SCG away from the degenerate hyperparameters that produced
    // the flat surrogate. When the count reaches
    // kMaxUninformativeRotations the true samples have still failed to
    // expose a mode -- the dimer cannot resolve a saddle direction here;
    // the burst is handed back to the NEB alongside the degenerate-probe
    // and alignment criteria.
    static constexpr gpr::Index_t kMaxUninformativeRotations = 3;
    gpr::Index_t consecutive_uninformative_rotations_ = 0;

    // Append `obs` to all_obs when it is EMD-distinct, or when the local
    // IMSPE stencil says an EMD-near row still reduces posterior
    // uncertainty by more than the observation-noise floor.
    bool appendObservationIfInformative(const gpr::Observation& obs);
    bool policySuppressesAccurateCall(const gpr::Observation& obs,
                                      DimerOracleProbeRole role);
    bool policyRetainObservations();
    // Keep the rows of all_obs at accepted (ascending, distinct, not every
    // row); the initial-observation prefix follows the rows.
    void retainObservationRows(const std::vector<int>& accepted);
    // Above max_observations_ rows, FPS-EMD down to seven eighths of the
    // bound (the latest rows, then the farthest in EMD).
    bool boundObservationsToTrajectory();
    bool coalesceObservationIntoNearestEmdRepresentative(
        const gpr::Observation& obs);
    // Append an accurate midpoint witness only when its true force is
    // terminal. A nonterminal EMD-near witness updates the nearest
    // dictionary representative in place, so the GP sees the certificate
    // residual without adding a rank-poor row.
    void appendConvergenceCertificateObservation(const gpr::Observation& obs);

    /// True for a burst that a band started and that hands its image back
    /// when the probes stop adding distinct observations.
    [[nodiscard]] bool handsBackDegenerateProbes() const noexcept
    {
        return alignment_abort_tol_ > 0.0 || abort_on_degenerate_probes_;
    }
    [[nodiscard]] bool shouldAbortDegenerateProbeBurst() const noexcept
    {
        return handsBackDegenerateProbes() &&
               consecutive_degenerate_probes_ >=
                   kMaxConsecutiveDegenerateProbes;
    }
    [[nodiscard]] bool searchStalledOnDegenerateProbes() const noexcept
    {
        return dimerSearchStalled(consecutive_degenerate_probes_);
    }
    [[nodiscard]] bool oracleBudgetSpent() noexcept
    {
        return max_oracle_calls_ > 0 &&
               getNumEvaluations() >= max_oracle_calls_;
    }
    /// True when the budget covers `rows` more oracle evaluations. Inside
    /// execute() an uncovered call throws OracleBudgetExhausted instead;
    /// elsewhere the caller sees a failed measurement. Every oracle call of
    /// the search passes here.
    bool requireOracleBudget(Eigen::Index rows);
    void requireWallClock() const
    {
        if (gpr::collectiveWallClockLimitReached(wall_clock_limit_))
            throw gpr::WallClockLimitReached{};
    }
    /// Measures the index certificate at a force stop of execute(). A stop
    /// it does not certify ends unconverged with UncertifiedForceStop.
    void certifyExecuteForceStop(pot::PotentialWrapper& potential);
    [[nodiscard]] bool shouldProbeImage1ForDegenerateMidpoint() const noexcept
    {
        return !evaluate_image1_each_phase_ &&
               consecutive_degenerate_probes_ >=
                   kMaxConsecutiveDegenerateProbes;
    }

    // Auxiliary counter
    gpr::Index_t file_counter = 0;
    gpr::EnergySurfaceOutputInfo debug_output_info;
    gpr::Index_t debug_level;
    /// Posterior mean Hessian of the last index certificate, in Cartesian
    /// coordinates. A prior only while the midpoint is still
    /// last_certificate_positions_.
    Eigen::MatrixXd last_certificate_hessian_;
    /// Geometry the certificate Hessian was built for.
    gpr::Coord last_certificate_positions_;
    // A local affine correction matches the measured energy and gradient
    // while preserving the posterior Hessian and covariance.
    LocalPotentialReference* local_potential_reference_ = nullptr;
    gpr::optim::SecantHessianConfig secant_config_;
    gpr::optim::SecantHessian secant_hessian_;
    std::vector<gpr::optim::SecantForceSample> secant_force_samples_;
    gpr::optim::SecantCurvatureCounts secant_counts_;
    std::size_t secant_pairs_checked_ = 0;
    bool secant_probe_in_progress_ = false;
    bool secant_orientation_seed_ = true;
    void syncSecantQuadraticPrior();
    /// Feed a true-force measurement to the secant. Its pair counts join the
    /// ledger only when this dimer is the one that measured it.
    void recordTrueForceSecant(const gpr::Observation& observation,
                               gpr::optim::SecantAccounting accounting =
                                   gpr::optim::SecantAccounting::Count);
    void rememberSecantForceSample(const Eigen::VectorXd& position,
                                   const Eigen::VectorXd& gradient,
                                   double energy);
    [[nodiscard]] Eigen::VectorXd secantQuadraticHessianAction(
        const Eigen::VectorXd& direction) const;
    void purchaseSecantConsistency(pot::PotentialWrapper& potential);
    void seedOrientationFromSecant(gpr::Coord& orient) const;
};

} /* namespace atmd */

#include "AtomicDimer.inl"  // inline getters/setters only

#endif /* GPR_GPR_H_ */
