// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * GPR.h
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
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ml/ScaleFreeTrustRegion.h"

#include "../data_types/Field.h"
#include "../managers/io/LogManager.h"
#include "../structures/Structures.h"
#include "auxiliary/ProblemSetUp.h"
#include "covariance_functions/ConstantCF.h"
#include "covariance_functions/SexpatCF.h"
#include "gpr/Enums.h"
#include "ml/GaussianProcessRegression.h"
#include "potentials/PotentialWrapper.h"

namespace gpr {
namespace tests {
class AtomicDimerTest;
}
}  // namespace gpr

namespace atmd {

[[nodiscard]] bool shouldLogDimerFinalState(
    gpr::Index_t debug_level) noexcept;

enum class HssvdModeSelectionPolicy : std::uint8_t {
    LowestCurvature = 0,
    ReferenceConnectedNegative = 1,
};

/// Select an HS-SVD eigenmode. Reference-connected selection follows the
/// negative-curvature mode with greatest overlap to the supplied mode; when
/// no negative mode exists it returns the lowest-curvature mode.
[[nodiscard]] Eigen::Index selectHssvdModeIndex(
    const Eigen::VectorXd& eigenvalues, const Eigen::MatrixXd& eigenvectors,
    const Eigen::VectorXd& reference,
    HssvdModeSelectionPolicy policy) noexcept;

/// Reference-connected OCI mode tracking uses the immutable path axis at each
/// rotation phase. Other dimer policies continue from the current orientation.
[[nodiscard]] const gpr::Coord& selectHssvdModeReference(
    const gpr::Coord& initial_reference,
    const gpr::Coord& current_orientation,
    HssvdModeSelectionPolicy policy,
    bool preserve_initial_reference) noexcept;

/// Nonpositive phase limits leave termination to the dimer's convergence,
/// cycle, curvature, trust, and alignment certificates. Positive limits are
/// explicit caller budgets.
[[nodiscard]] inline bool dimerPhaseBudgetAllows(
    gpr::Index_t phase, gpr::Index_t limit) noexcept
{
    return limit <= 0 || phase < limit;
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

/// Coordinate-resolution geometry identity for dimer cycle certificates.
/// Matches the GPNEB ~positionsCoincide~ threshold: squared Euclidean
/// residual of 1e-12 on the flattened coordinate matrix.
[[nodiscard]] inline bool dimerGeometriesCoincide(const gpr::Coord& a,
                                                  const gpr::Coord& b) noexcept
{
    if (a.rows() != b.rows() || a.cols() != b.cols() || a.size() == 0) {
        return false;
    }
    return (a - b).squaredNorm() <= 1e-12;
}

/// Terminal certificate for a condition-driven dimer relaxation step.
/// ~proposed~ is the map image of ~current~. ~preceding~ is the geometry
/// accepted on the previous inner step (null/empty on the first step).
/// ~force_*~ are surrogate force scales (max abs component) used only to
/// choose the lower-force member of a period-two cycle; ties keep current.
[[nodiscard]] inline DimerRelaxationCycleCertificate
certifyDimerRelaxationCycle(const gpr::Coord& current,
                            const gpr::Coord& proposed,
                            const gpr::Coord* preceding,
                            double force_current,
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

/// A trusted negative-curvature MMF proposal must reduce the translated-force
/// residual. Non-finite residuals terminate in every curvature regime. The
/// strict comparison supplies condition-driven terminality without an
/// iteration count or a fitted progress tolerance.
[[nodiscard]] inline bool shouldTerminateDimerRelaxationForLostProgress(
    double curvature, double current_residual,
    double proposed_residual) noexcept
{
    if (!std::isfinite(current_residual) ||
        !std::isfinite(proposed_residual)) {
        return true;
    }
    return curvature < 0.0 && !(proposed_residual < current_residual);
}

/// A trusted negative-curvature MMF step follows a translated-force root.
/// Backtracking keeps each surrogate proposal on a strict residual descent
/// path; coordinate resolution bounds the search when no descent point exists.
[[nodiscard]] inline bool
shouldBacktrackDimerRelaxationForResidualDecrease(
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
/// posterior action ratio sigma_F^2 / max(||F||^2, tau^2).
///
/// Both sides must be the SAME norm of the same object. The posterior term is
/// read per force component (Linf over the predictive variance vector), so the
/// residual is taken in the matching component norm rather than as an L2
/// aggregate: a trace-summed variance grows with 3N while a converged force
/// does not, so mixing the two makes the test tighten with system size for no
/// physical reason, and a large molecule is refused surrogate steps a small
/// one is granted at identical model quality.
[[nodiscard]] inline double dimerPosteriorActionForceScale(
    double current_residual, double force_tolerance) noexcept
{
    if (!(std::isfinite(current_residual) && current_residual >= 0.0) ||
        !(std::isfinite(force_tolerance) && force_tolerance > 0.0)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::max(current_residual, force_tolerance);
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
    UninformativeRotation,
    AlignmentLoss,
    PhaseBudget,
};

/// Categorical outcome of the first GP-surrogate relaxation action. The
/// certificate records the branch consumed by the dimer rather than a storage
/// revision or a dense-Hessian proxy.
enum class DimerSurrogateActionTermination : std::uint8_t {
    Uncertifiable = 0,
    Continue,
    ForceConverged,
    GeometryCycle,
    InteratomicTrustBoundary,
    IterationBudget,
};

struct DimerSurrogateActionCertificate {
    DimerSurrogateActionTermination termination =
        DimerSurrogateActionTermination::Uncertifiable;
    DimerProposalGlobalizationAction proposal_action =
        DimerProposalGlobalizationAction::OracleTrustedTrial;
    DimerResidualGlobalizationAction residual_action =
        DimerResidualGlobalizationAction::OracleTrustedTrial;
    gpr::Coord mode;
    double curvature = std::numeric_limits<double>::quiet_NaN();
    double rotation_tolerance = std::numeric_limits<double>::quiet_NaN();
    ConvergenceNormType force_norm = ConvergenceNormType::L2_NORM;
    bool valid = false;
};

/// A path-leashed recovery burst accepts only strict progress measured on the
/// true PES. Standalone searches and surrogate-filled phases keep exploring.
[[nodiscard]] DimerOracleProgressAction selectDimerOracleProgressAction(
    bool path_leashed_recovery, bool oracle_certified,
    double best_oracle_force, double trial_oracle_force) noexcept;

/// Use posterior force resolution as the global trust certificate and reserve
/// monotone residual line search for the local minimum-mode root basin.
[[nodiscard]] inline DimerProposalGlobalizationAction
selectDimerProposalGlobalizationAction(double curvature,
                                       double current_residual,
                                       double force_tolerance,
                                       double proposed_force_variance,
                                       double posterior_action_force_scale)
    noexcept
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
    if (!std::isfinite(proposed_force_std) ||
        proposed_force_std >= posterior_action_force_scale) {
        return DimerProposalGlobalizationAction::OracleTrustedTrial;
    }
    if (curvature < 0.0 && current_residual <= force_tolerance) {
        return DimerProposalGlobalizationAction::SearchLocalResidualDescent;
    }
    return DimerProposalGlobalizationAction::AcceptTrustedTrial;
}

/// Variant that lets a resolved posterior keep walking in the local basin.
/// Negative curvature at a resolved posterior is the normal saddle-adjacent
/// state, not evidence against the surrogate: demanding strict per-step
/// residual descent there measures on nearly every inner iteration (25 of 36
/// stops on hermes_singlet_000), because the translated residual often cannot
/// decrease along a translation-only segment while the dimer still needs to
/// rotate. The unresolved regime keeps the full gating unchanged.
[[nodiscard]] inline DimerProposalGlobalizationAction
selectDimerProposalGlobalizationActionResolvedWalk(
    double curvature, double current_residual, double force_tolerance,
    double proposed_force_variance, double posterior_action_force_scale)
    noexcept
{
    const DimerProposalGlobalizationAction gated =
        selectDimerProposalGlobalizationAction(
            curvature, current_residual, force_tolerance,
            proposed_force_variance, posterior_action_force_scale);
    if (gated == DimerProposalGlobalizationAction::SearchLocalResidualDescent) {
        return DimerProposalGlobalizationAction::AcceptTrustedTrial;
    }
    return gated;
}

[[nodiscard]] inline DimerProposalGlobalizationAction
selectDimerProposalGlobalizationAction(double curvature,
                                       double current_residual,
                                       double force_tolerance,
                                       double proposed_force_variance) noexcept
{
    return selectDimerProposalGlobalizationAction(
        curvature, current_residual, force_tolerance,
        proposed_force_variance, force_tolerance);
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
    return selectDimerResidualGlobalizationAction(
        curvature, current_residual, backtrack_accepted);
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
     * @brief Curvature of the converged min-mode (negative at a saddle).
     */
    double getLatestModeCurvature() const noexcept
    {
        return latest_mode_curvature_;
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
        return final_converged_ && std::isfinite(final_rotation_omega_) &&
               stop_citeria_dimer.angle_rotation > 0.0 &&
               final_rotation_omega_ <= stop_citeria_dimer.angle_rotation &&
               std::isfinite(latest_mode_curvature_) &&
               latest_mode_curvature_ < 0.0;
    }

    /**
     * @brief Return final force at the middle point.
     */
    [[nodiscard]] inline Eigen::VectorXd getFinalForceAtMidPoint() const;

    /**
     * @brief Return final force in the configured convergence norm.
     */
    [[nodiscard]] inline double getFinalForceNormForConvergence() const;

    /**
     * @brief Return final coordinates of the middle point.
     */
    [[nodiscard]] inline Eigen::VectorXd getFinalCoordOfMidPoint() const;

    /**
     * @brief Return the total number of force calls
     */
    [[nodiscard]] inline gpr::Index_t getTotalForceCalls() const;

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
        gpr::Coord position;      ///< midpoint coordinates (1 x D)
        gpr::Coord gradient;      ///< midpoint gradient (1 x D)
        double energy = 0.0;      ///< energy relative to E_zero_level
        double curvature = 0.0;   ///< dimer curvature estimate this phase
        double reference_alignment =
            std::numeric_limits<double>::quiet_NaN();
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
     * @param T The potential object pointer
     */
    void callGeneralPotentialFromEON(
        const gpr::vector3_reg (&cell_dimensions)[3],
        gpr::Observation& mid_point, pot::PotentialWrapper& potential);

    /**
     * @brief Final convergence test for force.
     *
     * @detail Function find maximum absolute component of the force acting on
     * the middle point of the dimer and returns \e true if the value is less
     * than \e T_dimer.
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
     * @param orient The orientation coordinates
     * @param stop_criteria The final convergence threshold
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

    /// Route accurate observations through the EMD/IMSPE admission gate
    /// before they reach the training set. The published implementation
    /// appends every accurate evaluation unconditionally; the gate exists
    /// for the NEB burst, whose per-burst SCG sees near-duplicate rows the
    /// dimer's own trajectory does not produce. Off by default, so a
    /// standalone dimer keeps every measurement it pays for.
    bool oracle_admission_gate_ = false;

public:
    void setOracleAdmissionGate(bool enabled) noexcept
    {
        oracle_admission_gate_ = enabled;
    }
    [[nodiscard]] bool getOracleAdmissionGate() const noexcept
    {
        return oracle_admission_gate_;
    }

private:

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
    std::pair<gpr::Coord, double> estimateLowestModeAndCurvatureFromGP(
        const gpr::Coord& R, const gpr::Coord* seed_orient = nullptr);
    gpr::Coord estimateLowestModeFromGP(
        const gpr::Coord& R, const gpr::Coord* seed_orient = nullptr);

    void optimizeGPRModel();
    /// Re-impose the caller-supplied likelihood noise floor after a
    /// hyperparameter refit (see setLikelihoodNoiseFloorSigma2).
    void applyLikelihoodNoiseFloorAfterRefit();
    void refreshGPRModelFixedTheta();
    bool refreshGPRModelFixedThetaIfObjectiveStationary();
    void calculateApproximatePotential(gpr::Observation& obs);
    void calculateApproximateVariance(gpr::Observation& obs);
    /// Whether the posterior can see the force a surrogate convergence claim
    /// reports. A claim below the posterior spread at that geometry carries
    /// no information and must not become the continuation anchor.
    [[nodiscard]] bool surrogateClaimIsSupported(
        const gpr::Observation& middle_point, const gpr::Coord& orient,
        double claimed_force);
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
                          gpr::Coord& R_new);

    struct InterAtomicTrustDistance {
        double distance = std::numeric_limits<double>::infinity();
        double threshold = 0.0;
    };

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

    // Returns curvature
    double performRotationAndTranslationWithGPR(
        const double stop_dimer_gp, gpr::Observation& middle_point,
        gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
        gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
        gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
        const size_t& outer_iter_idx, bool& require_midpoint_oracle,
        DimerSurrogateActionCertificate* first_action = nullptr,
        bool stop_after_first_action = false);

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
    void markGPRModelOptimizedForObservedData() noexcept
    {
        optimized_all_obs_revision_ = all_obs_revision_;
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

    /**
     * Coordinates, energies and gradients of all observation points (N_obs x D)
     */
    gpr::Observation all_obs;
    std::uint64_t all_obs_revision_ = 0;
    std::uint64_t optimized_all_obs_revision_ = kUnoptimizedObservationRevision;

    /**
     * Final results
     */
    gpr::Observation middle_point_final;
    double curvature_final;
    gpr::Coord orient_final;
    bool final_converged_ = false;
    double latest_mode_curvature_ = 0.0;
    // Rotational angle omega (radians) of the min-mode at the converged
    // midpoint, recorded alongside final_converged_. A small omega certifies
    // that the dimer axis is aligned with the true lowest-curvature eigenvector
    // (the saddle's reaction coordinate), so a flat saddle whose force sits in
    // the (conv_tol, 2 conv_tol) band can be accepted on the angle + negative
    // curvature instead of force alone. NaN until a converged phase records it.
    double final_rotation_omega_ = std::numeric_limits<double>::quiet_NaN();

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

    gpr::IterationsLimits max_iter_new_pairs;

    gpr::IterationsLimits max_iter_relax_rot;

    // Default-initialized: initialize() overwrites from the input
    // parameters; before that, defineStartPath reads it and an
    // indeterminate value silently selects the restart policy.
    bool assume_many_iterations = false;
    /// Monotone (best-midpoint/divisor) surrogate stop threshold for the
    /// classic walk, in place of the published current-anchor form. The
    /// current-anchor form loosens after a handback at a worse geometry --
    /// an anchor at 31 eV/A licenses a threshold of 3.1 -- so the next phase
    /// stops early at a poorly relaxed point and produces the next
    /// overshoot.
    ///
    /// Off by default, because that loosening is the negative feedback the
    /// published loop relies on: a bad measurement widens the tolerance, the
    /// next walk therefore stops near the anchor and re-measures there, and
    /// the search is pulled back. Pinning the tolerance at the best force
    /// ever seen removes it. Measured on singlet/017, the threshold froze at
    /// 0.2029 from the third phase while the anchor's true force ran to
    /// 7.9e9 eV/A over 300 phases, the interatomic rail firing three times
    /// in all of them. Earlier readings that favoured the monotone form were
    /// taken while the continuation anchor was separately disabled, so no
    /// walk could chase the frozen tolerance far enough to diverge.
    bool monotone_surrogate_threshold_ = false;
    /// Require a surrogate convergence claim to exceed the posterior spread
    /// at the same geometry before it becomes the continuation anchor. The
    /// published loop chains every relaxed midpoint unconditionally, so this
    /// is an addition on top of it, and it is off by default: the walk
    /// consults it exactly when it has relaxed, where the claim is small by
    /// construction and the spread at an extrapolated geometry is not, so
    /// the requirement is never met. Measured on the reference fixtures it
    /// fired on every phase of every cell, no phase recorded a stop point,
    /// and each phase re-entered at the initial geometry.
    bool surrogate_claim_gate_ = false;
    /// Measure the inner relaxation phase on the largest force component, as
    /// the published loop does, independently of the norm configured for the
    /// final criterion. Off leaves both on the configured norm.
    bool published_surrogate_force_metric_ = true;
    /// Refresh the scale of the sqrt-t prior on magnSigma2 from the current
    /// energy range on every relaxation phase, as the published loop does by
    /// letting that argument default. Off freezes it at the phase-zero range.
    bool refresh_signal_prior_each_phase_ = false;
    /// Grow the early-stop rail with the data instead of holding it at a flat
    /// bound. The published constructor turns this on and its initialiser
    /// overwrites only the metric and the flat threshold, so the flat value
    /// its configuration carries is never the bound that governed the runs.
    /// On by default: paired against the flat bound over two disjoint samples
    /// of the Hermes set the calls fall from 180 to 160 and from 132 to 105,
    /// with singlet/117 going 52 to 33 and singlet/066 46 to 33.
    bool adaptive_es_threshold_ = true;
    /// Deep-walk rescue: a cell whose phases keep exhausting the inner
    /// iteration budget earns the deep threshold surface (divisor raised,
    /// adaptive early stop off) for the remainder of the search. The deep
    /// surface converges the stalled tail cells but costs ordinary cells
    /// at fleet scale, so it is an escalation, never a default.
    bool deep_rescue_engaged_ = false;
    gpr::Index_t consecutive_budget_cut_phases_ = 0;
    /// Count of detected SCF-sheet inconsistencies (midpoint-rule
    /// violations between near rows).
    gpr::Index_t seam_events_ = 0;
    static constexpr gpr::Index_t kDeepRescuePatience = 3;
    /// Phases without a best-force improvement, while far from tolerance,
    /// before the rescue engages. Healthy approaches improve their best
    /// every few phases; endgame plateaus are excluded by the force gate.
    static constexpr gpr::Index_t kDeepRescuePlateauPatience = 15;
    static constexpr double kDeepRescueDivisor = 200.0;
    double rescue_best_force_seen_ = std::numeric_limits<double>::infinity();
    gpr::Index_t phases_since_best_improved_ = 0;
    /// Reject a relaxation phase whose measured force is worse than the force
    /// it started from: re-enter the next phase from the anchor rather than
    /// the geometry the walk reached, and narrow the corridor that licensed
    /// the excursion. The observation is kept either way.
    bool outer_trust_rejection_ = false;
    /// Apply the anchor-distance excursion bound in the classic walk too. The
    /// interatomic rail measures proximity to the observations, not how far
    /// the walk has travelled, and a long excursion can stay well inside it.
    bool classic_excursion_bound_ = false;
    /// Stop the inner walk once successive iterations stop reducing the
    /// surrogate force by this relative amount. Zero leaves the walk running
    /// to the configured tolerance. A fixed depth costs a few iterations on a
    /// small model and grinds where every prediction is expensive.
    double inner_stagnation_tol_ = 0.0;
    /// Break exact anchor replays by re-seeding the start orientation. Fires
    /// only when the phase anchor repeats bit-near-identically, which the
    /// deterministic loop can never escape on its own.
    bool replay_kick_ = true;
    gpr::Coord phase_replay_anchor_;
    gpr::Index_t replay_anchor_repeats_ = 0;
    gpr::Index_t replay_escapes_used_ = 0;
    static constexpr gpr::Index_t kMaxReplayEscapes = 8;
    /// Below this the surrogate force is the pure prior, not a relaxation:
    /// physical saddle forces pass at 1e-3 to 1e-2 and exact zeros only
    /// come from a vanished kernel tail.
    static constexpr double kPurePriorForceTol = 1e-8;
    /// The published max_energy bound: an oracle answer this far above the
    /// first measured energy is outside the model's domain.
    double max_energy_above_start_ = 10.0;
    double first_oracle_energy_ = std::numeric_limits<double>::quiet_NaN();
    bool last_row_rejected_energy_ = false;
    gpr::Index_t energy_rejected_handbacks_ = 0;
    /// Scale the next phase's relaxation depth by the surrogate's measured
    /// calibration at the last handback. On by default: the excess against
    /// the reference is concentrated in the high-force approach (31 phases
    /// against 6 above 1 eV/A on the paired cell), which is exactly where
    /// the miscalibration pulls the depth back to the published tenth, and
    /// it is the configuration that converged the phase-cap tail.
    bool adaptive_depth_ = true;
    double miscalibration_tolerance_ = 200.0;
    /// Earned relaxation depth: starts at the published shallow tenth and
    /// at most doubles per calibrated handback toward the configured
    /// divisor; a lie caps it at tolerance over the miscalibration at
    /// once. Slow recovery is the point -- an instant reset two-cycles.
    double effective_divisor_ = 10.0;
    double last_claimed_force_ = std::numeric_limits<double>::quiet_NaN();
    /// Measured-to-claimed force ratio at the last oracle handback; 1 is a
    /// calibrated surrogate, large is over-confident.
    double force_miscalibration_ = std::numeric_limits<double>::quiet_NaN();
    static constexpr gpr::Index_t kInnerStagnationPatience = 3;
    /// Multiplier on the early-stop corridor, halved on a rejected phase and
    /// doubled back toward one on an accepted one.
    double outer_trust_scale_ = 1.0;
    double outer_trust_min_scale_ = 0.125;
    /// Absolute rail (Angstrom) from the NEAREST observation; zero disables,
    /// which is the default. The reference parameter set declares and
    /// documents disp_max for this purpose but its dimer never reads the
    /// value, so the rail has never run there and is not fed from the
    /// configuration here either.
    double max_displacement_from_data_ = 0.0;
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

    // Dimensionless fraction of the training set's median pairwise spread
    // that a surrogate excursion may cover before the walk is handed back to
    // the true potential. Degree-1 homogeneity of the median pairwise
    // distance makes the resulting radius scale with the system, so this
    // constant carries no length units and needs no per-system tuning
    // (ScaleFreeTrustRegion.h states the same property for the band metric).
    /// One geometry the surrogate walk visited, with the posterior spread
    /// already computed there. The walk evaluates both every inner iteration
    /// and then discards all but the last; retaining them turns the dimer's
    /// continuous excursion into the discrete candidate set the acquisition
    /// strategies in gpr/neb/AcquisitionStrategy.h are written against.
    struct SurrogateCandidate {
        gpr::Coord positions;
        gpr::Coord orientation;
        /// Per-component predictive force variance at this geometry.
        double force_variance = 0.0;
        /// Translated-force residual the walk saw here.
        double residual = std::numeric_limits<double>::infinity();
        /// Excursion from the phase anchor, for the trust filter.
        double excursion = 0.0;
        bool valid = false;
    };

    std::vector<SurrogateCandidate> surrogate_candidates_;

    /// Spend the oracle call on an acquisition-selected geometry rather than
    /// the walk's endpoint.
    ///
    /// MEASURED NEGATIVE on the published Hermes fixtures at HF/3-21G, in
    /// three variants, and kept only as an opt-in experiment:
    ///   - variance over visited geometries: 171 vs 166 calls over five cells,
    ///     because scoring on uncertainty picks points the walk already passed
    ///     and trades position for information;
    ///   - constrained to non-regressing candidates: admissible picks collapse
    ///     to 0-8 from 6-17 and calls move by ~1, because on a descending walk
    ///     the endpoint already IS the best-residual point;
    ///   - forward probing along the travel direction: worse again once the
    ///     L-BFGS-history corruption was fixed, and still unproven.
    /// The headroom is small because the oracle-call count on a 48-DOF system
    /// is near what the information content allows: the published 16-37 calls
    /// per system already buy 768-1776 gradient components. Acquisition within
    /// a single search is not where a multiple comes from; a prior shared
    /// across chemically related systems is.
    bool use_surrogate_acquisition_ = false;
    /// Acquisition places the call at the farthest certified point of the
    /// walk (max progress) instead of the least certain admissible one.
    bool surrogate_acquisition_progress_ = false;

    /// Run the published relaxation loop: each phase relaxes on the surrogate
    /// until the surrogate force converges, the inner-iteration cap is hit, or
    /// the interatomic log-distance guard fires, with no posterior gating.
    /// The certified walk (default) additionally measures on posterior force
    /// resolution, negative-curvature residual stalls, and the excursion
    /// radius, which shortens phases and spends more oracle calls.
    bool classic_surrogate_walk_ = false;

    /// Certified gating in the data-sparse regime, classic continuation once
    /// the posterior is resolved: the SearchLocalResidualDescent branch is
    /// treated as a trusted trial, everything else is unchanged.
    bool hybrid_resolved_walk_ = false;

    /// Adaptive pruning of the training set by the exact block-downdate
    /// influence at the current dimer location. Off by default, matching the
    /// GPNEB gating of the same machinery.
    bool use_adaptive_prune_ = false;

    /// Measurement-placement license as a fraction of the median training
    /// spread; zero inherits the walk rail. Wider than the walk rail is the
    /// max-progress algorithm: measurements are ground truth and may land
    /// ahead of where the surrogate is trusted to walk.
    double measure_distance_fraction_ = 0.0;

    /// Stop the walk when the proposal is further than this fraction of the
    /// median training spread from the NEAREST observation. Zero disables.
    /// Distance to data, not distance to the phase anchor: the anchor form
    /// cuts corridor walks that never leave the data and licenses early walks
    /// that leave it immediately.
    double data_distance_fraction_ = 0.0;

    /// Anchor the walk's data-distance rail on the median interatomic scale
    /// of the newest observation instead of the between-observation spread.
    /// The spread starts at the initial dimer displacement and throttles the
    /// walk to a single step per phase exactly when reach pays; the
    /// interatomic median is O(bond length) from the first observation.
    bool data_distance_interatomic_ = false;

    /// Count of handbacks where acquisition moved the measurement off the
    /// endpoint, for the benchmark summary.
    std::size_t surrogate_acquisition_picks_ = 0;

public:
    inline void setSurrogateAcquisition(bool enabled) noexcept
    {
        use_surrogate_acquisition_ = enabled;
    }
    [[nodiscard]] bool getSurrogateAcquisition() const noexcept
    {
        return use_surrogate_acquisition_;
    }
    inline void setSurrogateAcquisitionProgress(bool enabled) noexcept
    {
        surrogate_acquisition_progress_ = enabled;
    }
    /// Excursion radius floor as a fraction of the median training spread.
    inline void setSurrogateExcursionRadiusFraction(double fraction) noexcept
    {
        if (std::isfinite(fraction) && fraction > 0.0) {
            surrogate_excursion_radius_fraction_ = fraction;
        }
    }
    [[nodiscard]] double getSurrogateExcursionRadiusFraction() const noexcept
    {
        return surrogate_excursion_radius_fraction_;
    }
    /// Select the published relaxation loop (no posterior gating) over the
    /// certified walk.
    inline void setClassicSurrogateWalk(bool classic) noexcept
    {
        classic_surrogate_walk_ = classic;
    }
    [[nodiscard]] bool getClassicSurrogateWalk() const noexcept
    {
        return classic_surrogate_walk_;
    }
    /// Certified gating while the posterior is unresolved, classic
    /// continuation once it resolves.
    inline void setHybridResolvedWalk(bool hybrid) noexcept
    {
        hybrid_resolved_walk_ = hybrid;
    }
    [[nodiscard]] bool getHybridResolvedWalk() const noexcept
    {
        return hybrid_resolved_walk_;
    }
    /// Adaptive influence pruning of the training set.
    inline void setAdaptivePrune(bool enabled) noexcept
    {
        use_adaptive_prune_ = enabled;
    }
    [[nodiscard]] bool getAdaptivePrune() const noexcept
    {
        return use_adaptive_prune_;
    }
    /// One minimum-influence row per call; see the implementation notes.
    int pruneObservationsAdaptive(const gpr::Observation& query_point);

    /// Median pair distance within one flattened geometry row: the physical
    /// length unit for measurement reach, stable from the first observation.
    static double medianInteratomicScale(
        const Eigen::Ref<const Eigen::RowVectorXd>& geometry);

    /// Data-distance bound as a fraction of the median training spread.
    inline void setDataDistanceFraction(double fraction) noexcept
    {
        if (std::isfinite(fraction) && fraction >= 0.0) {
            data_distance_fraction_ = fraction;
        }
    }
    [[nodiscard]] double getDataDistanceFraction() const noexcept
    {
        return data_distance_fraction_;
    }
    inline void setDataDistanceInteratomic(bool enabled) noexcept
    {
        data_distance_interatomic_ = enabled;
    }
    inline void setMonotoneSurrogateThreshold(bool enabled) noexcept
    {
        monotone_surrogate_threshold_ = enabled;
    }
    inline void setSurrogateClaimGate(bool enabled) noexcept
    {
        surrogate_claim_gate_ = enabled;
    }
    inline void setPublishedSurrogateForceMetric(bool enabled) noexcept
    {
        published_surrogate_force_metric_ = enabled;
    }
    inline void setRefreshSignalPriorEachPhase(bool enabled) noexcept
    {
        refresh_signal_prior_each_phase_ = enabled;
    }
    inline void setAdaptiveEarlyStopThreshold(bool enabled) noexcept
    {
        adaptive_es_threshold_ = enabled;
        early_params._use_adaptive_threshold = enabled;
    }
    inline void setOuterTrustRejection(bool enabled) noexcept
    {
        outer_trust_rejection_ = enabled;
    }
    inline void setClassicExcursionBound(bool enabled) noexcept
    {
        classic_excursion_bound_ = enabled;
    }
    inline void setInnerStagnationTolerance(double tol) noexcept
    {
        if (std::isfinite(tol) && tol >= 0.0) inner_stagnation_tol_ = tol;
    }
    inline void setMaxEnergyAboveStart(double bound) noexcept
    {
        if (std::isfinite(bound)) max_energy_above_start_ = bound;
    }
    inline void setAdaptiveDepth(bool enabled) noexcept
    {
        adaptive_depth_ = enabled;
    }
    /// Numerator of the calibration throttle: the adaptive depth divisor
    /// is tolerance / miscalibration, clamped to [10, divisor], where the
    /// miscalibration is the measured-to-claimed force ratio at the last
    /// handback. Larger tolerates a more over-confident surrogate before
    /// shortening the phase.
    inline void setMiscalibrationTolerance(double tol) noexcept
    {
        if (std::isfinite(tol) && tol > 0.0) miscalibration_tolerance_ = tol;
    }
    inline void setMaxInitialRotations(gpr::Index_t n) noexcept
    {
        max_iter_init_rot.outer = n;
    }
    /// Cap on inner surrogate-walk iterations per relaxation phase. Extra
    /// iterations cost surrogate evaluations only, never oracle calls; a
    /// truncated walk hands back a mid-descent geometry the oracle then
    /// measures.
    inline void setMaxInnerIterations(gpr::Index_t n) noexcept
    {
        if (n > 0) max_iter_new_pairs.inner = n;
    }
    [[nodiscard]] double getInnerStagnationTolerance() const noexcept
    {
        return inner_stagnation_tol_;
    }
    [[nodiscard]] bool getClassicExcursionBound() const noexcept
    {
        return classic_excursion_bound_;
    }
    /// Divisor setting the inner relaxation tolerance as a fraction of the
    /// force measured at the anchor. Larger relaxes further per phase, which
    /// is only useful while a corridor bounds how far the walk may travel.
    inline void setSurrogateToleranceDivisor(double divisor) noexcept
    {
        if (std::isfinite(divisor) && divisor > 0.0)
            divisor_stop_criteria_gpr = divisor;
    }
    [[nodiscard]] bool getOuterTrustRejection() const noexcept
    {
        return outer_trust_rejection_;
    }
    /// Select the metric the early-stop rail measures distance to the
    /// observations in. The max1DLog branch replaces the configured bound
    /// with |log(ratioAtLimit)|, so selecting it discards both the metric and
    /// the threshold the configuration asked for.
    inline void setEarlyStopDistanceMetric(DistanceMetricType metric) noexcept
    {
        early_params._dist_metric = metric;
    }
    [[nodiscard]] DistanceMetricType getEarlyStopDistanceMetric() const noexcept
    {
        return early_params._dist_metric;
    }
    [[nodiscard]] bool getAdaptiveEarlyStopThreshold() const noexcept
    {
        return adaptive_es_threshold_;
    }
    [[nodiscard]] bool getRefreshSignalPriorEachPhase() const noexcept
    {
        return refresh_signal_prior_each_phase_;
    }
    [[nodiscard]] bool getPublishedSurrogateForceMetric() const noexcept
    {
        return published_surrogate_force_metric_;
    }
    [[nodiscard]] bool getSurrogateClaimGate() const noexcept
    {
        return surrogate_claim_gate_;
    }
    [[nodiscard]] bool getDataDistanceInteratomic() const noexcept
    {
        return data_distance_interatomic_;
    }
    inline void setMeasureDistanceFraction(double fraction) noexcept
    {
        if (std::isfinite(fraction) && fraction >= 0.0) {
            measure_distance_fraction_ = fraction;
        }
    }
    /// Anchor the self-tuning excursion radius at tau * (median training
    /// spread). Zero leaves only the static radius floor, which never grows
    /// with demonstrated surrogate quality.
    inline void setSurrogateExcursionTau(double tau) noexcept
    {
        if (std::isfinite(tau) && tau >= 0.0) {
            surrogate_excursion_tau_ = tau;
        }
    }
    [[nodiscard]] double getSurrogateExcursionTau() const noexcept
    {
        return surrogate_excursion_tau_;
    }
    [[nodiscard]] std::size_t surrogateAcquisitionPicks() const noexcept
    {
        return surrogate_acquisition_picks_;
    }

private:

    /// Retain one visited geometry as an acquisition candidate. Bounded: the
    /// buffer holds at most imspe_history_size entries and overwrites oldest
    /// first, so a long excursion cannot grow it without limit.
    void recordSurrogateCandidate(const gpr::Coord& positions,
                                  const gpr::Coord& orientation,
                                  double force_variance, double residual,
                                  double excursion);

    /// Probe geometries the walk has NOT visited, along the direction it was
    /// travelling, and retain them as candidates.
    ///
    /// Harvesting visited geometries cannot reduce oracle calls: on a
    /// descending walk the endpoint is already the best-residual point, so a
    /// progress-preserving selection over the trajectory almost always picks
    /// the endpoint itself (measured: admissible picks collapse to 0-8 per
    /// cell from 6-17 once progress is required, and call counts move by ~1).
    /// Choosing where to measure means proposing geometries ahead of the walk,
    /// not behind it. Each probe costs one GP variance evaluation -- 5% of
    /// runtime by the phase profile -- and no oracle call.
    void probeForwardCandidates(const gpr::Coord& from,
                                const gpr::Coord& step,
                                const gpr::Coord& orientation, double radius,
                                double endpoint_residual);

    /// Index of the candidate an oracle call should be spent on, or -1 when
    /// none is admissible. Candidates beyond @p radius from the phase anchor
    /// are extrapolation; candidates whose residual is worse than
    /// @p endpoint_residual would trade position for information and are
    /// excluded too.
    [[nodiscard]] int selectSurrogateCandidate(
        double radius, double endpoint_residual) const;

    /// Fraction of the training spread a surrogate excursion may cover.
    /// Non-positive disables the bound entirely, which is the default: the
    /// bound measured net negative on calls (a bare bound only makes the walk
    /// yield earlier; singlet_001 30 -> 35) and the rho adaptation intended to
    /// fix that collapsed the radius near convergence until three cells that
    /// converged without it stopped converging. Both failure modes are now
    /// repaired, but the combination is still unproven, so it is opt-in.
    double surrogate_excursion_tau_ = 0.0;

    /// Radius floor as a fraction of the median pairwise training spread.
    /// With tau = 0 this floor is the excursion bound the walk actually feels,
    /// and it decides how far the surrogate may travel before an oracle call.
    /// Measured on the Hermes cells at HF/3-21G: removing the bound entirely
    /// costs calls (hermes_singlet_079 30 -> 43, hermes_singlet_000 39 -> 48),
    /// so the bound earns its place and only its magnitude is open.
    double surrogate_excursion_radius_fraction_ = 0.05;

    /// Self-tuning excursion radius. A bare bound only ever makes the walk
    /// yield earlier, which costs oracle calls (measured: singlet_001 30 -> 35
    /// with the bound and no adaptation). The TREGO ratio of realized to
    /// predicted residual improvement grows the radius while the surrogate is
    /// demonstrably predictive and shrinks it when it is not, so a better GP
    /// converts into longer trusted excursions and therefore fewer calls.
    gpr::ScaleFreeTrustRegion surrogate_trust_;
    bool surrogate_trust_initialized_ = false;
    /// True residual at the start of the current relaxation phase, and the
    /// residual the surrogate predicted for the geometry it handed back.
    double phase_entry_residual_ = std::numeric_limits<double>::quiet_NaN();
    double phase_predicted_residual_ = std::numeric_limits<double>::quiet_NaN();

    /// Fold one completed phase into the radius: rho = realized improvement /
    /// predicted improvement, measured from the phase entry residual.
    void updateSurrogateTrustFromPhase(double measured_residual);
    /// tau * median pairwise distance over the current training geometries.
    /// Non-finite or non-positive when no spread is available, in which case
    /// the caller leaves the excursion unbounded and the resolution gate is
    /// the only handback trigger.
    [[nodiscard]] double surrogateExcursionRadius() const;

    bool profile_phase_timing_ = false;
    bool use_hssvd_analytic_curvature_ = false;
    HssvdModeSelectionPolicy hssvd_mode_selection_policy_ =
        HssvdModeSelectionPolicy::LowestCurvature;
    double accurate_potential_seconds_ = 0.0;
    double gp_optimize_seconds_ = 0.0;
    double gp_predict_seconds_ = 0.0;
    double gp_predict_mean_seconds_ = 0.0;
    double gp_predict_variance_seconds_ = 0.0;
    double gp_fixed_theta_refresh_seconds_ = 0.0;
    gpr::Index_t accurate_potential_calls_ = 0;
    gpr::Index_t gp_optimize_calls_ = 0;
    gpr::Index_t gp_predict_calls_ = 0;
    gpr::Index_t gp_predict_mean_calls_ = 0;
    gpr::Index_t gp_predict_variance_calls_ = 0;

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

        /// Relative threshold expressed as a fraction of the GP signal
        /// variance (magnSigma2). At gate time the effective absolute
        /// threshold is `accept_tau_relative * magnSigma2(now)`. This
        /// makes the gate system-adaptive: the same relative knob
        /// works on cuh2 (small magnSigma2) and PETMAD (larger
        /// magnSigma2) without per-fixture tuning. Active only when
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
    [[nodiscard]] double getVarianceAcceptTau() const noexcept
    {
        return variance_gate_.accept_tau;
    }

    /// Convenience setter for the relative accept_tau alone. The
    /// effective absolute threshold is recomputed on every gate call
    /// from the current magnSigma2, so this setter need not be
    /// re-invoked when SCG re-fits the hyperparameters between outer
    /// iterations.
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
    /// each outer dimer phase computes alpha = |d.tau| between the
    /// current dimer axis and the axis that initialized the burst.
    /// The burst terminates when alpha drops below this tolerance.
    /// <= 0 disables the check.
    void setAlignmentAbortTol(double tol) noexcept
    {
        alignment_abort_tol_ = tol;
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
    [[nodiscard]] double getAlignmentAbortTol() const noexcept
    {
        return alignment_abort_tol_;
    }
    /// When set, the band-tangent alignment-abort leash is suspended once the
    /// dimer is CLOSE to its force criterion (current |F|max < 2x the dimer
    /// convergence force). The controller enables this only for bursts where
    /// the band tangent is an unreliable saddle-mode seed -- the GP is
    /// over-confident-but-inaccurate at the CI, or the CI has reached the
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
    void setHssvdModeSelectionPolicy(
        HssvdModeSelectionPolicy policy) noexcept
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
    [[nodiscard]] const std::string& getHdf5TracePath() const noexcept
    {
        return hdf5_trace_path_;
    }
    // The per-iteration dimer trace is a debug artifact; OFF by default so
    // benchmark/production runs never write a shared gpr_optim_out.h5 that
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
    bool hdf5_trace_enabled_ = false;
    std::string hdf5_trace_path_ = "gpr_optim_out.h5";
    VarianceGateConfig variance_gate_{};
    std::vector<DimerPhaseRecord> phase_history_;
    DimerSurrogateActionCertificate first_surrogate_action_;
    DimerRelaxationTerminationReason relaxation_termination_reason_ =
        DimerRelaxationTerminationReason::Unspecified;
    double likelihood_noise_floor_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();
    gpr::GPModelProfile self_owned_model_profile_ = gpr::GPModelProfile::EXTENDED;
    bool self_owned_use_zbl_prior_mean_ = false;
    double alignment_abort_tol_ = 0.0;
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
    /// Metric for the inner relaxation phase. The published loop compares the
    /// largest force component against a tolerance set from the largest
    /// component at the anchor, and keeps the vector norm for the final
    /// criterion on the true surface; a single knob driving both cannot
    /// express that. On by default: with both on the largest component the
    /// final criterion is looser than the reference it is compared against,
    /// which is worth between one and four calls a cell on the Hermes set.
    [[nodiscard]] double surrogateForceMetric(
        const Eigen::Ref<const Eigen::RowVectorXd>& positions,
        const Eigen::Ref<const Eigen::RowVectorXd>& gradient) const;
    [[nodiscard]] double surrogateForceMetric(
        const gpr::Observation& obs) const;
    [[nodiscard]] double surrogateForceTolerance(
        const gpr::Observation& oracle_middle_point) const;
    [[nodiscard]] double bestObservedForceNorm() const;
    [[nodiscard]] double bestMidpointForceNorm() const;
    /// Riemannian trust-region Newton for the lowest Rayleigh-quotient mode
    /// on the unit sphere (ROPTLIB's SphereTxRQ under RTRNewton). Returns the
    /// reduced-coordinate mode and its curvature; NaN curvature on failure.
    /// Solve the minimum mode as Riemannian optimisation on the sphere
    /// rather than by a dense projected eigensolve, and install the result
    /// in the classic walk.
    ///
    /// Off by default. Over 22 systems drawn in two independent random
    /// samples at HF/3-21G under an NWChem oracle, neither selected using
    /// this flag, the excess against the published reference falls from 38%
    /// to 27%, better on 15, tied on 2 and worse on 5, with two systems at
    /// or under the reference count. That gain does not survive the fleet:
    /// on the 79 systems finished under both production runs the excess is
    /// 28% with this solver against 26% without, better on 37, which is a
    /// coin flip. The 22-cell samples were too small to resolve a difference
    /// this size, so the flag stays available and the default stays with the
    /// dense projected eigensolve.
    bool riemannian_min_mode_ = false;
    static constexpr gpr::Index_t kRiemannianMaxOuter = 40;

public:
    void setRiemannianMinMode(bool enabled) noexcept
    {
        riemannian_min_mode_ = enabled;
    }
    [[nodiscard]] bool getRiemannianMinMode() const noexcept
    {
        return riemannian_min_mode_;
    }

private:
    [[nodiscard]] std::pair<Eigen::VectorXd, double> riemannianLowestModeRTR(
        const std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>&
            apply_reduced_hessian,
        const Eigen::VectorXd& seed, gpr::Index_t max_outer, double angle_tol,
        std::size_t& hessian_applications) const;
    /// Lowest true force seen at a MIDPOINT. The monotone surrogate
    /// threshold is a fraction of this, and the convergence criterion
    /// applies to midpoints alone, so a structural image-1 companion --
    /// displaced by the dimer separation and never a convergence candidate
    /// -- must not set it.
    double best_midpoint_force_ = std::numeric_limits<double>::infinity();
    void noteMidpointOracleForce(const gpr::Observation& midpoint);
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
    /// Effective admission threshold: the larger of the geometric
    /// stencil bound above and the information-resolution limit
    /// d_min = l_min * sqrt(sigma2 / magnSigma2) / 2 derived from the
    /// live hyperparameters (observations spaced closer than d_min
    /// carry no saddle-curvature information at the prevailing noise
    /// level, so admitting them only degrades conditioning).
    [[nodiscard]] double effectiveEmdDedupThreshold() const;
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

    /// Identity of the conditioned model: observation count and the fitted
    /// hyperparameters. Two phases sharing a stamp cannot produce different
    /// surrogate walks.
    struct DimerModelStamp {
        Eigen::Index rows = -1;
        double magn_sigma2 = std::numeric_limits<double>::quiet_NaN();
        double length_scale_norm = std::numeric_limits<double>::quiet_NaN();
        [[nodiscard]] bool matches(const DimerModelStamp& o) const noexcept
        {
            return rows >= 0 && rows == o.rows &&
                   magn_sigma2 == o.magn_sigma2 &&
                   length_scale_norm == o.length_scale_norm;
        }
    };
    DimerModelStamp last_frozen_stamp_;
    /// Phases that ended with the handback rejected as an exact duplicate
    /// while the model stamp stayed identical. See isDimerReplayingPhase().
    gpr::Index_t consecutive_replayed_phases_ = 0;
    static constexpr gpr::Index_t kMaxReplayedPhases = 4;
    [[nodiscard]] DimerModelStamp currentDimerModelStamp() const;
    void noteExactDuplicateHandback();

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
    bool coalesceObservationIntoNearestEmdRepresentative(
        const gpr::Observation& obs);
    // Append an accurate midpoint witness only when its true force is
    // terminal. A nonterminal EMD-near witness updates the nearest
    // dictionary representative in place, so the GP sees the certificate
    // residual without adding a rank-poor row.
    void appendConvergenceCertificateObservation(const gpr::Observation& obs);

    [[nodiscard]] bool shouldAbortDegenerateProbeBurst() const noexcept
    {
        return alignment_abort_tol_ > 0.0 &&
               consecutive_degenerate_probes_ >=
                   kMaxConsecutiveDegenerateProbes;
    }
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
};

} /* namespace atmd */

#include "AtomicDimer.inl"  // inline getters/setters only

#endif /* GPR_GPR_H_ */
