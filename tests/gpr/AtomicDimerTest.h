/*
 * AtomicDimerTest.h
 *
 *  Created on: 18 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef TESTS_GPR_ATOMICDIMERTEST_H_
#define TESTS_GPR_ATOMICDIMERTEST_H_

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "../../gpr/AtomicDimer.h"

namespace gpr {
namespace tests {

class AtomicDimerTest : public ::testing::Test {
public:
    AtomicDimerTest();
    virtual ~AtomicDimerTest();

    void measureArchiveMidpoint(gpr::Observation& observation,
                                pot::PotentialWrapper& potential)
    {
        dimer.evaluateAccurateEnergyAndForceAtMidPoint(observation, potential);
    }
    bool measureArchiveCandidate(gpr::Observation& observation,
                                 pot::PotentialWrapper& potential)
    {
        return dimer.evaluateAccurateEnergyAndForce(observation, potential);
    }
    void seedArchiveForTest(const gpr::Observation& archive,
                            const gpr::Index_t initial_count)
    {
        dimer.all_obs = archive;
        dimer.N_obs_init = initial_count;
    }

    void defineStartPath(const gpr::Coord& R_latest_conv,
                         const gpr::Coord& orient_latest_conv,
                         const gpr::Coord& orient_init_gpr,
                         const gpr::Index_t outer_iter_idx,
                         gpr::Coord& R_previous, gpr::Coord& orient_previous,
                         gpr::Observation& middle_point, gpr::Coord& orient);
    bool isInterAtomicDistanceTooBig(const gpr::Coord& R_new,
                                     const gpr::Coord& R_all,
                                     gpr::Index_t& num_es1);
    bool limitTranslationAtSeed(const gpr::Coord& seed,
                                const gpr::Coord& current,
                                gpr::Coord& proposed);
    bool retractTranslationForTest(const gpr::Coord& current,
                                   gpr::Coord& proposed);
    bool projectInterAtomicTrustBoundaryForTest(const gpr::Coord& R_current,
                                                const gpr::Coord& R_trial,
                                                const gpr::Coord& R_all,
                                                gpr::Coord& R_projected);
    void setObservedDataAndFitGPR(const gpr::Observation& observed_data);
    bool maybeSkipAccurateViaVariance(gpr::Observation& obs);
    gpr::Coord lowestModeFromGradientJacobian(
        const gpr::FieldMatrixd& gradient_jacobian, const gpr::Coord& R) const;
    gpr::Coord estimateLowestModeFromGP(const gpr::Coord& R);
    gpr::Coord estimateLowestModeFromGP(const gpr::Coord& R,
                                        const gpr::Coord& seed_orient);
    std::pair<gpr::Coord, double> estimateLowestModeAndCurvatureFromGP(
        const gpr::Coord& R, const gpr::Coord& seed_orient);
    double calculateCurvatureForTest(const gpr::Coord& orient,
                                     const gpr::Observation& approx_obs);
    // The search entry in clear() and execute() clears this latch.
    void resetInexactCurvatureLogForTest()
    {
        dimer.inexact_curvature_logged_ = false;
    }
    double performRotationAndTranslationWithGPR(
        const double stop_dimer_gp, gpr::Observation& middle_point,
        gpr::Coord& orient, gpr::Coord& R_latest_conv, gpr::Coord& R_previous,
        gpr::Coord& orient_latest_conv, gpr::Coord& orient_previous,
        gpr::Coord& R_new, gpr::Index_t& num_esmax, gpr::Index_t& num_es1,
        const size_t& outer_iter_idx);
    void expectFirstSurrogateActionPreviewMatchesExecutedStep(bool use_hssvd);
    void verifyTranslationHistoryResetsAtPhaseBoundary();
    void verifyKappaSaddleRefinement();
    void verifyDisabledIndexRecoveryMakesNoOracleProbes();
    void verifyCurvatureUncertaintyUsesJointCovariance(bool stable);
    void verifyFailedContourPreviewRetainsModel();
    void verifyProjectedStepContractsToTheSurrogateSaddle();
    void verifyLocalRestartUsesCurrentCurvature();
    void verifyAnalyticSpectrumWithAlignedStencil(bool active_residual,
                                                  bool curved_chart = false);
    void verifyAnalyticRefinementOmitsContourVariance(bool active_residual);
    void verifyInexactCurvatureNoteOncePerSearch();
    void verifyRefusedCurvatureSkipsTranslation();
    std::size_t performPureWithInitialApproxPredictDeltaForTest(
        const gpr::Coord& R, gpr::Coord& orient);
    std::size_t performPureWithApproxOrientPredictDeltaForTest(
        const gpr::Coord& R, const gpr::Coord& approx_orient,
        gpr::Coord& orient);
    std::pair<std::size_t, std::size_t>
    performPureWithApproxOrientCallDeltasForTest(
        const gpr::Coord& R, const gpr::Coord& approx_orient,
        gpr::Coord& orient);
    std::size_t performPureWithInitialApproxHssvdHvpDeltaForTest(
        const gpr::Coord& R, gpr::Coord& orient);
    std::size_t performPureWithCertifiedApproxHssvdHvpDeltaForTest(
        const gpr::Coord& R, gpr::Coord& orient);
    std::pair<std::size_t, std::size_t>
    performPureWithInitialApproxModelPotentialAndHvpDeltasForTest(
        const gpr::Coord& R, gpr::Coord& orient);
    void setGPRRotationToleranceForTest(double angle);
    void verifyEscapeGeometryChecks();
    void verifyDuplicateThreshold();
    bool checkRotationalConvergenceForTest(const gpr::Coord& orient,
                                           const gpr::Coord& orient_old,
                                           double stop_criteria);
    void setGPRRotationIterationsForTest(gpr::Index_t iterations);
    void setDimerForceToleranceForTest(double force);
    double initialRotationStopCriterionForTest() const;
    bool shouldAbortDegenerateProbeBurst(gpr::Index_t consecutive_probes,
                                         double alignment_abort_tol);
    bool appendObservationIfInformativeForTest(
        const gpr::Observation& observed_data);
    void appendConvergenceCertificateObservationForTest(
        const gpr::Observation& observed_data);
    double effectiveEmdDedupThresholdForTest() const;
    void setEmdDedupThresholdForTest(double threshold);
    void setLatestModeCurvatureFromDimerScaleForTest();
    gpr::Index_t consecutiveDegenerateProbesForTest() const;
    void setObservedDataForOptimizationTest(
        const gpr::Observation& observed_data);
    bool hasOptimizedCurrentObservedDataForTest() const;
    void synchronizeObservedDataForTest();
    void optimizeGPRModelForTest();
    gpr::Index_t gpOptimizeCallsForTest() const;
    void appendPhaseRecordForTest(double curvature);
    void assignFinalResultsForTest(const gpr::Observation& middle_point);
    void clearDimerForTest();
    void verifyCurvatureStateReset(bool clear);
    void evaluateInitialMidpointForTest(gpr::Observation& midpoint,
                                        pot::PotentialWrapper& potential);
    void purchaseSecantConsistencyForTest(const gpr::Coord& reference,
                                          pot::PotentialWrapper& potential);
    void seedOrientationFromSecantForTest(gpr::Coord& orient) const
    {
        dimer.seedOrientationFromSecant(orient);
    }
    void verifyInitialRotationResidualFit();
    void verifyNanOrientationDoesNotPublishAnImage();
    void verifyInfiniteOrientationDoesNotPublishAnImage();
    void verifyMeasuredForceRescueIsObserved(bool burst = false,
                                             double known_region = 0.0);
    void verifyOracleKeepsSurrogateEndpoint();
    void verifyMeasuredTrustBoundaryRequestsOracle();
    void verifyRejectedTrialIsRefittedBeforeRescue(
        bool verify_contraction = false);
    void verifyFinalCurvatureUsesMeasuredForces(
        double oracle_sign, double surrogate_equilibrium = 3.6,
        bool verify_full_refit = false);
    void verifyMeasuredRotationRejectsConvergence(bool at_start);
    void verifyExternalTerminalCertificateHandback(bool at_start);
    void verifyMeasuredRotationRefinesAtFixedMidpoint();
    void verifyMeasuredRotationFromPositiveCurvature();
    void verifyForceQuietPhaseRefreshesMode();
    void verifyAnalyticHessianRotation();
    void verifyPositiveGpSecondModeIsMeasured();
    void verifyCompleteMeasuredTransverseSpace(
        double hidden_curvature, bool verify_trust_anchor = false,
        double quartic = 0.0, double cross_stencil_error = 0.0,
        bool verify_measured_escape_length = false,
        double min_escape_length = 0.0);
    void verifyCenteredMeasuredSpectrum();
    void verifyRefinedPositiveComplement();
    void verifyWeakNegativeModelComplement(double hidden_curvature);
    void verifyRefinedTransportedNegativePair();
    void verifyWeakModeRestart(bool measured_negative = false);
    void verifyMeasuredEscapeWithUnresolvedStationaryCubic();
    void verifyFiniteForceMassMetric();
    void verifyIndexProbeRemovesRigidComponents(
        bool supply_unit_masses, bool complete_stencil_follows = false);
    void verifyPreliminaryIndexProbeTracksCoupledMode();
    void verifyForceStopCertificateMeasuresOnlyVibrations();
    void verifyForceStopCertificateDefaultMeasuresEveryCoordinate();
    void verifyPreliminaryIndexProbeReturnsMeasuredMode(bool coupled);
    void verifyProgressiveMeasuredSpectrum(bool negative_complement,
                                           bool coupled_complement = false,
                                           double cross_stencil_error = 0.0,
                                           int repeat_index_check = 0,
                                           bool stiff_column_error = false);
    void verifySurrogateNegativeModesMeasuredBeforeTranslation();
    void verifyFittedKernelRetainedUntilContradiction();
    void verifyRefitChecksCurrentPosterior(bool curvature_contradiction);
    /// A fitted triatomic posterior with one consistent measured row; the
    /// row's calibrated spread is returned through spread.
    gpr::Observation prepareFittedPosteriorWithMeasuredRow(double& spread);
    void verifyRefitVerdictUsesTrialCalibration();
    void verifyRefitGuardConditionsAfterFutileFit();
    void verifyRefitGuardTracksLikelihoodNoise();
    void verifyRefinementCorrectsAWrongSoftCurvature();
    void verifyRefinementHonoursEveryOracleProbeBudget();
    void verifyIndexOneRefinementRefreshHonoursOracleBudget();
    void verifyMeasuredRefreshKeepsUnmeasuredCurvature();
    void verifyOwnedCurvatureProbes(bool check_budget, bool owner_failure);
    void verifyRefinementAbandonsALinearDescent(double slope, double floor,
                                                std::size_t expected_calls,
                                                double max_step,
                                                bool complete_stencil = false);
    void verifyIndexZeroRefinementClimbs(double gradient, double tolerance,
                                         double mass = 1.0);
    void verifyTransverseRefinementHardCase(double gradient);
    void verifySoftSecondModeRefinement(bool missing_measurement = false,
                                        double max_step = 0.01,
                                        double quartic = 0.5);
    void verifySoftSecondModeRefinementTurnsTorsions(bool coupled,
                                                     std::uint64_t most_calls);
    void verifyIdenticalMidpointRetainsFittedModel(bool supplied);
    void verifyConsistentForcesAvoidCorrectionFit();
    void verifyRejectedConsistentForceTrialRefits();
    void verifyFixedThetaRefreshRetainsActiveCorrection();
    void verifyCertificateTargetPreservesLocalGlobalization();
    void verifyMeasuredLocalPotential(bool check_derivatives);
    void verifyTransverseCurvatureContradictionRefits(bool before_phase);
    void verifyMeasuredCurvatureIsLocal(bool verify_step);
    void verifySecondNegativeDirectionEndsABurst(bool burst);
    void verifyFailedTrialLeavesNoCurvature();
    void verifyTerminalCertificateKeepsConfiguredTranslation();
    void verifyTrustedDimerOvershootBacktracks();
    void verifyLocalForceBasinUsesConfiguredNorm();
    void verifyTrustedGlobalDimerStepCanIncreaseResidual(
        bool below_tolerance = false);
    void verifyMeasuredRotationStopsAtResolution();
    void verifyMeasuredRotationIgnoresEnergyResolution();
    void verifyMeasuredRotationRetainsActions();
    void verifyMeasuredRotationSurvivesResidualGrowth();
    void verifyTerminalIndexSuppliesMeasuredMode(bool retain_certified = false);
    void verifyIndexStencilSeedsTerminalRotation();
    void verifyStationaryEnergyBoundHandback();
    void verifyHyperparameterPoolFollowsTheFootprint();
    void verifyFootprintRefitKeepsTheMeasuredCurvature();
    void verifyStationaryFootprintRefitKeepsSignalVariance();
    void verifyPositiveDispMaxCapsFixedTrustThreshold();
    void verifyMax1dLogRatioLimitStopsWhenReached();
    void verifySurrogateForceStopIgnoresUnreadMember();
    void verifyPositiveLargeIterationCountAssumesManyIterations();
    void verifyRotationToleranceOutsideOpenPiIntervalIsRejected();
    void verifyNonPositiveDimerSeparationRefusesInitialization();
    void verifyVacuumOracleCellLogsSplitWithoutRetargetingOracle();
    void verifyFixedThetaRefreshConditionsWithoutRebuild();
    void verifyFixedThetaRefreshUpdatesVarianceFootprint();
    void verifyFixedThetaRefreshPreservesVarianceSupport();
    void verifyHigherIndexCannotConvergeAfterRecovery(
        bool force_quiet_start = false);
    void verifyMeasuredEscapeFloor();
    void verifyMeasuredEscapeCollectiveOwnership(bool root_moves,
                                                 bool different_energy = false);
    void verifyExecuteRejectsIncorrectAtoms();
    void verifyRefinementRejectsInaccurateTrialBelowFloor();
    void verifyFailedRetractionRejectsCartesianTrial();
    void verifySuccessfulSurrogateEscapeConditionsEndpoint(bool use_index1);
    void verifyMeasuredFallbackConsumesFittedCurvature(
        bool restart, bool external = false, bool unequal_masses = false);
    void verifyTraceFrameKeepsTheCrystallographicCell();
    void prepareOtgpdSearch(bool enabled, double force_tolerance,
                            gpr::Index_t outer_limit, int report_level = 0);
    void verifyOtgpdFitSeeds();
    void verifyOtgpdFitKeepsRawTargets();
    void verifyOtgpdFitRefreshesPriorsWhenSexpatSeedStays();
    void verifyOtgpdStopCriteria();
    void verifyOtgpdRelaxation();
    void verifyOtgpdSearchMeasuresEveryPhase();
    void verifyOtgpdSearchStopsAtPhaseBudget();
    void verifyOtgpdSeveralPairTypes();
    void verifySellaInternalRelaxationWithAnalyticHvp();
    void verifySellaInternalSubsystemFallsBackToCartesian();
    void verifyForceStopCertificateLanczosCertifiesLargeSaddle();
    void verifyAnalyticHvpCertifiesLanczosAndModeCurvature();

    atmd::AtomicDimer dimer;

    double threshold;  // Epsilon for comparison operators.
};

} /* namespace tests */
} /* namespace gpr */

#endif /* TESTS_GPR_ATOMICDIMERTEST_H_ */
