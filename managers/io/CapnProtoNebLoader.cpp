// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Reader adapters share the same mappings for binary and TOML configuration.

#include <iostream>
#include <stdexcept>

#include "CapnProtoManager.h"
#include "UnifiedConfigMessage.h"
#include "gpr/ml/gp/RigidNullDeflation.h"
#include "gpr/neb/AcquisitionStrategy.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/OCINEBController.h"

namespace gpr::io {

namespace {

// First schema whose omitted gpr.prior reads as the published defaults.
// Version 5 publishes those defaults with the vibrational stencil. Version
// 6 adds stablePosteriorVariance and does not move this threshold.
constexpr uint16_t kPublishedPriorSchemaVersion = 5;

gpr::neb::AcquisitionType mapAcquisition(gpr::schema::AcquisitionType a)
{
    using S = gpr::schema::AcquisitionType;
    using T = gpr::neb::AcquisitionType;
    switch (a) {
        case S::MAX_VARIANCE:
            return T::MaxVariance;
        case S::MAX_FORCE:
            return T::MaxForce;
        case S::UCB:
            return T::UCB;
        case S::THOMPSON_SAMPLING:
            return T::ThompsonSampling;
        case S::IMSPE:
            return T::IMSPE;
        case S::EXPECTED_IMPROVEMENT:
            return T::ExpectedImprovement;
        case S::PRIORITY_CASCADE:
            return T::PriorityCascade;
        case S::TPE:
            return T::TPE;
        case S::PSBAX:
            return T::PSBAX;
    }
    throw std::invalid_argument("Unknown acquisition value in configuration");
}

gpr::neb::NEBMode mapMode(gpr::schema::NebMode m)
{
    using S = gpr::schema::NebMode;
    using T = gpr::neb::NEBMode;
    switch (m) {
        case S::STANDARD:
            return T::Standard;
        case S::AIE:
            return T::AIE;
        case S::OIE:
            return T::OIE;
        case S::GP_AIE:
            return T::GP_AIE;
        case S::GP_OIE:
            return T::GP_OIE;
    }
    throw std::invalid_argument("Unknown NEB mode in configuration");
}

DistanceMetricType mapDistanceMetric(gpr::schema::DistanceMetric m)
{
    using S = gpr::schema::DistanceMetric;
    switch (m) {
        case S::MAX1_D_LOG:
            return DistanceMetricType::MAX_1D_LOG;
        case S::RMSD:
            return DistanceMetricType::RMSD;
        case S::EMD:
            return DistanceMetricType::EMD;
    }
    throw std::invalid_argument("Unknown distance metric in configuration");
}

gpr::UncertaintyMode mapUncertaintyMode(gpr::schema::UncertaintyMode m)
{
    using S = gpr::schema::UncertaintyMode;
    switch (m) {
        case S::MAP:
            return gpr::UncertaintyMode::MAP;
        case S::LAPLACE:
            return gpr::UncertaintyMode::LAPLACE;
        case S::LAPLACE_SLICE:
            return gpr::UncertaintyMode::LAPLACE_SLICE;
        case S::BMA:
            return gpr::UncertaintyMode::BMA;
        case S::SVGD:
            return gpr::UncertaintyMode::SVGD;
        case S::EB:
            return gpr::UncertaintyMode::EB;
    }
    throw std::invalid_argument("Unknown uncertainty mode in configuration");
}

gpr::HyperparameterOptimizationMode mapHyperparameterWorkflowMode(
    gpr::schema::HyperparameterWorkflowMode m)
{
    using S = gpr::schema::HyperparameterWorkflowMode;
    switch (m) {
        case S::MAP_LBFGS:
            return gpr::HyperparameterOptimizationMode::MAP_LBFGS;
        case S::SCG:
            return gpr::HyperparameterOptimizationMode::SCG;
        case S::INLA:
            return gpr::HyperparameterOptimizationMode::INLA;
    }
    throw std::invalid_argument(
        "Unknown hyperparameter workflow in configuration");
}

gpr::HyperparameterObjectiveMode mapHyperparameterObjective(
    gpr::schema::HyperparameterObjective o)
{
    using S = gpr::schema::HyperparameterObjective;
    switch (o) {
        case S::NLML:
            return gpr::HyperparameterObjectiveMode::NLML;
        case S::LOO:
            return gpr::HyperparameterObjectiveMode::LOO;
        case S::BLOCK_LOO:
            return gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    }
    throw std::invalid_argument(
        "Unknown hyperparameter objective in configuration");
}

gpr::neb::MetatomicSO3Policy mapSo3Policy(gpr::schema::MetatomicSo3Policy p)
{
    using S = gpr::schema::MetatomicSo3Policy;
    switch (p) {
        case S::RAW:
            return gpr::neb::MetatomicSO3Policy::Raw;
        case S::ADAPTIVE:
            return gpr::neb::MetatomicSO3Policy::Adaptive;
        case S::ALWAYS:
            return gpr::neb::MetatomicSO3Policy::Always;
    }
    throw std::invalid_argument(
        "Unknown rotational averaging policy in configuration");
}

// Collapses the 4-way VarianceArm enum onto the use_psis_laplace /
// use_psis_deterministic / use_delta_method triplet GPNEBConfig still
// carries (see schema/params.capnp's VarianceArm doc comment).
void applyVarianceArm(gpr::schema::VarianceArm arm,
                      gpr::neb::GPNEBConfig& config)
{
    using S = gpr::schema::VarianceArm;
    switch (arm) {
        case S::PSIS_RANDOM:
        case S::PSIS_DETERMINISTIC:
        case S::DELTA_METHOD:
        case S::NONE:
            break;
        default:
            throw std::invalid_argument(
                "Unknown variance arm in configuration");
    }
    config.use_psis_laplace = (arm == S::PSIS_RANDOM);
    config.use_psis_deterministic = (arm == S::PSIS_DETERMINISTIC);
    config.use_delta_method = (arm == S::DELTA_METHOD);
}

gpr::schema::NebParams::Reader requireNeb(
    gpr::schema::InputParameters::Reader params, const char* caller)
{
    auto method = params.getMethod();
    if (!method.hasNeb()) {
        throw std::runtime_error(
            std::string("Error: capnp config carries no NebParams (method "
                        "union is not neb): ") +
            caller);
    }
    return method.getNeb();
}

void applyCoreNebConfig(gpr::schema::InputParameters::Reader params,
                        gpr::neb::GPNEBConfig& config,
                        bool validate_rigid_deflation = true)
{
    auto neb = requireNeb(params, "loadNebConfigFromCapnp");

    // --- NEB driver knobs (NebParams) ------------------------------------
    config.mode = mapMode(neb.getMode());
    config.acquisition = mapAcquisition(neb.getAcquisition());
    config.conv_tol = neb.getConvergedForce();
    config.convergence_force_norm.reset();
    if (neb.getForceNorm().isSelected()) {
        switch (neb.getForceNorm().getSelected()) {
            case gpr::schema::ConvergenceForceNorm::L2_NORM:
                config.convergence_force_norm = ConvergenceNormType::L2_NORM;
                break;
            case gpr::schema::ConvergenceForceNorm::LINF_NORM:
                config.convergence_force_norm = ConvergenceNormType::LINF_NORM;
                break;
            case gpr::schema::ConvergenceForceNorm::MAX_FORCE_ON_ATOM:
                config.convergence_force_norm =
                    ConvergenceNormType::MAX_FORCE_ON_ATOM;
                break;
            default:
                throw std::invalid_argument(
                    "Unknown NEB convergence force norm");
        }
    }
    config.max_outer_iter = neb.getMaxIterations();
    config.max_inner_iter_gp = neb.getMaxInnerIter();
    config.spring_constant = neb.getSpringConstant();
    config.spring_constant_min = neb.getSpringConstantMin();
    config.use_geometric_spring = neb.getGeometricSpring();
    config.climbing_image = neb.getClimbingImage();
    config.climbing_image_converged_only = neb.getClimbingImageConvergedOnly();
    config.ci_activation_tol = neb.getCiActivationTol();
    config.ci_activation_factor = neb.getCiActivationFactor();
    config.use_idpp = neb.getIdpp();
    config.use_sidpp = neb.getSidpp();
    config.sidpp_alpha = neb.getSidppAlpha();
    config.sidpp_geodesic = neb.getSidppGeodesic();
    config.use_geodesic_image_prior = neb.getGeodesicImagePrior();
    config.use_three_phase_picker = neb.getThreePhasePicker();
    config.seed_full_chain = neb.getSeedFullChain();
    config.evals_per_iter = neb.getOieEvals();
    config.per_image_min_train = neb.getPerImageMinTrain();
    config.per_image_knn = neb.getPerImageKnn();
    config.imspe_refit_skip_relative_tol = neb.getImspeRefitSkipRelativeTol();
    config.theta_shift_skip_tol = neb.getThetaShiftSkipTol();
    config.theta_shift_skip_auto = neb.getThetaShiftSkipAuto();
    config.scalefree_trust = neb.getScalefreeTrust();
    config.scalefree_tau = neb.getScalefreeTau();
    config.reparam_period = neb.getReparamPeriod();
    config.reparam_tol = neb.getReparamTol();
    config.eon_inner_mode = neb.getEonInnerMode();

    // --- L-BFGS inner-relaxation block (NebLbfgs) -------------------------
    auto lbfgs = neb.getLbfgs();
    config.lbfgs_max_move = lbfgs.getMaxMove();
    config.lbfgs_memory = lbfgs.getMemory();
    config.lbfgs_inverse_curvature = lbfgs.getInverseCurvature();
    config.lbfgs_finite_difference = lbfgs.getFiniteDifference();
    config.lbfgs_auto_scale = lbfgs.getAutoScale();
    config.lbfgs_angle_reset = lbfgs.getAngleReset();
    config.lbfgs_distance_reset = lbfgs.getDistanceReset();
    config.lbfgs_sketch_history = lbfgs.getSketchHistory();
    config.lbfgs_sketch_seed = lbfgs.getSketchSeed();
    config.lbfgs_sketch_h0_rank = lbfgs.getSketchH0Rank();
    config.lbfgs_sketch_h0_eps = lbfgs.getSketchH0Eps();
    gpr::neb::GPNEBConfig::requireLbfgsNewtonAgreement(
        lbfgs.getNewtonAgreement());
    config.lbfgs_newton_agreement = lbfgs.getNewtonAgreement();

    // --- Trust-region / certifier block (NebTrust) ------------------------
    auto trust = neb.getTrust();
    config.trust_metric = mapDistanceMetric(trust.getMetric());
    config.use_adaptive_trust = trust.getUseAdaptive();
    config.trust_radius = trust.getRadius();
    config.trust_adaptive_A = trust.getAdaptiveA();
    config.trust_adaptive_floor = trust.getAdaptiveFloor();
    config.trust_t_min = trust.getTMin();
    config.trust_delta_explore = trust.getDeltaExplore();
    config.trust_half_life = trust.getHalfLife();
    config.trust_ratio_at_limit = trust.getRatioAtLimit();

    // --- Shared GP conditioning blocks -----------------------------------
    // Principled nugget lives in HsSvd (kernel-factorization conditioning);
    // the length-scale prior in the hyperparameter-optimizer block.
    auto hssvd = params.getHsSvd();
    config.use_hssvd_solver = hssvd.getUseSolver();
    config.principled_nugget = hssvd.getPrincipledNugget();
    config.kappa_max = hssvd.getKappaMax();
    config.use_rigid_null_deflation =
        params.getGpr().getUseRigidNullDeflation();
    if (validate_rigid_deflation) {
        gpr::detail::validateRigidNullDeflationConfiguration(
            config.use_rigid_null_deflation, config.principled_nugget);
    }
    config.use_ls_prior =
        params.getOptimizer().getLengthScalePriors().getLengthScalePrior();
    config.vibrational_stencil =
        neb.getVibrationalStencil() ==
                gpr::schema::VibrationalStencil::VIBRATIONAL
            ? gpr::optim::VibrationalStencil::Vibrational
            : gpr::optim::VibrationalStencil::Full;
}

void applyCoreOciConfig(gpr::schema::InputParameters::Reader params,
                        gpr::neb::OCINEBConfig& config)
{
    auto mmf = requireNeb(params, "loadOciMmfConfigFromCapnp").getMmf();
    config.use_mmf = mmf.getUseMmf();
    config.rg_minmode_dimer = mmf.getRgMinmodeDimer();
    config.trigger_force = mmf.getTriggerForce();
    config.trigger_factor = mmf.getTriggerFactor();
    config.max_steps = mmf.getMaxSteps();
    config.alignment_cos_tol = mmf.getAngleTol();
    config.dimer_max_phases = mmf.getMaxPhases();
    config.dimer_max_inner_iter = mmf.getMaxInnerIter();
    config.dimer_max_rot_iter = mmf.getMaxRotIter();
    config.dimer_eval_image1 = mmf.getEvalImage1();
    config.perturb_along_tangent = mmf.getPerturb();
    config.keep_force_improving_burst = mmf.getKeepImproving();
    config.dimer_imspe_soft_threshold = mmf.getImspeSoftThreshold();
}

}  // namespace

void GpInitializationOverrides::apply(gpr::InputParameters& parameters) const
{
    if (gp_sigma2) parameters.gp_sigma2.value = *gp_sigma2;
    if (jitter_sigma2) parameters.jitter_sigma2.value = *jitter_sigma2;
    if (sigma2) parameters.sigma2.value = *sigma2;
    if (max_iter) parameters.max_iter.value = *max_iter;
    if (tolerance_func) parameters.tolerance_func.value = *tolerance_func;
    if (tolerance_sol) parameters.tolerance_sol.value = *tolerance_sol;
}

GpInitializationOverrides readGpInitializationOverrides(
    gpr::schema::InputParameters::Reader params)
{
    GpInitializationOverrides result;
    using Field = gpr::schema::GpInitializationField;
    for (const auto field: params.getGpInitializationFields()) {
        switch (field) {
            case Field::COVARIANCE_NOISE:
                result.gp_sigma2 = params.getGpr().getGpSigma2();
                break;
            case Field::JITTER:
                result.jitter_sigma2 = params.getGpr().getJitterSigma2();
                break;
            case Field::LIKELIHOOD_NOISE:
                result.sigma2 = params.getGpr().getNoiseSigma2();
                break;
            case Field::MAX_ITERATIONS:
                result.max_iter = params.getOptimizer().getMaxIter();
                break;
            case Field::FUNCTION_TOLERANCE:
                result.tolerance_func = params.getOptimizer().getTolFunc();
                break;
            case Field::SOLUTION_TOLERANCE:
                result.tolerance_sol = params.getOptimizer().getTolSol();
                break;
            default:
                throw std::invalid_argument(
                    "Unknown GP initialization field in configuration");
        }
    }
    return result;
}

void applyDimerConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                               gpr::InputParameters& parameters)
{
    if (!params.getMethod().isDimer())
        throw std::runtime_error(
            "Unified configuration does not select method.dimer");

    const auto dimer = params.getMethod().getDimer();
    parameters.actdist_fro.value = dimer.getActdistFro();
    parameters.dimer_sep.value = dimer.getDimerSep();
    if (dimer.getMethodRot() != gpr::schema::DimerOptimizer::LBFGS ||
        dimer.getMethodTrans() != gpr::schema::DimerOptimizer::LBFGS)
        throw std::invalid_argument("Unknown dimer optimizer in configuration");
    parameters.method_rot.value = "LBFGS_alg";
    parameters.method_trans.value = "LBFGS_alg";
    const auto translation = dimer.getParamTrans();
    parameters.param_trans.value[0] = translation.getStepLength();
    parameters.param_trans.value[1] = translation.getMaxStepLength();
    parameters.rotation_removal_projection_threshold.value =
        translation.getRotremThresh();
    parameters.T_dimer.value = dimer.getFinalConvergenceForce();

    const auto initial = dimer.getInitialRotations();
    parameters.num_iter_initrot.value =
        static_cast<int>(initial.getMaxIterations());
    parameters.initrot_nogp.value = initial.getUseGpr() ? 0 : 1;
    parameters.T_anglerot_init.value = initial.getConvergenceAngle();
    const auto relaxation = dimer.getRelaxation();
    parameters.num_bigiter.value =
        static_cast<int>(relaxation.getMaxOuterIterations());
    parameters.num_iter.value =
        static_cast<int>(relaxation.getMaxInnerIterations());
    parameters.num_iter_rot_gp.value =
        static_cast<int>(relaxation.getMaxRotationIterations());
    parameters.num_bigiter_initloc.value =
        static_cast<int>(relaxation.getWarmupFromInitialLocation());
    parameters.num_bigiter_initparam.value =
        static_cast<int>(relaxation.getWarmupFromInitHyperparameters());
    parameters.islarge_num_iter.value =
        relaxation.getAssumeManyIterations() ? 1 : 0;
    parameters.T_anglerot_gp.value = relaxation.getConvergence().getAngle();
    parameters.divisor_T_dimer_gp.value = dimer.getDivisorTdimerGP();
    parameters.disp_max.value = dimer.getMidpointMaxDisp();
    parameters.ratio_at_limit.value = dimer.getRatioAtLimit();
    switch (dimer.getConvergenceForceNorm()) {
        case gpr::schema::ConvergenceForceNorm::L2_NORM:
            parameters.convergence_force_norm.value = 0;
            break;
        case gpr::schema::ConvergenceForceNorm::LINF_NORM:
            parameters.convergence_force_norm.value = 1;
            break;
        case gpr::schema::ConvergenceForceNorm::MAX_FORCE_ON_ATOM:
            parameters.convergence_force_norm.value = 2;
            break;
        default:
            throw std::invalid_argument(
                "Unknown convergence force norm in configuration");
    }

    const auto run = params.getRunSelector();
    parameters.i_dist.value = run.getIDist();
    parameters.i_run.value = run.getIRun();
    const auto separations = run.getSepDists();
    for (std::size_t i = 0; i < separations.size() && i < 4; ++i)
        parameters.dist_sp.value[i] = separations[i];

    const auto gp = params.getGpr();
    parameters.gp_sigma2.value = gp.getGpSigma2();
    parameters.jitter_sigma2.value = gp.getJitterSigma2();
    parameters.sigma2.value = gp.getNoiseSigma2();
    parameters.use_alpha_k_predict_mean.value = gp.getUseAlphaKPredictMean();
    parameters.use_alpha_k_laplace_mean.value = gp.getUseAlphaKLaplaceMean();
    parameters.laplace_skip_scg_threshold.value = gp.getSkipScgThreshold();
    parameters.use_training_geometry_handle.value =
        gp.getUseTrainingGeometryHandle();
    parameters.profile_predict_mean.value = gp.getProfilePredictMean();
    parameters.profile_energy_split.value = gp.getProfileEnergySplit();
    parameters.profile_gradient_split.value = gp.getProfileGradientSplit();
    parameters.use_rigid_null_deflation.value = gp.getUseRigidNullDeflation();
    gpr::detail::validateRigidNullDeflationConfiguration(
        parameters.use_rigid_null_deflation.value,
        params.getHsSvd().getPrincipledNugget());
    parameters.log_training_geometry.value = gp.getLogTrainingGeometry();
    parameters.log_rank_block_cholesky.value = gp.getLogRankBlockCholesky();
    // Schema version 5 and later read an omitted prior as the published
    // defaults. A writer from an earlier schema, including a version 4
    // oraclePlugin message, that omitted it meant zeros, so that message
    // keeps reading as zeros, which GP initialization rejects by name.
    if (params.getSchemaVersion() < kPublishedPriorSchemaVersion &&
        !gp.hasPrior()) {
        parameters.prior_mu.value = 0.0;
        parameters.prior_nu.value = 0.0;
        parameters.prior_s2.value = 0.0;
    } else {
        const auto prior = gp.getPrior();
        parameters.prior_mu.value = prior.getMu();
        parameters.prior_nu.value = prior.getNu();
        parameters.prior_s2.value = prior.getS2();
    }

    const auto early = params.getEarlyStopping();
    parameters.es_dist_metric.value = mapDistanceMetric(early.getDistMetric());
    parameters.es_threshold.value = early.getThreshold();
    parameters.es_use_adaptive_threshold.value =
        early.getUseAdaptiveThreshold();
    parameters.es_adaptive_A.value = early.getAdaptiveA();
    parameters.es_adaptive_floor.value = early.getAdaptiveFloor();
    parameters.es_t_min.value = early.getTMin();
    parameters.es_delta_explore.value = early.getDeltaExplore();
    parameters.es_half_life.value = early.getHalfLife();

    const auto optimizer = params.getOptimizer();
    parameters.check_derivative.value =
        optimizer.getCheckDerivative() ? "true" : "false";
    parameters.max_iter.value = optimizer.getMaxIter();
    parameters.tolerance_func.value = optimizer.getTolFunc();
    parameters.tolerance_sol.value = optimizer.getTolSol();
    if (optimizer.isScg()) {
        parameters.optimization_alg.value = "SCG_opt";
        const auto scg = optimizer.getScg();
        parameters.lambda_limit.value = scg.getLambdaLimit();
        parameters.lambda.value = scg.getLambda();
        switch (scg.getCurvatureMode()) {
            case gpr::schema::ScgCurvatureMode::EXACT:
                parameters.curvature_mode.value = "exact";
                break;
            case gpr::schema::ScgCurvatureMode::FINITE_DIFFERENCE:
                parameters.curvature_mode.value = "finite_difference";
                break;
            case gpr::schema::ScgCurvatureMode::NLML_HESSIAN_VECTOR:
                parameters.curvature_mode.value = "nlml_hessian_vector";
                break;
            default:
                throw std::invalid_argument(
                    "Unknown SCG curvature mode in configuration");
        }
    } else if (optimizer.isAdam()) {
        parameters.optimization_alg.value = "ADAM_opt";
        const auto adam = optimizer.getAdam();
        parameters.learning_rate.value = adam.getLr();
        parameters.learning_rate_decay.value = adam.getLrd();
        parameters.beta1.value = adam.getB1();
        parameters.beta2.value = adam.getB2();
        parameters.epsilon.value = adam.getEps();
        parameters.weight_decay.value = adam.getWeightDecay();
        parameters.amsgrad.value = adam.getAmsgrad();
    } else {
        throw std::invalid_argument(
            "Unknown hyperparameter algorithm in configuration");
    }

    const auto pruning = params.getPruning();
    parameters.use_prune.value = pruning.getUsePrune();
    parameters.start_prune_at.value = pruning.getPruneBegin();
    parameters.nprune_vals.value = pruning.getPruneNVals();
    parameters.prune_threshold.value = pruning.getPruneThreshold();
    const auto debug = params.getDebug();
    parameters.report_level.value = debug.getReportLevel();
    parameters.debug_level.value = debug.getDebugLevel();
    parameters.debug_output_dir.value = debug.getDebugOutDir().cStr();
    parameters.debug_output_file_R.value = debug.getDebugPosFile().cStr();
    parameters.debug_output_file_E.value = debug.getDebugEnergyFile().cStr();
    parameters.debug_output_file_G.value = debug.getDebugGradFile().cStr();
    parameters.debug_output_file_extension.value =
        debug.getDebugOutExt().cStr();
    parameters.debug_offset_from_mid_point.value =
        debug.getDebugOffsetMidPoint();
    parameters.debug_dy.value = debug.getDebugDy();
    parameters.debug_dz.value = debug.getDebugDz();
    parameters.profile_dimer_times.value = debug.getProfileDimerTimes();

    const auto linalg = params.getLinearAlgebra();
    parameters.scalapack_block_size.value = linalg.getScalapackBlockSize();
    parameters.scalapack_nprow.value = linalg.getScalapackNprow();
    parameters.cutlass_plugin_path.value = linalg.getCutlassPluginPath().cStr();
    const auto cell = params.getCellDimensions();
    for (std::size_t i = 0; i < cell.size() && i < 9; ++i)
        parameters.cell_dimensions.value[i] = cell[i];
}

void applyNebConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                             gpr::neb::GPNEBConfig& config,
                             bool validate_rigid_deflation)
{
    applyCoreNebConfig(params, config, validate_rigid_deflation);

    // --- Uncertainty / variance arm ----------------------------------------
    auto uncertainty = params.getUncertainty();
    config.uncertainty_mode = mapUncertaintyMode(uncertainty.getMode());
    applyVarianceArm(uncertainty.getVarianceArm(), config);
    config.rff_features = uncertainty.getRffFeatures();
    config.rff_force_tol_fraction = uncertainty.getRffForceTolFraction();
    config.inner_unc_relative = uncertainty.getInnerUncRelative();
    config.stable_posterior_variance = uncertainty.getStablePosteriorVariance();

    // --- Shared GP conditioning blocks -----------------------------------
    auto hssvd = params.getHsSvd();
    config.use_hssvd_objective_contractions =
        hssvd.getUseObjectiveContractions();
    config.hssvd_dual_chop_tol = hssvd.getDualChopTol();
    config.hssvd_dual_randomized_sketch = hssvd.getDualRandomizedSketch();
    config.hssvd_dual_lapack_rrr = hssvd.getDualLapackRrr();
    config.hssvd_local_active_set_size = hssvd.getLocalActiveSetSize();
    config.hssvd_local_posterior_active_set_size =
        hssvd.getLocalPosteriorActiveSetSize();

    auto optimizer = params.getOptimizer();
    if (optimizer.getWorkflowModeExplicit() ||
        optimizer.getWorkflowMode() !=
            gpr::schema::HyperparameterWorkflowMode::INLA) {
        config.hyperparameter_mode =
            mapHyperparameterWorkflowMode(optimizer.getWorkflowMode());
    }
    if (optimizer.getObjectiveExplicit() ||
        optimizer.getObjective() !=
            gpr::schema::HyperparameterObjective::NLML) {
        config.hyperparameter_objective =
            mapHyperparameterObjective(optimizer.getObjective());
        config.hyperparameter_objective_explicit = true;
    }

    auto gpr_model = params.getGpr();
    config.disable_output_normalization =
        gpr_model.getDisableOutputNormalization();
    config.use_zbl_prior_mean = gpr_model.getUseZblPriorMean();
    config.use_rigid_null_deflation = gpr_model.getUseRigidNullDeflation();

    auto linalg = params.getLinearAlgebra();
    config.scalapack_block_size = linalg.getScalapackBlockSize();
    config.scalapack_nprow = linalg.getScalapackNprow();
    config.linalg_mode =
        linalg.getMode() == gpr::schema::LinalgMode::LIBRARY
            ? gpr::linalg::DistributedFactorization::Library
            : gpr::linalg::DistributedFactorization::Reproducible;

    // --- Trace ---------------------------------------------------------
    auto trace = params.getTrace();
    config.record_band_trace = trace.getBandHistory();
    config.record_band_trace_geometry =
        trace.getBandHistory() && trace.getGeometriesConV2();
}

void applyOciConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                             gpr::neb::OCINEBConfig& config)
{
    applyCoreOciConfig(params, config);

    auto uncertainty = params.getUncertainty();
    const double accept_tau = uncertainty.getAcceptTau();
    const double accept_tau_relative = uncertainty.getAcceptTauRelative();
    if (accept_tau > 0.0) config.dimer_variance_tau_abs = accept_tau;
    if (accept_tau_relative >= 0.0)
        config.dimer_variance_tau_rel = accept_tau_relative;
}

void applyMetatomicConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                                   MetatomicConfigFields& metatomic)
{
    metatomic.model_path = params.getModel().cStr();
    metatomic.device = params.getDevice().cStr();
    auto meta = params.getMetatomic();
    metatomic.n_symmetry_rotations = meta.getRotations();
    metatomic.so3_probe_scatter = meta.getSo3Probe();
    metatomic.so3_policy = mapSo3Policy(meta.getSo3Policy());
    metatomic.uncertainty_threshold = meta.getUncertaintyThreshold();
}

void applyDriverConfigFromCapnp(gpr::schema::InputParameters::Reader params,
                                NebDriverConfig& driver)
{
    if (params.getReactant().size() > 0)
        driver.reactant = params.getReactant().cStr();
    if (params.getProduct().size() > 0)
        driver.product = params.getProduct().cStr();
    driver.potential = params.getPotential().cStr();
    driver.output = params.getOutput().cStr();
    if (params.getConOutput().size() > 0)
        driver.con_output = params.getConOutput().cStr();
    driver.seed = params.getSeed();

    auto neb = requireNeb(params, "applyDriverConfigFromCapnp");
    driver.n_images = neb.getNImages();
    driver.endpoint_assign = neb.getEndpointAssign();
    driver.endpoint_assign_kmax = neb.getEndpointAssignKmax();
    driver.midrun_realign = neb.getMidrunRealign();

    driver.use_prune = false;
    if (params.getPruning().getUsePrune()) {
        std::cerr << "warning: usePrune is deprecated and ignored; use "
                     "adaptivePrune for bounded active sets\n";
    }

    auto trace = params.getTrace();
    driver.trace_band_history = trace.getBandHistory();
    if (trace.getTraceConPath().size() > 0)
        driver.trace_con_output = trace.getTraceConPath().cStr();

    auto linalg = params.getLinearAlgebra();
    driver.linalg_threads = linalg.getThreads();
    driver.training_product_library = linalg.getTrainingProductLibrary().cStr();

    driver.irc_saddle_hessian =
        neb.getIrcSaddleHessian() == gpr::schema::IrcSaddleHessian::MODEL
            ? "model"
            : "measured";
    if (params.getGpInit().size() > 0)
        driver.gp_init = params.getGpInit().cStr();
    driver.vibrational_stencil =
        neb.getVibrationalStencil() ==
                gpr::schema::VibrationalStencil::VIBRATIONAL
            ? "vibrational"
            : "full";
}

void loadNebConfigFromCapnp(const std::string& filename,
                            gpr::neb::GPNEBConfig& config)
{
    UnifiedConfigMessage message(filename);
    applyCoreNebConfig(message.reader(), config);
}

void loadOciMmfConfigFromCapnp(const std::string& filename,
                               gpr::neb::OCINEBConfig& config)
{
    UnifiedConfigMessage message(filename);
    applyCoreOciConfig(message.reader(), config);
}

}  // namespace gpr::io
