// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include "CapnProtoManager.h"

#include "gpr/Enums.h"
#include "schema/gprd_params.capnp.h"

namespace gpr::io {

void loadParametersFromCapnp(const std::string& binary_filename,
                             gpr::InputParameters& parameters)
{
    int fd = open(binary_filename.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Error: Could not open file: " +
                                 binary_filename);
    }

    struct stat file_stats;
    if (fstat(fd, &file_stats) < 0) {
        close(fd);
        throw std::runtime_error("Error: Could not get file stats for: " +
                                 binary_filename);
    }
    off_t size = file_stats.st_size;

    if (size == 0) {
        close(fd);
        throw std::runtime_error("Error: Input file is empty: " +
                                 binary_filename);
    }
    const void* mapped_ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped_ptr == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("Error: Could not mmap file: " +
                                 binary_filename);
    }

    kj::ArrayPtr<const capnp::word> wordPtr(
        reinterpret_cast<const capnp::word*>(mapped_ptr),
        size / sizeof(capnp::word));
    capnp::FlatArrayMessageReader reader(wordPtr);
    auto paramsReader = reader.getRoot<::InputParameters>();

    // --- Adapt from Cap'n Proto reader to gpr::InputParameters ---

    // --- Run Selector ---
    auto runSelectorReader = paramsReader.getRunSelector();
    parameters.i_dist.value = runSelectorReader.getIDist();
    parameters.i_run.value = runSelectorReader.getIRun();
    auto sepDistsReader = runSelectorReader.getSepDists();
    for (size_t i = 0; i < sepDistsReader.size() && i < 4; ++i) {
        parameters.dist_sp.value[i] = sepDistsReader[i];
    }

    // --- Problem Group ---
    auto problemReader = paramsReader.getProblem();
    parameters.actdist_fro.value = problemReader.getActdistFro();
    parameters.dimer_sep.value = problemReader.getDimerSep();
    if (problemReader.getMethodRot() == DimerOptimizer::LBFGS)
        parameters.method_rot.value = "LBFGS_alg";
    if (problemReader.getMethodTrans() == DimerOptimizer::LBFGS)
        parameters.method_trans.value = "LBFGS_alg";

    auto paramTransReader = problemReader.getParamTrans();
    parameters.param_trans.value[0] = paramTransReader.getStepLength();
    parameters.param_trans.value[1] = paramTransReader.getMaxStepLength();
    parameters.rotation_removal_projection_threshold.value =
        paramTransReader.getRotremThresh();

    // Final convergence on the true PES
    parameters.T_dimer.value = problemReader.getFinalConvergenceForce();

    // Initial rotations phase
    auto initialRotationsReader = problemReader.getInitialRotations();
    parameters.num_iter_initrot.value =
        initialRotationsReader.getMaxIterations();
    // Note the inversion: initrot_nogp=1 means NO GP, so useGpr=false
    parameters.initrot_nogp.value = initialRotationsReader.getUseGpr() ? 0 : 1;
    parameters.T_anglerot_init.value =
        initialRotationsReader.getConvergenceAngle();

    // Main relaxation phase
    auto relaxationReader = problemReader.getRelaxation();
    parameters.num_bigiter.value = relaxationReader.getMaxOuterIterations();
    parameters.num_iter.value = relaxationReader.getMaxInnerIterations();
    parameters.num_iter_rot_gp.value =
        relaxationReader.getMaxRotationIterations();
    parameters.num_bigiter_initloc.value =
        relaxationReader.getWarmupFromInitialLocation();
    parameters.num_bigiter_initparam.value =
        relaxationReader.getWarmupFromInitHyperparameters();
    parameters.islarge_num_iter.value =
        relaxationReader.getAssumeManyIterations() ? 1 : 0;
    // 'inittrans_nogp' has no gpr::InputParameters field.

    auto relaxationConvergenceReader = relaxationReader.getConvergence();
    parameters.T_anglerot_gp.value = relaxationConvergenceReader.getAngle();
    // gpr::InputParameters uses T_dimer for the relaxation force criterion.

    // Other problem parameters
    parameters.divisor_T_dimer_gp.value = problemReader.getDivisorTdimerGP();
    parameters.disp_max.value = problemReader.getMidpointMaxDisp();
    parameters.ratio_at_limit.value = problemReader.getRatioAtLimit();

    // Convergence force norm
    switch (problemReader.getConvergenceForceNorm()) {
        case (::ConvergenceForceNorm::L2_NORM):
            parameters.convergence_force_norm.value = 0;
            break;
        case (::ConvergenceForceNorm::LINF_NORM):
            parameters.convergence_force_norm.value = 1;
            break;
        case (::ConvergenceForceNorm::MAX_FORCE_ON_ATOM):
            parameters.convergence_force_norm.value = 2;
            break;
    }

    // --- GPR Model ---
    auto gprReader = paramsReader.getGpr();
    parameters.gp_sigma2.value = gprReader.getGpSigma2();
    // The kernel's initial signal variance reads parameters.magnSigma2;
    // without this line the config's gpSigma2 lands only in the dead
    // gp_sigma2 field and the first fit starts unanchored (measured: the
    // N=2 hyperparameter fit wanders to magnSigma2 ~ 1.6e4 where the
    // published stack, initialized at its configured 1e-7, fits O(1)).
    parameters.magnSigma2.value = gprReader.getGpSigma2();
    parameters.jitter_sigma2.value = gprReader.getJitterSigma2();
    parameters.sigma2.value = gprReader.getNoiseSigma2();
    parameters.use_alpha_k_predict_mean.value =
        gprReader.getUseAlphaKPredictMean();
    parameters.use_alpha_k_laplace_mean.value =
        gprReader.getUseAlphaKLaplaceMean();
    parameters.laplace_skip_scg_threshold.value =
        gprReader.getSkipScgThreshold();
    parameters.use_training_geometry_handle.value =
        gprReader.getUseTrainingGeometryHandle();
    parameters.profile_predict_mean.value = gprReader.getProfilePredictMean();
    parameters.profile_energy_split.value = gprReader.getProfileEnergySplit();
    parameters.profile_gradient_split.value =
        gprReader.getProfileGradientSplit();
    parameters.log_training_geometry.value = gprReader.getLogTrainingGeometry();
    parameters.log_rank_block_cholesky.value =
        gprReader.getLogRankBlockCholesky();
    auto priorReader = gprReader.getPrior();
    parameters.prior_mu.value = priorReader.getMu();
    parameters.prior_nu.value = priorReader.getNu();
    parameters.prior_s2.value = priorReader.getS2();

    // --- Early stopping
    auto earlyStoppingReader = paramsReader.getEarlyStopping();
    switch (earlyStoppingReader.getDistMetric()) {
        case (::DistanceMetric::MAX1_D_LOG): {
            parameters.es_dist_metric.value = DistanceMetricType::MAX_1D_LOG;
            break;
        }
        case (::DistanceMetric::RMSD): {
            parameters.es_dist_metric.value = DistanceMetricType::RMSD;
            break;
        }
        case (::DistanceMetric::EMD): {
            parameters.es_dist_metric.value = DistanceMetricType::EMD;
            break;
        }
        default:
            throw("Shouldn't be here");
    }
    parameters.es_threshold.value = earlyStoppingReader.getThreshold();
    parameters.es_use_adaptive_threshold.value =
        earlyStoppingReader.getUseAdaptiveThreshold();
    parameters.es_adaptive_A.value = earlyStoppingReader.getAdaptiveA();
    parameters.es_adaptive_floor.value = earlyStoppingReader.getAdaptiveFloor();
    parameters.es_t_min.value = earlyStoppingReader.getTMin();
    parameters.es_delta_explore.value = earlyStoppingReader.getDeltaExplore();
    parameters.es_half_life.value = earlyStoppingReader.getHalfLife();

    // --- Hyperparameter Optimizer ---
    auto optimizerReader = paramsReader.getOptimizer();
    parameters.check_derivative.value =
        optimizerReader.getCheckDerivative() ? "true" : "false";
    parameters.max_iter.value = optimizerReader.getMaxIter();
    parameters.tolerance_func.value = optimizerReader.getTolFunc();
    parameters.tolerance_sol.value = optimizerReader.getTolSol();

    switch (optimizerReader.getAlgorithm()) {
        case HyperparameterOptimizer::SCG: {
            parameters.optimization_alg.value = "SCG_opt";
            auto scgReader = optimizerReader.getScg();
            parameters.lambda_limit.value = scgReader.getLambdaLimit();
            parameters.lambda.value = scgReader.getLambda();
            switch (scgReader.getCurvatureMode()) {
                case (::ScgCurvatureMode::EXACT):
                    parameters.curvature_mode.value = "exact";
                    break;
                case (::ScgCurvatureMode::FINITE_DIFFERENCE):
                    parameters.curvature_mode.value = "finite_difference";
                    break;
            }
            break;
        }
        case HyperparameterOptimizer::ADAM: {
            parameters.optimization_alg.value = "ADAM_opt";
            auto adamReader = optimizerReader.getAdam();
            parameters.learning_rate.value = adamReader.getLr();
            parameters.learning_rate_decay.value = adamReader.getLrd();
            parameters.beta1.value = adamReader.getB1();
            parameters.beta2.value = adamReader.getB2();
            parameters.epsilon.value = adamReader.getEps();
            parameters.weight_decay.value = adamReader.getWeightDecay();
            parameters.amsgrad.value = adamReader.getAmsgrad();
            break;
        }
        case HyperparameterOptimizer::CERES: {
            // The selector in GaussianProcessRegression::initialize has always
            // matched this string; only the schema could not carry it, so the
            // published Ceres_opt configuration was unreachable via params.bin.
            parameters.optimization_alg.value = "Ceres_opt";
            break;
        }
        case HyperparameterOptimizer::MAP_LBFGS: {
            parameters.optimization_alg.value = "MapLBFGS_opt";
            break;
        }
    }

    // Farthest-point-sampling subset for each hyperparameter fit. Zero leaves
    // the library default; the published comparison pins history = 10 on EMD.
    if (optimizerReader.getFpsHistory() > 0) {
        parameters.fps_history.value = optimizerReader.getFpsHistory();
    }
    switch (optimizerReader.getFpsMetric()) {
        case (::DistanceMetric::MAX1_D_LOG):
            parameters.fps_metric.value = DistanceMetricType::MAX_1D_LOG;
            break;
        case (::DistanceMetric::EMD):
            parameters.fps_metric.value = DistanceMetricType::EMD;
            break;
        case (::DistanceMetric::RMSD):
            parameters.fps_metric.value = DistanceMetricType::RMSD;
            break;
    }

    // --- Pruning ---
    auto pruningReader = paramsReader.getPruning();
    parameters.use_prune.value = pruningReader.getUsePrune();
    parameters.start_prune_at.value = pruningReader.getPruneBegin();
    parameters.nprune_vals.value = pruningReader.getPruneNVals();
    parameters.prune_threshold.value = pruningReader.getPruneThreshold();

    // --- Debug ---
    auto debugReader = paramsReader.getDebug();
    parameters.report_level.value = debugReader.getReportLevel();
    parameters.debug_level.value = debugReader.getDebugLevel();
    parameters.debug_output_dir.value = debugReader.getDebugOutDir().cStr();
    parameters.debug_output_file_R.value = debugReader.getDebugPosFile().cStr();
    parameters.debug_output_file_E.value =
        debugReader.getDebugEnergyFile().cStr();
    parameters.debug_output_file_G.value =
        debugReader.getDebugGradFile().cStr();
    parameters.debug_output_file_extension.value =
        debugReader.getDebugOutExt().cStr();
    parameters.debug_offset_from_mid_point.value =
        debugReader.getDebugOffsetMidPoint();
    parameters.debug_dy.value = debugReader.getDebugDy();
    parameters.debug_dz.value = debugReader.getDebugDz();
    parameters.profile_dimer_times.value = debugReader.getProfileDimerTimes();

    // --- Linear algebra ---
    auto linalgReader = paramsReader.getLinearAlgebra();
    parameters.scalapack_block_size.value =
        linalgReader.getScalapackBlockSize();
    parameters.scalapack_nprow.value = linalgReader.getScalapackNprow();
    parameters.cutlass_plugin_path.value =
        linalgReader.getCutlassPluginPath().cStr();

    // --- Cell Dimensions ---
    auto cellDimsReader = paramsReader.getCellDimensions();
    for (size_t i = 0; i < cellDimsReader.size() && i < 9; ++i) {
        parameters.cell_dimensions.value[i] = cellDimsReader[i];
    }

    // Cleanup
    munmap(const_cast<void*>(mapped_ptr), size);
    close(fd);
}
}  // namespace gpr::io
