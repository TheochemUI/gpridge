// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CapnProtoManager.h"

#include <capnp/any.h>

#include <array>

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

namespace {

std::size_t sectionCount(auto bounded)
{
    return static_cast<std::size_t>(capnp::unbound(bounded));
}

struct RootShape {
    std::size_t data_words;
    std::size_t pointers;
};

RootShape rootShape(capnp::MessageReader& reader)
{
    const auto any =
        reader.getRoot<capnp::AnyPointer>().getAs<capnp::AnyStruct>();
    return RootShape{any.getDataSection().size() / sizeof(capnp::word),
                     any.getPointerSection().size()};
}

template <typename Params>
RootShape schemaShape()
{
    const auto size = capnp::_::structSize<Params>();
    return RootShape{sectionCount(size.data), sectionCount(size.pointers)};
}

bool equals(const RootShape& lhs, const RootShape& rhs)
{
    return lhs.data_words == rhs.data_words && lhs.pointers == rhs.pointers;
}

template <std::size_t N>
bool matchesAny(const RootShape& shape, const std::array<RootShape, N>& known)
{
    for (const auto& candidate: known) {
        if (equals(shape, candidate)) return true;
    }
    return false;
}

bool fitsWithin(const RootShape& shape, const RootShape& envelope)
{
    return shape.data_words <= envelope.data_words &&
           shape.pointers <= envelope.pointers;
}

template <typename List>
void copyFloats(List src, capnp::List<double>::Builder dst)
{
    for (unsigned int i = 0; i < src.size(); ++i)
        dst.set(i, src[i]);
}

}  // namespace

bool readerIsLegacyDimer(capnp::MessageReader& reader)
{
    const auto root = rootShape(reader);
    const std::array unified_shapes = {
        schemaShape<gpr::schema::InputParameters>(),
    };
    const std::array legacy_shapes = {
        schemaShape<::InputParameters>(),
        // input/capnp_params.bin in tests/ is a legacy binary from before
        // the schema reached today's root-section size.
        RootShape{6, 10},
    };

    const bool is_unified = matchesAny(root, unified_shapes);
    const bool is_legacy = matchesAny(root, legacy_shapes);
    if (is_unified && is_legacy) {
        throw std::runtime_error(
            "Ambiguous Cap'n Proto root shape: the message cannot be "
            "classified as params.capnp or gprd_params.capnp.");
    }
    if (is_unified) return false;
    if (is_legacy) return true;

    if (fitsWithin(root, unified_shapes.front()) ||
        fitsWithin(root, legacy_shapes.front())) {
        throw std::runtime_error(
            "Ambiguous Cap'n Proto root shape: the message does not match "
            "either InputParameters struct exactly.");
    }

    throw std::runtime_error(
        "Unsupported Cap'n Proto root shape: expected params.capnp or "
        "gprd_params.capnp InputParameters.");
}

void overlayLegacyDimerReader(capnp::MessageReader& reader,
                              gpr::schema::InputParameters::Builder unified)
{
    const auto legacy = reader.getRoot<::InputParameters>();
    const auto problem = legacy.getProblem();
    auto dimer = unified.getMethod().getDimer();
    dimer.setActdistFro(problem.getActdistFro());
    dimer.setDimerSep(problem.getDimerSep());
    dimer.setMethodRot(gpr::schema::DimerOptimizer::LBFGS);
    dimer.setMethodTrans(gpr::schema::DimerOptimizer::LBFGS);
    {
        const auto src = problem.getParamTrans();
        auto dst = dimer.initParamTrans();
        dst.setStepLength(src.getStepLength());
        dst.setMaxStepLength(src.getMaxStepLength());
        dst.setRotremThresh(src.getRotremThresh());
    }
    dimer.setFinalConvergenceForce(problem.getFinalConvergenceForce());
    {
        const auto src = problem.getInitialRotations();
        auto dst = dimer.initInitialRotations();
        dst.setMaxIterations(src.getMaxIterations());
        dst.setUseGpr(src.getUseGpr());
        dst.setConvergenceAngle(src.getConvergenceAngle());
    }
    {
        const auto src = problem.getRelaxation();
        auto dst = dimer.initRelaxation();
        dst.setMaxOuterIterations(src.getMaxOuterIterations());
        dst.setMaxInnerIterations(src.getMaxInnerIterations());
        dst.setMaxRotationIterations(src.getMaxRotationIterations());
        dst.setWarmupFromInitialLocation(src.getWarmupFromInitialLocation());
        dst.setWarmupFromInitHyperparameters(
            src.getWarmupFromInitHyperparameters());
        dst.setAssumeManyIterations(src.getAssumeManyIterations());
        dst.initConvergence().setAngle(src.getConvergence().getAngle());
    }
    dimer.setDivisorTdimerGP(problem.getDivisorTdimerGP());
    dimer.setMidpointMaxDisp(problem.getMidpointMaxDisp());
    dimer.setRatioAtLimit(problem.getRatioAtLimit());
    switch (problem.getConvergenceForceNorm()) {
        case ::ConvergenceForceNorm::LINF_NORM:
            dimer.setConvergenceForceNorm(
                gpr::schema::ConvergenceForceNorm::LINF_NORM);
            break;
        case ::ConvergenceForceNorm::MAX_FORCE_ON_ATOM:
            dimer.setConvergenceForceNorm(
                gpr::schema::ConvergenceForceNorm::MAX_FORCE_ON_ATOM);
            break;
        default:
            dimer.setConvergenceForceNorm(
                gpr::schema::ConvergenceForceNorm::L2_NORM);
            break;
    }
    {
        const auto src = legacy.getOrientInit();
        copyFloats(src, dimer.initOrientInit(src.size()));
    }
    {
        const auto src = legacy.getOrientStart();
        copyFloats(src, dimer.initOrientStart(src.size()));
    }
    {
        const auto src = legacy.getDisplacedPositions();
        copyFloats(src, dimer.initDisplacedPositions(src.size()));
    }

    const auto gpr_src = legacy.getGpr();
    auto gpr = unified.getGpr();
    gpr.setGpSigma2(gpr_src.getGpSigma2());
    gpr.setJitterSigma2(gpr_src.getJitterSigma2());
    gpr.setNoiseSigma2(gpr_src.getNoiseSigma2());
    gpr.setUseAlphaKPredictMean(gpr_src.getUseAlphaKPredictMean());
    gpr.setUseAlphaKLaplaceMean(gpr_src.getUseAlphaKLaplaceMean());
    gpr.setSkipScgThreshold(gpr_src.getSkipScgThreshold());
    gpr.setUseTrainingGeometryHandle(gpr_src.getUseTrainingGeometryHandle());
    gpr.setProfilePredictMean(gpr_src.getProfilePredictMean());
    gpr.setProfileEnergySplit(gpr_src.getProfileEnergySplit());
    gpr.setProfileGradientSplit(gpr_src.getProfileGradientSplit());
    gpr.setLogTrainingGeometry(gpr_src.getLogTrainingGeometry());
    gpr.setLogRankBlockCholesky(gpr_src.getLogRankBlockCholesky());
    {
        const auto src = gpr_src.getPrior();
        auto dst = gpr.getPrior();
        dst.setMu(src.getMu());
        dst.setNu(src.getNu());
        dst.setS2(src.getS2());
    }

    const auto early_src = legacy.getEarlyStopping();
    auto early = unified.getEarlyStopping();
    switch (early_src.getDistMetric()) {
        case ::DistanceMetric::MAX1_D_LOG:
            early.setDistMetric(gpr::schema::DistanceMetric::MAX1_D_LOG);
            break;
        case ::DistanceMetric::RMSD:
            early.setDistMetric(gpr::schema::DistanceMetric::RMSD);
            break;
        default:
            early.setDistMetric(gpr::schema::DistanceMetric::EMD);
            break;
    }
    early.setThreshold(early_src.getThreshold());
    early.setUseAdaptiveThreshold(early_src.getUseAdaptiveThreshold());
    early.setAdaptiveA(early_src.getAdaptiveA());
    early.setAdaptiveFloor(early_src.getAdaptiveFloor());
    early.setTMin(early_src.getTMin());
    early.setDeltaExplore(early_src.getDeltaExplore());
    early.setHalfLife(early_src.getHalfLife());

    const auto opt_src = legacy.getOptimizer();
    auto optimizer = unified.getOptimizer();
    optimizer.setCheckDerivative(opt_src.getCheckDerivative());
    optimizer.setMaxIter(opt_src.getMaxIter());
    optimizer.setTolFunc(opt_src.getTolFunc());
    optimizer.setTolSol(opt_src.getTolSol());
    if (opt_src.getAlgorithm() == ::HyperparameterOptimizer::ADAM) {
        optimizer.setAlgorithm(gpr::schema::HyperparameterOptimizer::ADAM);
        const auto src = opt_src.getAdam();
        auto dst = optimizer.initAdam();
        dst.setLr(src.getLr());
        dst.setLrd(src.getLrd());
        dst.setB1(src.getB1());
        dst.setB2(src.getB2());
        dst.setEps(src.getEps());
        dst.setWeightDecay(src.getWeightDecay());
        dst.setAmsgrad(src.getAmsgrad());
    } else {
        optimizer.setAlgorithm(gpr::schema::HyperparameterOptimizer::SCG);
        const auto src = opt_src.getScg();
        auto dst = optimizer.initScg();
        dst.setLambdaLimit(src.getLambdaLimit());
        dst.setLambda(src.getLambda());
        dst.setCurvatureMode(
            src.getCurvatureMode() == ::ScgCurvatureMode::FINITE_DIFFERENCE
                ? gpr::schema::ScgCurvatureMode::FINITE_DIFFERENCE
                : gpr::schema::ScgCurvatureMode::EXACT);
    }

    const auto prune_src = legacy.getPruning();
    auto pruning = unified.getPruning();
    pruning.setUsePrune(prune_src.getUsePrune());
    pruning.setPruneBegin(prune_src.getPruneBegin());
    pruning.setPruneNVals(prune_src.getPruneNVals());
    pruning.setPruneThreshold(prune_src.getPruneThreshold());

    const auto debug_src = legacy.getDebug();
    auto debug = unified.getDebug();
    debug.setReportLevel(debug_src.getReportLevel());
    debug.setDebugLevel(debug_src.getDebugLevel());
    debug.setDebugOutDir(debug_src.getDebugOutDir().cStr());
    debug.setDebugPosFile(debug_src.getDebugPosFile().cStr());
    debug.setDebugEnergyFile(debug_src.getDebugEnergyFile().cStr());
    debug.setDebugGradFile(debug_src.getDebugGradFile().cStr());
    debug.setDebugOutExt(debug_src.getDebugOutExt().cStr());
    debug.setDebugOffsetMidPoint(debug_src.getDebugOffsetMidPoint());
    debug.setDebugDy(debug_src.getDebugDy());
    debug.setDebugDz(debug_src.getDebugDz());
    debug.setProfileDimerTimes(debug_src.getProfileDimerTimes());

    const auto linalg_src = legacy.getLinearAlgebra();
    auto linalg = unified.getLinearAlgebra();
    linalg.setScalapackBlockSize(linalg_src.getScalapackBlockSize());
    linalg.setScalapackNprow(linalg_src.getScalapackNprow());
    linalg.setCutlassPluginPath(linalg_src.getCutlassPluginPath().cStr());

    const auto run_src = legacy.getRunSelector();
    auto run = unified.getRunSelector();
    run.setIDist(run_src.getIDist());
    run.setIRun(run_src.getIRun());
    {
        const auto src = run_src.getSepDists();
        copyFloats(src, run.initSepDists(src.size()));
    }
    {
        const auto src = legacy.getCellDimensions();
        copyFloats(src, unified.initCellDimensions(src.size()));
    }
    unified.setConfigFile(legacy.getConfigFile().cStr());
}

}  // namespace gpr::io
