// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CapnProtoManager.h"

#include <capnp/any.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <stdexcept>

#include "gpr/Enums.h"
#include "schema/gprd_params.capnp.h"

namespace gpr::io {

void loadParametersFromCapnp(const std::string& binary_filename,
                             gpr::InputParameters& parameters)
{
    int fd = open(binary_filename.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        throw std::runtime_error("Error: Could not open file: " +
                                 binary_filename);
    }
    // Cap'n Proto throws on a truncated or malformed message. Release the
    // descriptor and the mapping on every exit, including those throws.
    struct MappedFile {
        int fd;
        void* ptr;
        std::size_t length;
        explicit MappedFile(int open_fd)
            : fd(open_fd), ptr(MAP_FAILED), length(0)
        {
        }
        ~MappedFile()
        {
            if (ptr != MAP_FAILED) munmap(ptr, length);
            if (fd >= 0) close(fd);
        }
        MappedFile(const MappedFile&) = delete;
        MappedFile& operator=(const MappedFile&) = delete;
        MappedFile(MappedFile&&) = delete;
        MappedFile& operator=(MappedFile&&) = delete;
    } mapped(fd);

    struct stat file_stats;
    if (fstat(mapped.fd, &file_stats) < 0) {
        throw std::runtime_error("Error: Could not get file stats for: " +
                                 binary_filename);
    }
    off_t size = file_stats.st_size;
    if (size < 0) {
        throw std::runtime_error("Error: Input file has an invalid size: " +
                                 binary_filename);
    }
    if (size == 0) {
        throw std::runtime_error("Error: Input file is empty: " +
                                 binary_filename);
    }
    if (!S_ISREG(file_stats.st_mode)) {
        throw std::runtime_error("Error: Input is not a regular file: " +
                                 binary_filename);
    }
    if (static_cast<std::size_t>(size) % sizeof(capnp::word) != 0) {
        throw std::runtime_error("Error: Truncated Cap'n Proto message: " +
                                 binary_filename);
    }
    void* view = mmap(nullptr, static_cast<std::size_t>(size), PROT_READ,
                      MAP_SHARED, mapped.fd, 0);
    if (view == MAP_FAILED) {
        throw std::runtime_error("Error: Could not mmap file: " +
                                 binary_filename);
    }
    mapped.length = static_cast<std::size_t>(size);
    mapped.ptr = view;
    const void* mapped_ptr = mapped.ptr;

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
    if (problemReader.getMethodRot() != DimerOptimizer::LBFGS ||
        problemReader.getMethodTrans() != DimerOptimizer::LBFGS)
        throw std::runtime_error("Unknown dimer optimizer in configuration");
    parameters.method_rot.value = "LBFGS_alg";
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
        default:
            throw std::runtime_error(
                "Unknown convergence force norm in configuration");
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
    // A gprd_params message predates the published prior defaults. One that
    // omits gpr.prior meant zeros and keeps reading as zeros, which GP
    // initialization rejects by name; the schema default is not applied.
    if (gprReader.hasPrior()) {
        auto priorReader = gprReader.getPrior();
        parameters.prior_mu.value = priorReader.getMu();
        parameters.prior_nu.value = priorReader.getNu();
        parameters.prior_s2.value = priorReader.getS2();
    } else {
        parameters.prior_mu.value = 0.0;
        parameters.prior_nu.value = 0.0;
        parameters.prior_s2.value = 0.0;
    }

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
            throw std::runtime_error(
                "Unknown distance metric in configuration");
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
                case (::ScgCurvatureMode::NLML_HESSIAN_VECTOR):
                    parameters.curvature_mode.value = "nlml_hessian_vector";
                    break;
                default:
                    throw std::runtime_error(
                        "Unknown SCG curvature mode in configuration");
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
        default:
            throw std::runtime_error(
                "Unknown hyperparameter algorithm in configuration");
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

    // MappedFile releases the mapping and the descriptor.
}

namespace {

constexpr std::size_t sectionCount(auto bounded)
{
    return static_cast<std::size_t>(capnp::unbound(bounded));
}

struct RootShape {
    std::size_t data_words;
    std::size_t pointers;
};

template <typename Params>
constexpr RootShape schemaRoot()
{
    constexpr auto size = capnp::_::structSize<Params>();
    return {sectionCount(size.data), sectionCount(size.pointers)};
}

constexpr bool within(RootShape root, RootShape smallest, RootShape largest)
{
    return root.data_words >= smallest.data_words &&
           root.data_words <= largest.data_words &&
           root.pointers >= smallest.pointers &&
           root.pointers <= largest.pointers;
}

constexpr bool same(RootShape a, RootShape b)
{
    return a.data_words == b.data_words && a.pointers == b.pointers;
}

// Since their field numbers settled, both InputParameters structs have only
// gained fields (the schema/*.capnp.ordinals records keep it so), and a
// writer emits the full sections of its own revision. params.capnp has had
// one data word since its first revision, which had 20 pointers, so each of
// its roots up to the current one is a prefix of the current layout.
// gprd_params.capnp gained data words and pointers in different revisions,
// so a root between two of its revisions, such as 7 data words and 10
// pointers, came from no writer and is refused. Its revisions wrote these
// roots, oldest first; the first ends at cellDimensions @17, as in
// input/capnp_params.bin. The revision before it put pruning at @13, where
// earlyStopping is now, in a root of 6 data words and 9 pointers, which is
// refused. The first revision used other numbers in a root of the same 6
// and 10, so its messages cannot be told apart.
constexpr std::array<RootShape, 4> kLegacyRoots{
    {{6, 10}, {6, 14}, {7, 14}, {7, 15}}};
constexpr RootShape kOldestUnifiedRoot{1, 20};
constexpr RootShape kLegacyRoot = schemaRoot<::InputParameters>();
constexpr RootShape kUnifiedRoot = schemaRoot<gpr::schema::InputParameters>();
static_assert(same(kLegacyRoots.back(), kLegacyRoot),
              "the last gprd_params.capnp root must be the current struct's; "
              "list the root of each revision that changes its size");
static_assert(within(kOldestUnifiedRoot, kOldestUnifiedRoot, kUnifiedRoot),
              "the oldest params.capnp root must fit inside its current root");

constexpr bool isLegacyRoot(RootShape root)
{
    for (const auto& legacy: kLegacyRoots)
        if (same(root, legacy)) return true;
    return false;
}
static_assert(kLegacyRoot.pointers < kOldestUnifiedRoot.pointers,
              "no root may be both a gprd_params.capnp and a params.capnp "
              "revision");

std::string count(std::size_t smallest, std::size_t largest,
                  const std::string& noun)
{
    std::string text = std::to_string(smallest);
    if (largest != smallest) text += " to " + std::to_string(largest);
    return text + " " + noun + (largest == 1 ? "" : "s");
}

std::string describe(RootShape smallest, RootShape largest)
{
    return count(smallest.data_words, largest.data_words, "data word") +
           " and " + count(smallest.pointers, largest.pointers, "pointer");
}

std::string describeLegacyRoots()
{
    std::string text;
    for (std::size_t i = 0; i < kLegacyRoots.size(); ++i) {
        if (i > 0) text += i + 1 == kLegacyRoots.size() ? " or " : ", ";
        text += describe(kLegacyRoots[i], kLegacyRoots[i]);
    }
    return text;
}

// `version` is empty when the root carries no params.capnp schema version
// to name. The size text stays the same either way, so existing checks for
// an unmatched root keep matching.
std::string unmatchedRoot(RootShape root, const std::string& version)
{
    std::string text = "Cap'n Proto root of " + describe(root, root);
    if (!version.empty()) text += " with schema version " + version;
    text += " matches no InputParameters revision: params.capnp roots have " +
            describe(kOldestUnifiedRoot, kUnifiedRoot) + " (at least " +
            describe(kUnifiedRoot, kUnifiedRoot) +
            " from a newer writer), gprd_params.capnp roots have " +
            describeLegacyRoots();
    return text;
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
    const auto any =
        reader.getRoot<capnp::AnyPointer>().getAs<capnp::AnyStruct>();
    const RootShape root{any.getDataSection().size() / sizeof(capnp::word),
                         any.getPointerSection().size()};
    if (isLegacyRoot(root)) return true;
    // Versions this build knows wrote a root in [kOldestUnifiedRoot,
    // kUnifiedRoot]. A writer newer than this build appends to the current
    // root and stamps a schema version the caller rejects. The same larger
    // root stamped with a known version matches nothing in that table.
    if (within(root, kOldestUnifiedRoot, kUnifiedRoot)) return false;
    if (root.data_words >= kUnifiedRoot.data_words &&
        root.pointers >= kUnifiedRoot.pointers) {
        const auto version =
            reader.getRoot<gpr::schema::InputParameters>().getSchemaVersion();
        if (version > gpr::schema::CURRENT_SCHEMA_VERSION) return false;
        throw std::runtime_error(unmatchedRoot(root, std::to_string(version)));
    }
    throw std::runtime_error(unmatchedRoot(root, {}));
}

void overlayLegacyDimerReader(capnp::MessageReader& reader,
                              gpr::schema::InputParameters::Builder unified)
{
    const auto legacy = reader.getRoot<::InputParameters>();
    const auto problem = legacy.getProblem();
    auto dimer = unified.getMethod().getDimer();
    dimer.setActdistFro(problem.getActdistFro());
    dimer.setDimerSep(problem.getDimerSep());
    if (problem.getMethodRot() != DimerOptimizer::LBFGS ||
        problem.getMethodTrans() != DimerOptimizer::LBFGS)
        throw std::runtime_error("Unknown dimer optimizer in configuration");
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
        case ::ConvergenceForceNorm::L2_NORM:
            dimer.setConvergenceForceNorm(
                gpr::schema::ConvergenceForceNorm::L2_NORM);
            break;
        default:
            throw std::runtime_error(
                "Unknown convergence force norm in configuration");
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
        // An omitted legacy prior meant zeros. Write them explicitly so
        // the schema 4 default does not replace them in the converted
        // message.
        auto dst = gpr.getPrior();
        if (gpr_src.hasPrior()) {
            const auto src = gpr_src.getPrior();
            dst.setMu(src.getMu());
            dst.setNu(src.getNu());
            dst.setS2(src.getS2());
        } else {
            dst.setMu(0.0);
            dst.setNu(0.0);
            dst.setS2(0.0);
        }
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
        case ::DistanceMetric::EMD:
            early.setDistMetric(gpr::schema::DistanceMetric::EMD);
            break;
        default:
            throw std::runtime_error(
                "Unknown distance metric in configuration");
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
    } else if (opt_src.getAlgorithm() == ::HyperparameterOptimizer::SCG) {
        optimizer.setAlgorithm(gpr::schema::HyperparameterOptimizer::SCG);
        const auto src = opt_src.getScg();
        auto dst = optimizer.initScg();
        dst.setLambdaLimit(src.getLambdaLimit());
        dst.setLambda(src.getLambda());
        switch (src.getCurvatureMode()) {
            case ::ScgCurvatureMode::FINITE_DIFFERENCE:
                dst.setCurvatureMode(
                    gpr::schema::ScgCurvatureMode::FINITE_DIFFERENCE);
                break;
            case ::ScgCurvatureMode::NLML_HESSIAN_VECTOR:
                dst.setCurvatureMode(
                    gpr::schema::ScgCurvatureMode::NLML_HESSIAN_VECTOR);
                break;
            case ::ScgCurvatureMode::EXACT:
                dst.setCurvatureMode(gpr::schema::ScgCurvatureMode::EXACT);
                break;
            default:
                throw std::runtime_error(
                    "Unknown SCG curvature mode in configuration");
        }
    } else {
        throw std::runtime_error(
            "Unknown hyperparameter algorithm in configuration");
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
