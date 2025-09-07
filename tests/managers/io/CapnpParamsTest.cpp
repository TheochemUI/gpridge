#include "CapnpParamsTest.h"

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../../structures/Structures.h"
#include "managers/io/FileManager.h"
#include "schema/gprd_params.capnp.h"

namespace gpr {
namespace tests {

CapnpParamsTest::CapnpParamsTest()
{
    // TODO Auto-generated constructor stub
}

CapnpParamsTest::~CapnpParamsTest()
{
    // TODO Auto-generated destructor stub
}

/**
 * @brief Loads parameters by reading a memory-mapped Cap'n Proto binary file.
 *
 * This function replaces the manual text parsing of FileManager::readInputFile.
 * It opens the binary file, maps it to memory, and populates the legacy
 * gpr::InputParameters struct.
 *
 * @param binary_filename The path to the Cap'n Proto binary file (e.g.,
 * "capnp_params.bin").
 * @param parameters The legacy C++ parameters struct to be filled.
 */
void loadParametersFromCapnp(const std::string& binary_filename,
                             gpr::InputParameters& parameters)
{
    int fd = open(binary_filename.c_str(), O_RDONLY);
    ASSERT_NE(fd, -1) << "Test prerequisite failed: could not open "
                      << binary_filename;

    struct stat file_stats;
    ASSERT_EQ(fstat(fd, &file_stats), 0);
    off_t size = file_stats.st_size;

    const void* mapped_ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    ASSERT_NE(mapped_ptr, MAP_FAILED);

    kj::ArrayPtr<const capnp::word> wordPtr(
        reinterpret_cast<const capnp::word*>(mapped_ptr),
        size / sizeof(capnp::word));
    capnp::FlatArrayMessageReader reader(wordPtr);
    auto paramsReader = reader.getRoot<::InputParameters>();

    // --- Adapt from Cap'n Proto Reader to legacy gpr::InputParameters struct
    // ---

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
    parameters.islarge_num_iter.value =
        relaxationReader.getAssumeManyIterations() ? 1 : 0;
    // Note: 'inittrans_nogp' is not present in the legacy struct, but if it
    // were, the logic would be:
    // !relaxationReader.getUseGprForInitialTranslation()

    auto relaxationConvergenceReader = relaxationReader.getConvergence();
    parameters.T_anglerot_gp.value = relaxationConvergenceReader.getAngle();
    // The legacy code re-used T_dimer for the relaxation force criterion.
    // If you had a separate legacy variable, you'd map `getForce()` to it here.

    // Other problem parameters
    parameters.divisor_T_dimer_gp.value = problemReader.getDivisorTdimerGP();
    parameters.disp_max.value = problemReader.getMidpointMaxDisp();
    parameters.ratio_at_limit.value = problemReader.getRatioAtLimit();

    // --- GPR Model ---
    auto gprReader = paramsReader.getGpr();
    parameters.gp_sigma2.value = gprReader.getGpSigma2();
    parameters.jitter_sigma2.value = gprReader.getJitterSigma2();
    parameters.sigma2.value = gprReader.getNoiseSigma2();
    auto priorReader = gprReader.getPrior();
    parameters.prior_mu.value = priorReader.getMu();
    parameters.prior_nu.value = priorReader.getNu();
    parameters.prior_s2.value = priorReader.getS2();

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
            break;
        }
        case HyperparameterOptimizer::ADAM: {
            parameters.optimization_alg.value =
                "ADAM_opt";  // Assuming this legacy string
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

    // --- Cell Dimensions ---
    auto cellDimsReader = paramsReader.getCellDimensions();
    for (size_t i = 0; i < cellDimsReader.size() && i < 9; ++i) {
        parameters.cell_dimensions.value[i] = cellDimsReader[i];
    }

    // Cleanup
    munmap(const_cast<void*>(mapped_ptr), size);
    close(fd);
}

TEST(ParameterLoading, LegacyVsCapnp)
{
    // --- Phase 1: Load parameters using the legacy FileManager ---
    gpr::InputParameters params_legacy;
    gpr::io::FileManager fm;
    ASSERT_NO_THROW({ fm.readInputFile("input/input.dat", params_legacy); })
        << "Test prerequisite failed: could not parse legacy input.dat";

    // --- Phase 2: Load parameters using the new Cap'n Proto loader ---
    gpr::InputParameters params_capnp;
    ASSERT_NO_THROW({
        loadParametersFromCapnp("input/capnp_params.bin", params_capnp);
    }) << "The new Cap'n Proto loader threw an exception.";

    // --- Phase 3: Assert that the two structures are identical ---

    // Integers & Bools
    EXPECT_EQ(params_legacy.i_dist.value, params_capnp.i_dist.value);
    EXPECT_EQ(params_legacy.i_run.value, params_capnp.i_run.value);
    EXPECT_EQ(params_legacy.actdist_fro.value, params_capnp.actdist_fro.value);
    EXPECT_EQ(params_legacy.num_iter_initrot.value,
              params_capnp.num_iter_initrot.value);
    EXPECT_EQ(params_legacy.num_iter_rot_gp.value,
              params_capnp.num_iter_rot_gp.value);
    EXPECT_EQ(params_legacy.num_bigiter.value, params_capnp.num_bigiter.value);
    EXPECT_EQ(params_legacy.num_iter.value, params_capnp.num_iter.value);
    EXPECT_EQ(params_legacy.islarge_num_iter.value,
              params_capnp.islarge_num_iter.value);
    EXPECT_EQ(params_legacy.max_iter.value, params_capnp.max_iter.value);
    EXPECT_EQ(params_legacy.start_prune_at.value,
              params_capnp.start_prune_at.value);
    EXPECT_EQ(params_legacy.nprune_vals.value, params_capnp.nprune_vals.value);
    EXPECT_EQ(params_legacy.divisor_T_dimer_gp.value,
              params_capnp.divisor_T_dimer_gp.value);
    EXPECT_EQ(params_legacy.report_level.value,
              params_capnp.report_level.value);
    EXPECT_EQ(params_legacy.debug_level.value, params_capnp.debug_level.value);
    EXPECT_EQ(static_cast<bool>(params_legacy.initrot_nogp.value),
              static_cast<bool>(params_capnp.initrot_nogp.value));
    EXPECT_EQ(params_legacy.use_prune.value, params_capnp.use_prune.value);

    // Doubles
    EXPECT_DOUBLE_EQ(params_legacy.dimer_sep.value,
                     params_capnp.dimer_sep.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_dimer.value, params_capnp.T_dimer.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_anglerot_init.value,
                     params_capnp.T_anglerot_init.value);
    EXPECT_DOUBLE_EQ(params_legacy.T_anglerot_gp.value,
                     params_capnp.T_anglerot_gp.value);
    EXPECT_DOUBLE_EQ(params_legacy.disp_max.value, params_capnp.disp_max.value);
    EXPECT_DOUBLE_EQ(params_legacy.ratio_at_limit.value,
                     params_capnp.ratio_at_limit.value);
    EXPECT_DOUBLE_EQ(params_legacy.gp_sigma2.value,
                     params_capnp.gp_sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.jitter_sigma2.value,
                     params_capnp.jitter_sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.sigma2.value, params_capnp.sigma2.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_mu.value, params_capnp.prior_mu.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_nu.value, params_capnp.prior_nu.value);
    EXPECT_DOUBLE_EQ(params_legacy.prior_s2.value, params_capnp.prior_s2.value);
    EXPECT_DOUBLE_EQ(params_legacy.lambda.value, params_capnp.lambda.value);
    EXPECT_DOUBLE_EQ(params_legacy.lambda_limit.value,
                     params_capnp.lambda_limit.value);
    EXPECT_DOUBLE_EQ(params_legacy.tolerance_func.value,
                     params_capnp.tolerance_func.value);
    EXPECT_DOUBLE_EQ(params_legacy.tolerance_sol.value,
                     params_capnp.tolerance_sol.value);
    EXPECT_DOUBLE_EQ(params_legacy.prune_threshold.value,
                     params_capnp.prune_threshold.value);
    EXPECT_DOUBLE_EQ(params_legacy.rotation_removal_projection_threshold.value,
                     params_capnp.rotation_removal_projection_threshold.value);

    // Strings
    EXPECT_STREQ(params_legacy.method_rot.value.c_str(),
                 params_capnp.method_rot.value.c_str());
    EXPECT_STREQ(params_legacy.method_trans.value.c_str(),
                 params_capnp.method_trans.value.c_str());
    EXPECT_STREQ(params_legacy.optimization_alg.value.c_str(),
                 params_capnp.optimization_alg.value.c_str());
    EXPECT_STREQ(params_legacy.check_derivative.value.c_str(),
                 params_capnp.check_derivative.value.c_str());
    EXPECT_STREQ(params_legacy.debug_output_dir.value.c_str(),
                 params_capnp.debug_output_dir.value.c_str());

    // Arrays
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.dist_sp.value[i],
                         params_capnp.dist_sp.value[i]);
    }
    for (int i = 0; i < 2; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.param_trans.value[i],
                         params_capnp.param_trans.value[i]);
    }
    for (int i = 0; i < 9; ++i) {
        EXPECT_DOUBLE_EQ(params_legacy.cell_dimensions.value[i],
                         params_capnp.cell_dimensions.value[i]);
    }
}

} /* namespace tests */
} /* namespace gpr */
