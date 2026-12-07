// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Round-trip coverage for the unified-schema (params.capnp) NEB loader. Builds
// a NebParams message in memory, serializes it, reads it back through
// loadNebConfigFromCapnp, and asserts the GPNEBConfig fields -- including the
// 9-way acquisition switch and the config-routed scale-free / GP-conditioning
// knobs that replaced the former GPR_* env vars.

#include <capnp/message.h>
#include <capnp/serialize.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <limits>
#include <string>

#include "gpr/neb/AcquisitionStrategy.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/OCINEBController.h"
#include "managers/io/CapnProtoManager.h"
#include "managers/io/UnifiedConfigMessage.h"
#include "schema/params.capnp.h"

namespace {

// Serialize a builder to a fresh temp file, return its path.
std::string writeTempMessage(capnp::MessageBuilder& message)
{
    char tmpl[] = "/tmp/gprn_neb_capnp_XXXXXX";
    int fd = mkstemp(tmpl);
    EXPECT_GE(fd, 0);
    capnp::writeMessageToFd(fd, message);
    close(fd);
    return std::string(tmpl);
}

TEST(CapnpNebLoader, RoundTripNebParams)
{
    capnp::MallocMessageBuilder message;
    auto params = message.initRoot<gpr::schema::InputParameters>();
    auto neb = params.getMethod().initNeb();  // selects the method.neb arm

    neb.setMode(gpr::schema::NebMode::GP_OIE);
    neb.setAcquisition(gpr::schema::AcquisitionType::PSBAX);
    neb.setConvergedForce(0.0514221);
    neb.setMaxIterations(123);
    neb.setSpringConstant(9.72);
    neb.setSpringConstantMin(0.972);
    neb.setClimbingImage(true);
    neb.setClimbingImageConvergedOnly(false);
    neb.setCiActivationTol(0.42);
    neb.setCiActivationFactor(0.73);
    neb.setSidpp(true);
    neb.setSidppGeodesic(true);
    neb.setGeodesicImagePrior(true);
    neb.setThreePhasePicker(false);
    neb.setOieEvals(2);
    neb.setPerImageKnn(11);
    neb.setScalefreeTrust(true);
    neb.setScalefreeTau(1.25);

    auto hssvd = params.initHsSvd();
    hssvd.setPrincipledNugget(true);
    hssvd.setKappaMax(5000.0);

    params.initOptimizer().initLengthScalePriors().setLengthScalePrior(true);

    const std::string path = writeTempMessage(message);

    gpr::neb::GPNEBConfig config;
    ASSERT_NO_THROW(gpr::io::loadNebConfigFromCapnp(path, config));
    std::remove(path.c_str());

    EXPECT_EQ(config.mode, gpr::neb::NEBMode::GP_OIE);
    EXPECT_EQ(config.acquisition, gpr::neb::AcquisitionType::PSBAX);
    EXPECT_DOUBLE_EQ(config.conv_tol, 0.0514221);
    EXPECT_EQ(config.max_outer_iter, 123);
    EXPECT_EQ(config.max_inner_iter_gp, 0);
    EXPECT_DOUBLE_EQ(config.spring_constant, 9.72);
    EXPECT_DOUBLE_EQ(config.spring_constant_min, 0.972);
    EXPECT_TRUE(config.climbing_image);
    EXPECT_FALSE(config.climbing_image_converged_only);
    EXPECT_DOUBLE_EQ(config.ci_activation_tol, 0.42);
    EXPECT_DOUBLE_EQ(config.ci_activation_factor, 0.73);
    EXPECT_TRUE(config.use_sidpp);
    EXPECT_TRUE(config.sidpp_geodesic);
    EXPECT_TRUE(config.use_geodesic_image_prior);
    EXPECT_FALSE(config.use_three_phase_picker);
    EXPECT_EQ(config.evals_per_iter, 2);
    EXPECT_EQ(config.per_image_knn, 11);

    // Config-routed scale-free + GP-conditioning knobs (former GPR_* env vars).
    EXPECT_TRUE(config.scalefree_trust);
    EXPECT_DOUBLE_EQ(config.scalefree_tau, 1.25);
    EXPECT_TRUE(config.principled_nugget);
    EXPECT_DOUBLE_EQ(config.kappa_max, 5000.0);
    EXPECT_TRUE(config.use_ls_prior);
}

// Every schema AcquisitionType enumerant maps to a distinct gpr::neb value.
TEST(CapnpNebLoader, AcquisitionSwitchCoversAllNine)
{
    const std::pair<gpr::schema::AcquisitionType, gpr::neb::AcquisitionType>
        cases[] = {
            {gpr::schema::AcquisitionType::MAX_VARIANCE,
             gpr::neb::AcquisitionType::MaxVariance},
            {gpr::schema::AcquisitionType::MAX_FORCE,
             gpr::neb::AcquisitionType::MaxForce},
            {gpr::schema::AcquisitionType::UCB, gpr::neb::AcquisitionType::UCB},
            {gpr::schema::AcquisitionType::THOMPSON_SAMPLING,
             gpr::neb::AcquisitionType::ThompsonSampling},
            {gpr::schema::AcquisitionType::IMSPE,
             gpr::neb::AcquisitionType::IMSPE},
            {gpr::schema::AcquisitionType::EXPECTED_IMPROVEMENT,
             gpr::neb::AcquisitionType::ExpectedImprovement},
            {gpr::schema::AcquisitionType::PRIORITY_CASCADE,
             gpr::neb::AcquisitionType::PriorityCascade},
            {gpr::schema::AcquisitionType::TPE, gpr::neb::AcquisitionType::TPE},
            {gpr::schema::AcquisitionType::PSBAX,
             gpr::neb::AcquisitionType::PSBAX},
        };
    for (const auto& [schema_acq, expected]: cases) {
        capnp::MallocMessageBuilder message;
        auto params = message.initRoot<gpr::schema::InputParameters>();
        params.getMethod().initNeb().setAcquisition(schema_acq);
        const std::string path = writeTempMessage(message);
        gpr::neb::GPNEBConfig config;
        ASSERT_NO_THROW(gpr::io::loadNebConfigFromCapnp(path, config));
        std::remove(path.c_str());
        EXPECT_EQ(config.acquisition, expected);
    }
}

// Unset schema fields must load as the CLI / GPNEBConfig defaults. A
// params.bin that never writes these knobs must not silently switch
// TPE->IMSPE, k_max 5.0->0.1, nugget/ls-prior off, or MMF inner-iter 0->25.
TEST(CapnpNebLoader, UnsetSchemaDefaultsMatchCli)
{
    capnp::MallocMessageBuilder message;
    auto params = message.initRoot<gpr::schema::InputParameters>();
    params.getMethod().initNeb();
    const std::string path = writeTempMessage(message);

    gpr::neb::GPNEBConfig config;
    ASSERT_NO_THROW(gpr::io::loadNebConfigFromCapnp(path, config));
    EXPECT_EQ(config.acquisition, gpr::neb::AcquisitionType::TPE);
    EXPECT_DOUBLE_EQ(config.spring_constant, 5.0);
    EXPECT_TRUE(config.principled_nugget);
    EXPECT_TRUE(config.use_ls_prior);

    gpr::neb::OCINEBConfig oci;
    ASSERT_NO_THROW(gpr::io::loadOciMmfConfigFromCapnp(path, oci));
    EXPECT_EQ(oci.dimer_max_inner_iter, 0);
    std::remove(path.c_str());
}

// A message whose method union is NOT neb must be rejected, not silently
// mapped to defaults.
TEST(CapnpNebLoader, RejectsNonNebMethod)
{
    capnp::MallocMessageBuilder message;
    auto params = message.initRoot<gpr::schema::InputParameters>();
    params.getMethod().initDimer();  // selects the dimer arm
    const std::string path = writeTempMessage(message);
    gpr::neb::GPNEBConfig config;
    EXPECT_THROW(gpr::io::loadNebConfigFromCapnp(path, config),
                 std::runtime_error);
    std::remove(path.c_str());
}

TEST(CapnpDimerLoader, UnifiedBinaryProjectsDimerAndSharedParameters)
{
    capnp::MallocMessageBuilder message;
    auto params = message.initRoot<gpr::schema::InputParameters>();
    params.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    auto dimer = params.getMethod().initDimer();
    dimer.setActdistFro(3.25);
    dimer.setDimerSep(0.0125);
    dimer.initParamTrans().setStepLength(0.125);
    dimer.getParamTrans().setMaxStepLength(0.75);
    dimer.getParamTrans().setRotremThresh(0.03125);
    dimer.setFinalConvergenceForce(0.0514221);
    dimer.initInitialRotations().setMaxIterations(17);
    dimer.getInitialRotations().setUseGpr(false);
    dimer.getInitialRotations().setConvergenceAngle(0.0873);
    dimer.initRelaxation().setMaxOuterIterations(31);
    dimer.getRelaxation().setMaxInnerIterations(32);
    dimer.getRelaxation().setMaxRotationIterations(33);
    dimer.getRelaxation().initConvergence().setAngle(0.004);
    dimer.setDivisorTdimerGP(4);
    dimer.setMidpointMaxDisp(0.42);
    dimer.setRatioAtLimit(0.61);
    dimer.setConvergenceForceNorm(
        gpr::schema::ConvergenceForceNorm::MAX_FORCE_ON_ATOM);
    params.initGpr().setGpSigma2(1e-4);
    params.getGpr().setJitterSigma2(2e-4);
    params.getGpr().setNoiseSigma2(3e-4);
    params.initOptimizer().setMaxIter(400);
    params.getOptimizer().setTolFunc(1e-3);
    params.getOptimizer().setTolSol(2e-3);
    params.getOptimizer().initScg().setLambda(5e-4);
    params.getOptimizer().getScg().setLambdaLimit(5e10);
    params.initEarlyStopping().setDistMetric(gpr::schema::DistanceMetric::EMD);
    params.getEarlyStopping().setThreshold(1.2);
    params.initLinearAlgebra().setScalapackBlockSize(64);

    const std::string path = writeTempMessage(message);
    gpr::io::UnifiedConfigMessage unified(path);
    gpr::InputParameters actual;
    ASSERT_NO_THROW(
        gpr::io::applyDimerConfigFromCapnp(unified.reader(), actual));
    std::remove(path.c_str());

    EXPECT_DOUBLE_EQ(actual.actdist_fro.value, 3.25);
    EXPECT_DOUBLE_EQ(actual.dimer_sep.value, 0.0125);
    EXPECT_DOUBLE_EQ(actual.param_trans.value[0], 0.125);
    EXPECT_DOUBLE_EQ(actual.param_trans.value[1], 0.75);
    EXPECT_DOUBLE_EQ(actual.rotation_removal_projection_threshold.value,
                     0.03125);
    EXPECT_DOUBLE_EQ(actual.T_dimer.value, 0.0514221);
    EXPECT_EQ(actual.num_iter_initrot.value, 17);
    EXPECT_EQ(actual.initrot_nogp.value, 1);
    EXPECT_EQ(actual.num_bigiter.value, 31);
    EXPECT_EQ(actual.num_iter.value, 32);
    EXPECT_EQ(actual.num_iter_rot_gp.value, 33);
    EXPECT_EQ(actual.convergence_force_norm.value, 2);
    EXPECT_DOUBLE_EQ(actual.gp_sigma2.value, 1e-4);
    EXPECT_DOUBLE_EQ(actual.jitter_sigma2.value, 2e-4);
    EXPECT_DOUBLE_EQ(actual.sigma2.value, 3e-4);
    EXPECT_EQ(actual.max_iter.value, 400);
    EXPECT_DOUBLE_EQ(actual.tolerance_func.value, 1e-3);
    EXPECT_DOUBLE_EQ(actual.tolerance_sol.value, 2e-3);
    EXPECT_EQ(actual.es_dist_metric.value, DistanceMetricType::EMD);
    EXPECT_DOUBLE_EQ(actual.es_threshold.value, 1.2);
    EXPECT_EQ(actual.scalapack_block_size.value, 64);
}

}  // namespace

TEST(CapnpNebLoader, BinaryOverridesKeepCliOwnedSelections)
{
    capnp::MallocMessageBuilder message;
    auto params = message.initRoot<gpr::schema::InputParameters>();
    auto neb = params.getMethod().initNeb();
    neb.setSpringConstant(7.25);
    neb.setMode(gpr::schema::NebMode::GP_AIE);
    neb.getMmf().setUseMmf(true);
    params.getOptimizer().setWorkflowMode(
        gpr::schema::HyperparameterWorkflowMode::SCG);
    params.getOptimizer().setObjective(
        gpr::schema::HyperparameterObjective::LOO);
    params.getUncertainty().setMode(gpr::schema::UncertaintyMode::MAP);
    params.getUncertainty().setAcceptTau(0.75);
    params.getGpr().setDisableOutputNormalization(false);
    params.getLinearAlgebra().setScalapackBlockSize(16);
    const auto path = writeTempMessage(message);

    gpr::neb::GPNEBConfig config;
    config.hyperparameter_mode = gpr::HyperparameterOptimizationMode::INLA;
    config.hyperparameter_objective =
        gpr::HyperparameterObjectiveMode::LOCAL_LOO;
    config.uncertainty_mode = gpr::UncertaintyMode::LAPLACE;
    config.disable_output_normalization = true;
    config.scalapack_block_size = 64;
    gpr::io::loadNebConfigFromCapnp(path, config);
    EXPECT_DOUBLE_EQ(config.spring_constant, 7.25);
    EXPECT_EQ(config.mode, gpr::neb::NEBMode::GP_AIE);
    EXPECT_EQ(config.hyperparameter_mode,
              gpr::HyperparameterOptimizationMode::INLA);
    EXPECT_EQ(config.hyperparameter_objective,
              gpr::HyperparameterObjectiveMode::LOCAL_LOO);
    EXPECT_EQ(config.uncertainty_mode, gpr::UncertaintyMode::LAPLACE);
    EXPECT_TRUE(config.disable_output_normalization);
    EXPECT_EQ(config.scalapack_block_size, 64);

    gpr::neb::OCINEBConfig oci;
    oci.dimer_variance_tau_abs = 0.125;
    gpr::io::loadOciMmfConfigFromCapnp(path, oci);
    EXPECT_TRUE(oci.use_mmf);
    EXPECT_DOUBLE_EQ(oci.dimer_variance_tau_abs, 0.125);
    std::remove(path.c_str());
}

TEST(CapnpNebLoader, RejectsRigidNullDeflationWithPrincipledNugget)
{
    // Default principledNugget in schema/params.capnp is true.
    capnp::MallocMessageBuilder bad_neb;
    auto bad_params = bad_neb.initRoot<gpr::schema::InputParameters>();
    bad_params.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    bad_params.getMethod().initNeb();
    bad_params.initGpr().setUseRigidNullDeflation(true);
    const auto bad_path = writeTempMessage(bad_neb);

    gpr::neb::GPNEBConfig cfg;
    EXPECT_THROW(gpr::io::loadNebConfigFromCapnp(bad_path, cfg),
                 std::invalid_argument);
    EXPECT_THROW(gpr::io::applyNebConfigFromCapnp(bad_params.asReader(), cfg),
                 std::invalid_argument);
    std::remove(bad_path.c_str());

    // Explicitly disabling principledNugget allows rigid-null deflation.
    capnp::MallocMessageBuilder ok_neb;
    auto ok_params = ok_neb.initRoot<gpr::schema::InputParameters>();
    ok_params.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    ok_params.getMethod().initNeb();
    ok_params.initGpr().setUseRigidNullDeflation(true);
    ok_params.initHsSvd().setPrincipledNugget(false);
    const auto ok_path = writeTempMessage(ok_neb);

    gpr::neb::GPNEBConfig ok_cfg;
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_THROW(gpr::io::loadNebConfigFromCapnp(ok_path, ok_cfg),
                 std::invalid_argument);
#else
    ASSERT_NO_THROW(gpr::io::loadNebConfigFromCapnp(ok_path, ok_cfg));
    EXPECT_TRUE(ok_cfg.use_rigid_null_deflation);
    EXPECT_FALSE(ok_cfg.principled_nugget);
#endif
    std::remove(ok_path.c_str());

    // Dimer projection also rejects the conflicting pair.
    capnp::MallocMessageBuilder bad_dimer;
    auto dimer_params = bad_dimer.initRoot<gpr::schema::InputParameters>();
    dimer_params.setSchemaVersion(gpr::schema::CURRENT_SCHEMA_VERSION);
    dimer_params.getMethod().initDimer();
    dimer_params.initGpr().setUseRigidNullDeflation(true);
    gpr::InputParameters dimer_out;
    EXPECT_THROW(
        gpr::io::applyDimerConfigFromCapnp(dimer_params.asReader(), dimer_out),
        std::invalid_argument);
    dimer_params.initHsSvd().setPrincipledNugget(false);
#ifdef GPR_LINALG_SCALAPACK
    EXPECT_THROW(
        gpr::io::applyDimerConfigFromCapnp(dimer_params.asReader(), dimer_out),
        std::invalid_argument);
#else
    ASSERT_NO_THROW(
        gpr::io::applyDimerConfigFromCapnp(dimer_params.asReader(), dimer_out));
    EXPECT_TRUE(dimer_out.use_rigid_null_deflation.value);
#endif
}

TEST(CapnpNebLoader, NewtonAgreementRejectsNegativeAndNonFinite)
{
    for (const double bad: {-1.0, std::numeric_limits<double>::quiet_NaN()}) {
        SCOPED_TRACE(bad);
        capnp::MallocMessageBuilder message;
        auto params = message.initRoot<gpr::schema::InputParameters>();
        params.getMethod().initNeb().getLbfgs().setNewtonAgreement(bad);
        const std::string path = writeTempMessage(message);
        gpr::neb::GPNEBConfig config;
        try {
            gpr::io::loadNebConfigFromCapnp(path, config);
            ADD_FAILURE() << "the value was accepted";
        } catch (const std::invalid_argument& error) {
            EXPECT_STREQ(error.what(),
                         "band.lbfgs.newton_agreement must be finite and "
                         "non-negative");
        }
        std::remove(path.c_str());
    }
}

TEST(CapnpNebLoader, NewtonAgreementRoundTrip)
{
    for (const double value: {0.0, 1.25}) {
        SCOPED_TRACE(value);
        capnp::MallocMessageBuilder message;
        auto params = message.initRoot<gpr::schema::InputParameters>();
        params.getMethod().initNeb().getLbfgs().setNewtonAgreement(value);
        const std::string path = writeTempMessage(message);
        gpr::neb::GPNEBConfig config;
        config.lbfgs_newton_agreement = 9.0;
        ASSERT_NO_THROW(gpr::io::loadNebConfigFromCapnp(path, config));
        std::remove(path.c_str());
        EXPECT_DOUBLE_EQ(config.lbfgs_newton_agreement, value);
    }
}
