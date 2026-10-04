// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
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
#include <string>

#include "gpr/neb/AcquisitionStrategy.h"
#include "gpr/neb/GPNEB.h"
#include "gpr/neb/OCINEBController.h"
#include "managers/io/CapnProtoManager.h"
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
