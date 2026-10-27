// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Create/destroy matrix for the public C API. Not algorithm coverage:
// only that every documented construct pair can be called without
// crashing and that destroy(nullptr) is safe.

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gpr/capi/gpr_optim_c.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/StudentTProcessRegression.h"

TEST(CapiLifecycle, AtomsCreateDestroySimple)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(3);
    ASSERT_NE(atoms, nullptr);
    gpr_atoms_destroy(atoms);
    gpr_atoms_destroy(nullptr);
}

// atom_types is a dense index (0, 1, ...); the pairtype enumeration is dense
// over [0, max_type]. Atomic numbers there would build a (Z+1)^2 pairtype
// matrix and silently degenerate the kernel to a constant, so they must be
// refused rather than accepted.
TEST(CapiLifecycle, AtomsRejectAtomicNumbersAsTypes)
{
    const int atomic_numbers[3] = {1, 1, 78};  // H, H, Pt
    gpr_atoms_config_t cfg = gpr_atoms_config_defaults();
    cfg.n_atoms_total = 3;
    cfg.atom_types = atomic_numbers;

    EXPECT_EQ(gpr_atoms_create(&cfg), nullptr);
    EXPECT_NE(std::string(gpr_last_error()).find("atomic_nrs"),
              std::string::npos)
        << "error should point the caller at the atomic_nrs field, got: "
        << gpr_last_error();
}

TEST(CapiLifecycle, AtomsRejectNegativeTypes)
{
    const int bad_types[2] = {0, -1};
    gpr_atoms_config_t cfg = gpr_atoms_config_defaults();
    cfg.n_atoms_total = 2;
    cfg.atom_types = bad_types;

    EXPECT_EQ(gpr_atoms_create(&cfg), nullptr);
}

// The documented dense form still works: n atoms may carry indices 0..n-1.
TEST(CapiLifecycle, AtomsAcceptDenseTypeIndices)
{
    const int dense_types[3] = {0, 1, 1};
    gpr_atoms_config_t cfg = gpr_atoms_config_defaults();
    cfg.n_atoms_total = 3;
    cfg.atom_types = dense_types;

    gpr_atoms_t atoms = gpr_atoms_create(&cfg);
    ASSERT_NE(atoms, nullptr);
    EXPECT_EQ(gpr_atoms_n_pairtypes(atoms), 3);  // (0,0) (0,1) (1,1)
    gpr_atoms_destroy(atoms);
}

TEST(CapiLifecycle, ModelCreateDestroyUninitialized)
{
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_destroy(model);
    gpr_model_destroy(nullptr);
}

TEST(CapiLifecycle, ModelInitThenDestroy)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(CapiLifecycle, ModelInitRejectsUnimplementedOptimizer)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;

    // The default selects the one optimizer the C API exposes.
    EXPECT_EQ(config.optim_alg, GPR_OPT_SCG);
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    // GPR_OPT_FACTORIZED names no optimizer the library implements. It has to
    // be refused rather than quietly resolved to SCG.
    config.optim_alg = GPR_OPT_FACTORIZED;
    EXPECT_EQ(gpr_model_init(model, &config, atoms), GPR_ERR_INVALID_ARG);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(CapiLifecycle, TrainingRejectsNonAtomicCoordinateDimensions)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(1);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    const gpr_model_config_t config = gpr_model_config_defaults();
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    const double positions[2] = {0.1, 0.2};
    const double energy = 0.05;
    const double gradient[2] = {0.2, 0.4};
    EXPECT_EQ(gpr_model_train(model, positions, &energy, gradient, 1, 2),
              GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("moving atom count"),
              std::string::npos);
    EXPECT_EQ(gpr_model_n_observations(model), 0);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(CapiLifecycle, RepeatedCreateDestroyNoCrash)
{
    for (int i = 0; i < 32; ++i) {
        gpr_atoms_t atoms = gpr_atoms_create_simple(4);
        ASSERT_NE(atoms, nullptr);
        gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
        ASSERT_NE(model, nullptr);
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
}

TEST(CapiLifecycle, VersionCallable)
{
    ASSERT_NE(gpr_version(), nullptr);
    int major = -1, minor = -1, patch = -1;
    gpr_version_components(&major, &minor, &patch);
    EXPECT_GE(major, 0);
    EXPECT_GE(minor, 0);
    EXPECT_GE(patch, 0);
}

namespace {

class CapiModelState : public ::testing::TestWithParam<gpr_model_type_t> {
protected:
    void SetUp() override
    {
        atoms = gpr_atoms_create_simple(2);
        model = gpr_model_create(GetParam());
        ASSERT_NE(atoms, nullptr);
        ASSERT_NE(model, nullptr);
        config = gpr_model_config_defaults();
        config.max_iter = 1;
        config.jitter_sigma2 = 7.25e-5;
        ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

        geometry.n_pt = 1;
        geometry.pairtype.resize(1, 1);
        geometry.pairtype.setZero();
        geometry.atoms_mov.type.resize(1, 2);
        geometry.atoms_mov.type.setZero();
        geometry.is_frozen.resize(1, 2);
        geometry.is_frozen.setConstant(MOVING_ATOM);
        geometry.atomicNrs.resize(1, 2);
        geometry.atomicNrs.setOnes();
        geometry.id.resize(1, 2);
        geometry.id << 0, 1;

        gpr::InputParameters params;
        params.gp_sigma2.value = config.sigma2;
        params.sigma2.value = config.sigma2;
        params.jitter_sigma2.value = config.jitter_sigma2;
        params.magnSigma2.value = config.magn_sigma2;
        params.constSigma2.value = config.const_sigma2;
        params.prior_mu.value = config.prior_mu;
        params.prior_nu.value = config.prior_nu;
        params.prior_s2.value = config.prior_s2;
        params.max_iter.value = config.max_iter;
        params.tolerance_func.value = config.tol_func;
        params.tolerance_sol.value = config.tol_sol;
        params.report_level.value = config.report_level;
        params.optimization_alg.value = "SCG_opt";
        if (GetParam() == GPR_MODEL_TP) {
            auto tp = std::make_unique<gpr::StudentTProcessRegression>();
            tp->setHyperpriorParameters(config.tp_hyperprior_a,
                                        config.tp_hyperprior_b);
            native = std::move(tp);
        } else {
            native = std::make_unique<gpr::GaussianProcessRegression>();
        }
        native->initialize(params, geometry);
        native->setUseZBLPriorMean(false);
        native->setUseFFPriorMean(false);

        observations.R.resize(2, 6);
        observations.R << 0, 0, 0, 1, 0, 0, 0, 0, 0, 1.7, 0.2, 0;
        observations.E.resize(2, 1);
        observations.E << -0.4, 1.25;
        observations.G.resize(2, 6);
        observations.G << -0.2, 0, 0, 0.2, 0, 0, -0.3, -0.1, 0, 0.3, 0.1, 0;
    }

    void TearDown() override
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }

    void train()
    {
        native->setHyperparameters(observations, geometry);
        native->optimize(observations);
        ASSERT_EQ(gpr_model_train(model, observations.R.data(),
                                  observations.E.data(), observations.G.data(),
                                  observations.R.rows(), observations.R.cols()),
                  GPR_SUCCESS)
            << gpr_last_error();
    }

    void checkAlpha()
    {
        const auto& expected = native->getAlpha();
        ASSERT_EQ(expected.size(), observations.R.rows() * 7);
        constexpr double sentinel = 12345.0;
        std::vector<double> buffer(expected.size() + 2, sentinel);
        EXPECT_EQ(
            gpr_model_get_alpha(model, buffer.data(), expected.size() - 1),
            GPR_ERR_INVALID_ARG);
        for (double value: buffer)
            EXPECT_DOUBLE_EQ(value, sentinel);
        ASSERT_EQ(gpr_model_get_alpha(model, buffer.data(), buffer.size()),
                  GPR_SUCCESS)
            << gpr_last_error();
        for (Eigen::Index i = 0; i < expected.size(); ++i)
            EXPECT_DOUBLE_EQ(buffer[i], expected[i]) << i;
        EXPECT_DOUBLE_EQ(buffer[expected.size()], sentinel);
        EXPECT_DOUBLE_EQ(buffer[expected.size() + 1], sentinel);
        EXPECT_STREQ(gpr_last_error(), "");
    }

    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;
    gpr_model_config_t config{};
    gpr::AtomsConfiguration geometry;
    gpr::Observation observations;
    std::unique_ptr<gpr::GaussianProcessRegression> native;
};

TEST_P(CapiModelState, JitterMatchesInitializationAndTraining)
{
    double jitter = -1;
    ASSERT_EQ(gpr_model_get_jitter(model, &jitter), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(jitter, config.jitter_sigma2);
    ASSERT_NO_FATAL_FAILURE(train());
    ASSERT_EQ(gpr_model_get_jitter(model, &jitter), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(jitter, native->getJitterSigma2());
    EXPECT_DOUBLE_EQ(jitter, config.jitter_sigma2);
}

TEST_P(CapiModelState, AlphaMatchesNativePosteriorAndChecksCapacity)
{
    double untouched = 12345;
    EXPECT_EQ(gpr_model_get_alpha(model, &untouched, 1), GPR_ERR_NOT_TRAINED);
    EXPECT_DOUBLE_EQ(untouched, 12345);
    ASSERT_NO_FATAL_FAILURE(train());
    EXPECT_EQ(gpr_model_get_alpha(model, nullptr, 14), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_get_alpha(model, &untouched, 0), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_get_alpha(model, &untouched, -1), GPR_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(untouched, 12345);
    checkAlpha();
}

TEST_P(CapiModelState, AlphaTracksNoiseUpdatesAndAppendedObservations)
{
    ASSERT_NO_FATAL_FAILURE(train());
    ASSERT_EQ(gpr_model_set_sigma2(model, 2e-4), GPR_SUCCESS);
    native->setLikelihoodNoiseVariance(2e-4, &observations);
    ASSERT_NO_FATAL_FAILURE(checkAlpha());

    gpr::Observation extra;
    extra.R.resize(1, 6);
    extra.R << 0, 0, 0, 2.2, 0.3, 0;
    extra.E.resize(1, 1);
    extra.E << 0.8;
    extra.G.resize(1, 6);
    extra.G << -0.4, -0.2, 0, 0.4, 0.2, 0;
    ASSERT_EQ(gpr_model_update(model, extra.R.data(), extra.E.data(),
                               extra.G.data(), 1, 6),
              GPR_SUCCESS);
    observations.append(extra);
    native->setHyperparameters(observations, geometry);
    native->optimize(observations);
    ASSERT_EQ(gpr_model_n_observations(model), 3);
    checkAlpha();
}

TEST_P(CapiModelState, ReinitializationInvalidatesWeightsAndReplacesJitter)
{
    ASSERT_NO_FATAL_FAILURE(train());
    config.jitter_sigma2 = 8e-4;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    double value = -1;
    ASSERT_EQ(gpr_model_get_jitter(model, &value), GPR_SUCCESS);
    EXPECT_DOUBLE_EQ(value, config.jitter_sigma2);
    EXPECT_EQ(gpr_model_get_alpha(model, &value, 1), GPR_ERR_NOT_TRAINED);
    EXPECT_DOUBLE_EQ(value, config.jitter_sigma2);
}

INSTANTIATE_TEST_SUITE_P(GaussianAndStudentT, CapiModelState,
                         ::testing::Values(GPR_MODEL_GP, GPR_MODEL_TP));

TEST(CapiModelStateValidation, InvalidHandlesAndUninitializedJitterDoNotWrite)
{
    double value = 12345;
    EXPECT_EQ(gpr_model_get_jitter(nullptr, &value), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_model_get_alpha(nullptr, &value, 1), GPR_ERR_NULL_HANDLE);
    auto model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    EXPECT_EQ(gpr_model_get_jitter(model, &value), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_get_jitter(model, nullptr), GPR_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(value, 12345);
    gpr_model_destroy(model);
}

}  // namespace

// A dimer config that skipped gpr_dimer_config_defaults() has a zero
// separation: the two images coincide and no search is defined. The search
// refuses it before touching the potential.
TEST(CapiLifecycle, DimerSearchRefusesAZeroSeparation)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_dimer_config_t zeroed;
    std::memset(&zeroed, 0, sizeof zeroed);
    const double R[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 1.35};
    const double orient[6] = {0.0, 0.0, -0.7, 0.0, 0.0, 0.7};
    double saddle[6] = {};
    double energy = 0.0;
    int force_calls = -1;
    int calls = 0;
    gpr_force_fn force = [](long, const double*, const int*, double*, double*,
                            double*, const double*,
                            void* user) { ++*static_cast<int*>(user); };
    const int status = gpr_dimer_search(
        force, &calls, atoms, R, orient, &zeroed, nullptr, nullptr, nullptr, 0,
        saddle, &energy, nullptr, nullptr, &force_calls, nullptr);
    EXPECT_EQ(status, GPR_ERR_INVALID_ARG);
    EXPECT_NE(std::string(gpr_last_error()).find("dimer_sep"),
              std::string::npos)
        << gpr_last_error();
    EXPECT_EQ(calls, 0);
    gpr_atoms_destroy(atoms);
}
