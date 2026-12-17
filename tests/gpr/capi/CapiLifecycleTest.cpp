// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Create/destroy matrix for the public C API. Not algorithm coverage:
// only that every documented construct pair can be called without
// crashing and that destroy(nullptr) is safe.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "../ml/gp/BorderedCertificateEnvelope.h"
#include "../ml/gp/MpmathPosteriorVariance.h"
#include "../ml/gp/MpmathSpectrumFloor.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/capi/gpridge_c.h"
#include "gpr/capi/gpridge_testing.h"
#include "gpr/linalg/ExactSchur.h"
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

TEST(CapiLifecycle, FrozenReferenceContributesToModelPrediction)
{
    const int frozen[] = {0, 1};
    const double reference[] = {1., 0., 0., 0., 0., 0.};
    gpr_atoms_config_t geometry = gpr_atoms_simple(2);
    geometry.is_frozen = frozen;
    geometry.positions = reference;
    auto atoms = gpr_atoms_create(&geometry);
    ASSERT_NE(atoms, nullptr);
    auto gp = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(gp, nullptr);
    auto config = gpr_model_config_defaults();
    ASSERT_EQ(gpr_model_init(gp, &config, atoms), GPR_SUCCESS);
    const double x[] = {1., 0., 0., 1.2, 0., 0., 1.4, 0., 0.};
    const double energy[] = {1., 1.44, 1.96};
    const double gradients[] = {2., 0., 0., 2.4, 0., 0., 2.8, 0., 0.};
    ASSERT_EQ(gpr_model_train_checked(gp, x, 9, energy, 3, gradients, 9, 3, 3),
              GPR_SUCCESS);
    double prediction, gradient[3];
    ASSERT_EQ(
        gpr_model_predict_checked(gp, x + 3, 3, &prediction, gradient, 3, 3),
        GPR_SUCCESS);
    EXPECT_NEAR(gradient[0], 2.4, 0.1);
    gpr_model_destroy(gp);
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

class StablePosteriorVarianceScope {
public:
    explicit StablePosteriorVarianceScope(bool enabled)
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(enabled);
    }
    ~StablePosteriorVarianceScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }

private:
    bool previous_;
};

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

TEST_P(CapiModelState, HssvdBackendDefaultsAndCholeskyOptInTrains)
{
    int enabled = -1;
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
    EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_HSSVD);

    ASSERT_EQ(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_DEFAULT),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
    EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_DEFAULT);
    ASSERT_NO_FATAL_FAILURE(train());
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
    EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_DEFAULT);

    ASSERT_EQ(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_CHOLESKY),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
    EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_CHOLESKY);
    for (const int invalid: {-1, 3, 7}) {
        SCOPED_TRACE(invalid);
        EXPECT_EQ(gpr_model_set_hssvd_backend(model, invalid),
                  GPR_ERR_INVALID_ARG);
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
        ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
        EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_CHOLESKY);
    }

    config.use_hssvd_backend = GPR_HSSVD_BACKEND_HSSVD;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
    EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_HSSVD);
}

TEST(CapiModelStateValidation, ZeroInitKeepsTheHssvdDefault)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(atoms, nullptr);
    ASSERT_NE(model, nullptr);

    gpr_model_config_t zero{};
    zero.prior_s2 = 1.0;
    EXPECT_EQ(zero.use_hssvd_backend, GPR_HSSVD_BACKEND_DEFAULT);
    ASSERT_EQ(gpr_model_init(model, &zero, atoms), GPR_SUCCESS);
    int enabled = 0;
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
    EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_DEFAULT);

    zero.use_hssvd_backend = GPR_HSSVD_BACKEND_CHOLESKY;
    ASSERT_EQ(gpr_model_init(model, &zero, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
    EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_CHOLESKY);

    for (const int invalid: {-1, 3, 7}) {
        SCOPED_TRACE(invalid);
        zero.use_hssvd_backend = invalid;
        EXPECT_EQ(gpr_model_init(model, &zero, atoms), GPR_ERR_INVALID_ARG);
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
        ASSERT_EQ(gpr_model_get_hssvd_backend(model, &enabled), GPR_SUCCESS);
        EXPECT_EQ(enabled, GPR_HSSVD_BACKEND_CHOLESKY);
    }

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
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

TEST(CapiModelStateValidation, HssvdBackendRejectsInvalidAndUninitializedModels)
{
    int enabled = 12345;
    EXPECT_EQ(gpr_model_set_hssvd_backend(nullptr, 0), GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_model_get_hssvd_backend(nullptr, &enabled),
              GPR_ERR_NULL_HANDLE);
    auto model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    EXPECT_EQ(gpr_model_set_hssvd_backend(model, 0), GPR_ERR_INVALID_ARG);
    EXPECT_STREQ(gpr_last_error(),
                 "model not initialized; call gpr_model_init first");
    EXPECT_EQ(gpr_model_get_hssvd_backend(model, &enabled),
              GPR_ERR_INVALID_ARG);
    EXPECT_STREQ(gpr_last_error(),
                 "model not initialized; call gpr_model_init first");
    EXPECT_EQ(gpr_model_get_hssvd_backend(model, nullptr), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(enabled, 12345);
    gpr_model_destroy(model);
}

void countingZeroOracle(int n_coords, const double*, double* energy,
                        double* gradient, void* user_data)
{
    ++*static_cast<int*>(user_data);
    *energy = 0.0;
    std::fill(gradient, gradient + n_coords, 0.0);
}

void countingZeroForce(long n_atoms, const double*, const int*, double* forces,
                       double* energy, double*, const double*, void* user_data)
{
    ++*static_cast<int*>(user_data);
    *energy = 0.0;
    std::fill(forces, forces + 3 * n_atoms, 0.0);
}

TEST(CapiModelStateValidation, GpNebSearchesRefuseHssvdBackendOutsideTheEnum)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    int potential_calls = 0;
    gpr_potential_t potential =
        gpr_potential_from_force(countingZeroForce, &potential_calls);
    ASSERT_NE(potential, nullptr);
    const double initial[6] = {0.0, 0.0, 0.0, 1.2, 0.0, 0.0};
    const double final_state[6] = {0.0, 0.0, 0.0, 1.4, 0.0, 0.0};
    gpr_neb_config_t config = gpr_neb_config_defaults();
    config.mode = GPR_NEB_GP_OIE;
    const gpr_ocineb_config_t oci = gpr_ocineb_config_defaults();
    gpr_model_config_t model = gpr_model_config_defaults();
    const auto expectRefused = [](gpr_neb_t result) {
        EXPECT_EQ(result, nullptr);
        EXPECT_EQ(gpr_last_status(), GPR_ERR_INVALID_ARG);
        EXPECT_NE(std::string(gpr_last_error()).find("use_hssvd_backend"),
                  std::string::npos)
            << gpr_last_error();
        gpr_neb_result_destroy(result);
    };
    for (const int invalid: {-1, 3, 7}) {
        SCOPED_TRACE(invalid);
        model.use_hssvd_backend = invalid;
        int oracle_calls = 0;
        expectRefused(gpr_neb_search_gp(countingZeroOracle, &oracle_calls,
                                        atoms, &model, initial, final_state, 6,
                                        3, &config));
        expectRefused(gpr_ocineb_search(countingZeroOracle, &oracle_calls,
                                        atoms, &model, initial, final_state, 6,
                                        3, &config, &oci));
        expectRefused(gpr_neb_search_gp_potential(potential, atoms, nullptr,
                                                  &model, initial, final_state,
                                                  6, 3, &config));
        EXPECT_EQ(oracle_calls, 0);
    }
    EXPECT_EQ(potential_calls, 0);
    gpr_potential_destroy(potential);
    gpr_atoms_destroy(atoms);
}

}  // namespace

TEST(CapiEvidenceCalibrationApi, EvidenceCalibrationAndFixedFactorAppend)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    constexpr double nominal_probability = 0.95;
    constexpr double central_normal_95_quantile = 1.959963984540054;
    constexpr double comparison_tolerance = 1.0e-12;
    const double distances[n_train + 2] = {0.95, 1.05, 1.2, 1.4, 1.7, 1.3, 3.0};
    double positions[(n_train + 2) * n_coords] = {};
    double energies[n_train + 2] = {};
    double gradients[(n_train + 2) * n_coords] = {};
    for (int row = 0; row < n_train + 2; ++row) {
        positions[row * n_coords + 3] = distances[row];
        gpr_potential_lj(positions + row * n_coords, 2, 1.0, 1.0,
                         energies + row, gradients + row * n_coords);
    }

    {
        gpr_atoms_t atoms = gpr_atoms_create_simple(2);
        gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
        ASSERT_NE(atoms, nullptr);
        ASSERT_NE(model, nullptr);
        gpr_model_config_t config = gpr_model_config_defaults();
        config.max_iter = 1;
        ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

        gpr_marginal_likelihood_report_t report;
        std::memset(&report, 0xa5, sizeof report);
        const gpr_marginal_likelihood_report_t untouched_report = report;
        double lengthscale = -1.0;
        EXPECT_EQ(gpr_model_train_marginal_likelihood_checked(
                      model, positions, n_train * n_coords, energies, n_train,
                      gradients, n_train * n_coords, n_train, n_coords, &report,
                      &lengthscale, 1),
                  GPR_ERR_OPTIMIZER);
        EXPECT_EQ(std::memcmp(&report, &untouched_report, sizeof report), 0);
        EXPECT_DOUBLE_EQ(lengthscale, -1.0);

        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(atoms, nullptr);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    gpr_marginal_likelihood_report_t fit;
    std::memset(&fit, 0xa5, sizeof fit);
    const gpr_marginal_likelihood_report_t untouched_fit = fit;
    double lengthscale = -1.0;
    EXPECT_EQ(
        gpr_model_train_marginal_likelihood_checked(
            model, positions, n_train * n_coords, energies, n_train, gradients,
            n_train * n_coords, n_train, n_coords, &fit, &lengthscale, 0),
        GPR_ERR_INVALID_ARG);
    EXPECT_EQ(std::memcmp(&fit, &untouched_fit, sizeof fit), 0);
    EXPECT_DOUBLE_EQ(lengthscale, -1.0);
    EXPECT_EQ(gpr_model_n_observations(model), 0);
    EXPECT_EQ(gpr_model_train_marginal_likelihood_checked(
                  model, positions, n_train * n_coords - 1, energies, n_train,
                  gradients, n_train * n_coords, n_train, n_coords, &fit,
                  &lengthscale, 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(std::memcmp(&fit, &untouched_fit, sizeof fit), 0);
    EXPECT_DOUBLE_EQ(lengthscale, -1.0);
    ASSERT_EQ(
        gpr_model_train_marginal_likelihood_checked(
            model, positions, n_train * n_coords, energies, n_train, gradients,
            n_train * n_coords, n_train, n_coords, &fit, &lengthscale, 1),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_TRUE(std::isfinite(fit.objective));
    EXPECT_TRUE(std::isfinite(fit.signal_variance));
    EXPECT_TRUE(std::isfinite(fit.noise_variance));
    EXPECT_TRUE(std::isfinite(fit.log_determinant));
    EXPECT_GE(fit.quadratic, 0.0);
    EXPECT_GT(lengthscale, 0.0);
    EXPECT_EQ(fit.n_lengthscales, 1);
    const double independently_assembled_evidence =
        0.5 * (static_cast<double>(n_train * (n_coords + 1)) *
                   std::log(2.0 * std::acos(-1.0)) +
               fit.log_determinant + fit.quadratic);
    EXPECT_NEAR(fit.objective, independently_assembled_evidence,
                comparison_tolerance * std::max(1.0, std::abs(fit.objective)));

    // Independently rebuild the dense fitted covariance and evaluate
    // 0.5*(log |K| + y^T K^-1 y + n log(2*pi)). This deliberately does not
    // use the report's decomposition fields.
    gpr::AtomsConfiguration native_atoms;
    native_atoms.n_pt = 1;
    native_atoms.pairtype.resize(1, 1);
    native_atoms.pairtype.setZero();
    native_atoms.atoms_mov.type.resize(1, 2);
    native_atoms.atoms_mov.type.setZero();
    native_atoms.is_frozen.resize(1, 2);
    native_atoms.is_frozen.setConstant(MOVING_ATOM);
    native_atoms.atomicNrs.resize(1, 2);
    native_atoms.atomicNrs.setOnes();
    native_atoms.id.resize(1, 2);
    native_atoms.id << 0, 1;
    gpr::InputParameters native_params;
    native_params.gp_sigma2.value = config.sigma2;
    native_params.sigma2.value = config.sigma2;
    native_params.jitter_sigma2.value = config.jitter_sigma2;
    native_params.magnSigma2.value = config.magn_sigma2;
    native_params.constSigma2.value = config.const_sigma2;
    native_params.prior_mu.value = config.prior_mu;
    native_params.prior_nu.value = config.prior_nu;
    native_params.prior_s2.value = config.prior_s2;
    native_params.max_iter.value = config.max_iter;
    native_params.tolerance_func.value = config.tol_func;
    native_params.tolerance_sol.value = config.tol_sol;
    native_params.report_level.value = 0;
    native_params.optimization_alg.value = "SCG_opt";
    gpr::Observation native_observation;
    native_observation.R =
        Eigen::Map<const gpr::FieldMatrixd>(positions, n_train, n_coords);
    native_observation.E =
        Eigen::Map<const gpr::FieldMatrixd>(energies, n_train, 1);
    native_observation.G =
        Eigen::Map<const gpr::FieldMatrixd>(gradients, n_train, n_coords);
    gpr::GaussianProcessRegression native_model;
    native_model.initialize(native_params, native_atoms);
    native_model.setHyperparameters(native_observation, native_atoms);
    const auto native_fit =
        native_model.optimizeMarginalLikelihood(native_observation);
    EXPECT_EQ(native_fit.optimizer_restarts, 0);
    Eigen::MatrixXd covariance;
    native_model.evaluateTrainingCovarianceMatrix(
        native_model.getRMatrix(), native_model.getRIndices(), covariance,
        /*serial_per_rank=*/true);
    covariance.diagonal().array() += native_model.getJitterSigma2();
    aux::AuxiliaryFunctionality auxiliary;
    Eigen::VectorXd targets;
    auxiliary.assembleVectorFromEnergyAndGradient(native_observation, targets);
    targets.head(n_train).array() -= native_model.outputMean();
    targets /= native_model.outputScale();
    const Eigen::LLT<Eigen::MatrixXd> dense_factor(covariance);
    ASSERT_EQ(dense_factor.info(), Eigen::Success);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigenvalues(covariance);
    ASSERT_EQ(eigenvalues.info(), Eigen::Success);
    const double lambda_min = eigenvalues.eigenvalues().minCoeff();
    const double lambda_max = eigenvalues.eigenvalues().maxCoeff();
    ASSERT_GT(lambda_min, 0.0);
    const double condition_number = lambda_max / lambda_min;
    // This is intentionally ill-conditioned enough to exercise the dense
    // reference, but remains below the fixture's calibrated condition bound.
    ASSERT_LT(condition_number, 1.0e9);
    // The independent dense LLT reference is stable to a few parts per
    // billion here. Keep the production comparison tight enough to reject an
    // evidence regression rather than scaling its allowance with cond(K).
    constexpr double dense_evidence_relative_tolerance = 1.0e-8;
    const double dense_log_determinant =
        2.0 *
        dense_factor.matrixL().toDenseMatrix().diagonal().array().log().sum();
    const double dense_quadratic = targets.dot(dense_factor.solve(targets));
    const double dense_evidence =
        0.5 * (static_cast<double>(targets.size()) *
                   std::log(2.0 * std::acos(-1.0)) +
               dense_log_determinant + dense_quadratic) +
        static_cast<double>(targets.size()) *
            std::log(native_model.outputScale());
    const double dense_evidence_error_bound =
        dense_evidence_relative_tolerance *
        std::max(1.0, std::abs(fit.objective));
    EXPECT_NEAR(native_fit.objective, dense_evidence,
                dense_evidence_relative_tolerance *
                    std::max(1.0, std::abs(native_fit.objective)));
    EXPECT_NEAR(fit.objective, dense_evidence,
                dense_evidence_relative_tolerance *
                    std::max(1.0, std::abs(fit.objective)));
    // Drive the production evidence calculation with a small relative jitter
    // perturbation and confirm the resulting shift exceeds the comparison
    // bound.
    {
        gpr_model_t perturbed_model = gpr_model_create(GPR_MODEL_GP);
        ASSERT_NE(perturbed_model, nullptr);
        gpr_model_config_t perturbed_config = config;
        perturbed_config.jitter_sigma2 = config.jitter_sigma2 * (1.0 + 1.2e-3);
        ASSERT_EQ(gpr_model_init(perturbed_model, &perturbed_config, atoms),
                  GPR_SUCCESS);
        gpr_marginal_likelihood_report_t perturbed_fit;
        double perturbed_lengthscale = -1.0;
        ASSERT_EQ(gpr_model_train_marginal_likelihood_checked(
                      perturbed_model, positions, n_train * n_coords, energies,
                      n_train, gradients, n_train * n_coords, n_train, n_coords,
                      &perturbed_fit, &perturbed_lengthscale, 1),
                  GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_GT(std::abs(perturbed_fit.objective - dense_evidence),
                  dense_evidence_error_bound);
        gpr_model_destroy(perturbed_model);
    }

    gpr_calibration_report_t loo;
    std::memset(&loo, 0xa5, sizeof loo);
    const gpr_calibration_report_t untouched_loo = loo;
    EXPECT_EQ(gpr_model_calibrate_loo_checked(model, 0.0, &loo),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(std::memcmp(&loo, &untouched_loo, sizeof loo), 0);
    ASSERT_EQ(gpr_model_calibrate_loo_checked(model, nominal_probability, &loo),
              GPR_SUCCESS)
        << gpr_last_error();

    double loo_z_sum = 0.0;
    double loo_z_square_sum = 0.0;
    double loo_log_density_sum = 0.0;
    std::size_t loo_covered = 0;
    std::vector<double> brute_force_z;
    brute_force_z.reserve(static_cast<std::size_t>(targets.size()));
    for (Eigen::Index omitted = 0; omitted < targets.size(); ++omitted) {
        Eigen::MatrixXd reduced(covariance.rows() - 1, covariance.cols() - 1);
        Eigen::VectorXd reduced_targets(targets.size() - 1);
        Eigen::VectorXd cross(covariance.rows() - 1);
        Eigen::Index reduced_row = 0;
        for (Eigen::Index row = 0; row < covariance.rows(); ++row) {
            if (row == omitted) continue;
            reduced_targets(reduced_row) = targets(row);
            cross(reduced_row) = covariance(row, omitted);
            Eigen::Index reduced_col = 0;
            for (Eigen::Index col = 0; col < covariance.cols(); ++col) {
                if (col == omitted) continue;
                reduced(reduced_row, reduced_col++) = covariance(row, col);
            }
            ++reduced_row;
        }
        const Eigen::LLT<Eigen::MatrixXd> refit(reduced);
        ASSERT_EQ(refit.info(), Eigen::Success);
        const double mean = cross.dot(refit.solve(reduced_targets));
        const double variance =
            covariance(omitted, omitted) - cross.dot(refit.solve(cross));
        ASSERT_GT(variance, 0.0);
        const double z = (targets(omitted) - mean) / std::sqrt(variance);
        const double physical_variance =
            variance * native_model.outputScale() * native_model.outputScale();
        brute_force_z.push_back(z);
        loo_z_sum += z;
        loo_z_square_sum += z * z;
        loo_log_density_sum -=
            0.5 * (std::log(2.0 * std::acos(-1.0) * physical_variance) + z * z);
        if (std::abs(z) <= central_normal_95_quantile) ++loo_covered;
    }
    const double loo_count = static_cast<double>(brute_force_z.size());
    const double brute_force_loo_rms = std::sqrt(loo_z_square_sum / loo_count);
    std::size_t loo_calibrated_covered = 0;
    for (const double z: brute_force_z)
        if (std::abs(z) <= central_normal_95_quantile * brute_force_loo_rms)
            ++loo_calibrated_covered;
    EXPECT_EQ(loo.components, brute_force_z.size());
    EXPECT_DOUBLE_EQ(loo.posterior_variance_scale, 1.0);
    EXPECT_NEAR(loo.mean_standardized_residual, loo_z_sum / loo_count,
                dense_evidence_relative_tolerance);
    EXPECT_NEAR(loo.rms_standardized_residual, brute_force_loo_rms,
                dense_evidence_relative_tolerance);
    EXPECT_NEAR(loo.calibration_scale, brute_force_loo_rms,
                dense_evidence_relative_tolerance);
    // This 35-by-35 kernel has cond_2(K) = 4.612e8. CHOLMOD selects the
    // simplicial factor (flops/nnz(L) is under the supernodal switch) and
    // the release build measures ||K-LL^T||_2/||K||_2 = 9.80e-17, one ulp,
    // so the normwise solves move by at most 4.52e-8. With z_rms = 0.420
    // the mean log density, whose magnitude is 3.260, moves by at most
    // 4.52e-8 * (0.5 + 1.5 z_rms^2) = 3.46e-8. Scaling 1e-8 by
    // max(1, |mean|) allows 3.26e-8 on that magnitude; 1.07e-8 covers the
    // whole bound (3.49e-8) and the observed 1.79e-8 gap. Counting every
    // elimination, n^2*eps*cond_2 = 1.25e-4, overstates a one-ulp residual
    // and is not the tolerance. Eigen keeps the absolute 1e-8.
#ifdef GPR_LINALG_CHOLMOD
    const double loo_log_density_tolerance =
        1.07e-8 * std::max(1.0, std::abs(loo.mean_log_predictive_density));
#else
    const double loo_log_density_tolerance = dense_evidence_relative_tolerance;
#endif
    EXPECT_NEAR(loo.mean_log_predictive_density,
                loo_log_density_sum / loo_count, loo_log_density_tolerance);
    EXPECT_DOUBLE_EQ(loo.empirical_coverage,
                     static_cast<double>(loo_covered) / loo_count);
    EXPECT_DOUBLE_EQ(loo.calibrated_coverage,
                     static_cast<double>(loo_calibrated_covered) / loo_count);
    const int fit_iterations = fit.optimizer_iterations;

    EXPECT_EQ(gpr_model_append_fixed_checked(
                  model, positions + n_train * n_coords, n_coords - 1,
                  energies + n_train, 1, gradients + n_train * n_coords,
                  n_coords, 1, n_coords),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_n_observations(model), n_train);
    ASSERT_EQ(
        gpr_model_append_fixed_checked(
            model, positions + n_train * n_coords, n_coords, energies + n_train,
            1, gradients + n_train * n_coords, n_coords, 1, n_coords),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(gpr_model_n_observations(model), n_train + 1);
    EXPECT_EQ(gpr_model_fit_iterations(model), fit_iterations);

    gpr_calibration_report_t calibration;
    std::memset(&calibration, 0xa5, sizeof calibration);
    const gpr_calibration_report_t untouched_calibration = calibration;
    EXPECT_EQ(gpr_model_calibrate_forces_checked(
                  model, positions + (n_train + 1) * n_coords, n_coords - 1,
                  gradients + (n_train + 1) * n_coords, n_coords, 1, n_coords,
                  nominal_probability, &calibration),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(
        std::memcmp(&calibration, &untouched_calibration, sizeof calibration),
        0);
    ASSERT_EQ(gpr_model_calibrate_forces_checked(
                  model, positions + (n_train + 1) * n_coords, n_coords,
                  gradients + (n_train + 1) * n_coords, n_coords, 1, n_coords,
                  nominal_probability, &calibration),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_DOUBLE_EQ(calibration.nominal_probability, nominal_probability);
    EXPECT_GT(calibration.posterior_variance_scale, 0.0);
    EXPECT_TRUE(std::isfinite(calibration.calibration_scale));
    EXPECT_TRUE(std::isfinite(calibration.mean_log_predictive_density));
    EXPECT_DOUBLE_EQ(calibration.calibration_scale,
                     calibration.rms_standardized_residual);
    EXPECT_GE(calibration.empirical_coverage, 0.0);
    EXPECT_LE(calibration.empirical_coverage, 1.0);
    EXPECT_GE(calibration.calibrated_coverage, 0.0);
    EXPECT_LE(calibration.calibrated_coverage, 1.0);

    double predicted_energy = 0.0;
    double predicted_gradient[n_coords] = {};
    double predicted_energy_variance = 0.0;
    double predicted_gradient_variance[n_coords] = {};
    ASSERT_EQ(
        gpr_model_predict_full(model, positions + (n_train + 1) * n_coords,
                               &predicted_energy, predicted_gradient,
                               &predicted_energy_variance,
                               predicted_gradient_variance, n_coords),
        GPR_SUCCESS);
    double z_sum = 0.0;
    double z_square_sum = 0.0;
    std::size_t stochastic_components = 0;
    std::size_t covered = 0;
    std::size_t calibrated_covered = 0;
    for (int coordinate = 0; coordinate < n_coords; ++coordinate) {
        const double latent_variance =
            predicted_gradient_variance[coordinate] /
                calibration.posterior_variance_scale -
            fit.noise_variance;
        const double residual =
            predicted_gradient[coordinate] -
            gradients[(n_train + 1) * n_coords + coordinate];
        if (latent_variance == 0.0 && residual == 0.0) continue;
        ASSERT_GT(latent_variance, 0.0);
        const double z = residual / std::sqrt(latent_variance);
        ++stochastic_components;
        z_sum += z;
        z_square_sum += z * z;
        if (std::abs(z) <= central_normal_95_quantile) ++covered;
        if (std::abs(z) <=
            central_normal_95_quantile * calibration.calibration_scale)
            ++calibrated_covered;
    }
    ASSERT_GT(stochastic_components, 0);
    EXPECT_EQ(calibration.components, stochastic_components);
    const double independently_computed_mean = z_sum / stochastic_components;
    const double independently_computed_rms =
        std::sqrt(z_square_sum / stochastic_components);
    EXPECT_NEAR(calibration.mean_standardized_residual,
                independently_computed_mean, comparison_tolerance);
    EXPECT_NEAR(calibration.rms_standardized_residual,
                independently_computed_rms, comparison_tolerance);
    EXPECT_DOUBLE_EQ(calibration.empirical_coverage,
                     static_cast<double>(covered) / stochastic_components);
    EXPECT_DOUBLE_EQ(
        calibration.calibrated_coverage,
        static_cast<double>(calibrated_covered) / stochastic_components);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(CapiEvidenceCalibrationApi, CholeskyBackendAppendsAfterPlainTraining)
{
    // gpr_model_train on the default HS-SVD backend keeps no Cholesky factor
    // to extend; selecting the Cholesky backend before training lets later
    // rows join at the fitted hyperparameters.
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    const double distances[n_train + 1] = {0.95, 1.05, 1.2, 1.4, 1.7, 1.3};
    double positions[(n_train + 1) * n_coords] = {};
    double energies[n_train + 1] = {};
    double gradients[(n_train + 1) * n_coords] = {};
    for (int row = 0; row < n_train + 1; ++row) {
        positions[row * n_coords + 3] = distances[row];
        gpr_potential_lj(positions + row * n_coords, 2, 1.0, 1.0,
                         energies + row, gradients + row * n_coords);
    }
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(atoms, nullptr);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_CHOLESKY),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_train(model, positions, energies, gradients, n_train,
                              n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    const int fit_iterations = gpr_model_fit_iterations(model);
    ASSERT_EQ(
        gpr_model_append_fixed_checked(
            model, positions + n_train * n_coords, n_coords, energies + n_train,
            1, gradients + n_train * n_coords, n_coords, 1, n_coords),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(gpr_model_n_observations(model), n_train + 1);
    EXPECT_EQ(gpr_model_fit_iterations(model), fit_iterations);
    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

TEST(CapiEvidenceCalibrationApi,
     MarginalLikelihoodConvergesAfterMapTrainUnderDefaultNoise)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    // Rgmin SCG hands a stalled step to L-BFGS, and the reported count is
    // the SCG steps plus that fallback. Pass 0 follows MAP and set_sigma2.
    // Pass 1 follows gpr_model_init, which rebuilds the model: it fits from
    // the library defaults like a fresh one, so both passes take the same
    // number of steps.
    constexpr int expected_map_iterations = 18;
    constexpr int expected_ml_iterations[2] = {28, 28};
    double positions[n_train * n_coords] = {};
    double energies[n_train] = {};
    double gradients[n_train * n_coords] = {};
    for (int row = 0; row < n_train; ++row) {
        positions[row * n_coords + 3] = 1.0 + 0.12 * row;
        positions[row * n_coords + 4] = 0.04 * row;
        gpr_potential_lj(positions + row * n_coords, 2, 1.0, 1.0,
                         energies + row, gradients + row * n_coords);
    }

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(atoms, nullptr);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 25;
    config.report_level = 0;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    ASSERT_EQ(gpr_model_train(model, positions, energies, gradients, n_train,
                              n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(gpr_model_fit_iterations(model), expected_map_iterations);
    EXPECT_STREQ(gpr_model_fit_stop_reason(model), "library");
    ASSERT_EQ(gpr_model_set_sigma2(model, 1.0e-4), GPR_SUCCESS);

    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
        }
        gpr_marginal_likelihood_report_t fit = {};
        double lengthscale = -1.0;
        ASSERT_EQ(gpr_model_train_marginal_likelihood_checked(
                      model, positions, n_train * n_coords, energies, n_train,
                      gradients, n_train * n_coords, n_train, n_coords, &fit,
                      &lengthscale, 1),
                  GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_TRUE(std::isfinite(fit.objective));
        EXPECT_GT(lengthscale, 0.0);
        EXPECT_EQ(fit.n_lengthscales, 1);
        // The count follows the last bits of the linear algebra (a third
        // BLAS took 30 for 28): the report and the model agree exactly,
        // and the count is within three iterations of the measured one.
        EXPECT_NEAR(static_cast<double>(fit.optimizer_iterations),
                    static_cast<double>(expected_ml_iterations[pass]), 3.0);
        EXPECT_EQ(gpr_model_fit_iterations(model),
                  static_cast<int>(fit.optimizer_iterations));
        EXPECT_STREQ(gpr_model_fit_stop_reason(model), "library");
        int restarts = -1;
        EXPECT_EQ(gpr_model_fit_restarts(model, &restarts), GPR_SUCCESS);
        EXPECT_EQ(restarts, 0);
    }

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// A restart that reseeds goes through setHyperparameters, which installs the
// length-scale prior a MAP fit uses when the model asks for one. The
// marginal-likelihood fit must leave the kernel's priors as it set them.
TEST(CapiEvidenceCalibrationApi, MarginalLikelihoodRestartKeepsThePriorState)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    double positions[n_train * n_coords] = {};
    double energies[n_train] = {};
    double gradients[n_train * n_coords] = {};
    for (int row = 0; row < n_train; ++row) {
        positions[row * n_coords + 3] = 1.0 + 0.12 * row;
        positions[row * n_coords + 4] = 0.04 * row;
        gpr_potential_lj(positions + row * n_coords, 2, 1.0, 1.0,
                         energies + row, gradients + row * n_coords);
    }
    const gpr_model_config_t config = gpr_model_config_defaults();
    gpr::AtomsConfiguration atoms;
    atoms.n_pt = 1;
    atoms.pairtype.resize(1, 1);
    atoms.pairtype.setZero();
    atoms.atoms_mov.type.resize(1, 2);
    atoms.atoms_mov.type.setZero();
    atoms.is_frozen.resize(1, 2);
    atoms.is_frozen.setConstant(MOVING_ATOM);
    atoms.atomicNrs.resize(1, 2);
    atoms.atomicNrs.setOnes();
    atoms.id.resize(1, 2);
    atoms.id << 0, 1;
    gpr::InputParameters params;
    params.gp_sigma2.value = config.sigma2;
    params.sigma2.value = config.sigma2;
    params.jitter_sigma2.value = config.jitter_sigma2;
    params.magnSigma2.value = config.magn_sigma2;
    params.constSigma2.value = config.const_sigma2;
    params.prior_mu.value = config.prior_mu;
    params.prior_nu.value = config.prior_nu;
    params.prior_s2.value = config.prior_s2;
    params.max_iter.value = 15;
    params.tolerance_func.value = config.tol_func;
    params.tolerance_sol.value = config.tol_sol;
    params.report_level.value = 0;
    params.optimization_alg.value = "SCG_opt";
    gpr::Observation observation;
    observation.R =
        Eigen::Map<const gpr::FieldMatrixd>(positions, n_train, n_coords);
    observation.E = Eigen::Map<const gpr::FieldMatrixd>(energies, n_train, 1);
    observation.G =
        Eigen::Map<const gpr::FieldMatrixd>(gradients, n_train, n_coords);
    const auto expect_prior_free = [](const gpr::SexpatCF& kernel) {
        EXPECT_FALSE(kernel.hasHierarchicalPrior());
        EXPECT_EQ(kernel.hierarchicalPriorMu().size(), 0);
        EXPECT_FALSE(kernel.hasPcLengthScalePrior());
    };

    // A deadline that has already passed stops the first start before it
    // improves on its seed, so the restart reseeds the scales. It stops the
    // restart too, and the fit fails after counting it.
    {
        gpr::GaussianProcessRegression model;
        model.initialize(params, atoms);
        model.setUseLsPrior(true);
        model.setHyperparameters(observation, atoms);
        ASSERT_TRUE(model.getSexpAtCovarianceFunction().hasHierarchicalPrior());
        const auto start = gpr::WallClockLimit::Clock::now();
        auto clock_reads = std::make_shared<int>(0);
        model.setWallClockLimit(std::make_shared<const gpr::WallClockLimit>(
            1.0, [clock_reads, start] {
                return (*clock_reads)++ == 0 ? start
                                             : start + std::chrono::hours(1);
            }));
        EXPECT_THROW(model.optimizeMarginalLikelihood(observation),
                     std::runtime_error);
        EXPECT_EQ(model.lastFitRestarts(), 1);
        expect_prior_free(model.getSexpAtCovarianceFunction());
        EXPECT_TRUE(model.getUseLsPrior());
    }

    // Fifteen iterations stop the first start short of convergence after it
    // improved, so the restart continues from that iterate and converges.
    {
        gpr::GaussianProcessRegression model;
        model.initialize(params, atoms);
        model.setUseLsPrior(true);
        model.setHyperparameters(observation, atoms);
        const auto fit = model.optimizeMarginalLikelihood(observation);
        EXPECT_EQ(fit.optimizer_restarts, 1);
        EXPECT_EQ(model.lastFitRestarts(), 1);
        EXPECT_EQ(fit.iterations, model.lastFitIterations());
        expect_prior_free(model.getSexpAtCovarianceFunction());
    }
}

// With output standardization off the objective frame divides centered
// targets by their RMS, and the installed noise is in those raw units. A
// literal ceiling of 1 then treats the optimum of a noisy dimer (noise
// about 1.3) as noise-dominated, reseeds it, and the short second budget
// fails. The restart has to continue from that improved point.
TEST(CapiEvidenceCalibrationApi, RawScaleRestartContinuesPastUnitNoise)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    gpr::Observation observation;
    observation.R = gpr::FieldMatrixd::Zero(n_train, n_coords);
    observation.E.resize(n_train, 1);
    observation.G = gpr::FieldMatrixd::Zero(n_train, n_coords);
    for (int row = 0; row < n_train; ++row) {
        observation.R(row, 3) = 1.0 + 0.12 * row;
        observation.R(row, 4) = 0.04 * row;
        double energy = 0.0;
        double gradient[n_coords] = {};
        gpr_potential_lj(observation.R.row(row).data(), 2, 1.0, 1.0, &energy,
                         gradient);
        observation.E(row, 0) = energy + (row % 2 == 0 ? 3.0 : -3.0);
        for (int k = 0; k < n_coords; ++k)
            observation.G(row, k) = gradient[k];
    }
    const gpr_model_config_t config = gpr_model_config_defaults();
    gpr::AtomsConfiguration atoms;
    atoms.n_pt = 1;
    atoms.pairtype.resize(1, 1);
    atoms.pairtype.setZero();
    atoms.atoms_mov.type.resize(1, 2);
    atoms.atoms_mov.type.setZero();
    atoms.is_frozen.resize(1, 2);
    atoms.is_frozen.setConstant(MOVING_ATOM);
    atoms.atomicNrs.resize(1, 2);
    atoms.atomicNrs.setOnes();
    atoms.id.resize(1, 2);
    atoms.id << 0, 1;
    const auto prepare = [&](gpr::GaussianProcessRegression& model,
                             int max_iter) {
        gpr::InputParameters params;
        params.gp_sigma2.value = 4.0;
        params.sigma2.value = 4.0;
        params.jitter_sigma2.value = config.jitter_sigma2;
        params.magnSigma2.value = config.magn_sigma2;
        params.constSigma2.value = config.const_sigma2;
        params.prior_mu.value = config.prior_mu;
        params.prior_nu.value = config.prior_nu;
        params.prior_s2.value = config.prior_s2;
        params.max_iter.value = max_iter;
        params.tolerance_func.value = config.tol_func;
        params.tolerance_sol.value = config.tol_sol;
        params.report_level.value = 0;
        params.optimization_alg.value = "SCG_opt";
        model.initialize(params, atoms);
        model.setDisableOutputNormalization(true);
        model.setUseLsPrior(false);
        model.setHyperparameters(observation, atoms);
    };

    gpr::GaussianProcessRegression stopped;
    prepare(stopped, 4);
    const auto short_fit = stopped.optimizeMarginalLikelihood(observation);
    EXPECT_EQ(short_fit.optimizer_restarts, 1);
    EXPECT_EQ(stopped.lastFitRestarts(), 1);
    EXPECT_GT(short_fit.noise_variance, 1.0);

    gpr::GaussianProcessRegression converged;
    prepare(converged, 40);
    const auto long_fit = converged.optimizeMarginalLikelihood(observation);
    EXPECT_EQ(long_fit.optimizer_restarts, 0);
    EXPECT_NEAR(short_fit.objective, long_fit.objective, 1e-2);
    EXPECT_NEAR(short_fit.noise_variance, long_fit.noise_variance, 1e-2);
    EXPECT_NEAR(short_fit.signal_variance, long_fit.signal_variance, 1e-2);
}

namespace {

// One cold L-BFGS step is capped by this Euclidean distance in log
// hyperparameters. A pass with max_iter 1 takes at most one such step, so a
// log-variance coordinate moves by at most this much.
constexpr double kRestartLogMove = 0.2;
// The reseed writes max(1e-4, jitter). The tests set jitter to this value.
constexpr double kRestartNoiseSeed = 1.0e-4;

struct RestartBranch {
    double rms = 0.0;
    double ceiling = 0.0;
    double installed = 0.0;
    double noise = 0.0;
    double likelihood = 0.0;
    double output_scale = 1.0;
    int restarts = -1;
    int iterations = -1;
    bool threw = false;
    std::string message;
};

// RMS of the centered joint targets, matching the objective frame: the energy
// block is centered and the gradient block is left as stored. Output
// standardization is off, so the frame does not divide by another scale.
double centeredTargetRms(const gpr::Observation& observation)
{
    const Eigen::Index n_energy = observation.E.size();
    double sum = 0.0;
    for (Eigen::Index i = 0; i < n_energy; ++i)
        sum += observation.E(i, 0);
    const double mean =
        n_energy > 0 ? sum / static_cast<double>(n_energy) : 0.0;
    double sumsq = 0.0;
    for (Eigen::Index i = 0; i < n_energy; ++i) {
        const double delta = observation.E(i, 0) - mean;
        sumsq += delta * delta;
    }
    sumsq += observation.G.squaredNorm();
    const double slots =
        static_cast<double>(observation.E.size() + observation.G.size());
    return slots > 0.0 ? std::sqrt(sumsq / slots) : 0.0;
}

gpr::AtomsConfiguration onePairDimer()
{
    gpr::AtomsConfiguration atoms;
    atoms.n_pt = 1;
    atoms.pairtype.resize(1, 1);
    atoms.pairtype.setZero();
    atoms.atoms_mov.type.resize(1, 2);
    atoms.atoms_mov.type.setZero();
    atoms.is_frozen.resize(1, 2);
    atoms.is_frozen.setConstant(MOVING_ATOM);
    atoms.atomicNrs.resize(1, 2);
    atoms.atomicNrs.setOnes();
    atoms.id.resize(1, 2);
    atoms.id << 0, 1;
    return atoms;
}

// A failed prior-free start whose noise is `unit_noise` at output scale 1.
// Energies are scaled by `output_scale` and the noise by its square, which is
// how a variance transforms. The noise coordinate is held on the first pass,
// so that pass's noise is the installed value. The mask is dropped when the
// pass returns, and the second pass may spend its one capped step. The noise
// left behind is therefore the branch: the jitter seed after a reseed, or the
// installed noise after a continue, up to that step.
RestartBranch runCappedRestart(double target_rms, double unit_noise,
                               double output_scale)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 4;
    const double slots = static_cast<double>(n_train * (1 + n_coords));
    const double amplitude =
        target_rms * std::sqrt(slots / static_cast<double>(n_train));
    gpr::Observation observation;
    observation.R = gpr::FieldMatrixd::Zero(n_train, n_coords);
    observation.E = gpr::FieldMatrixd::Zero(n_train, 1);
    observation.G = gpr::FieldMatrixd::Zero(n_train, n_coords);
    for (int row = 0; row < n_train; ++row) {
        observation.R(row, 3) = 1.0 + 0.12 * row;
        observation.R(row, 4) = 0.04 * row;
        observation.E(row, 0) =
            (row % 2 == 0 ? amplitude : -amplitude) * output_scale;
    }

    RestartBranch out;
    out.rms = centeredTargetRms(observation);
    out.ceiling = out.rms * out.rms;
    out.installed = unit_noise * output_scale * output_scale;

    const gpr::AtomsConfiguration atoms = onePairDimer();
    gpr::InputParameters params;
    params.gp_sigma2.value = out.installed;
    params.sigma2.value = out.installed;
    params.jitter_sigma2.value = kRestartNoiseSeed;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0.0;
    params.prior_nu.value = 20.0;
    params.prior_s2.value = 1.0;
    params.max_iter.value = 1;
    params.tolerance_func.value = 1.0e-18;
    params.tolerance_sol.value = 1.0e-18;
    params.report_level.value = 0;
    params.optimization_alg.value = "MAP_LBFGS_opt";

    gpr::GaussianProcessRegression model;
    model.initialize(params, atoms);
    model.setDisableOutputNormalization(true);
    model.setUseLsPrior(false);
    model.setHyperparameters(observation, atoms);
    using NoiseUpdate =
        gpr::GaussianProcessRegression::LikelihoodNoiseVarianceUpdate;
    const auto noise_update = model.setLikelihoodNoiseVariance(out.installed);
    EXPECT_TRUE(noise_update == NoiseUpdate::Updated ||
                noise_update == NoiseUpdate::Unchanged);
    EXPECT_NEAR(model.getSigma2(), out.installed,
                1.0e-12 * (1.0 + out.installed));
    EXPECT_GT(model.fittedKernelParameters().size(), 0);
    model.setRgminInitialLogMove(kRestartLogMove);
    model.setRgminInitialLogMoveWholeSession(false);
    model.setFitTolerancesForTesting(1.0e-18, 1.0e-18);
    model.setScgMaxIterationsForTesting(1);
    const auto kernel = model.fittedKernelParameters();
    std::vector<bool> hold_noise(static_cast<std::size_t>(kernel.size()) + 1,
                                 true);
    if (!hold_noise.empty()) hold_noise.back() = false;
    model.setHyperparameterActiveMaskForTesting(hold_noise);

    try {
        const auto fit = model.optimizeMarginalLikelihood(observation);
        out.restarts = fit.optimizer_restarts;
        out.noise = fit.noise_variance;
        out.iterations = fit.iterations;
    } catch (const std::runtime_error& error) {
        out.threw = true;
        out.message = error.what();
        out.restarts = model.lastFitRestarts();
        out.noise = model.getSigma2();
        out.iterations = model.lastFitIterations();
    }
    out.likelihood =
        model.totalPosteriorNoiseVarianceForTesting() - model.getJitterSigma2();
    out.output_scale = model.outputScale();
    return out;
}

std::string branchText(const RestartBranch& branch)
{
    return "rms=" + std::to_string(branch.rms) +
           " ceiling=" + std::to_string(branch.ceiling) +
           " installed=" + std::to_string(branch.installed) +
           " noise=" + std::to_string(branch.noise) +
           " likelihood=" + std::to_string(branch.likelihood) +
           " scale=" + std::to_string(branch.output_scale) +
           " restarts=" + std::to_string(branch.restarts) +
           " iterations=" + std::to_string(branch.iterations) +
           " threw=" + std::to_string(branch.threw) + " " + branch.message;
}

bool withinFactor(double value, double center, double factor)
{
    const double slack = 1.0e-9 * (1.0 + std::abs(center));
    return value > center / factor - slack && value < center * factor + slack;
}

}  // namespace

// Targets narrower than 1 put the frame ceiling, the squared RMS, below 1.
// A failed start whose noise lies between that ceiling and 1 used to continue
// and is now reseeded. The noise also lies below the RMS itself, so a ceiling
// that compared the variance with the unsquared scale would continue too. One
// capped step cannot carry the jitter seed up to the installed noise, so the
// noise after the restart is the branch itself.
TEST(CapiEvidenceCalibrationApi, RawScaleRestartReseedsBetweenCeilingAndOne)
{
    const RestartBranch branch = runCappedRestart(0.2, 0.1, 1.0);
    const double step = std::exp(kRestartLogMove);
    const double reseed_factor = step * 1.02;
    const double continue_factor = reseed_factor;
    ASSERT_LT(branch.rms, 1.0) << branchText(branch);
    ASSERT_GT(branch.installed, branch.ceiling) << branchText(branch);
    ASSERT_LT(branch.installed, branch.rms) << branchText(branch);
    ASSERT_LT(branch.installed, 1.0) << branchText(branch);
    ASSERT_LT(kRestartNoiseSeed * reseed_factor,
              branch.installed / continue_factor)
        << branchText(branch);
    ASSERT_NEAR(branch.output_scale, 1.0, 0.0) << branchText(branch);
    ASSERT_NEAR(branch.noise, branch.likelihood, 1.0e-12 * (1.0 + branch.noise))
        << branchText(branch);
    EXPECT_EQ(branch.restarts, 1) << branchText(branch);
    EXPECT_TRUE(branch.threw) << branchText(branch);
    EXPECT_NE(branch.message.find("did not converge"), std::string::npos)
        << branchText(branch);
    EXPECT_TRUE(withinFactor(branch.noise, kRestartNoiseSeed, reseed_factor))
        << branchText(branch);
}

// The ceiling and the raw noise both scale with the square of the outputs, so
// the continue decision does too. The wide copy's noise sits above 1 and the
// scaled copy's below 1, and both are below their ceilings, so both continue
// and keep the installed noise. The wide noise also exceeds the RMS itself,
// so a ceiling that compared the variance with the unsquared scale would
// reseed it. Matching the trajectories would require them to converge, which
// a scaled copy of the recorded fit does not.
TEST(CapiEvidenceCalibrationApi, RawScaleRestartDecisionFollowsOutputScale)
{
    const RestartBranch wide = runCappedRestart(2.0, 3.0, 1.0);
    const RestartBranch narrow = runCappedRestart(2.0, 3.0, 0.4);
    const double step = std::exp(kRestartLogMove);
    const double continue_factor = step * 1.02;
    ASSERT_NEAR(wide.rms, 2.0, 1.0e-12) << branchText(wide);
    ASSERT_NEAR(narrow.rms, 0.8, 1.0e-12) << branchText(narrow);
    ASSERT_GT(wide.installed, 1.0) << branchText(wide);
    ASSERT_GT(wide.installed, wide.rms) << branchText(wide);
    ASSERT_LT(wide.installed, wide.ceiling) << branchText(wide);
    ASSERT_LT(narrow.rms, 1.0) << branchText(narrow);
    ASSERT_LT(narrow.installed, narrow.ceiling) << branchText(narrow);
    ASSERT_LT(narrow.installed, 1.0) << branchText(narrow);
    for (const RestartBranch& branch: {wide, narrow}) {
        ASSERT_NEAR(branch.output_scale, 1.0, 0.0) << branchText(branch);
        ASSERT_NEAR(branch.noise, branch.likelihood,
                    1.0e-12 * (1.0 + std::abs(branch.noise)))
            << branchText(branch);
        EXPECT_EQ(branch.restarts, 1) << branchText(branch);
        EXPECT_TRUE(branch.threw) << branchText(branch);
        EXPECT_NE(branch.message.find("did not converge"), std::string::npos)
            << branchText(branch);
        EXPECT_TRUE(
            withinFactor(branch.noise, branch.installed, continue_factor))
            << branchText(branch);
        EXPECT_FALSE(withinFactor(branch.noise, kRestartNoiseSeed, step * 1.02))
            << branchText(branch);
    }
}

namespace {

struct ReinitFit {
    gpr_marginal_likelihood_report_t report = {};
    double lengthscale = -1.0;
    double magn_sigma2 = -1.0;
    double sigma2 = -1.0;
    double jitter = -1.0;
    int fit_iterations = -1;
};

constexpr int kReinitCoords = 6;
constexpr int kReinitTrain = 5;

void fitMarginalLikelihoodOf(gpr_model_t model, const double* positions,
                             const double* energies, const double* gradients,
                             ReinitFit& out)
{
    ASSERT_EQ(
        gpr_model_train_marginal_likelihood_checked(
            model, positions, kReinitTrain * kReinitCoords, energies,
            kReinitTrain, gradients, kReinitTrain * kReinitCoords, kReinitTrain,
            kReinitCoords, &out.report, &out.lengthscale, 1),
        GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_get_magn_sigma2(model, &out.magn_sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_sigma2(model, &out.sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_jitter(model, &out.jitter), GPR_SUCCESS);
    out.fit_iterations = gpr_model_fit_iterations(model);
}

}  // namespace

// gpr_model_init leaves the model untrained and in the state of a model that
// was just created and initialised with the same configuration: a fit on it
// reproduces the fit of a fresh model bit for bit, whatever the model held
// before.
TEST(CapiEvidenceCalibrationApi, ReinitialisedModelFitsLikeAFreshModel)
{
    // rgmin: the SCG steps plus the L-BFGS fallback steps.
    constexpr int expected_ml_iterations = 28;
    double positions[kReinitTrain * kReinitCoords] = {};
    double energies[kReinitTrain] = {};
    double gradients[kReinitTrain * kReinitCoords] = {};
    for (int row = 0; row < kReinitTrain; ++row) {
        positions[row * kReinitCoords + 3] = 1.0 + 0.12 * row;
        positions[row * kReinitCoords + 4] = 0.04 * row;
        gpr_potential_lj(positions + row * kReinitCoords, 2, 1.0, 1.0,
                         energies + row, gradients + row * kReinitCoords);
    }
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 25;
    config.report_level = 0;

    gpr_model_t fresh = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(fresh, nullptr);
    ASSERT_EQ(gpr_model_init(fresh, &config, atoms), GPR_SUCCESS);
    ReinitFit expected;
    ASSERT_NO_FATAL_FAILURE(fitMarginalLikelihoodOf(fresh, positions, energies,
                                                    gradients, expected));
    // The count follows the last bits of the linear algebra (a third BLAS or
    // Kokkos backend took 30 for 28): the report and model agree exactly, and
    // the count is within three iterations of the measured baseline.
    EXPECT_NEAR(static_cast<double>(expected.report.optimizer_iterations),
                static_cast<double>(expected_ml_iterations), 3.0);
    EXPECT_EQ(expected.fit_iterations, expected.report.optimizer_iterations);

    gpr_model_t reused = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(reused, nullptr);
    ASSERT_EQ(gpr_model_init(reused, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(reused, positions, energies, gradients,
                              kReinitTrain, kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_set_sigma2(reused, 3.0e-3), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_init(reused, &config, atoms), GPR_SUCCESS);

    EXPECT_EQ(gpr_model_n_observations(reused), 0);
    double lengthscale = -1.0;
    double magn_sigma2 = -1.0;
    double sigma2 = -1.0;
    ASSERT_EQ(gpr_model_n_lengthscales(reused), 1);
    ASSERT_EQ(gpr_model_get_lengthscales(reused, &lengthscale), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_magn_sigma2(reused, &magn_sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_sigma2(reused, &sigma2), GPR_SUCCESS);
    EXPECT_EQ(lengthscale, 1.0);
    EXPECT_EQ(magn_sigma2, config.magn_sigma2);
    EXPECT_EQ(sigma2, config.sigma2);

    ReinitFit actual;
    ASSERT_NO_FATAL_FAILURE(fitMarginalLikelihoodOf(reused, positions, energies,
                                                    gradients, actual));
    EXPECT_EQ(actual.report.optimizer_iterations,
              expected.report.optimizer_iterations);
    EXPECT_EQ(actual.fit_iterations, expected.fit_iterations);
    EXPECT_EQ(actual.report.objective, expected.report.objective);
    EXPECT_EQ(actual.report.log_determinant, expected.report.log_determinant);
    EXPECT_EQ(actual.report.quadratic, expected.report.quadratic);
    EXPECT_EQ(actual.report.signal_variance, expected.report.signal_variance);
    EXPECT_EQ(actual.report.noise_variance, expected.report.noise_variance);
    EXPECT_EQ(actual.lengthscale, expected.lengthscale);
    EXPECT_EQ(actual.magn_sigma2, expected.magn_sigma2);
    EXPECT_EQ(actual.sigma2, expected.sigma2);
    EXPECT_EQ(actual.jitter, expected.jitter);

    gpr_model_destroy(reused);
    gpr_model_destroy(fresh);
    gpr_atoms_destroy(atoms);
}

namespace {

constexpr int kReinitQueries = 2;

struct TrainedState {
    gpr_model_type_t type = GPR_MODEL_GP;
    int n_observations = -1;
    std::vector<double> lengthscales;
    double magn_sigma2 = -1.0;
    double sigma2 = -1.0;
    double jitter = -1.0;
    double tp_prefactor = -1.0;
    int fit_iterations = -1;
    std::string fit_stop_reason;
    std::vector<double> alpha;
    gpr_calibration_report_t loo = {};
    double energy[kReinitQueries] = {};
    double gradient[kReinitQueries * kReinitCoords] = {};
    double energy_variance[kReinitQueries] = {};
    double gradient_variance[kReinitQueries * kReinitCoords] = {};
};

void readTrainedState(gpr_model_t model, const double* queries,
                      TrainedState& out)
{
    out.type = gpr_model_type(model);
    out.n_observations = gpr_model_n_observations(model);
    const int n_lengthscales = gpr_model_n_lengthscales(model);
    ASSERT_GT(n_lengthscales, 0);
    out.lengthscales.assign(n_lengthscales, -1.0);
    ASSERT_EQ(gpr_model_get_lengthscales(model, out.lengthscales.data()),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_magn_sigma2(model, &out.magn_sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_sigma2(model, &out.sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_jitter(model, &out.jitter), GPR_SUCCESS);
    if (out.type == GPR_MODEL_TP) {
        ASSERT_EQ(gpr_model_tp_prefactor(model, &out.tp_prefactor), GPR_SUCCESS)
            << gpr_last_error();
    } else {
        ASSERT_EQ(gpr_model_calibrate_loo_checked(model, 0.95, &out.loo),
                  GPR_SUCCESS)
            << gpr_last_error();
    }
    out.fit_iterations = gpr_model_fit_iterations(model);
    out.fit_stop_reason = gpr_model_fit_stop_reason(model);
    out.alpha.assign(
        static_cast<std::size_t>(out.n_observations) * (kReinitCoords + 1),
        -1.0);
    ASSERT_EQ(gpr_model_get_alpha(model, out.alpha.data(),
                                  static_cast<int>(out.alpha.size())),
              GPR_SUCCESS)
        << gpr_last_error();
    for (int q = 0; q < kReinitQueries; ++q) {
        ASSERT_EQ(gpr_model_predict_full(
                      model, queries + q * kReinitCoords, out.energy + q,
                      out.gradient + q * kReinitCoords, out.energy_variance + q,
                      out.gradient_variance + q * kReinitCoords, kReinitCoords),
                  GPR_SUCCESS)
            << gpr_last_error();
    }
}

void expectTrainedStateEqual(const TrainedState& actual,
                             const TrainedState& expected)
{
    EXPECT_EQ(actual.type, expected.type);
    EXPECT_EQ(actual.n_observations, expected.n_observations);
    EXPECT_EQ(actual.lengthscales, expected.lengthscales);
    EXPECT_EQ(actual.magn_sigma2, expected.magn_sigma2);
    EXPECT_EQ(actual.sigma2, expected.sigma2);
    EXPECT_EQ(actual.jitter, expected.jitter);
    EXPECT_EQ(actual.tp_prefactor, expected.tp_prefactor);
    EXPECT_EQ(actual.fit_iterations, expected.fit_iterations);
    EXPECT_EQ(actual.fit_stop_reason, expected.fit_stop_reason);
    EXPECT_EQ(actual.alpha, expected.alpha);
    EXPECT_EQ(std::memcmp(&actual.loo, &expected.loo, sizeof actual.loo), 0);
    EXPECT_EQ(std::memcmp(actual.energy, expected.energy, sizeof actual.energy),
              0);
    EXPECT_EQ(
        std::memcmp(actual.gradient, expected.gradient, sizeof actual.gradient),
        0);
    EXPECT_EQ(std::memcmp(actual.energy_variance, expected.energy_variance,
                          sizeof actual.energy_variance),
              0);
    EXPECT_EQ(std::memcmp(actual.gradient_variance, expected.gradient_variance,
                          sizeof actual.gradient_variance),
              0);
}

}  // namespace

// gpr_model_init on GPR_MODEL_TP reconstructs the Student-t subtype and
// restores tp_hyperprior_a and tp_hyperprior_b, so a re-initialized TP model
// reproduces a fresh TP model bit for bit on state, prefactor, and predictions,
// while differing measurably from a TP with different hyperpriors.
TEST(CapiEvidenceCalibrationApi, ReinitialisedTpModelFitsLikeAFreshModel)
{
    double positions[kReinitTrain * kReinitCoords] = {};
    double energies[kReinitTrain] = {};
    double gradients[kReinitTrain * kReinitCoords] = {};
    for (int row = 0; row < kReinitTrain; ++row) {
        positions[row * kReinitCoords + 3] = 1.0 + 0.12 * row;
        positions[row * kReinitCoords + 4] = 0.04 * row;
        gpr_potential_lj(positions + row * kReinitCoords, 2, 1.0, 1.0,
                         energies + row, gradients + row * kReinitCoords);
    }
    const double queries[kReinitQueries * kReinitCoords] = {
        0.0, 0.0, 0.0, 1.07, 0.03, 0.0, 0.0, 0.0, 0.0, 1.5, 0.1, 0.02};

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);

    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 25;
    config.report_level = 0;
    config.tp_hyperprior_a = 3.5;
    config.tp_hyperprior_b = 2.5;

    gpr_model_config_t flat_config = config;
    flat_config.tp_hyperprior_a = 1e-20;
    flat_config.tp_hyperprior_b = 1e-20;

    gpr_model_t fresh = gpr_model_create(GPR_MODEL_TP);
    ASSERT_NE(fresh, nullptr);
    ASSERT_EQ(gpr_model_init(fresh, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(fresh, positions, energies, gradients,
                              kReinitTrain, kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    TrainedState expected;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(fresh, queries, expected));
    EXPECT_EQ(expected.type, GPR_MODEL_TP);
    EXPECT_GT(expected.tp_prefactor, 0.0);
    EXPECT_TRUE(std::isfinite(expected.tp_prefactor));

    gpr_model_t flat_tp = gpr_model_create(GPR_MODEL_TP);
    ASSERT_NE(flat_tp, nullptr);
    ASSERT_EQ(gpr_model_init(flat_tp, &flat_config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(flat_tp, positions, energies, gradients,
                              kReinitTrain, kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    TrainedState flat_state;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(flat_tp, queries, flat_state));
    EXPECT_NE(expected.tp_prefactor, flat_state.tp_prefactor);
    EXPECT_NE(expected.energy_variance[0], flat_state.energy_variance[0]);

    gpr_model_t gp = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(gp, nullptr);
    ASSERT_EQ(gpr_model_init(gp, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(gp, positions, energies, gradients, kReinitTrain,
                              kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    double gp_prefactor = -1.0;
    EXPECT_EQ(gpr_model_tp_prefactor(gp, &gp_prefactor), GPR_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(gp_prefactor, -1.0);
    TrainedState gp_state;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(gp, queries, gp_state));
    EXPECT_NE(expected.energy_variance[0], gp_state.energy_variance[0]);

    gpr_model_t reused = gpr_model_create(GPR_MODEL_TP);
    ASSERT_NE(reused, nullptr);
    ASSERT_EQ(gpr_model_init(reused, &flat_config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(reused, positions, energies, gradients,
                              kReinitTrain, kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_set_sigma2(reused, 3.0e-3), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_init(reused, &config, atoms), GPR_SUCCESS);

    EXPECT_EQ(gpr_model_type(reused), GPR_MODEL_TP);
    EXPECT_EQ(gpr_model_n_observations(reused), 0);
    double sentinel = -1.0;
    EXPECT_EQ(gpr_model_tp_prefactor(reused, &sentinel), GPR_ERR_NOT_TRAINED);
    EXPECT_DOUBLE_EQ(sentinel, -1.0);
    EXPECT_EQ(gpr_model_get_alpha(reused, &sentinel, 1), GPR_ERR_NOT_TRAINED);
    EXPECT_DOUBLE_EQ(sentinel, -1.0);
    double lengthscale = -1.0;
    double magn_sigma2 = -1.0;
    double sigma2 = -1.0;
    double jitter = -1.0;
    ASSERT_EQ(gpr_model_n_lengthscales(reused), 1);
    ASSERT_EQ(gpr_model_get_lengthscales(reused, &lengthscale), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_magn_sigma2(reused, &magn_sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_sigma2(reused, &sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_jitter(reused, &jitter), GPR_SUCCESS);
    EXPECT_EQ(lengthscale, 1.0);
    EXPECT_EQ(magn_sigma2, config.magn_sigma2);
    EXPECT_EQ(sigma2, config.sigma2);
    EXPECT_EQ(jitter, config.jitter_sigma2);

    ASSERT_EQ(gpr_model_train(reused, positions, energies, gradients,
                              kReinitTrain, kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();
    TrainedState actual;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(reused, queries, actual));
    expectTrainedStateEqual(actual, expected);
    EXPECT_NE(actual.tp_prefactor, flat_state.tp_prefactor);
    EXPECT_NE(actual.energy_variance[0], flat_state.energy_variance[0]);

    gpr_model_destroy(reused);
    gpr_model_destroy(gp);
    gpr_model_destroy(flat_tp);
    gpr_model_destroy(fresh);
    gpr_atoms_destroy(atoms);
}

// A gpr_model_init that fails leaves a trained TP model as it was: its
// subtype, observations, hyperparameters, prefactor, and predictions survive.
TEST(CapiEvidenceCalibrationApi, FailedTpReinitialisationKeepsTrainedModel)
{
    double positions[kReinitTrain * kReinitCoords] = {};
    double energies[kReinitTrain] = {};
    double gradients[kReinitTrain * kReinitCoords] = {};
    for (int row = 0; row < kReinitTrain; ++row) {
        positions[row * kReinitCoords + 3] = 1.0 + 0.12 * row;
        positions[row * kReinitCoords + 4] = 0.04 * row;
        gpr_potential_lj(positions + row * kReinitCoords, 2, 1.0, 1.0,
                         energies + row, gradients + row * kReinitCoords);
    }
    const double queries[kReinitQueries * kReinitCoords] = {
        0.0, 0.0, 0.0, 1.07, 0.03, 0.0, 0.0, 0.0, 0.0, 1.5, 0.1, 0.02};

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_TP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 25;
    config.report_level = 0;
    config.tp_hyperprior_a = 3.5;
    config.tp_hyperprior_b = 2.5;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(model, positions, energies, gradients,
                              kReinitTrain, kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();

    TrainedState before;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(model, queries, before));
    ASSERT_EQ(before.type, GPR_MODEL_TP);
    ASSERT_EQ(before.n_observations, kReinitTrain);
    ASSERT_GT(before.fit_iterations, 0);
    ASSERT_GT(before.tp_prefactor, 0.0);

    gpr_model_config_t refused = config;
    refused.sigma2 = 3.0e-3;
    refused.jitter_sigma2 = 2.5e-4;
    refused.magn_sigma2 = 4.0;
    refused.tp_hyperprior_a = 0.25;
    refused.tp_hyperprior_b = 0.5;
    refused.max_iter = 1;
    refused.optim_alg = GPR_OPT_FACTORIZED;
    EXPECT_EQ(gpr_model_init(model, &refused, atoms), GPR_ERR_INVALID_ARG);
    EXPECT_STRNE(gpr_last_error(), "");
    refused.optim_alg = GPR_OPT_SCG;
    EXPECT_EQ(gpr_model_init(model, nullptr, atoms), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_init(model, &refused, nullptr), GPR_ERR_INVALID_ARG);
    gpr_atoms_t retired = gpr_atoms_create_simple(2);
    ASSERT_NE(retired, nullptr);
    gpr_atoms_destroy(retired);
    EXPECT_EQ(gpr_model_init(model, &refused, retired), GPR_ERR_NULL_HANDLE);

    TrainedState after;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(model, queries, after));
    expectTrainedStateEqual(after, before);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// A gpr_model_init that fails leaves a trained model as it was: its
// observations, hyperparameters, fit diagnostics and predictions survive.
// Every read below is a pure function of the stored posterior evaluated by
// the same code path in the same process, so the comparisons are bitwise.
TEST(CapiEvidenceCalibrationApi, FailedReinitialisationKeepsTrainedModel)
{
    double positions[kReinitTrain * kReinitCoords] = {};
    double energies[kReinitTrain] = {};
    double gradients[kReinitTrain * kReinitCoords] = {};
    for (int row = 0; row < kReinitTrain; ++row) {
        positions[row * kReinitCoords + 3] = 1.0 + 0.12 * row;
        positions[row * kReinitCoords + 4] = 0.04 * row;
        gpr_potential_lj(positions + row * kReinitCoords, 2, 1.0, 1.0,
                         energies + row, gradients + row * kReinitCoords);
    }
    const double queries[kReinitQueries * kReinitCoords] = {
        0.0, 0.0, 0.0, 1.07, 0.03, 0.0, 0.0, 0.0, 0.0, 1.5, 0.1, 0.02};

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 25;
    config.report_level = 0;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(model, positions, energies, gradients,
                              kReinitTrain, kReinitCoords),
              GPR_SUCCESS)
        << gpr_last_error();

    TrainedState before;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(model, queries, before));
    ASSERT_EQ(before.n_observations, kReinitTrain);
    ASSERT_GT(before.fit_iterations, 0);
    ASSERT_NE(before.lengthscales[0], 1.0);

    // Each refused configuration differs from the trained one in every
    // setting a re-init would apply, so applying any of it before the
    // refusal shows up in the hyperparameters read afterwards.
    gpr_model_config_t refused = config;
    refused.sigma2 = 3.0e-3;
    refused.jitter_sigma2 = 2.5e-4;
    refused.magn_sigma2 = 4.0;
    refused.max_iter = 1;
    refused.optim_alg = GPR_OPT_FACTORIZED;
    EXPECT_EQ(gpr_model_init(model, &refused, atoms), GPR_ERR_INVALID_ARG);
    EXPECT_STRNE(gpr_last_error(), "");
    refused.optim_alg = GPR_OPT_SCG;
    EXPECT_EQ(gpr_model_init(model, nullptr, atoms), GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_init(model, &refused, nullptr), GPR_ERR_INVALID_ARG);
    gpr_atoms_t retired = gpr_atoms_create_simple(2);
    ASSERT_NE(retired, nullptr);
    gpr_atoms_destroy(retired);
    EXPECT_EQ(gpr_model_init(model, &refused, retired), GPR_ERR_NULL_HANDLE);

    TrainedState after;
    ASSERT_NO_FATAL_FAILURE(readTrainedState(model, queries, after));
    EXPECT_EQ(after.n_observations, before.n_observations);
    EXPECT_EQ(after.lengthscales, before.lengthscales);
    EXPECT_EQ(after.magn_sigma2, before.magn_sigma2);
    EXPECT_EQ(after.sigma2, before.sigma2);
    EXPECT_EQ(after.jitter, before.jitter);
    EXPECT_EQ(after.fit_iterations, before.fit_iterations);
    EXPECT_EQ(after.fit_stop_reason, before.fit_stop_reason);
    EXPECT_EQ(after.alpha, before.alpha);
    EXPECT_EQ(std::memcmp(&after.loo, &before.loo, sizeof after.loo), 0);
    EXPECT_EQ(std::memcmp(after.energy, before.energy, sizeof after.energy), 0);
    EXPECT_EQ(
        std::memcmp(after.gradient, before.gradient, sizeof after.gradient), 0);
    EXPECT_EQ(std::memcmp(after.energy_variance, before.energy_variance,
                          sizeof after.energy_variance),
              0);
    EXPECT_EQ(std::memcmp(after.gradient_variance, before.gradient_variance,
                          sizeof after.gradient_variance),
              0);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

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

// Lennard-Jones geometries trained below the condition floor. The C model
// and a native model share the simple two-atom configuration, so the
// native kernel is the one the report's floor and eps_K describe. At a
// spacing of 0.1 the floored noise is 0.55 of the certificate gap, so the
// refusal does not ride on rounding.
struct LjSubFloor {
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;
    static constexpr int n_obs = 4;
    static constexpr int n_coords = 6;
    double R[n_obs * n_coords] = {};
    double E[n_obs] = {};
    double G[n_obs * n_coords] = {};
    gpr_model_config_t config{};
    double queries[12] = {0.0, 0.0, 0.0, 1.2, 0.02, 0.0,
                          0.0, 0.0, 0.0, 1.4, 0.1,  0.0};
    MpmathSpectrumFloor spectrum{};
    double physical_scale = 1.0;
    // Bounds on the certificate gap in the physical frame from the native
    // model's stored kernel and its mpmath spectrum.
    gpr_test::CertificateGapEnvelope gap_envelope{};

    ~LjSubFloor()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
};

LjSubFloor trainLjSubFloor()
{
    LjSubFloor trained;
    constexpr int n_obs = 4;
    constexpr int n_coords = 6;
    double R[n_obs * n_coords] = {};
    double E[n_obs];
    double G[n_obs * n_coords];
    for (int i = 0; i < n_obs; ++i) {
        double* x = R + i * n_coords;
        x[3] = 1.0 + 0.1 * i;
        x[4] = 0.05 * i;
        if (gpr_potential_lj(x, 2, 1.0, 1.0, &E[i], G + i * n_coords) !=
            GPR_SUCCESS) {
            throw std::runtime_error("Lennard-Jones oracle failed");
        }
    }

    trained.atoms = gpr_atoms_create_simple(2);
    trained.model = gpr_model_create(GPR_MODEL_GP);
    if (trained.atoms == nullptr || trained.model == nullptr) {
        throw std::runtime_error("could not create the sub-floor model");
    }
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 40;
    config.sigma2 = 1e-28;
    config.jitter_sigma2 = 0.0;
    if (gpr_model_init(trained.model, &config, trained.atoms) != GPR_SUCCESS ||
        gpr_model_train(trained.model, R, E, G, n_obs, n_coords) !=
            GPR_SUCCESS) {
        throw std::runtime_error(gpr_last_error());
    }

    gpr::AtomsConfiguration geometry;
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

    gpr::Observation observations;
    observations.R.resize(n_obs, n_coords);
    observations.E.resize(n_obs, 1);
    observations.G.resize(n_obs, n_coords);
    for (int i = 0; i < n_obs; ++i) {
        observations.E(i, 0) = E[i];
        for (int j = 0; j < n_coords; ++j) {
            observations.R(i, j) = R[i * n_coords + j];
            observations.G(i, j) = G[i * n_coords + j];
        }
    }

    gpr::GaussianProcessRegression native;
    native.initialize(params, geometry);
    native.setUseZBLPriorMean(false);
    native.setUseFFPriorMean(false);
    native.setHyperparameters(observations, geometry);
    native.optimize(observations);
    trained.physical_scale = native.outputScale() * native.outputScale();
    const gpr::StableBasisND& basis = native.hssvdBasisForTesting();
    trained.gap_envelope = gpr_test::certificateGapEnvelope(
        gpr_test::mpmathKernelSpectrum(basis.borderedKernelForTesting()),
        basis.borderedAssemblyErrorForTesting(), trained.physical_scale);

    gpr::EigenMatrix signal;
    native.evaluateTrainingCovarianceMatrix(native.getRMatrix(),
                                            native.getRIndices(), signal,
                                            /*serial_per_rank=*/true);
    signal.diagonal().array() -= native.getLikGaussian().getSigma2();
    signal = 0.5 * (signal + signal.transpose()).eval();
    trained.spectrum = mpmathSpectrumFloor(signal);
    std::memcpy(trained.R, R, sizeof trained.R);
    std::memcpy(trained.E, E, sizeof trained.E);
    std::memcpy(trained.G, G, sizeof trained.G);
    trained.config = config;
    return trained;
}

// An energy-variance interval for a model trained below the condition floor
// uses that floored noise. The floored noise is below the certificate gap,
// so the interval returns GPR_ERR_CHOLESKY.
TEST(CapiIntervalFloor, SubFloorNoiseTrainsThenCertifies)
{
    requireMpmathOrSkip();
    LjSubFloor trained = trainLjSubFloor();
    const double neps = static_cast<double>(trained.spectrum.n) *
                        std::numeric_limits<double>::epsilon();
    ASSERT_LE(trained.spectrum.s2_min, neps * trained.spectrum.norm2);
    const double floor_tol =
        spectrumFloorTolerance(trained.spectrum) * trained.physical_scale;
    const double floor = trained.spectrum.floor * trained.physical_scale;
    // The gap in the physical output frame, sound for the native kernel and
    // within the resolution of its binary64 eigenpairs.

    gpr_noise_floor_report_t noise;
    ASSERT_EQ(gpr_model_get_noise_floor_report(trained.model, &noise),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_GT(noise.sigma2_requested, 0.0);
    EXPECT_LT(noise.sigma2_requested, noise.sigma2_floored);
    EXPECT_EQ(noise.floor_active, 1);
    EXPECT_EQ(noise.sigma2_interval, noise.sigma2_floored);
    EXPECT_EQ(noise.certified, 0);
    EXPECT_NEAR(noise.sigma2_floored, floor, floor_tol);
    EXPECT_TRUE(gpr_test::envelopeContains(
        trained.gap_envelope, gpr_test::toEnvelope(noise.certificate_gap)))
        << std::setprecision(17) << "gap " << noise.certificate_gap << " in ["
        << static_cast<double>(trained.gap_envelope.lower) << ", "
        << static_cast<double>(trained.gap_envelope.upper) << "]";
    gpr_noise_floor_report_t again;
    ASSERT_EQ(gpr_model_get_noise_floor_report(trained.model, &again),
              GPR_SUCCESS);
    EXPECT_EQ(std::memcmp(&noise, &again, sizeof noise), 0);

    double lo[2] = {-9.0, -9.0};
    double hi[2] = {-9.0, -9.0};
    EXPECT_EQ(
        gpr_model_predict_energy_variance_interval(
            trained.model, trained.queries, 2, LjSubFloor::n_coords, lo, hi),
        GPR_ERR_CHOLESKY)
        << gpr_last_error();

    for (const double oracle_variance: {1e-32, 1e-24}) {
        ASSERT_EQ(gpr_model_set_sigma2(trained.model, oracle_variance),
                  GPR_SUCCESS);
        gpr_noise_floor_report_t oracle;
        ASSERT_EQ(gpr_model_get_noise_floor_report(trained.model, &oracle),
                  GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_EQ(oracle.certified, 0);
        EXPECT_EQ(oracle.sigma2_floored, noise.sigma2_floored);
        EXPECT_EQ(oracle.sigma2_interval, oracle.sigma2_floored);
        EXPECT_EQ(gpr_model_predict_energy_variance_interval(
                      trained.model, trained.queries, 2, LjSubFloor::n_coords,
                      lo, hi),
                  GPR_ERR_CHOLESKY)
            << gpr_last_error();
    }

    gpr_model_t analytic = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(analytic, nullptr);
    trained.config.sigma2 = 0.0;
    ASSERT_EQ(gpr_model_init(analytic, &trained.config, trained.atoms),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train(analytic, trained.R, trained.E, trained.G,
                              LjSubFloor::n_obs, LjSubFloor::n_coords),
              GPR_SUCCESS);
    EXPECT_EQ(gpr_model_predict_energy_variance_interval(
                  analytic, trained.queries, 2, LjSubFloor::n_coords, lo, hi),
              GPR_ERR_CHOLESKY)
        << gpr_last_error();
    gpr_noise_floor_report_t analytic_noise;
    ASSERT_EQ(gpr_model_get_noise_floor_report(analytic, &analytic_noise),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(analytic_noise.sigma2_requested, 0.0);
    EXPECT_EQ(analytic_noise.floor_active, 1);
    EXPECT_EQ(analytic_noise.certified, 0);
    EXPECT_EQ(analytic_noise.sigma2_floored, noise.sigma2_floored);
    EXPECT_EQ(analytic_noise.certificate_gap, noise.certificate_gap);
    gpr_model_destroy(analytic);

    gpr_noise_floor_report_t untouched = {-1.0, -1.0, -1.0, -1.0, -1, -1};
    gpr_noise_floor_report_t refused = untouched;
    EXPECT_EQ(gpr_model_get_noise_floor_report(nullptr, &refused),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_model_get_noise_floor_report(trained.model, nullptr),
              GPR_ERR_INVALID_ARG);
    gpr_model_t untrained = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(untrained, nullptr);
    EXPECT_EQ(gpr_model_get_noise_floor_report(untrained, &refused),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(std::memcmp(&refused, &untouched, sizeof(refused)), 0);
    gpr_model_destroy(untrained);
}

// The same geometries with a noise above the condition floor and the
// certificate gap. The interval is certified and returns GPR_SUCCESS.
TEST(CapiIntervalFloor, SupraGapNoiseCertifies)
{
    requireMpmathOrSkip();
    LjSubFloor trained = trainLjSubFloor();
    gpr_noise_floor_report_t noise;
    ASSERT_EQ(gpr_model_get_noise_floor_report(trained.model, &noise),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(noise.certified, 0);
    // The reported noise is rounded down and the gap rounded up when scaled
    // by the output-scale enclosure, one binary64 step each, plus one for the
    // strict inequality: the noise that certifies lies three steps above the
    // reported gap.
    double above = noise.certificate_gap;
    for (int step = 0; step < 3; ++step)
        above = std::nextafter(above, std::numeric_limits<double>::infinity());
    above = std::max(noise.sigma2_floored, above);
    ASSERT_EQ(gpr_model_set_sigma2(trained.model, above), GPR_SUCCESS);
    gpr_noise_floor_report_t set;
    ASSERT_EQ(gpr_model_get_noise_floor_report(trained.model, &set),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(set.certified, 1);
    EXPECT_EQ(set.floor_active, 0);
    EXPECT_EQ(set.sigma2_floored, set.sigma2_requested);
    EXPECT_EQ(set.sigma2_interval, set.sigma2_floored);
    EXPECT_EQ(set.certificate_gap, noise.certificate_gap);
    double lo[2] = {-9.0, -9.0};
    double hi[2] = {-9.0, -9.0};
    ASSERT_EQ(
        gpr_model_predict_energy_variance_interval(
            trained.model, trained.queries, 2, LjSubFloor::n_coords, lo, hi),
        GPR_SUCCESS)
        << gpr_last_error();
    for (int q = 0; q < 2; ++q) {
        double point = 0.0;
        double gradient[LjSubFloor::n_coords];
        ASSERT_EQ(gpr_model_predict_variance(
                      trained.model, trained.queries + q * LjSubFloor::n_coords,
                      &point, gradient, LjSubFloor::n_coords),
                  GPR_SUCCESS);
        EXPECT_TRUE(std::isfinite(lo[q]) && std::isfinite(hi[q]));
        EXPECT_LE(lo[q], hi[q]);
        EXPECT_GE(hi[q], point);
    }
}

// The C API variance of a sub-floor model on its dense Cholesky posterior,
// at and next to the training geometries where the variance cancels the
// prior. Every energy and gradient channel of every query must be
// nonnegative and match an 80-digit reference. With a serial host factor
// the reference is prior - ||W||^2 of the panel W = L^{-1} k the handle
// reduces, clamped to zero inside the four-ulp allowance, so the bound is
// the final rounding and calibration scale, 4 eps of the variance; a
// rounded sum of squares subtracted from the prior is off by eps of the
// prior. A distributed or device factor solves in another order; there the
// reference is the Schur complement of the gathered factor and the bound is
// the forward-solve rounding (n + 2) eps (prior + ||L^{-1} k||^2).
TEST(CapiIntervalFloor, StablePosteriorVarianceMatchesMpmathAtEveryQuery)
{
    LjSubFloor trained = trainLjSubFloor();
    ASSERT_EQ(gpr::capi::testing::setHssvdBackend(trained.model,
                                                  GPR_HSSVD_BACKEND_CHOLESKY),
              GPR_SUCCESS)
        << gpr_last_error();
    gpr::GaussianProcessRegression* native =
        gpr::capi::testing::nativeModel(trained.model);
    ASSERT_NE(native, nullptr);
    ASSERT_FALSE(native->getHssvdBackend());
    // The oracle is the latent posterior; the predictive convention would
    // add the likelihood noise to every reported channel.
    native->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    // Condition every query on the full training factor, the panel the
    // reference reduces, rather than on a nearest-configuration subset.
    native->setVarianceSubsetConfigurations(0);
    native->setVarianceSubsetFootprint(false);

    constexpr int n_coords = LjSubFloor::n_coords;
    constexpr int channels = n_coords + 1;
    std::vector<std::array<double, n_coords>> queries;
    for (int i = 0; i < LjSubFloor::n_obs; ++i) {
        std::array<double, n_coords> at{};
        std::copy_n(trained.R + i * n_coords, n_coords, at.begin());
        queries.push_back(at);
        auto near = at;
        near[3] += 1.0e-9;
        queries.push_back(near);
        near = at;
        near[4] -= 1.0e-6;
        queries.push_back(near);
    }
    for (int q = 0; q < 2; ++q) {
        std::array<double, n_coords> query{};
        std::copy_n(trained.queries + q * n_coords, n_coords, query.begin());
        queries.push_back(query);
    }

    gpr::EigenMatrix positions(static_cast<Eigen::Index>(queries.size()),
                               n_coords);
    for (std::size_t q = 0; q < queries.size(); ++q)
        for (int c = 0; c < n_coords; ++c)
            positions(static_cast<Eigen::Index>(q), c) = queries[q][c];
    const double eps = std::numeric_limits<double>::epsilon();
    const double scale = native->outputScale() * native->outputScale() *
                         native->reportedVarianceCalibrationFactor();
    Eigen::VectorXd expected, allowance;
#if !defined(GPR_LINALG_SCALAPACK) && !defined(GPR_LINALG_KOKKOS)
    // The handle predicts one geometry per call, so each query's panel is
    // whitened on its own, as the handle does.
    const Eigen::Index n_rows = positions.rows() * channels;
    expected.resize(n_rows);
    for (Eigen::Index q = 0; q < positions.rows(); ++q) {
        gpr::EigenMatrix whitened;
        Eigen::VectorXd prior;
        ASSERT_TRUE(native->denseVariancePanelForTesting(positions.row(q),
                                                         whitened, prior));
        ASSERT_EQ(prior.size(), channels);
        const Eigen::VectorXd reference = mpmathCholeskyPosteriorVariance(
            gpr::EigenMatrix::Identity(whitened.rows(), whitened.rows()),
            whitened, prior);
        for (int c = 0; c < channels; ++c) {
            double value = reference(c);
            ASSERT_TRUE(
                gpr::linalg::acceptStablePosteriorVariance(value, prior(c)))
                << "query " << q << " channel " << c << " reference "
                << reference(c);
            expected(c * positions.rows() + q) = scale * value;
        }
    }
    allowance = 4.0 * eps * expected.cwiseAbs();
#else
    gpr::EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, query_rows, query_indices);
#ifdef GPR_LINALG_SCALAPACK
    const gpr::EigenMatrix factor = native->wholeRankCachedCholeskyFactor();
#else
    const gpr::EigenMatrix factor = native->getL();
#endif
    const gpr::EigenMatrix cross = native->trainingCrossCovarianceInFactorRows(
        query_rows, query_indices, /*serial_per_rank=*/true);
    gpr::EigenMatrix prior_matrix;
    native->evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                                     query_indices, prior_matrix,
                                     /*serial_per_rank=*/true);
    const Eigen::VectorXd prior = prior_matrix.diagonal();
    ASSERT_EQ(factor.rows(), cross.rows());
    expected = scale * mpmathCholeskyPosteriorVariance(factor, cross, prior);
    const Eigen::VectorXd explained = factor.triangularView<Eigen::Lower>()
                                          .solve(cross)
                                          .colwise()
                                          .squaredNorm()
                                          .transpose();
    const double n = static_cast<double>(factor.rows());
    allowance = scale * (n + 2.0) * eps * (prior + explained);
#endif
    const Eigen::Index n_query = positions.rows();

    const StablePosteriorVarianceScope gate(true);
    int checked = 0;
    for (Eigen::Index q = 0; q < n_query; ++q) {
        double energy = -1.0;
        double gradient[n_coords];
        std::fill_n(gradient, n_coords, -1.0);
        ASSERT_EQ(
            gpr_model_predict_variance(
                trained.model, queries[static_cast<std::size_t>(q)].data(),
                &energy, gradient, n_coords),
            GPR_SUCCESS)
            << gpr_last_error();
        for (int c = 0; c < channels; ++c) {
            // Query rows are channel-major: channel c of query q.
            const Eigen::Index row = c * n_query + q;
            const double actual = c == 0 ? energy : gradient[c - 1];
            EXPECT_GE(actual, 0.0) << "query " << q << " channel " << c;
            EXPECT_LE(std::abs(actual - expected(row)), allowance(row))
                << "query " << q << " channel " << c << " actual " << actual
                << " reference " << expected(row);
            ++checked;
        }
    }
    EXPECT_EQ(checked, static_cast<int>(n_query) * channels);
}

// A fixed random-feature count above the design cutoff replaces the exact
// solve and drops the dual weight vector. The documented length is still
// n_obs * (1 + n_coords): a shorter buffer is invalid, and a buffer of that
// length is not filled with a zero-length copy.
TEST(CapiLifecycle, RffReplacementAlphaUsesDocumentedLength)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_set_rff_features(model, 4, 0.0), GPR_SUCCESS);

    constexpr int n_obs = 2;
    constexpr int n_coords = 6;
    constexpr int documented = n_obs * (1 + n_coords);
    const std::vector<double> positions = {0, 0, 0, 1,   0,   0,
                                           0, 0, 0, 1.7, 0.2, 0};
    const std::vector<double> energies = {-0.4, 1.25};
    const std::vector<double> gradients = {-0.2, 0,    0, 0.2, 0,   0,
                                           -0.3, -0.1, 0, 0.3, 0.1, 0};
    ASSERT_EQ(gpr_model_train(model, positions.data(), energies.data(),
                              gradients.data(), n_obs, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    double energy = 0.0;
    double gradient[n_coords];
    ASSERT_EQ(
        gpr_model_predict(model, positions.data(), &energy, gradient, n_coords),
        GPR_SUCCESS)
        << gpr_last_error();

    constexpr double sentinel = 12345.0;
    double short_buffer = sentinel;
    EXPECT_EQ(gpr_model_get_alpha(model, &short_buffer, 1),
              GPR_ERR_INVALID_ARG);
    EXPECT_DOUBLE_EQ(short_buffer, sentinel);

    std::vector<double> weights(static_cast<std::size_t>(documented), sentinel);
    EXPECT_EQ(gpr_model_get_alpha(model, weights.data(), documented),
              GPR_ERR_UNSUPPORTED);
    for (double value: weights)
        EXPECT_DOUBLE_EQ(value, sentinel);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// The selection is the solver of the next train. A trained prediction keeps
// the solver it was conditioned with until that train.
TEST(CapiLifecycle, HssvdBackendSelectionWaitsForTheNextTrain)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    constexpr int n_obs = 2;
    constexpr int n_coords = 6;
    const std::vector<double> positions = {0, 0, 0, 1,   0,   0,
                                           0, 0, 0, 1.7, 0.2, 0};
    const std::vector<double> energies = {-0.4, 1.25};
    const std::vector<double> gradients = {-0.2, 0,    0, 0.2, 0,   0,
                                           -0.3, -0.1, 0, 0.3, 0.1, 0};
    ASSERT_EQ(gpr_model_train(model, positions.data(), energies.data(),
                              gradients.data(), n_obs, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();

    const double* query = positions.data();
    double energy = 0.0;
    double gradient[n_coords];
    double var_energy = 0.0;
    double var_gradient[n_coords];
    ASSERT_EQ(gpr_model_predict(model, query, &energy, gradient, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_predict_variance(model, query, &var_energy,
                                         var_gradient, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_TRUE(std::isfinite(energy));
    ASSERT_TRUE(std::isfinite(var_energy));

    ASSERT_EQ(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_CHOLESKY),
              GPR_SUCCESS);
    int selected = -1;
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &selected), GPR_SUCCESS);
    EXPECT_EQ(selected, GPR_HSSVD_BACKEND_CHOLESKY);

    double after_energy = 0.0;
    double after_gradient[n_coords];
    double after_var_energy = 0.0;
    double after_var_gradient[n_coords];
    ASSERT_EQ(gpr_model_predict(model, query, &after_energy, after_gradient,
                                n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_predict_variance(model, query, &after_var_energy,
                                         after_var_gradient, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_TRUE(std::isfinite(after_energy));
    EXPECT_DOUBLE_EQ(after_energy, energy);
    EXPECT_TRUE(std::isfinite(after_var_energy));
    EXPECT_DOUBLE_EQ(after_var_energy, var_energy);
    for (int i = 0; i < n_coords; ++i) {
        EXPECT_DOUBLE_EQ(after_gradient[i], gradient[i]) << i;
        EXPECT_DOUBLE_EQ(after_var_gradient[i], var_gradient[i]) << i;
    }

    gpr::GaussianProcessRegression* native =
        gpr::capi::testing::nativeModel(model);
    ASSERT_NE(native, nullptr);
    EXPECT_TRUE(native->getHssvdBackend());

    ASSERT_EQ(gpr_model_train(model, positions.data(), energies.data(),
                              gradients.data(), n_obs, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_FALSE(native->getHssvdBackend());

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// A refused update must not apply the pending solver. The next successful
// train does.
TEST(CapiLifecycle, HssvdBackendSelectionStaysPendingWhenUpdateIsRefused)
{
    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 1;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    constexpr int n_obs = 2;
    constexpr int n_coords = 6;
    const std::vector<double> positions = {0, 0, 0, 1,   0,   0,
                                           0, 0, 0, 1.7, 0.2, 0};
    const std::vector<double> energies = {-0.4, 1.25};
    const std::vector<double> gradients = {-0.2, 0,    0, 0.2, 0,   0,
                                           -0.3, -0.1, 0, 0.3, 0.1, 0};
    ASSERT_EQ(gpr_model_train(model, positions.data(), energies.data(),
                              gradients.data(), n_obs, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();

    ASSERT_EQ(gpr_model_set_hssvd_backend(model, GPR_HSSVD_BACKEND_CHOLESKY),
              GPR_SUCCESS);

    const double* query = positions.data();
    double energy = 0.0;
    double gradient[n_coords];
    double var_energy = 0.0;
    double var_gradient[n_coords];
    ASSERT_EQ(gpr_model_predict(model, query, &energy, gradient, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_predict_variance(model, query, &var_energy,
                                         var_gradient, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    gpr::GaussianProcessRegression* native =
        gpr::capi::testing::nativeModel(model);
    ASSERT_NE(native, nullptr);
    const bool solver_before = native->getHssvdBackend();

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> bad_row = {0, 0, 0, 1.2, 0.1, 0};
    const std::vector<double> bad_energy = {nan};
    const std::vector<double> bad_gradient(n_coords, 0.0);
    EXPECT_EQ(gpr_model_update(model, bad_row.data(), bad_energy.data(),
                               bad_gradient.data(), 1, n_coords),
              GPR_ERR_INVALID_ARG);

    double after_energy = 0.0;
    double after_gradient[n_coords];
    double after_var_energy = 0.0;
    double after_var_gradient[n_coords];
    ASSERT_EQ(gpr_model_predict(model, query, &after_energy, after_gradient,
                                n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(gpr_model_predict_variance(model, query, &after_var_energy,
                                         after_var_gradient, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(std::memcmp(&after_energy, &energy, sizeof(energy)), 0);
    EXPECT_EQ(std::memcmp(after_gradient, gradient, sizeof(gradient)), 0);
    EXPECT_EQ(std::memcmp(&after_var_energy, &var_energy, sizeof(var_energy)),
              0);
    EXPECT_EQ(
        std::memcmp(after_var_gradient, var_gradient, sizeof(var_gradient)), 0);
    EXPECT_EQ(native->getHssvdBackend(), solver_before);
    int selected = -1;
    ASSERT_EQ(gpr_model_get_hssvd_backend(model, &selected), GPR_SUCCESS);
    EXPECT_EQ(selected, GPR_HSSVD_BACKEND_CHOLESKY);

    ASSERT_EQ(gpr_model_train(model, positions.data(), energies.data(),
                              gradients.data(), n_obs, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_FALSE(native->getHssvdBackend());

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}
