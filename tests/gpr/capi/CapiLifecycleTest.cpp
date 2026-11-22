// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Create/destroy matrix for the public C API. Not algorithm coverage:
// only that every documented construct pair can be called without
// crashing and that destroy(nullptr) is safe.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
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
#include "../ml/gp/MpmathSpectrumFloor.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/capi/ModelHandle.h"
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

TEST(CapiEvidenceCalibrationApi, EvidenceCalibrationAndFixedFactorAppend)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    constexpr double nominal_probability = 0.95;
    constexpr double central_normal_95_quantile = 1.959963984540054;
    constexpr double comparison_tolerance = 1.0e-12;
    // Independent Eigen LLT accumulation differs from the production
    // compensated factorization by a few parts per billion on this matrix.
    constexpr double dense_evidence_relative_tolerance = 1.0e-8;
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
        EXPECT_EQ(
            gpr_model_train_marginal_likelihood_checked(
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
    EXPECT_NEAR(native_fit.objective, dense_evidence,
                dense_evidence_relative_tolerance *
                    std::max(1.0, std::abs(native_fit.objective)));
    EXPECT_NEAR(fit.objective, dense_evidence,
                dense_evidence_relative_tolerance *
                    std::max(1.0, std::abs(fit.objective)));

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
    EXPECT_NEAR(loo.mean_log_predictive_density,
                loo_log_density_sum / loo_count,
                dense_evidence_relative_tolerance);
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

TEST(CapiEvidenceCalibrationApi,
     MarginalLikelihoodConvergesAfterMapTrainUnderDefaultNoise)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
#ifdef USE_RGMIN
    // Rgmin SCG hands a stalled step to L-BFGS, and the reported count is
    // the SCG steps plus that fallback. Pass 0 follows MAP and set_sigma2.
    // Pass 1 follows gpr_model_init, which writes the configured variances
    // (const_sigma2 defaults to 0) onto a model that still holds the
    // previous output scale. That is initialization, and the two starts
    // take different numbers of steps.
    constexpr int expected_map_iterations = 18;
    constexpr int expected_ml_iterations[2] = {28, 32};
#else
    // Builtin SCG has no fallback, so these are its own steps.
    constexpr int expected_map_iterations = 14;
    constexpr int expected_ml_iterations[2] = {18, 22};
#endif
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

namespace {

// One Lennard-Jones dimer row at separation `distance`. Every call to the
// oracle is counted so a test can pin how many true evaluations a workflow
// pays for.
struct CountingDimerOracle {
    int calls = 0;
    void row(double distance, double* position, double* energy,
             double* gradient)
    {
        std::fill(position, position + 6, 0.0);
        position[3] = distance;
        gpr_potential_lj(position, 2, 1.0, 1.0, energy, gradient);
        ++calls;
    }
};

}  // namespace

// What the marginal-likelihood fit of the five-row dimer fixture produces
// depends on the optimizer that runs it: the rgmin L-BFGS, or the compatibility
// solver of a -Duse_rgmin=disabled build. Each configuration pins its own
// exact values, taken from a run of that configuration; the laws that hold in
// both are asserted separately and never relaxed.
struct EvidenceGateGolden {
    double fit_objective;
    double fit_lengthscale;
    int verdict[7];
    // The running total since the last fit: an append keeps it, a warm refit
    // resets it.
    double evidence[7];
    // The hyperparameters after the first warm refit.
    double warm_lengthscale;
    double warm_magn_sigma2;
    double warm_sigma2;
    int appends;
    int warm_refits;
};

#ifdef USE_RGMIN
constexpr EvidenceGateGolden kEvidenceGateGolden = {
    -63.886233910142352,
    0.35135591328207877,
    {GPR_ROWS_CONSISTENT, GPR_ROWS_CONSISTENT, GPR_ROWS_CONTRADICTED,
     GPR_ROWS_CONSISTENT, GPR_ROWS_CONTRADICTED, GPR_ROWS_CONTRADICTED,
     GPR_ROWS_CONTRADICTED},
    {0.12789377938937518, 0.12789377938937518, 61.789256859723736, 0.0,
     355.40137479391268, 2.2765182177912737, 17.544168743510124},
    0.088198301822012604,
    0.50355465417169354,
    6.9126995841268274e-09,
    3,
    4};
#else
constexpr EvidenceGateGolden kEvidenceGateGolden = {
    -63.852198069838373,
    0.35205096458692481,
    {GPR_ROWS_CONSISTENT, GPR_ROWS_CONSISTENT, GPR_ROWS_CONTRADICTED,
     GPR_ROWS_CONSISTENT, GPR_ROWS_CONTRADICTED, GPR_ROWS_CONSISTENT,
     GPR_ROWS_CONTRADICTED},
    {0.12355774151481569, 0.12355774151481569, 61.431833043998495, 0.0,
     304.94665948299513, 0.13387891479028169, 1.7230007330818338},
    0.060673582744928414,
    0.50424828495584673,
    3.789690485835498e-07,
    4,
    3};
#endif

// The evidence gate: rows the fitted posterior explains are appended at the
// fitted hyperparameters, and rows it contradicts trigger one warm refit.
// Every verdict, running evidence total, call count and fitted
// hyperparameter below is an exact property of this fixed fixture (single
// oracle, seven incoming rows) in the optimizer configuration of the build,
// not a bound.
TEST(CapiRowsAgreeAndWarmRefit, EvidenceGateAppendsAndRefitsExactly)
{
    constexpr int n_coords = 6;
    constexpr int n_train = 5;
    constexpr int n_incoming = 7;
    constexpr double value_tolerance = 1.0e-9;
    // These sigma2 goldens were bit-identical across the gate's GCC 13/15,
    // BLAS-kernel and Highway configurations. Keep a small relative allowance
    // for comparison arithmetic, not an absolute window at this scale.
    constexpr double sigma2_relative_tolerance = 1.0e-12;
    constexpr EvidenceGateGolden golden = kEvidenceGateGolden;
    const double train_distances[n_train] = {0.95, 1.05, 1.2, 1.4, 1.7};
    const double incoming_distances[n_incoming] = {1.3, 1.5, 0.8, 2.5,
                                                   0.7, 1.1, 3.0};
    const int* const expected_verdict = golden.verdict;
    const double* const expected_evidence = golden.evidence;

    CountingDimerOracle oracle;
    double positions[(n_train + n_incoming) * n_coords] = {};
    double energies[n_train + n_incoming] = {};
    double gradients[(n_train + n_incoming) * n_coords] = {};
    for (int row = 0; row < n_train; ++row)
        oracle.row(train_distances[row], positions + row * n_coords,
                   energies + row, gradients + row * n_coords);
    ASSERT_EQ(oracle.calls, n_train);

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(atoms, nullptr);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 100;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);

    gpr_marginal_likelihood_report_t fit;
    double lengthscale = -1.0;
    ASSERT_EQ(
        gpr_model_train_marginal_likelihood_checked(
            model, positions, n_train * n_coords, energies, n_train, gradients,
            n_train * n_coords, n_train, n_coords, &fit, &lengthscale, 1),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_NEAR(fit.objective, golden.fit_objective, value_tolerance);
    EXPECT_NEAR(lengthscale, golden.fit_lengthscale, value_tolerance);

    int n_rows = n_train;
    int appends = 0;
    int warm_refits = 0;
    int judged = 0;
    double previous_total = 0.0;
    for (int incoming = 0; incoming < n_incoming; ++incoming) {
        double* const position = positions + n_rows * n_coords;
        double* const gradient = gradients + n_rows * n_coords;
        oracle.row(incoming_distances[incoming], position, energies + n_rows,
                   gradient);
        int verdict = -7;
        double evidence = -7.0;
        ASSERT_EQ(gpr_model_rows_agree_checked(
                      model, position, n_coords, energies + n_rows, 1, gradient,
                      n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
                  GPR_SUCCESS)
            << gpr_last_error();
        ++judged;
        EXPECT_EQ(verdict, expected_verdict[incoming]) << "row " << incoming;
        EXPECT_NEAR(evidence, expected_evidence[incoming], 1.0e-8)
            << "row " << incoming;
        // Laws of the gate that hold for every optimizer: a row is
        // contradicted exactly when the running total reaches one nat, and
        // the total only grows until a fit resets it.
        EXPECT_EQ(verdict == GPR_ROWS_CONTRADICTED, evidence >= 1.0)
            << "row " << incoming;
        EXPECT_GE(evidence, previous_total) << "row " << incoming;
        previous_total = evidence;
        EXPECT_EQ(gpr_model_n_observations(model), n_rows)
            << "judging must not change the rows";

        ++n_rows;
        if (verdict == GPR_ROWS_CONSISTENT) {
            ASSERT_EQ(gpr_model_append_fixed_checked(
                          model, position, n_coords, energies + n_rows - 1, 1,
                          gradient, n_coords, 1, n_coords),
                      GPR_SUCCESS)
                << gpr_last_error();
            ++appends;
        } else {
            ASSERT_EQ(gpr_model_train_warm_checked(
                          model, positions, n_rows * n_coords, energies, n_rows,
                          gradients, n_rows * n_coords, n_rows, n_coords),
                      GPR_SUCCESS)
                << gpr_last_error();
            ++warm_refits;
            previous_total = 0.0;
        }
        EXPECT_EQ(gpr_model_n_observations(model), n_rows);

        if (incoming == 2) {
            double fitted_lengthscale = -1.0, magn_sigma2 = -1.0, sigma2 = -1.0;
            ASSERT_EQ(gpr_model_get_lengthscales(model, &fitted_lengthscale),
                      GPR_SUCCESS);
            ASSERT_EQ(gpr_model_get_magn_sigma2(model, &magn_sigma2),
                      GPR_SUCCESS);
            ASSERT_EQ(gpr_model_get_sigma2(model, &sigma2), GPR_SUCCESS);
            EXPECT_NEAR(fitted_lengthscale, golden.warm_lengthscale,
                        value_tolerance);
            EXPECT_NEAR(magn_sigma2, golden.warm_magn_sigma2, value_tolerance);
            EXPECT_NEAR(sigma2, golden.warm_sigma2,
                        sigma2_relative_tolerance * golden.warm_sigma2);

            // The same eight rows fitted from the data-derived start land on
            // other hyperparameters: the warm refit started at the fitted ones.
            gpr_model_t cold = gpr_model_create(GPR_MODEL_GP);
            ASSERT_NE(cold, nullptr);
            ASSERT_EQ(gpr_model_init(cold, &config, atoms), GPR_SUCCESS);
            ASSERT_EQ(gpr_model_train_checked(
                          cold, positions, n_rows * n_coords, energies, n_rows,
                          gradients, n_rows * n_coords, n_rows, n_coords),
                      GPR_SUCCESS)
                << gpr_last_error();
            double cold_lengthscale = -1.0, cold_magn_sigma2 = -1.0,
                   cold_sigma2 = -1.0;
            ASSERT_EQ(gpr_model_get_lengthscales(cold, &cold_lengthscale),
                      GPR_SUCCESS);
            ASSERT_EQ(gpr_model_get_magn_sigma2(cold, &cold_magn_sigma2),
                      GPR_SUCCESS);
            ASSERT_EQ(gpr_model_get_sigma2(cold, &cold_sigma2), GPR_SUCCESS);
            EXPECT_NEAR(cold_lengthscale, 0.310674199537209, value_tolerance);
            EXPECT_NEAR(cold_magn_sigma2, 36.431309641672, value_tolerance);
            EXPECT_NEAR(cold_sigma2, 1.0e-4, value_tolerance);
            gpr_model_destroy(cold);
        }
    }

    EXPECT_EQ(judged, 7);
    EXPECT_EQ(appends, golden.appends);
    EXPECT_EQ(warm_refits, golden.warm_refits);
    EXPECT_EQ(appends + warm_refits, n_incoming);
    EXPECT_EQ(oracle.calls, n_train + n_incoming);
    EXPECT_EQ(gpr_model_n_observations(model), n_train + n_incoming);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

namespace {

struct FittedDimerModel {
    static constexpr int n_coords = 6;
    static constexpr int n_train = 5;
    gpr_atoms_t atoms = nullptr;
    gpr_model_t model = nullptr;
    int init_status = GPR_ERR_INTERNAL;
    int train_status = GPR_ERR_INTERNAL;
    CountingDimerOracle oracle;
    double positions[(n_train + 1) * n_coords] = {};
    double energies[n_train + 1] = {};
    double gradients[(n_train + 1) * n_coords] = {};

    explicit FittedDimerModel(gpr_model_type_t type = GPR_MODEL_GP)
    {
        const double distances[n_train + 1] = {0.95, 1.05, 1.2, 1.4, 1.7, 1.3};
        for (int row = 0; row < n_train + 1; ++row)
            oracle.row(distances[row], positions + row * n_coords,
                       energies + row, gradients + row * n_coords);
        atoms = gpr_atoms_create_simple(2);
        model = gpr_model_create(type);
        gpr_model_config_t config = gpr_model_config_defaults();
        config.max_iter = 100;
        init_status = gpr_model_init(model, &config, atoms);
        // The marginal-likelihood fit keeps a Cholesky posterior that rows
        // can be appended to; the default fit of this build does not.
        if (type == GPR_MODEL_GP) {
            gpr_marginal_likelihood_report_t report;
            double lengthscale = 0.0;
            train_status = gpr_model_train_marginal_likelihood_checked(
                model, positions, n_train * n_coords, energies, n_train,
                gradients, n_train * n_coords, n_train, n_coords, &report,
                &lengthscale, 1);
        } else {
            train_status = gpr_model_train_checked(
                model, positions, n_train * n_coords, energies, n_train,
                gradients, n_train * n_coords, n_train, n_coords);
        }
    }
    ~FittedDimerModel()
    {
        gpr_model_destroy(model);
        gpr_atoms_destroy(atoms);
    }
    FittedDimerModel(const FittedDimerModel&) = delete;
    FittedDimerModel& operator=(const FittedDimerModel&) = delete;
};

// A measured row at `position` whose gradient is exactly the posterior mean
// and whose energy sits `spreads` posterior standard deviations above the
// posterior mean energy. `sd_energy` receives that standard deviation.
void energy_surprise_row(gpr_model_t model, const double* position,
                         double spreads, double* energy, double* gradient,
                         double* sd_energy)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    double mean_energy = 0.0, variance_energy = 0.0;
    double variance_gradient[n_coords];
    ASSERT_EQ(
        gpr_model_predict_full(model, position, &mean_energy, gradient,
                               &variance_energy, variance_gradient, n_coords),
        GPR_SUCCESS);
    ASSERT_GT(variance_energy, 0.0);
    *sd_energy = std::sqrt(variance_energy);
    *energy = mean_energy + spreads * *sd_energy;
}

}  // namespace

// The posterior of the fixture depends on the optimizer that fitted it (see
// EvidenceGateGolden): one pin per configuration.
struct RefusalFixtureGolden {
    // Evidence of the sixth dimer row against the fitted posterior.
    double single_row_evidence;
    // Evidence of the same row when every force component is 25 off.
    double shifted_gradient_evidence;
};

#ifdef USE_RGMIN
constexpr RefusalFixtureGolden kRefusalFixture = {0.12789377938937518,
                                                  54170.342643266376};
#else
constexpr RefusalFixtureGolden kRefusalFixture = {0.12355774151481569,
                                                  54079.586156788122};
#endif

// Argument and state errors leave outputs and the model untouched.
TEST(CapiRowsAgreeAndWarmRefit, RefusalsLeaveOutputsAndModelAlone)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    FittedDimerModel fixture;
    ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    ASSERT_EQ(fixture.oracle.calls, n_train + 1);
    gpr_model_t const model = fixture.model;
    const double* const position = fixture.positions + n_train * n_coords;
    const double* const energy = fixture.energies + n_train;
    const double* const gradient = fixture.gradients + n_train * n_coords;
    const double* const positions = fixture.positions;
    const double* const energies = fixture.energies;
    const double* const gradients = fixture.gradients;

    // An untrained model cannot be judged against.
    gpr_model_t untrained = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(untrained, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    ASSERT_EQ(gpr_model_init(untrained, &config, fixture.atoms), GPR_SUCCESS);

    int verdict = -7;
    double evidence = -7.0;
    EXPECT_EQ(gpr_model_rows_agree_checked(nullptr, position, n_coords, energy,
                                           1, gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_model_rows_agree_checked(
                  untrained, position, n_coords, energy, 1, gradient, n_coords,
                  1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_NOT_TRAINED);
    EXPECT_EQ(gpr_model_train_warm_checked(
                  nullptr, positions, n_train * n_coords, energies, n_train,
                  gradients, n_train * n_coords, n_train, n_coords),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_model_train_warm_checked(
                  untrained, positions, n_train * n_coords, energies, n_train,
                  gradients, n_train * n_coords, n_train, n_coords),
              GPR_ERR_NOT_TRAINED);
    gpr_model_destroy(untrained);
    EXPECT_EQ(verdict, -7);
    EXPECT_DOUBLE_EQ(evidence, -7.0);

    EXPECT_EQ(gpr_model_rows_agree_checked(
                  model, position, n_coords - 1, energy, 1, gradient, n_coords,
                  1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, energy, 0,
                                           gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, energy, 1,
                                           gradient, n_coords - 1, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, energy, 1,
                                           gradient, n_coords, 1, n_coords + 1,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, energy, 1,
                                           gradient, n_coords, 1, n_coords, 99,
                                           &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, energy, 1,
                                           gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, nullptr, &evidence),
              GPR_ERR_INVALID_ARG);
    // Every measured input and oracle output must be finite.
    EXPECT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, nullptr,
                                           0, gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();
    const double infinite_energy = std::numeric_limits<double>::infinity();
    double non_finite_position[n_coords];
    double non_finite_gradient[n_coords];
    std::copy_n(position, n_coords, non_finite_position);
    std::copy_n(gradient, n_coords, non_finite_gradient);
    non_finite_position[0] = not_a_number;
    non_finite_gradient[n_coords - 1] = infinite_energy;
    EXPECT_EQ(gpr_model_rows_agree_checked(
                  model, non_finite_position, n_coords, energy, 1, gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(
                  model, position, n_coords, energy, 1, non_finite_gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(
                  model, position, n_coords, &not_a_number, 1, gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_rows_agree_checked(
                  model, position, n_coords, &infinite_energy, 1, gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(verdict, -7);
    EXPECT_DOUBLE_EQ(evidence, -7.0);

    EXPECT_EQ(gpr_model_train_warm_checked(
                  model, positions, n_coords * (n_train + 1) - 1, energies,
                  n_train + 1, gradients, n_coords * (n_train + 1), n_train + 1,
                  n_coords),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(gpr_model_train_warm_checked(
                  model, positions, n_train * n_coords, energies, n_train,
                  gradients, n_train * n_coords, n_train, n_coords + 3),
              GPR_ERR_INVALID_ARG);
    // A warm refit refuses non-finite rows as the judgement does, before the
    // optimizer sees them.
    double fitted_lengthscale = -1.0, fitted_magn_sigma2 = -1.0;
    ASSERT_EQ(gpr_model_get_lengthscales(model, &fitted_lengthscale),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_magn_sigma2(model, &fitted_magn_sigma2),
              GPR_SUCCESS);
    double warm_positions[n_train * n_coords];
    double warm_energies[n_train];
    double warm_gradients[n_train * n_coords];
    for (int poisoned = 0; poisoned < 3; ++poisoned) {
        std::copy_n(positions, n_train * n_coords, warm_positions);
        std::copy_n(energies, n_train, warm_energies);
        std::copy_n(gradients, n_train * n_coords, warm_gradients);
        if (poisoned == 0) warm_positions[n_coords + 3] = not_a_number;
        if (poisoned == 1) warm_energies[n_train - 1] = infinite_energy;
        if (poisoned == 2) warm_gradients[0] = -infinite_energy;
        EXPECT_EQ(
            gpr_model_train_warm_checked(
                model, warm_positions, n_train * n_coords, warm_energies,
                n_train, warm_gradients, n_train * n_coords, n_train, n_coords),
            GPR_ERR_INVALID_ARG)
            << "poisoned " << poisoned;
    }
    double kept_lengthscale = -2.0, kept_magn_sigma2 = -2.0;
    ASSERT_EQ(gpr_model_get_lengthscales(model, &kept_lengthscale),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_magn_sigma2(model, &kept_magn_sigma2), GPR_SUCCESS);
    EXPECT_EQ(kept_lengthscale, fitted_lengthscale);
    EXPECT_EQ(kept_magn_sigma2, fitted_magn_sigma2);
    EXPECT_EQ(gpr_model_n_observations(model), n_train);

    // None of the refusals charged the budget: the first measured judgement
    // starts from zero. A null evidence pointer is an absent optional output
    // and the judgement is charged all the same.
    verdict = -7;
    ASSERT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, energy, 1,
                                           gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, nullptr),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
    ASSERT_EQ(gpr_model_rows_agree_checked(model, position, n_coords, energy, 1,
                                           gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    // The unreported call above was charged too: the same nat total each.
    EXPECT_NEAR(evidence, 2.0 * kRefusalFixture.single_row_evidence, 1.0e-9);

    ASSERT_EQ(gpr_model_train_warm_checked(
                  model, positions, n_train * n_coords, energies, n_train,
                  gradients, n_train * n_coords, n_train, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    double contradicted_gradient[n_coords];
    for (int i = 0; i < n_coords; ++i)
        contradicted_gradient[i] = gradient[i] + 25.0;
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  model, position, n_coords, energy, 1, contradicted_gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_NEAR(evidence, kRefusalFixture.shifted_gradient_evidence, 1.0e-6);
    EXPECT_EQ(gpr_model_n_observations(model), n_train);
}

// A row whose forces are the posterior mean exactly is still judged by its
// energy: a force-only criterion would accept it for any energy.
TEST(CapiRowsAgreeAndWarmRefit, EnergySurpriseContradictsWithExactForces)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    FittedDimerModel fixture;
    ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    const double* const position = fixture.positions + n_train * n_coords;

    double energy = 0.0, sd_energy = 0.0;
    double gradient[n_coords];
    int verdict = -7;
    double evidence = -7.0;

    // At the posterior mean the evidence is zero.
    energy_surprise_row(fixture.model, position, 0.0, &energy, gradient,
                        &sd_energy);
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, position, n_coords, &energy, 1, gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
    EXPECT_DOUBLE_EQ(evidence, 0.0);

    // 100 spreads of energy error with exact forces: (100^2 - 1) / 2 nats.
    energy_surprise_row(fixture.model, position, 100.0, &energy, gradient,
                        &sd_energy);
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, position, n_coords, &energy, 1, gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    // Every captured binding run produced 4999.5 to the shown precision.
    // Relative tolerance scales this analytic value and still allows only
    // normal floating-point evaluation noise.
    EXPECT_NEAR(evidence, 4999.5, 1.0e-12 * 4999.5);
    EXPECT_EQ(gpr_model_n_observations(fixture.model), n_train);
}

// The accepted energy error is bounded: 0.5 * (r^2 - 1) < 1 nat means a row
// is accepted below sqrt(3) spreads and contradicts above it.
TEST(CapiRowsAgreeAndWarmRefit, EnergyErrorIsBoundedBelowSqrtThreeSpreads)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    FittedDimerModel fixture;
    ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    const double* const position = fixture.positions + n_train * n_coords;
    const double spreads[2] = {1.7, 1.75};
    const double expected_evidence[2] = {0.945, 1.03125};
    const int expected_verdict[2] = {GPR_ROWS_CONSISTENT,
                                     GPR_ROWS_CONTRADICTED};
    for (int k = 0; k < 2; ++k) {
        double energy = 0.0, sd_energy = 0.0;
        double gradient[n_coords];
        int verdict = -7;
        double evidence = -7.0;
        // Each probe starts from an empty budget.
        ASSERT_EQ(gpr_model_train_warm_checked(
                      fixture.model, fixture.positions, n_train * n_coords,
                      fixture.energies, n_train, fixture.gradients,
                      n_train * n_coords, n_train, n_coords),
                  GPR_SUCCESS)
            << gpr_last_error();
        energy_surprise_row(fixture.model, position, spreads[k], &energy,
                            gradient, &sd_energy);
        ASSERT_EQ(gpr_model_rows_agree_checked(
                      fixture.model, position, n_coords, &energy, 1, gradient,
                      n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
                  GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_EQ(verdict, expected_verdict[k]) << spreads[k];
        EXPECT_NEAR(evidence, expected_evidence[k], 1.0e-9) << spreads[k];
    }
}

// Reported gradient variances already contain the model's LOO calibration.
// A force residual at twice that reported standard deviation is therefore
// exactly 1.5 nats, even when the fitted calibration factor is above one.
TEST(CapiRowsAgreeAndWarmRefit,
     ForceErrorUsesReportedCalibratedVarianceExactlyOnce)
{
    constexpr int n_atoms = 3;
    constexpr int n_coords = 3 * n_atoms;
    constexpr int n_train = 5;
    double positions[n_train * n_coords] = {};
    double energies[n_train] = {};
    double gradients[n_train * n_coords] = {};
    for (int row = 0; row < n_train; ++row) {
        double* const position = positions + row * n_coords;
        position[3] = 1.0 + 0.1 * row;
        position[6] = 0.4 + 0.03 * row;
        position[7] = 1.1 + 0.05 * row;
        gpr_potential_lj(position, n_atoms, 1.0, 1.0, energies + row,
                         gradients + row * n_coords);
        energies[row] += row % 2 == 0 ? 2.0 : -2.0;
        for (int coordinate = 0; coordinate < n_coords; ++coordinate)
            gradients[row * n_coords + coordinate] +=
                (row + coordinate) % 2 == 0 ? 2.0 : -2.0;
    }

    gpr_atoms_t atoms = gpr_atoms_create_simple(n_atoms);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(atoms, nullptr);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 100;
    config.report_level = 0;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train_checked(model, positions, n_train * n_coords,
                                      energies, n_train, gradients,
                                      n_train * n_coords, n_train, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    gpr_calibration_report_t loo;
    ASSERT_EQ(gpr_model_calibrate_loo_checked(model, 0.95, &loo), GPR_SUCCESS);
    EXPECT_GT(loo.calibration_scale, 1.0);
    EXPECT_NEAR(loo.calibration_scale, 53.299511105549101,
                1.0e-12 * 53.299511105549101);

    double query[n_coords] = {0.0, 0.0, 0.0, 1.25, 0.0, 0.0, 0.48, 1.22, 0.0};
    double energy = 0.0;
    double gradient[n_coords] = {};
    double energy_variance = 0.0;
    double gradient_variance[n_coords] = {};
    ASSERT_EQ(
        gpr_model_predict_full(model, query, &energy, gradient,
                               &energy_variance, gradient_variance, n_coords),
        GPR_SUCCESS)
        << gpr_last_error();
    double force_variance = 0.0;
    for (const double component: gradient_variance) {
        ASSERT_GE(component, 0.0);
        force_variance += component;
    }
    ASSERT_GT(force_variance, 0.0);
    gradient[0] += 2.0 * std::sqrt(force_variance);

    int verdict = -7;
    double evidence = -7.0;
    ASSERT_EQ(gpr_model_rows_agree_checked(model, query, n_coords, &energy, 1,
                                           gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_NEAR(evidence, 1.5, 1.0e-12);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// The one-nat budget accumulates across calls: rows each worth 0.75 nat are
// consistent alone and contradict together, however they are split into
// calls. Appending keeps the running total and a fit resets it.
TEST(CapiRowsAgreeAndWarmRefit, EvidenceBudgetAccumulatesAcrossCalls)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    FittedDimerModel fixture;
    ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    const double* const first_position = fixture.positions + n_train * n_coords;
    double second_position[n_coords] = {};
    second_position[3] = 1.5;
    // sqrt(2.5) spreads of energy error is exactly 0.75 nat.
    const double spreads = std::sqrt(2.5);

    double first_energy = 0.0, second_energy = 0.0, sd = 0.0;
    double first_gradient[n_coords], second_gradient[n_coords];
    energy_surprise_row(fixture.model, first_position, spreads, &first_energy,
                        first_gradient, &sd);
    energy_surprise_row(fixture.model, second_position, spreads, &second_energy,
                        second_gradient, &sd);
    int verdict = -7;
    double evidence = -7.0;

    // One call per row: 0.75, then 1.5.
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, first_position, n_coords, &first_energy, 1,
                  first_gradient, n_coords, 1, n_coords, GPR_NORM_L2, &verdict,
                  &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
    EXPECT_NEAR(evidence, 0.75, 1.0e-9);
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, second_position, n_coords, &second_energy, 1,
                  second_gradient, n_coords, 1, n_coords, GPR_NORM_L2, &verdict,
                  &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_NEAR(evidence, 1.5, 1.0e-9);

    // The budget stays spent: even a row at the posterior mean is
    // contradicted until a fit resets it.
    double mean_energy = 0.0;
    double mean_gradient[n_coords];
    energy_surprise_row(fixture.model, first_position, 0.0, &mean_energy,
                        mean_gradient, &sd);
    ASSERT_EQ(gpr_model_rows_agree_checked(fixture.model, first_position,
                                           n_coords, &mean_energy, 1,
                                           mean_gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_NEAR(evidence, 1.5, 1.0e-9);

    // The same two rows in one call are worth the same 1.5 nats.
    ASSERT_EQ(gpr_model_train_warm_checked(
                  fixture.model, fixture.positions, n_train * n_coords,
                  fixture.energies, n_train, fixture.gradients,
                  n_train * n_coords, n_train, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    energy_surprise_row(fixture.model, first_position, spreads, &first_energy,
                        first_gradient, &sd);
    energy_surprise_row(fixture.model, second_position, spreads, &second_energy,
                        second_gradient, &sd);
    double batch_positions[2 * n_coords], batch_gradients[2 * n_coords];
    const double batch_energies[2] = {first_energy, second_energy};
    for (int i = 0; i < n_coords; ++i) {
        batch_positions[i] = first_position[i];
        batch_positions[n_coords + i] = second_position[i];
        batch_gradients[i] = first_gradient[i];
        batch_gradients[n_coords + i] = second_gradient[i];
    }
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, batch_positions, 2 * n_coords, batch_energies,
                  2, batch_gradients, 2 * n_coords, 2, n_coords, GPR_NORM_L2,
                  &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_NEAR(evidence, 1.5, 1.0e-9);

    // An append at fixed hyperparameters keeps the running total; a warm
    // refit resets it.
    ASSERT_EQ(gpr_model_train_warm_checked(
                  fixture.model, fixture.positions, n_train * n_coords,
                  fixture.energies, n_train, fixture.gradients,
                  n_train * n_coords, n_train, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    energy_surprise_row(fixture.model, first_position, spreads, &first_energy,
                        first_gradient, &sd);
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, first_position, n_coords, &first_energy, 1,
                  first_gradient, n_coords, 1, n_coords, GPR_NORM_L2, &verdict,
                  &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_NEAR(evidence, 0.75, 1.0e-9);
    ASSERT_EQ(gpr_model_append_fixed_checked(
                  fixture.model, first_position, n_coords, &first_energy, 1,
                  first_gradient, n_coords, 1, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    energy_surprise_row(fixture.model, second_position, 0.0, &mean_energy,
                        mean_gradient, &sd);
    ASSERT_EQ(gpr_model_rows_agree_checked(fixture.model, second_position,
                                           n_coords, &mean_energy, 1,
                                           mean_gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
    EXPECT_NEAR(evidence, 0.75, 1.0e-9);
}

TEST(CapiRowsAgreeAndWarmRefit, PosteriorSettersResetAccumulatedEvidence)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    const double spreads = std::sqrt(2.5);  // 0.75 nat per row

    auto run_c_setter_check = [&](const char* label, auto&& apply_setter) {
        SCOPED_TRACE(label);
        FittedDimerModel fixture;
        ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
        ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();

        const double* const first_position =
            fixture.positions + n_train * n_coords;
        double second_position[n_coords] = {};
        second_position[3] = 1.5;

        double first_energy = 0.0, sd = 0.0;
        double first_gradient[n_coords];
        energy_surprise_row(fixture.model, first_position, spreads,
                            &first_energy, first_gradient, &sd);
        ASSERT_GT(sd, 0.0);

        int verdict = -7;
        double evidence = -7.0;
        ASSERT_EQ(gpr_model_rows_agree_checked(
                      fixture.model, first_position, n_coords, &first_energy, 1,
                      first_gradient, n_coords, 1, n_coords, GPR_NORM_L2,
                      &verdict, &evidence),
                  GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
        EXPECT_NEAR(evidence, 0.75, 1.0e-9);

        apply_setter(fixture);

        double second_energy = 0.0;
        double second_gradient[n_coords];
        energy_surprise_row(fixture.model, second_position, spreads,
                            &second_energy, second_gradient, &sd);
        ASSERT_GT(sd, 0.0);
        ASSERT_EQ(gpr_model_rows_agree_checked(
                      fixture.model, second_position, n_coords, &second_energy,
                      1, second_gradient, n_coords, 1, n_coords, GPR_NORM_L2,
                      &verdict, &evidence),
                  GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
        EXPECT_NEAR(evidence, 0.75, 1.0e-9);
    };

    run_c_setter_check("gpr_model_set_sigma2", [](FittedDimerModel& fixture) {
        double sigma2 = 0.0;
        ASSERT_EQ(gpr_model_get_sigma2(fixture.model, &sigma2), GPR_SUCCESS);
        ASSERT_EQ(gpr_model_set_sigma2(fixture.model, sigma2 * 2.5),
                  GPR_SUCCESS);
    });

    run_c_setter_check(
        "gpr_model_set_magn_sigma2", [](FittedDimerModel& fixture) {
            double magn = 0.0;
            ASSERT_EQ(gpr_model_get_magn_sigma2(fixture.model, &magn),
                      GPR_SUCCESS);
            ASSERT_EQ(gpr_model_set_magn_sigma2(fixture.model, magn * 1.5),
                      GPR_SUCCESS);
        });

    run_c_setter_check(
        "gpr_model_set_lengthscales", [](FittedDimerModel& fixture) {
            const int n_ls = gpr_model_n_lengthscales(fixture.model);
            ASSERT_GT(n_ls, 0);
            std::vector<double> ls(static_cast<std::size_t>(n_ls), 0.0);
            ASSERT_EQ(gpr_model_get_lengthscales(fixture.model, ls.data()),
                      GPR_SUCCESS);
            for (double& v: ls)
                v *= 1.1;
            ASSERT_EQ(
                gpr_model_set_lengthscales(fixture.model, ls.data(), n_ls),
                GPR_SUCCESS);
        });

    run_c_setter_check(
        "gpr_model_set_rff_features", [](FittedDimerModel& fixture) {
            ASSERT_EQ(gpr_model_set_rff_features(fixture.model, 24, 0.0),
                      GPR_SUCCESS);
        });

    run_c_setter_check("cpp_use_ls_prior", [](FittedDimerModel& fixture) {
        auto* gp = fixture.model->model.get();
        gp->setUseLsPrior(!gp->getUseLsPrior());
    });

    run_c_setter_check("cpp_use_zbl_prior_mean", [](FittedDimerModel& fixture) {
        auto* gp = fixture.model->model.get();
        gp->setUseZBLPriorMean(!gp->getUseZBLPriorMean());
    });

    run_c_setter_check("cpp_jitter_sigma2", [](FittedDimerModel& fixture) {
        auto* gp = fixture.model->model.get();
        gp->setJitterSigma2(gp->getJitterSigma2() + 1.0e-7);
    });

    run_c_setter_check("cpp_hyperparameter_objective_mode",
                       [](FittedDimerModel& fixture) {
                           auto* gp = fixture.model->model.get();
                           gp->setHyperparameterObjectiveMode(
                               gpr::HyperparameterObjectiveMode::LOO);
                       });

    run_c_setter_check("cpp_hierarchical_prior", [](FittedDimerModel& fixture) {
        auto* gp = fixture.model->model.get();
        const Eigen::Index n_ls =
            gp->getSexpAtCovarianceFunction().getLengthScaleRef().size();
        Eigen::VectorXd mu = Eigen::VectorXd::Zero(n_ls + 1);
        gp->setHierarchicalPrior(mu, 0.5);
    });

    run_c_setter_check("cpp_set_parameters", [](FittedDimerModel& fixture) {
        auto* gp = fixture.model->model.get();
        Eigen::VectorXd theta =
            gp->getSexpAtCovarianceFunction().combineParameters();
        theta(0) -= std::log(2.0);
        gp->setParameters(theta);
    });

    // Mode-changing setters must also bump the posterior stamp monotonically,
    // even if toggled back, so stale evidence from before the mutation is
    // never combined with subsequent rows.
    FittedDimerModel mode_fixture;
    ASSERT_EQ(mode_fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(mode_fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    auto* gp = mode_fixture.model->model.get();
    const double* const first_position =
        mode_fixture.positions + n_train * n_coords;
    double second_position[n_coords] = {};
    second_position[3] = 1.5;
    double first_energy = 0.0, sd = 0.0;
    double first_gradient[n_coords];
    energy_surprise_row(mode_fixture.model, first_position, spreads,
                        &first_energy, first_gradient, &sd);
    int verdict = -7;
    double evidence = -7.0;
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  mode_fixture.model, first_position, n_coords, &first_energy,
                  1, first_gradient, n_coords, 1, n_coords, GPR_NORM_L2,
                  &verdict, &evidence),
              GPR_SUCCESS);
    EXPECT_NEAR(evidence, 0.75, 1.0e-9);

    const auto stamp0 = gp->evidencePosteriorStamp();
    gp->setUncertaintyMode(gpr::UncertaintyMode::BMA);
    const auto stamp1 = gp->evidencePosteriorStamp();
    EXPECT_NE(stamp0, stamp1);
    gp->setUncertaintyMode(gpr::UncertaintyMode::MAP);
    const auto stamp2 = gp->evidencePosteriorStamp();
    EXPECT_NE(stamp1, stamp2);
    EXPECT_NE(stamp0, stamp2);

    gp->setHssvdBackend(true);
    EXPECT_NE(gp->evidencePosteriorStamp(), stamp2);
    gp->setHssvdBackend(false);

    gp->setUseDeltaMethod(true);
    gp->setUseDeltaMethod(false);

    gp->setUsePsisLaplace(true);
    gp->setUsePsisLaplace(false);

    gp->setUsePsisDeterministicGrid(true);
    gp->setUsePsisDeterministicGrid(false);

    gp->setUsePrecisionMatrix(true);
    gp->setUsePrecisionMatrix(false);

    gp->setDisableOutputNormalization(true);
    gp->setDisableOutputNormalization(false);

    gp->setPriorMeanStatistic(gpr::PriorMeanStatistic::Maximum);
    gp->setPriorMeanStatistic(gpr::PriorMeanStatistic::Mean);

    gp->setOutputScaleFloor(true);
    gp->setOutputScaleFloor(false);

    gp->setUseLogNormalMagnPrior(true);
    gp->setUseLogNormalMagnPrior(false);

    gp->setRobustNu(4.0);
    gp->setRobustNu(0.0);

    gp->setPrincipledNugget(!gp->getPrincipledNugget());
    gp->setKappaMax(gp->getKappaMax() * 0.5);

    gp->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
    gp->setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Predictive);

    gp->setModelProfile(gpr::GPModelProfile::GPRD_ZBL);
    gp->setModelProfile(gpr::GPModelProfile::EXTENDED);

    double second_energy = 0.0;
    double second_gradient[n_coords];
    energy_surprise_row(mode_fixture.model, second_position, spreads,
                        &second_energy, second_gradient, &sd);
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  mode_fixture.model, second_position, n_coords, &second_energy,
                  1, second_gradient, n_coords, 1, n_coords, GPR_NORM_L2,
                  &verdict, &evidence),
              GPR_SUCCESS);
    EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
    EXPECT_NEAR(evidence, 0.75, 1.0e-9);
}

namespace {

// Everything a caller can observe of a fitted model: its posterior at three
// queries, its hyperparameters, its rows and its evidence budget.
struct ObservedModel {
    static constexpr int n_queries = 3;
    static constexpr int n_coords = FittedDimerModel::n_coords;
    double energy[n_queries] = {};
    double energy_variance[n_queries] = {};
    double gradient[n_queries * n_coords] = {};
    double gradient_variance[n_queries * n_coords] = {};
    double lengthscale = 0.0;
    double magn_sigma2 = 0.0;
    double sigma2 = 0.0;
    int n_observations = 0;
    double evidence = 0.0;
    gpr::Observation rows;
};

void observe(gpr_model_t model, ObservedModel* out)
{
    constexpr int n_coords = ObservedModel::n_coords;
    double queries[ObservedModel::n_queries * n_coords] = {};
    const double distances[ObservedModel::n_queries] = {1.1, 1.25, 1.6};
    for (int q = 0; q < ObservedModel::n_queries; ++q)
        queries[q * n_coords + 3] = distances[q];
    for (int q = 0; q < ObservedModel::n_queries; ++q) {
        ASSERT_EQ(gpr_model_predict_full(
                      model, queries + q * n_coords, out->energy + q,
                      out->gradient + q * n_coords, out->energy_variance + q,
                      out->gradient_variance + q * n_coords, n_coords),
                  GPR_SUCCESS)
            << gpr_last_error();
    }
    ASSERT_EQ(gpr_model_get_lengthscales(model, &out->lengthscale),
              GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_magn_sigma2(model, &out->magn_sigma2), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_get_sigma2(model, &out->sigma2), GPR_SUCCESS);
    out->n_observations = gpr_model_n_observations(model);
    out->evidence = model->evidence_spent;
    out->rows = model->training_data;
}

// The posterior is compared exactly unless `posterior_rtol` is positive.
void expect_same_model(const ObservedModel& before, const ObservedModel& after,
                       double posterior_rtol = 0.0)
{
    constexpr int n_coords = ObservedModel::n_coords;
    const auto same = [posterior_rtol](double kept, double expected,
                                       const char* what, int where) {
        if (posterior_rtol == 0.0) {
            EXPECT_EQ(kept, expected) << what << " " << where;
        } else {
            EXPECT_NEAR(kept, expected, posterior_rtol * std::abs(expected))
                << what << " " << where;
        }
    };
    for (int q = 0; q < ObservedModel::n_queries; ++q) {
        same(after.energy[q], before.energy[q], "energy", q);
        same(after.energy_variance[q], before.energy_variance[q],
             "energy variance", q);
        for (int i = 0; i < n_coords; ++i) {
            same(after.gradient[q * n_coords + i],
                 before.gradient[q * n_coords + i], "gradient",
                 q * n_coords + i);
            same(after.gradient_variance[q * n_coords + i],
                 before.gradient_variance[q * n_coords + i],
                 "gradient variance", q * n_coords + i);
        }
    }
    EXPECT_EQ(after.lengthscale, before.lengthscale);
    EXPECT_EQ(after.magn_sigma2, before.magn_sigma2);
    EXPECT_EQ(after.sigma2, before.sigma2);
    EXPECT_EQ(after.n_observations, before.n_observations);
    EXPECT_EQ(after.evidence, before.evidence);
    ASSERT_EQ(after.rows.R.rows(), before.rows.R.rows());
    EXPECT_TRUE((after.rows.R.array() == before.rows.R.array()).all());
    EXPECT_TRUE((after.rows.E.array() == before.rows.E.array()).all());
    EXPECT_TRUE((after.rows.G.array() == before.rows.G.array()).all());
}

// Spend part of the evidence budget so that a refit that resets it shows.
void spend_evidence(FittedDimerModel& fixture)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    const double* const position = fixture.positions + n_train * n_coords;
    double energy = 0.0, sd = 0.0;
    double gradient[n_coords];
    energy_surprise_row(fixture.model, position, std::sqrt(2.5), &energy,
                        gradient, &sd);
    int verdict = -7;
    double evidence = -7.0;
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, position, n_coords, &energy, 1, gradient,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(verdict, GPR_ROWS_CONSISTENT);
    ASSERT_NEAR(evidence, 0.75, 1.0e-9);
}

int warm_refit_all_rows(FittedDimerModel& fixture)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_rows = FittedDimerModel::n_train + 1;
    return gpr_model_train_warm_checked(
        fixture.model, fixture.positions, n_rows * n_coords, fixture.energies,
        n_rows, fixture.gradients, n_rows * n_coords, n_rows, n_coords);
}

}  // namespace

// A warm refit that the wall-clock limit stops has not rebuilt the posterior.
// It reports GPR_ERR_OPTIMIZER and leaves the posterior, the hyperparameters,
// the rows and the evidence budget as they were, where it used to report
// success and drop the budget.
TEST(CapiRowsAgreeAndWarmRefit, WallClockStopRefusesAndKeepsTheModel)
{
    FittedDimerModel fixture;
    ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    spend_evidence(fixture);
    ObservedModel before;
    observe(fixture.model, &before);
    ASSERT_EQ(before.n_observations, FittedDimerModel::n_train);
    ASSERT_NEAR(before.evidence, 0.75, 1.0e-9);

    gpr::GaussianProcessRegression& gp = *fixture.model->model;
    gp.setWallClockLimit(std::make_shared<const gpr::WallClockLimit>(1.0e-9));
    ASSERT_TRUE(gp.wallClockLimitReached());
    EXPECT_EQ(warm_refit_all_rows(fixture), GPR_ERR_OPTIMIZER);
    EXPECT_NE(std::string(gpr_last_error()).find("wall-clock"),
              std::string::npos)
        << gpr_last_error();
    gp.setWallClockLimit(nullptr);

    ObservedModel after;
    observe(fixture.model, &after);
    expect_same_model(before, after);

    // Without the limit the same call refits, replaces the rows and resets
    // the budget.
    ASSERT_EQ(warm_refit_all_rows(fixture), GPR_SUCCESS) << gpr_last_error();
    EXPECT_EQ(gpr_model_n_observations(fixture.model),
              FittedDimerModel::n_train + 1);
    EXPECT_EQ(fixture.model->evidence_spent, 0.0);
}

// The limit can stop the fit at any of its checks: before it starts, inside
// the optimizer, or once the optimizer returns. Stopping at each check in turn
// gives the model back unchanged every time; a fit that the limit does not
// stop rebuilds the posterior.
TEST(CapiRowsAgreeAndWarmRefit, WallClockStopAtEveryCheckRestoresTheModel)
{
    const auto limit_after = [](gpr::GaussianProcessRegression& gp,
                                int allowed_reads,
                                std::shared_ptr<std::atomic<int>> reads) {
        const auto start = gpr::WallClockLimit::Clock::now();
        gp.setWallClockLimit(std::make_shared<const gpr::WallClockLimit>(
            1.0, [reads, start, allowed_reads] {
                return reads->fetch_add(1) < allowed_reads
                           ? start
                           : start + std::chrono::hours(1);
            }));
    };

    // A limit that never stops the fit counts its checks.
    int checks = 0;
    {
        FittedDimerModel fixture;
        ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
        auto reads = std::make_shared<std::atomic<int>>(0);
        limit_after(*fixture.model->model, std::numeric_limits<int>::max(),
                    reads);
        ASSERT_EQ(warm_refit_all_rows(fixture), GPR_SUCCESS)
            << gpr_last_error();
        checks = reads->load();
        fixture.model->model->setWallClockLimit(nullptr);
    }
    ASSERT_GT(checks, 3);

    int not_started = 0, stopped_inside = 0, completed = 0;
    for (int reads_allowed = 1; reads_allowed <= checks; ++reads_allowed) {
        SCOPED_TRACE("checks allowed before the stop: " +
                     std::to_string(reads_allowed));
        FittedDimerModel fixture;
        ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
        spend_evidence(fixture);
        ObservedModel before;
        observe(fixture.model, &before);

        limit_after(*fixture.model->model, reads_allowed,
                    std::make_shared<std::atomic<int>>(0));
        const int status = warm_refit_all_rows(fixture);
        const std::string message = gpr_last_error();
        fixture.model->model->setWallClockLimit(nullptr);

        ObservedModel after;
        observe(fixture.model, &after);
        if (status == GPR_SUCCESS) {
            ++completed;
            EXPECT_EQ(after.n_observations, FittedDimerModel::n_train + 1);
            EXPECT_EQ(after.evidence, 0.0);
            continue;
        }
        ASSERT_EQ(status, GPR_ERR_OPTIMIZER) << message;
        if (message.find("not started") != std::string::npos)
            ++not_started;
        else
            ++stopped_inside;
        EXPECT_NE(message.find("wall-clock"), std::string::npos) << message;
        expect_same_model(before, after);

        // The model is usable: without the limit the refit goes through.
        ASSERT_EQ(warm_refit_all_rows(fixture), GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_EQ(gpr_model_n_observations(fixture.model),
                  FittedDimerModel::n_train + 1);
        EXPECT_EQ(fixture.model->evidence_spent, 0.0);
    }
    EXPECT_GE(not_started, 1);
    EXPECT_GE(stopped_inside, 1);
    EXPECT_GE(completed, 1);
}

// A posterior that rows were appended to by a Cholesky border is rebuilt from
// the full factor when a stopped refit gives it back. Both factor the same
// covariance, so the hyperparameters, rows and evidence come back exactly and
// the posterior to the conditioning of the covariance, not bit for bit.
TEST(CapiRowsAgreeAndWarmRefit, WallClockStopRestoresAnAppendedPosterior)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    int stopped = 0;
    for (int reads_allowed = 2; reads_allowed < 160; reads_allowed += 6) {
        SCOPED_TRACE("checks allowed before the stop: " +
                     std::to_string(reads_allowed));
        FittedDimerModel fixture;
        ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
        ASSERT_EQ(
            gpr_model_append_fixed_checked(
                fixture.model, fixture.positions + n_train * n_coords, n_coords,
                fixture.energies + n_train, 1,
                fixture.gradients + n_train * n_coords, n_coords, 1, n_coords),
            GPR_SUCCESS)
            << gpr_last_error();
        ObservedModel before;
        observe(fixture.model, &before);

        const auto start = gpr::WallClockLimit::Clock::now();
        auto reads = std::make_shared<std::atomic<int>>(0);
        fixture.model->model->setWallClockLimit(
            std::make_shared<const gpr::WallClockLimit>(
                1.0, [reads, start, reads_allowed] {
                    return reads->fetch_add(1) < reads_allowed
                               ? start
                               : start + std::chrono::hours(1);
                }));
        const int status = warm_refit_all_rows(fixture);
        fixture.model->model->setWallClockLimit(nullptr);
        if (status == GPR_SUCCESS) continue;
        ASSERT_EQ(status, GPR_ERR_OPTIMIZER) << gpr_last_error();
        ++stopped;

        ObservedModel after;
        observe(fixture.model, &after);
        expect_same_model(before, after, 1.0e-6);
    }
    EXPECT_GE(stopped, 1);
}

// A warm refit whose covariance factorization fails after
// updateModelWithFullData bumps factorEpoch() must report GPR_ERR_OPTIMIZER and
// restore the retained state rather than committing the unfactored posterior
// and resetting evidence.
TEST(CapiRowsAgreeAndWarmRefit, FailedFactorizationRefusesAndRestoresTheModel)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = 2;
    CountingDimerOracle oracle;
    double train_R[n_train * n_coords] = {};
    double train_E[n_train] = {};
    double train_G[n_train * n_coords] = {};
    const double distances[n_train] = {0.95, 1.35};
    for (int row = 0; row < n_train; ++row) {
        oracle.row(distances[row], train_R + row * n_coords, train_E + row,
                   train_G + row * n_coords);
    }

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 2;
    config.sigma2 = 0.0;
    config.jitter_sigma2 = 0.0;
    config.magn_sigma2 = 1.0;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    model->model->setHssvdBackend(false);
    ASSERT_EQ(gpr_model_train_checked(model, train_R, n_train * n_coords,
                                      train_E, n_train, train_G,
                                      n_train * n_coords, n_train, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_TRUE(model->model->isDecomposedSuccessfully());

    double probe_R[n_coords] = {};
    double probe_E = 0.0;
    double probe_G[n_coords] = {};
    oracle.row(1.15, probe_R, &probe_E, probe_G);
    double surprise_E = 0.0, sd = 0.0;
    double surprise_G[n_coords] = {};
    energy_surprise_row(model, probe_R, std::sqrt(2.5), &surprise_E, surprise_G,
                        &sd);
    int verdict = -7;
    double evidence = -7.0;
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  model, probe_R, n_coords, &surprise_E, 1, surprise_G,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(verdict, GPR_ROWS_CONSISTENT);
    ASSERT_NEAR(evidence, 0.75, 1.0e-9);

    ObservedModel before;
    observe(model, &before);

    // Duplicate geometries with near-constant energies scale magnSigma2 up so
    // the rescue jitter ceiling (1e-6) cannot stabilize the singular matrix.
    double singular_R[n_train * n_coords] = {};
    double singular_G[n_train * n_coords] = {};
    for (int row = 0; row < n_train; ++row) {
        std::memcpy(singular_R + row * n_coords, train_R,
                    n_coords * sizeof(double));
        std::memcpy(singular_G + row * n_coords, train_G,
                    n_coords * sizeof(double));
    }
    const double singular_E[n_train] = {0.0, 1.0e-15};

    const int status = gpr_model_train_warm_checked(
        model, singular_R, n_train * n_coords, singular_E, n_train, singular_G,
        n_train * n_coords, n_train, n_coords);
    EXPECT_EQ(status, GPR_ERR_OPTIMIZER) << gpr_last_error();
    EXPECT_NE(std::string(gpr_last_error()).find("factorization"),
              std::string::npos)
        << gpr_last_error();
    EXPECT_TRUE(model->model->isDecomposedSuccessfully());

    ObservedModel after;
    observe(model, &after);
    expect_same_model(before, after);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// If optimize() throws after setHyperparameters() has already mutated the
// output coordinates and kernel hyperparameters (e.g.
// RFFFeatureSelectionError), gpr_model_train_warm_checked must restore the
// retained state before rethrowing so the C API error code/message mapping and
// the model are intact.
TEST(CapiRowsAgreeAndWarmRefit, ThrowingOptimizeRestoresRetainedState)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_two = 2;
    CountingDimerOracle oracle;
    double rows_R[n_two * n_coords] = {};
    double rows_E[n_two] = {};
    double rows_G[n_two * n_coords] = {};
    const double distances[n_two] = {0.95, 1.45};
    for (int row = 0; row < n_two; ++row) {
        oracle.row(distances[row], rows_R + row * n_coords, rows_E + row,
                   rows_G + row * n_coords);
    }

    gpr_atoms_t atoms = gpr_atoms_create_simple(2);
    ASSERT_NE(atoms, nullptr);
    gpr_model_t model = gpr_model_create(GPR_MODEL_GP);
    ASSERT_NE(model, nullptr);
    gpr_model_config_t config = gpr_model_config_defaults();
    config.max_iter = 10;
    // Exceeds the RFF force-tolerance noise gate, while 1 geometry defers it.
    config.sigma2 = 0.05;
    ASSERT_EQ(gpr_model_init(model, &config, atoms), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_set_rff_features(model, -1, 0.0), GPR_SUCCESS);
    ASSERT_EQ(gpr_model_train_checked(model, rows_R, n_coords, rows_E, 1,
                                      rows_G, n_coords, 1, n_coords),
              GPR_SUCCESS)
        << gpr_last_error();

    double probe_R[n_coords] = {};
    double probe_E = 0.0;
    double probe_G[n_coords] = {};
    oracle.row(1.15, probe_R, &probe_E, probe_G);
    double surprise_E = 0.0, sd = 0.0;
    double surprise_G[n_coords] = {};
    energy_surprise_row(model, probe_R, std::sqrt(2.5), &surprise_E, surprise_G,
                        &sd);
    int verdict = -7;
    double evidence = -7.0;
    ASSERT_EQ(gpr_model_rows_agree_checked(
                  model, probe_R, n_coords, &surprise_E, 1, surprise_G,
                  n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    ASSERT_EQ(verdict, GPR_ROWS_CONSISTENT);
    ASSERT_NEAR(evidence, 0.75, 1.0e-9);

    ObservedModel before;
    observe(model, &before);

    const int status = gpr_model_train_warm_checked(
        model, rows_R, n_two * n_coords, rows_E, n_two, rows_G,
        n_two * n_coords, n_two, n_coords);
    EXPECT_EQ(status, GPR_ERR_INTERNAL) << gpr_last_error();
    EXPECT_NE(std::string(gpr_last_error()).find("RFF feature selection"),
              std::string::npos)
        << gpr_last_error();

    ObservedModel after;
    observe(model, &after);
    expect_same_model(before, after);

    gpr_model_destroy(model);
    gpr_atoms_destroy(atoms);
}

// The predictive variance of this interface carries the noise, so a spread
// is never exactly zero here. An energy of 1e200 is finite but its squared
// ratio to the spread is not, a force error of 1e200 likewise has no finite
// norm, and charges of about 8.45e307 nats are finite but their sum is not.
// Either way the running total the model keeps is +inf: the rows are
// contradicted and every later call stays contradicted at +inf, never
// unmeasurable, until a fit resets the budget.
TEST(CapiRowsAgreeAndWarmRefit, UnboundedEvidenceStaysContradicted)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    FittedDimerModel fixture;
    ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    const double* const position = fixture.positions + n_train * n_coords;
    constexpr double unbounded = std::numeric_limits<double>::infinity();
    const auto judge = [&](const double* energy, const double* gradient,
                           int* verdict, double* evidence) {
        return gpr_model_rows_agree_checked(
            fixture.model, position, n_coords, energy, 1, gradient, n_coords, 1,
            n_coords, GPR_NORM_L2, verdict, evidence);
    };
    const auto reset = [&]() {
        return gpr_model_train_warm_checked(
            fixture.model, fixture.positions, n_train * n_coords,
            fixture.energies, n_train, fixture.gradients, n_train * n_coords,
            n_train, n_coords);
    };

    double mean_energy = 0.0, sd = 0.0;
    double mean_gradient[n_coords];
    energy_surprise_row(fixture.model, position, 0.0, &mean_energy,
                        mean_gradient, &sd);
    int verdict = -7;
    double evidence = -7.0;

    const double huge_energy = 1.0e200;
    for (int call = 0; call < 2; ++call) {
        ASSERT_EQ(judge(&huge_energy, mean_gradient, &verdict, &evidence),
                  GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED) << "call " << call;
        EXPECT_EQ(evidence, unbounded) << "call " << call;
    }
    ASSERT_EQ(judge(&mean_energy, mean_gradient, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_EQ(evidence, unbounded);

    // A force error of 1e200 is finite, but its L2 norm is not: the row is
    // measured, and its evidence is unbounded.
    ASSERT_EQ(reset(), GPR_SUCCESS) << gpr_last_error();
    energy_surprise_row(fixture.model, position, 0.0, &mean_energy,
                        mean_gradient, &sd);
    double huge_gradient[n_coords];
    std::copy(mean_gradient, mean_gradient + n_coords, huge_gradient);
    huge_gradient[3] += 1.0e200;
    ASSERT_EQ(judge(&mean_energy, huge_gradient, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_EQ(evidence, unbounded);
    ASSERT_EQ(judge(&mean_energy, mean_gradient, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_EQ(evidence, unbounded);

    // 1.3e154 spreads are worth about 8.45e307 nats, so two charges sum to a
    // finite total and the third overflows it.
    ASSERT_EQ(reset(), GPR_SUCCESS) << gpr_last_error();
    double surprised_energy = 0.0;
    double surprised_gradient[n_coords];
    energy_surprise_row(fixture.model, position, 1.3e154, &surprised_energy,
                        surprised_gradient, &sd);
    for (int call = 0; call < 3; ++call) {
        ASSERT_EQ(
            judge(&surprised_energy, surprised_gradient, &verdict, &evidence),
            GPR_SUCCESS)
            << gpr_last_error();
        EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED) << "call " << call;
        if (call < 2) {
            EXPECT_GT(evidence, (call + 1) * 8.0e307) << "call " << call;
            EXPECT_TRUE(std::isfinite(evidence)) << "call " << call;
        } else {
            EXPECT_EQ(evidence, unbounded);
        }
    }
    energy_surprise_row(fixture.model, position, 0.0, &mean_energy,
                        mean_gradient, &sd);
    ASSERT_EQ(judge(&mean_energy, mean_gradient, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONTRADICTED);
    EXPECT_EQ(evidence, unbounded);

    ASSERT_EQ(reset(), GPR_SUCCESS) << gpr_last_error();
    energy_surprise_row(fixture.model, position, 0.0, &mean_energy,
                        mean_gradient, &sd);
    ASSERT_EQ(judge(&mean_energy, mean_gradient, &verdict, &evidence),
              GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
    EXPECT_EQ(evidence, 0.0);
}

// A Student-t process has no Gaussian evidence, so its rows are not judged.
TEST(CapiRowsAgreeAndWarmRefit, StudentTRowsAreRefused)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    FittedDimerModel fixture(GPR_MODEL_TP);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    ASSERT_EQ(fixture.oracle.calls, FittedDimerModel::n_train + 1);
    int verdict = -7;
    double evidence = -7.0;
    EXPECT_EQ(gpr_model_rows_agree_checked(
                  fixture.model, fixture.positions, n_coords, fixture.energies,
                  1, fixture.gradients, n_coords, 1, n_coords, GPR_NORM_L2,
                  &verdict, &evidence),
              GPR_ERR_INVALID_ARG);
    EXPECT_EQ(verdict, -7);
    EXPECT_DOUBLE_EQ(evidence, -7.0);
    EXPECT_EQ(gpr_model_train_warm_checked(
                  fixture.model, fixture.positions,
                  FittedDimerModel::n_train * n_coords, fixture.energies,
                  FittedDimerModel::n_train, fixture.gradients,
                  FittedDimerModel::n_train * n_coords,
                  FittedDimerModel::n_train, n_coords),
              GPR_ERR_INVALID_ARG);
}

// A handle kept after gpr_model_destroy is refused with the typed error
// before any field is read, like every other model entry point.
TEST(CapiRowsAgreeAndWarmRefit, DestroyedModelHandlesAreRefusedNotDereferenced)
{
    constexpr int n_coords = FittedDimerModel::n_coords;
    constexpr int n_train = FittedDimerModel::n_train;
    FittedDimerModel fixture;
    ASSERT_EQ(fixture.init_status, GPR_SUCCESS);
    ASSERT_EQ(fixture.train_status, GPR_SUCCESS) << gpr_last_error();
    const double* const position = fixture.positions + n_train * n_coords;
    const double* const energy = fixture.energies + n_train;
    const double* const gradient = fixture.gradients + n_train * n_coords;

    gpr_model_t const dead = fixture.model;
    gpr_model_destroy(dead);
    fixture.model = nullptr;

    int verdict = -7;
    double evidence = -7.0;
    EXPECT_EQ(gpr_model_rows_agree_checked(dead, position, n_coords, energy, 1,
                                           gradient, n_coords, 1, n_coords,
                                           GPR_NORM_L2, &verdict, &evidence),
              GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
    EXPECT_NE(std::string(gpr_last_error())
                  .find("gpr_model_rows_agree_checked: model handle is not "
                        "live"),
              std::string::npos)
        << gpr_last_error();
    EXPECT_EQ(verdict, -7);
    EXPECT_DOUBLE_EQ(evidence, -7.0);

    EXPECT_EQ(
        gpr_model_train_warm_checked(
            dead, fixture.positions, n_train * n_coords, fixture.energies,
            n_train, fixture.gradients, n_train * n_coords, n_train, n_coords),
        GPR_ERR_NULL_HANDLE);
    EXPECT_EQ(gpr_last_status(), GPR_ERR_NULL_HANDLE);
    EXPECT_NE(std::string(gpr_last_error())
                  .find("gpr_model_train_warm_checked: model handle is not "
                        "live"),
              std::string::npos)
        << gpr_last_error();

    // The handle is judged before the buffers: a dead or NULL model with a
    // short buffer is a handle error, not an extent error.
    for (gpr_model_t const handle: {dead, gpr_model_t{nullptr}}) {
        EXPECT_EQ(gpr_model_rows_agree_checked(
                      handle, position, n_coords - 1, energy, 1, gradient,
                      n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
                  GPR_ERR_NULL_HANDLE);
        EXPECT_EQ(gpr_model_train_warm_checked(
                      handle, fixture.positions, n_train * n_coords - 1,
                      fixture.energies, n_train, fixture.gradients,
                      n_train * n_coords, n_train, n_coords),
                  GPR_ERR_NULL_HANDLE);
    }
    EXPECT_EQ(verdict, -7);
    EXPECT_DOUBLE_EQ(evidence, -7.0);

    // A live model is unaffected.
    FittedDimerModel live;
    ASSERT_EQ(live.train_status, GPR_SUCCESS) << gpr_last_error();
    ASSERT_EQ(
        gpr_model_rows_agree_checked(
            live.model, live.positions + n_train * n_coords, n_coords,
            live.energies + n_train, 1, live.gradients + n_train * n_coords,
            n_coords, 1, n_coords, GPR_NORM_L2, &verdict, &evidence),
        GPR_SUCCESS)
        << gpr_last_error();
    EXPECT_EQ(verdict, GPR_ROWS_CONSISTENT);
    ASSERT_EQ(
        gpr_model_train_warm_checked(
            live.model, live.positions, n_train * n_coords, live.energies,
            n_train, live.gradients, n_train * n_coords, n_train, n_coords),
        GPR_SUCCESS)
        << gpr_last_error();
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
// native kernel is the one the report's floor and eps_K describe.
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
        x[3] = 1.0 + 0.15 * i;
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
