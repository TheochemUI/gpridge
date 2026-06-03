// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/neb/OCINEBController.h"
#include "../../../gpr/ml/TrustRadius.h"
#include "../../../gpr/potentials/AnalyticalPotentials.h"

namespace {

// Muller-Brown oracle
auto mb_oracle = [](const Eigen::VectorXd& x)
    -> std::pair<double, Eigen::VectorXd> {
    std::vector<double> xy = {x(0), x(1)};
    auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xy);
    return {e, Eigen::Map<Eigen::VectorXd>(g.data(), 2)};
};

gpr::Observation makeRows(int n_rows, int dim)
{
    gpr::Observation obs;
    obs.R.resize(n_rows, dim);
    obs.E.resize(n_rows, 1);
    obs.G.resize(n_rows, dim);
    for (int i = 0; i < n_rows; ++i) {
        obs.R.row(i).setConstant(static_cast<double>(i));
        obs.E(i, 0) = static_cast<double>(i);
        obs.G.row(i).setConstant(-static_cast<double>(i));
    }
    return obs;
}

gpr::InputParameters makeTwoAtomGPParams()
{
    gpr::InputParameters params;
    params.gp_sigma2.value = 1e-5;
    params.jitter_sigma2.value = 1e-4;
    params.sigma2.value = 1e-7;
    params.magnSigma2.value = 0.0;
    params.constSigma2.value = 0.0;
    params.prior_mu.value = 0;
    params.prior_nu.value = 20;
    params.prior_s2.value = 1;
    params.optimization_alg.value = "SCG_opt";
    params.max_iter.value = 1;
    params.tolerance_func.value = 1e-3;
    params.tolerance_sol.value = 1e-3;
    params.lambda_limit.value = 1e16;
    params.lambda.value = 100.0;
    params.check_derivative.value = "false";
    params.es_dist_metric.value = DistanceMetricType::EMD;
    params.fps_metric.value = DistanceMetricType::EMD;
    params.fps_history.value = 5;
    return params;
}

gpr::AtomsConfiguration makeTwoAtomGPConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(MOVING_ATOM);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    for (gpr::Index_t i = 0; i < n_atoms; ++i)
        gpr::coord::set(cfg.atoms_mov.positions, 0, i,
                        gpr::coord::at(cfg.positions, i));
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

TEST(GPNEBTest, StandardNEB)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::Standard;
    config.max_outer_iter = 20;
    config.conv_tol = 1.0;  // loose convergence for speed
    config.spring_constant = 0.5;
    config.inner_step_size = 0.001;
    config.climbing_image = false;
    config.verbose = false;

    auto result = gpr::neb::gpNEB(mb_oracle, min1, min2, 5, config);

    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_GT(result.outer_iterations, 0);
    EXPECT_TRUE(std::isfinite(result.barrier_energy));
    EXPECT_FALSE(result.max_force_history.empty());
}

TEST(GPNEBTest, OIEMode)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    gpr::neb::GPNEBConfig config;
    config.mode = gpr::neb::NEBMode::OIE;
    config.max_outer_iter = 10;
    config.conv_tol = 1.0;
    config.spring_constant = 0.5;
    config.inner_step_size = 0.001;
    config.evals_per_iter = 1;
    config.acquisition = gpr::neb::AcquisitionType::MaxForce;
    config.climbing_image = false;
    config.verbose = false;

    auto result = gpr::neb::gpNEB(mb_oracle, min1, min2, 5, config);

    // OIE should use fewer oracle calls than standard
    EXPECT_GT(result.oracle_calls, 0);
    EXPECT_TRUE(std::isfinite(result.barrier_energy));
}

TEST(GPNEBTest, OIEDoesNotPreEvaluateAllIntermediates)
{
    Eigen::VectorXd initial(2), final_state(2);
    initial << -1.0, 0.0;
    final_state << 1.0, 0.0;

    int oracle_calls = 0;
    auto recording_oracle = [&oracle_calls](const Eigen::VectorXd& x)
        -> std::pair<double, Eigen::VectorXd> {
        ++oracle_calls;
        const double energy = x.squaredNorm();
        Eigen::VectorXd gradient = 2.0 * x;
        return {energy, gradient};
    };

    gpr::neb::GPNEBConfig cfg;
    cfg.mode = gpr::neb::NEBMode::OIE;
    cfg.max_outer_iter = 1;
    cfg.conv_tol = -1.0;
    cfg.inner_step_size = 0.0;
    cfg.evals_per_iter = 1;
    cfg.acquisition = gpr::neb::AcquisitionType::MaxForce;
    cfg.climbing_image = false;
    cfg.verbose = false;

    const int n_intermediate = 3;
    auto result = gpr::neb::gpNEB(recording_oracle, initial, final_state,
                                  n_intermediate, cfg);

    EXPECT_EQ(result.oracle_calls, 2 + cfg.evals_per_iter);
    EXPECT_EQ(oracle_calls, result.oracle_calls);
}

TEST(GPNEBTest, ImspeRefitSkipRequiresSmallRelativeGainAndLiveFit)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.acquisition = gpr::neb::AcquisitionType::IMSPE;
    cfg.imspe_refit_skip_relative_tol = 0.05;

    EXPECT_NEAR(gpr::neb::detail::imspeRelativeGain(0.2, 10.0), 0.02,
                1e-15);
    EXPECT_TRUE(gpr::neb::detail::shouldUseFixedThetaRefreshFromImspe(
        cfg, gpr::neb::AcquisitionType::IMSPE, 0.2, 10.0,
        /*reinit_hyperparams=*/false, /*frozen_sweep=*/false,
        /*rejected_proposal=*/false, /*oracle_updates_current_path=*/true));
    EXPECT_FALSE(gpr::neb::detail::shouldUseFixedThetaRefreshFromImspe(
        cfg, gpr::neb::AcquisitionType::IMSPE, 1.0, 10.0,
        /*reinit_hyperparams=*/false, /*frozen_sweep=*/false,
        /*rejected_proposal=*/false, /*oracle_updates_current_path=*/true));
    EXPECT_FALSE(gpr::neb::detail::shouldUseFixedThetaRefreshFromImspe(
        cfg, gpr::neb::AcquisitionType::IMSPE, 0.2, 10.0,
        /*reinit_hyperparams=*/true, /*frozen_sweep=*/false,
        /*rejected_proposal=*/false, /*oracle_updates_current_path=*/true));
    EXPECT_FALSE(gpr::neb::detail::shouldUseFixedThetaRefreshFromImspe(
        cfg, gpr::neb::AcquisitionType::IMSPE, 0.2, 10.0,
        /*reinit_hyperparams=*/false, /*frozen_sweep=*/true,
        /*rejected_proposal=*/false, /*oracle_updates_current_path=*/true));
    EXPECT_FALSE(gpr::neb::detail::shouldUseFixedThetaRefreshFromImspe(
        cfg, gpr::neb::AcquisitionType::IMSPE, 0.2, 10.0,
        /*reinit_hyperparams=*/false, /*frozen_sweep=*/false,
        /*rejected_proposal=*/true, /*oracle_updates_current_path=*/true));
    EXPECT_FALSE(gpr::neb::detail::shouldUseFixedThetaRefreshFromImspe(
        cfg, gpr::neb::AcquisitionType::UCB, 0.2, 10.0,
        /*reinit_hyperparams=*/false, /*frozen_sweep=*/false,
        /*rejected_proposal=*/false, /*oracle_updates_current_path=*/true));
    EXPECT_FALSE(gpr::neb::detail::shouldUseFixedThetaRefreshFromImspe(
        cfg, gpr::neb::AcquisitionType::IMSPE, 0.2, 0.0,
        /*reinit_hyperparams=*/false, /*frozen_sweep=*/false,
        /*rejected_proposal=*/false, /*oracle_updates_current_path=*/true));
}

TEST(GPNEBTest, ActiveLearningSessionAppendsTrainingRows)
{
    gpr::neb::ActiveLearningSession session;
    Eigen::VectorXd pos0(2);
    Eigen::VectorXd grad0(2);
    Eigen::VectorXd pos1(2);
    Eigen::VectorXd grad1(2);
    pos0 << -1.0, 0.25;
    grad0 << 0.5, -0.75;
    pos1 << 1.5, -0.5;
    grad1 << -0.25, 0.125;

    session.appendObservation(pos0, -2.0, grad0);
    session.appendObservation(pos1, -1.5, grad1);

    ASSERT_EQ(session.training_obs.R.rows(), 2);
    ASSERT_EQ(session.training_obs.R.cols(), 2);
    ASSERT_EQ(session.training_obs.E.rows(), 2);
    ASSERT_EQ(session.training_obs.E.cols(), 1);
    ASSERT_EQ(session.training_obs.G.rows(), 2);
    ASSERT_EQ(session.training_obs.G.cols(), 2);

    EXPECT_TRUE(session.training_obs.R.row(0).transpose().isApprox(pos0));
    EXPECT_TRUE(session.training_obs.R.row(1).transpose().isApprox(pos1));
    EXPECT_DOUBLE_EQ(session.training_obs.E(0, 0), -2.0);
    EXPECT_DOUBLE_EQ(session.training_obs.E(1, 0), -1.5);
    EXPECT_TRUE(session.training_obs.G.row(0).transpose().isApprox(grad0));
    EXPECT_TRUE(session.training_obs.G.row(1).transpose().isApprox(grad1));
}

TEST(GPNEBTest, InitializePerImageReusesSessionSetup)
{
    gpr::neb::ActiveLearningSession session;
    int setup_calls = 0;
    session.gp_setup = [&setup_calls](gpr::InputParameters& params,
                                      gpr::AtomsConfiguration& atoms_config) {
        ++setup_calls;
        params = makeTwoAtomGPParams();
        atoms_config = makeTwoAtomGPConfig();
    };

    session.initializePerImage(4);

    EXPECT_EQ(setup_calls, 1);
    ASSERT_EQ(session.image_models.size(), 4U);
    for (const auto& model: session.image_models) {
        EXPECT_NE(model.gp(), nullptr);
    }

    session.initializePerImage(4);
    EXPECT_EQ(setup_calls, 1);
}

TEST(GPNEBTest, GpOieFourteenImageSessionClonesHssvdConfigPerImage)
{
    gpr::neb::ActiveLearningSession session;
    session.gp_setup = [](gpr::InputParameters& params,
                          gpr::AtomsConfiguration& atoms_config) {
        params = makeTwoAtomGPParams();
        atoms_config = makeTwoAtomGPConfig();
    };

    gpr::EigenMatrix initial_path(14, 6);
    const Eigen::RowVectorXd reactant =
        makeTwoAtomGPConfig().positions.row(0);
    Eigen::RowVectorXd product = reactant;
    product(2) += 0.2;
    product(5) -= 0.2;
    for (Eigen::Index i = 0; i < initial_path.rows(); ++i) {
        const double t = static_cast<double>(i) /
                         static_cast<double>(initial_path.rows() - 1);
        initial_path.row(i) = (1.0 - t) * reactant + t * product;
    }

    auto harmonic_oracle = [](const Eigen::VectorXd& x)
        -> std::pair<double, Eigen::VectorXd> {
        return {0.5 * x.squaredNorm(), x};
    };

    gpr::neb::GPNEBConfig cfg;
    cfg.mode = gpr::neb::NEBMode::GP_OIE;
    cfg.has_initial_path = true;
    cfg.initial_path = initial_path;
    cfg.use_idpp = false;
    cfg.max_outer_iter = 0;
    cfg.climbing_image = false;
    cfg.verbose = false;
    cfg.gp_setup = session.gp_setup;
    cfg.hyperparameter_mode =
        gpr::HyperparameterOptimizationMode::MAP_LBFGS;
    cfg.uncertainty_mode = gpr::UncertaintyMode::MAP;
    cfg.use_hssvd_solver = true;
    cfg.hssvd_dual_lapack_rrr = true;
    cfg.hssvd_dual_chop_tol = 1.0e-5;
    cfg.hssvd_local_active_set_size = 7;
    cfg.hssvd_local_posterior_active_set_size = 11;
    cfg.disable_output_normalization = true;

    const Eigen::VectorXd initial = initial_path.row(0).transpose();
    const Eigen::VectorXd final_state =
        initial_path.row(initial_path.rows() - 1).transpose();
    (void)gpr::neb::gpNEB(harmonic_oracle, initial, final_state,
                          /*n_images=*/12, cfg, &session);

    ASSERT_EQ(session.image_models.size(), 14U);
    EXPECT_TRUE(session.gp.getHssvdBackend());
    EXPECT_TRUE(session.gp.getHssvdDualLapackRrr());
    EXPECT_DOUBLE_EQ(session.gp.getHssvdDualChopTolerance(), 1.0e-5);
    EXPECT_EQ(session.gp.getHssvdLocalActiveSetSize(), 7);
    EXPECT_EQ(session.gp.getHssvdLocalPosteriorActiveSetSize(), 11);
    EXPECT_TRUE(session.gp.getDisableOutputNormalization());
    EXPECT_EQ(session.gp.getHyperparameterOptimizationMode(),
              gpr::HyperparameterOptimizationMode::MAP_LBFGS);

    for (const auto& model: session.image_models) {
        ASSERT_NE(model.gp(), nullptr);
        EXPECT_TRUE(model.gp()->getHssvdBackend());
        EXPECT_TRUE(model.gp()->getHssvdDualLapackRrr());
        EXPECT_DOUBLE_EQ(model.gp()->getHssvdDualChopTolerance(), 1.0e-5);
        EXPECT_EQ(model.gp()->getHssvdLocalActiveSetSize(), 7);
        EXPECT_EQ(model.gp()->getHssvdLocalPosteriorActiveSetSize(), 11);
        EXPECT_TRUE(model.gp()->getDisableOutputNormalization());
        EXPECT_EQ(model.gp()->getHyperparameterOptimizationMode(),
                  gpr::HyperparameterOptimizationMode::MAP_LBFGS);
    }
}

TEST(GPNEBTest, ActiveLearningSessionDropsDuplicateGlobalRows)
{
    gpr::neb::ActiveLearningSession session;
    Eigen::VectorXd pos(2);
    Eigen::VectorXd grad0(2);
    Eigen::VectorXd grad1(2);
    pos << 0.25, -0.5;
    grad0 << 1.5, -2.0;
    grad1 << 9.0, 10.0;

    session.appendObservation(pos, 3.0, grad0);
    session.appendObservation(pos, 4.0, grad1);

    ASSERT_EQ(session.training_obs.R.rows(), 1);
    EXPECT_DOUBLE_EQ(session.training_obs.E(0, 0), 3.0);
    EXPECT_TRUE(session.training_obs.G.row(0).transpose().isApprox(grad0));
}

TEST(GPNEBTest, ActiveLearningSessionReusesGlobalDuplicateForImageRows)
{
    gpr::neb::ActiveLearningSession session;
    session.image_models.resize(4);

    Eigen::VectorXd pos(2);
    Eigen::VectorXd grad(2);
    pos << 0.25, -0.5;
    grad << 1.5, -2.0;

    session.appendObservation(1, pos, 3.0, grad);
    session.appendObservation(2, pos, 3.0, grad);

    ASSERT_EQ(session.training_obs.R.rows(), 1);
    ASSERT_EQ(session.image_models[1].observations().R.rows(), 1);
    ASSERT_EQ(session.image_models[2].observations().R.rows(), 1);
    ASSERT_EQ(session.image_models[2].selectedIndices().size(), 1U);
    EXPECT_EQ(session.image_models[2].selectedIndices()[0], 0);
}

TEST(GPNEBTest, ActiveLearningSessionAppendsImageLocalRows)
{
    gpr::neb::ActiveLearningSession session;
    session.image_models.resize(4);

    Eigen::VectorXd pos(2);
    Eigen::VectorXd grad(2);
    pos << 0.25, -0.5;
    grad << 1.5, -2.0;

    session.appendObservation(2, pos, 3.0, grad);

    ASSERT_EQ(session.training_obs.R.rows(), 1);
    ASSERT_EQ(session.image_models[2].observations().R.rows(), 1);
    EXPECT_EQ(session.image_models[0].observations().R.rows(), 0);
    EXPECT_EQ(session.image_models[1].observations().R.rows(), 0);
    EXPECT_EQ(session.image_models[3].observations().R.rows(), 0);

    session.appendObservation(99, pos, 4.0, grad);

    EXPECT_EQ(session.training_obs.R.rows(), 1);
    EXPECT_EQ(session.image_models[2].observations().R.rows(), 1);

    Eigen::VectorXd pos_far(2);
    pos_far << 0.75, -0.5;
    session.appendObservation(99, pos_far, 4.0, grad);

    EXPECT_EQ(session.training_obs.R.rows(), 2);
    EXPECT_EQ(session.image_models[2].observations().R.rows(), 1);
}

TEST(GPNEBTest, ImageModelMaterializationFollowsRevisionAndTheta)
{
    gpr::neb::ActiveLearningSession::ImageModel model;
    model.replaceNeighborhood(makeRows(2, 2), std::vector<int>{0, 1});

    Eigen::VectorXd theta0(2);
    theta0 << 1.0, 2.0;
    Eigen::VectorXd theta1(2);
    theta1 << 1.0, 3.0;

    EXPECT_FALSE(model.materializedFor(theta0));

    model.recordMaterialized(theta0);

    EXPECT_TRUE(model.materializedFor(theta0));
    EXPECT_FALSE(model.materializedFor(theta1));

    Eigen::VectorXd pos(2);
    Eigen::VectorXd grad(2);
    pos << 0.25, -0.5;
    grad << 1.5, -2.0;
    model.appendObservation(pos, 3.0, grad, 2);

    EXPECT_FALSE(model.materializedFor(theta0));
    EXPECT_EQ(model.observations().E.rows(), 3);
    ASSERT_EQ(model.selectedIndices().size(), 3U);
    EXPECT_EQ(model.selectedIndices()[2], 2);
}

TEST(GPNEBTest, NeighborhoodRowsMakeImageLocalUsable)
{
    gpr::neb::ActiveLearningSession::ImageModel model;
    model.replaceNeighborhood(makeRows(10, 2),
                              std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    EXPECT_EQ(model.directObservationCount(), 0);
    EXPECT_TRUE(model.hasEnoughRows(3));
    EXPECT_FALSE(model.hasEnoughDirectRows(3));

    Eigen::VectorXd pos(2);
    Eigen::VectorXd pos1(2);
    Eigen::VectorXd pos2(2);
    Eigen::VectorXd grad(2);
    pos << 0.25, -0.5;
    pos1 << 0.35, -0.5;
    pos2 << 0.45, -0.5;
    grad << 1.5, -2.0;
    model.appendObservation(pos, 3.0, grad, 10);
    model.appendObservation(pos1, 4.0, grad, 11);

    EXPECT_EQ(model.directObservationCount(), 2);
    EXPECT_FALSE(model.hasEnoughDirectRows(3));

    model.appendObservation(pos2, 5.0, grad, 12);

    EXPECT_EQ(model.directObservationCount(), 3);
    EXPECT_TRUE(model.hasEnoughDirectRows(3));
}

TEST(GPNEBTest, SessionImagePredictionEligibilityUsesNeighborhoodRows)
{
    gpr::neb::ActiveLearningSession session;
    session.image_models.resize(4);
    session.min_per_image_n_train = 3;
    session.image_models[2].setGP(
        std::make_unique<gpr::GaussianProcessRegression>());
    session.image_models[2].replaceNeighborhood(
        makeRows(10, 2), std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});

    EXPECT_TRUE(session.imageModelEligibleForPrediction(2));

    Eigen::VectorXd grad(2);
    grad << 1.5, -2.0;
    for (int i = 0; i < 3; ++i) {
        Eigen::VectorXd pos(2);
        pos << 0.25 + 0.1 * static_cast<double>(i), -0.5;
        session.image_models[2].appendObservation(pos, 3.0 + i, grad,
                                                  10 + i);
    }

    EXPECT_TRUE(session.imageModelEligibleForPrediction(2));
}

TEST(GPNEBTest, DuplicateDirectRowsDoNotMakeImageLocalEligible)
{
    gpr::neb::ActiveLearningSession::ImageModel model;

    Eigen::VectorXd pos(2);
    Eigen::VectorXd grad(2);
    pos << 0.25, -0.5;
    grad << 1.5, -2.0;

    model.appendObservation(pos, 3.0, grad, 10);
    model.appendObservation(pos, 4.0, grad, 11);
    model.appendObservation(pos, 5.0, grad, 12);

    EXPECT_EQ(model.observations().E.rows(), 1);
    EXPECT_EQ(model.directObservationCount(), 1);
    EXPECT_FALSE(model.hasEnoughDirectRows(3));
}

TEST(GPNEBTest, AdaptiveBaselineActivatesClimbingImage)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.climbing_image = true;
    cfg.phase1_min_iter = 10;
    cfg.ci_activation_factor = 0.2;

    // F0 = 5.0 -> threshold 0.2 * 5.0 = 1.0; true force 0.9 is below it.
    EXPECT_TRUE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.01));
}

TEST(GPNEBTest, AdaptiveActivationRejectsUnrelaxedAndInactiveCases)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.climbing_image = true;
    cfg.phase1_min_iter = 10;
    cfg.ci_activation_factor = 0.2;

    // Before phase1_min_iter.
    EXPECT_FALSE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, false, 9, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.01));
    // True force at/above the adaptive threshold (0.2 * 5.0 = 1.0).
    EXPECT_FALSE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, false, 10, /*true_force=*/1.0, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.01));
    EXPECT_FALSE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, false, 10, /*true_force=*/4.3, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.01));
    // F0 not yet established (no true force measured).
    EXPECT_FALSE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/0.0,
        /*ci_candidate_variance=*/0.01));
    // High candidate variance is handled by shouldEvaluateClimbingImageCandidate,
    // not by the activation predicate.
    EXPECT_TRUE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.08));
    // Climbing image already active.
    EXPECT_FALSE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, true, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.01));

    cfg.climbing_image = false;
    EXPECT_FALSE(gpr::neb::detail::shouldActivateClimbingImage(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.01));
}

TEST(GPNEBTest, AdaptiveActivationPrioritizesUntrustedCiCandidate)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.climbing_image = true;
    cfg.phase1_min_iter = 10;
    cfg.ci_activation_factor = 0.2;
    cfg.unc_convergence = 0.05;

    EXPECT_TRUE(gpr::neb::detail::shouldEvaluateClimbingImageCandidate(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.08, std::nullopt));

    EXPECT_FALSE(gpr::neb::detail::shouldEvaluateClimbingImageCandidate(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.01, std::nullopt));

    EXPECT_FALSE(gpr::neb::detail::shouldEvaluateClimbingImageCandidate(
        cfg, false, 10, /*true_force=*/1.4, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.08, std::nullopt));

    EXPECT_FALSE(gpr::neb::detail::shouldEvaluateClimbingImageCandidate(
        cfg, true, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.08, std::nullopt));
}

TEST(GPNEBTest, EffectivePosteriorVarianceThresholdScalesWithSignalVariance)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.unc_convergence = 0.05;

    EXPECT_DOUBLE_EQ(gpr::neb::detail::effectivePosteriorVarianceThreshold(
                         cfg, std::nullopt),
                     0.05);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::effectivePosteriorVarianceThreshold(
                         cfg, std::optional<double>{1.0}),
                     0.05);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::effectivePosteriorVarianceThreshold(
                         cfg, std::optional<double>{200.0}),
                     10.0);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::effectivePosteriorVarianceThreshold(
                         cfg, std::optional<double>{0.0}),
                     0.05);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::effectivePosteriorVarianceThreshold(
                         cfg, std::optional<double>{
                                  std::numeric_limits<double>::quiet_NaN()}),
                     0.05);
}

TEST(GPNEBTest, CiCandidateVarianceUsesEffectiveSignalScale)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.climbing_image = true;
    cfg.phase1_min_iter = 10;
    cfg.ci_activation_factor = 0.2;
    cfg.unc_convergence = 0.05;

    EXPECT_FALSE(gpr::neb::detail::shouldEvaluateClimbingImageCandidate(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/0.08, std::optional<double>{200.0}));
    EXPECT_TRUE(gpr::neb::detail::shouldEvaluateClimbingImageCandidate(
        cfg, false, 10, /*true_force=*/0.9, /*f0=*/5.0,
        /*ci_candidate_variance=*/12.0, std::optional<double>{200.0}));
}

TEST(GPNEBTest, InitialForceBaselineDoesNotGrowOnLaterExcursions)
{
    EXPECT_DOUBLE_EQ(gpr::neb::detail::updateInitialForceBaseline(
                         /*current_baseline=*/0.0, /*oracle_force=*/15.0,
                         /*ci_active=*/false),
                     15.0);

    EXPECT_DOUBLE_EQ(gpr::neb::detail::updateInitialForceBaseline(
                         /*current_baseline=*/15.0, /*oracle_force=*/728.0,
                         /*ci_active=*/false),
                     15.0);

    EXPECT_DOUBLE_EQ(gpr::neb::detail::updateInitialForceBaseline(
                         /*current_baseline=*/15.0, /*oracle_force=*/1.0,
                         /*ci_active=*/true),
                     15.0);

    EXPECT_DOUBLE_EQ(gpr::neb::detail::updateInitialForceBaseline(
                         /*current_baseline=*/15.0,
                         /*oracle_force=*/
                         std::numeric_limits<double>::quiet_NaN(),
                         /*ci_active=*/false),
                     15.0);
}

TEST(GPNEBTest, GpMinTrapDecisionRequiresGpFixedPointAndOracleMismatch)
{
    EXPECT_TRUE(gpr::neb::detail::shouldFlagGpMinTrap(
        /*max_gp_force=*/0.01, /*oracle_force=*/0.2, /*conv_tol=*/0.05,
        /*inner_conv_tol=*/0.05));

    EXPECT_FALSE(gpr::neb::detail::shouldFlagGpMinTrap(
        /*max_gp_force=*/0.08, /*oracle_force=*/0.2, /*conv_tol=*/0.05,
        /*inner_conv_tol=*/0.05));
    EXPECT_FALSE(gpr::neb::detail::shouldFlagGpMinTrap(
        /*max_gp_force=*/0.01, /*oracle_force=*/0.04, /*conv_tol=*/0.05,
        /*inner_conv_tol=*/0.05));
    EXPECT_FALSE(gpr::neb::detail::shouldFlagGpMinTrap(
        /*max_gp_force=*/std::numeric_limits<double>::quiet_NaN(),
        /*oracle_force=*/0.2, /*conv_tol=*/0.05, /*inner_conv_tol=*/0.05));
    EXPECT_FALSE(gpr::neb::detail::shouldFlagGpMinTrap(
        /*max_gp_force=*/0.01, /*oracle_force=*/0.2, /*conv_tol=*/0.05,
        /*inner_conv_tol=*/0.0));
}

TEST(GPNEBTest, OieGpInnerToleranceLoosensFarFromConvergence)
{
    gpr::neb::GPNEBConfig cfg;
    cfg.conv_tol = 0.05;
    cfg.inner_conv_tol = 0.05;
    cfg.gp_tol_divisor = 3.0;

    EXPECT_DOUBLE_EQ(gpr::neb::detail::oieGpInnerTolerance(
                         cfg, std::numeric_limits<double>::infinity()),
                     0.05);
    EXPECT_NEAR(gpr::neb::detail::oieGpInnerTolerance(cfg, 5.0), 2.5,
                1e-12);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::oieGpInnerTolerance(cfg, 0.05),
                     0.05);
}

TEST(GPNEBTest, PosteriorVarianceToleranceRequiresFinitePositiveVariance)
{
    EXPECT_TRUE(gpr::neb::detail::posteriorVarianceExceedsTolerance(
        /*max_variance=*/0.06, /*threshold=*/0.05));
    EXPECT_FALSE(gpr::neb::detail::posteriorVarianceExceedsTolerance(
        /*max_variance=*/0.05, /*threshold=*/0.05));
    EXPECT_FALSE(gpr::neb::detail::posteriorVarianceExceedsTolerance(
        /*max_variance=*/std::numeric_limits<double>::quiet_NaN(),
        /*threshold=*/0.05));
    EXPECT_FALSE(gpr::neb::detail::posteriorVarianceExceedsTolerance(
        /*max_variance=*/0.06, /*threshold=*/0.0));

    EXPECT_TRUE(gpr::neb::detail::posteriorVarianceConverged(
        /*max_variance=*/0.04, /*threshold=*/0.05));
    EXPECT_FALSE(gpr::neb::detail::posteriorVarianceConverged(
        /*max_variance=*/0.06, /*threshold=*/0.05));
}

TEST(GPNEBTest, AcquisitionSkipsObservedBestCandidate)
{
    std::vector<double> scores = {
        -std::numeric_limits<double>::infinity(), 10.0, 7.0, 3.0};
    std::vector<char> eligible = {0, 1, 1, 1};
    std::vector<Eigen::VectorXd> positions(4);
    for (int i = 1; i <= 3; ++i) {
        positions[i].resize(1);
        positions[i] << static_cast<double>(i);
    }
    gpr::Observation observed;
    observed.R.resize(1, 1);
    observed.E.resize(1, 1);
    observed.G.resize(1, 1);
    observed.R << 1.0;
    observed.E << 0.0;
    observed.G << 0.0;

    EXPECT_EQ(gpr::neb::detail::selectUnobservedAcquisitionIndex(
                  scores, eligible, positions, observed, /*current_idx=*/1),
              2);
}

TEST(GPNEBTest, AcquisitionKeepsObservedCandidateWhenAllEligibleObserved)
{
    std::vector<double> scores = {
        -std::numeric_limits<double>::infinity(), 10.0, 7.0};
    std::vector<char> eligible = {0, 1, 1};
    std::vector<Eigen::VectorXd> positions(3);
    for (int i = 1; i <= 2; ++i) {
        positions[i].resize(1);
        positions[i] << static_cast<double>(i);
    }
    gpr::Observation observed;
    observed.R.resize(2, 1);
    observed.E.resize(2, 1);
    observed.G.resize(2, 1);
    observed.R << 1.0, 2.0;
    observed.E << 0.0, 0.0;
    observed.G << 0.0, 0.0;

    EXPECT_EQ(gpr::neb::detail::selectUnobservedAcquisitionIndex(
                  scores, eligible, positions, observed, /*current_idx=*/1),
              1);
}

TEST(GPNEBTest, CurrentChainIsObservedOnlyWhenAllInteriorImagesHaveRows)
{
    Eigen::VectorXd initial(1), final_state(1);
    initial << 0.0;
    final_state << 3.0;
    gpr::neb::NEBPath path(initial, final_state, 2);

    gpr::Observation observed;
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(1);
    gpr::neb::detail::appendObservationRow(
        observed, path.image(1).positions, 0.0, gradient);
    EXPECT_FALSE(gpr::neb::detail::allInteriorImagesObserved(path, observed));

    gpr::neb::detail::appendObservationRow(
        observed, path.image(2).positions, 0.0, gradient);
    EXPECT_TRUE(gpr::neb::detail::allInteriorImagesObserved(path, observed));
}

TEST(GPNEBTest,
     RejectedProposalAcquisitionSkipsObservedCurrentProposalPosition)
{
    gpr::Observation training;
    Eigen::VectorXd observed_current(2);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(2);
    observed_current << 1.0, 1.0;
    gpr::neb::detail::appendObservationRow(training, observed_current, 0.0,
                                           gradient);

    Eigen::VectorXd proposed_positions(6);
    proposed_positions << 0.0, 0.0, 1.0, 1.0, 2.0, 2.0;
    const std::vector<double> proposal_scores = {
        -std::numeric_limits<double>::infinity(), 1.0, 10.0, 5.0,
        -std::numeric_limits<double>::infinity()};
    const std::vector<char> eligible = {0, 1, 1, 1, 0};

    const auto target =
        gpr::neb::detail::selectRejectedProposalAcquisitionTarget(
            proposed_positions, /*image_dof=*/2, proposal_scores, eligible,
            training, /*current_idx=*/2);

    ASSERT_TRUE(target);
    EXPECT_EQ(target.image_index, 3);
    Eigen::VectorXd expected(2);
    expected << 2.0, 2.0;
    EXPECT_TRUE(target.positions.isApprox(expected));
}

TEST(GPNEBTest, OieOracleTargetPrefersActiveClimbingImageBeforeVariance)
{
    std::vector<char> evaluated = {1, 0, 0, 0, 1};
    std::vector<double> variances = {0.0, 0.1, 0.2, 10.0, 0.0};
    const gpr::neb::detail::ProposalAcquisitionTarget rejected;

    EXPECT_EQ(gpr::neb::detail::selectOieOracleTarget(
                  /*n_images=*/5, /*frozen_sweep=*/false,
                  /*ci_active=*/true, /*ci_idx=*/2, evaluated, variances,
                  rejected, /*variance_exceeded=*/true,
                  /*max_var_idx=*/3),
              2);
}

TEST(GPNEBTest, OieOracleTargetKeepsRejectedProposalBeforeClimbingImage)
{
    std::vector<char> evaluated = {1, 0, 0, 0, 1};
    std::vector<double> variances = {0.0, 0.1, 0.2, 10.0, 0.0};
    gpr::neb::detail::ProposalAcquisitionTarget rejected;
    rejected.image_index = 1;
    rejected.positions = Eigen::VectorXd::Ones(2);

    EXPECT_EQ(gpr::neb::detail::selectOieOracleTarget(
                  /*n_images=*/5, /*frozen_sweep=*/false,
                  /*ci_active=*/true, /*ci_idx=*/2, evaluated, variances,
                  rejected, /*variance_exceeded=*/true,
                  /*max_var_idx=*/3),
              1);
}

TEST(GPNEBTest, OieOracleTargetFallsBackToVarianceWhenClimbingImageEvaluated)
{
    std::vector<char> evaluated = {1, 0, 1, 0, 1};
    std::vector<double> variances = {0.0, 0.1, 0.2, 10.0, 0.0};
    const gpr::neb::detail::ProposalAcquisitionTarget rejected;

    EXPECT_EQ(gpr::neb::detail::selectOieOracleTarget(
                  /*n_images=*/5, /*frozen_sweep=*/false,
                  /*ci_active=*/true, /*ci_idx=*/2, evaluated, variances,
                  rejected, /*variance_exceeded=*/true,
                  /*max_var_idx=*/3),
              3);
}

TEST(GPNEBTest, OieOracleTargetUsesVarianceWhenNoClimbingImageIsActive)
{
    std::vector<char> evaluated = {1, 0, 0, 0, 1};
    std::vector<double> variances = {0.0, 0.1, 0.2, 10.0, 0.0};
    const gpr::neb::detail::ProposalAcquisitionTarget rejected;

    EXPECT_EQ(gpr::neb::detail::selectOieOracleTarget(
                  /*n_images=*/5, /*frozen_sweep=*/false,
                  /*ci_active=*/false, /*ci_idx=*/2, evaluated, variances,
                  rejected, /*variance_exceeded=*/true,
                  /*max_var_idx=*/3),
              3);
}

TEST(GPNEBTest, OieOracleTargetSweepConfirmsClimbingImageFirst)
{
    std::vector<char> evaluated = {1, 0, 0, 0, 1};
    std::vector<double> variances = {0.0, 0.1, 0.2, 10.0, 0.0};
    const gpr::neb::detail::ProposalAcquisitionTarget rejected;

    EXPECT_EQ(gpr::neb::detail::selectOieOracleTarget(
                  /*n_images=*/5, /*frozen_sweep=*/true,
                  /*ci_active=*/true, /*ci_idx=*/2, evaluated, variances,
                  rejected, /*variance_exceeded=*/true,
                  /*max_var_idx=*/3),
              2);
}

TEST(GPNEBTest, ObservableVarianceUsesEnergyChannel)
{
    gpr::Observation variance;
    variance.E.resize(1, 1);
    variance.G.resize(1, 3);
    variance.E(0, 0) = 0.01;
    variance.G << 0.04, 0.09, 0.16;

    EXPECT_DOUBLE_EQ(gpr::neb::detail::observationEnergyVariance(variance),
                     0.01);
}

TEST(GPNEBTest, ObservableVarianceRejectsInvalidEnergyChannel)
{
    gpr::Observation variance;
    variance.E.resize(1, 1);
    variance.G.resize(1, 4);
    variance.E(0, 0) = std::numeric_limits<double>::quiet_NaN();
    variance.G << 0.04, 0.09, 0.16, 0.25;

    EXPECT_DOUBLE_EQ(gpr::neb::detail::observationEnergyVariance(variance),
                     0.0);
}

TEST(GPNEBTest, ObservableGradientVarianceUsesGradientTrace)
{
    gpr::Observation variance;
    variance.E.resize(1, 1);
    variance.G.resize(1, 3);
    variance.E(0, 0) = 0.01;
    variance.G << 0.04, 0.09, 0.16;

    EXPECT_DOUBLE_EQ(
        gpr::neb::detail::observationGradientVarianceTrace(variance),
        0.29);
}

TEST(GPNEBTest, ObservableGradientVarianceRejectsInvalidComponents)
{
    gpr::Observation variance;
    variance.E.resize(1, 1);
    variance.G.resize(1, 4);
    variance.E(0, 0) = 100.0;
    variance.G << 0.04, std::numeric_limits<double>::quiet_NaN(), -1.0,
        0.09;

    EXPECT_DOUBLE_EQ(
        gpr::neb::detail::observationGradientVarianceTrace(variance),
        0.13);
}

TEST(GPNEBTest, PosteriorVarianceSanitizerRejectsNegativeArtifacts)
{
    EXPECT_DOUBLE_EQ(gpr::neb::detail::sanitizePosteriorVariance(0.12), 0.12);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::sanitizePosteriorVariance(0.0), 0.0);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::sanitizePosteriorVariance(-1e-12), 0.0);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::sanitizePosteriorVariance(-43.0), 0.0);
    EXPECT_DOUBLE_EQ(gpr::neb::detail::sanitizePosteriorVariance(
                         std::numeric_limits<double>::quiet_NaN()),
                     0.0);
}

TEST(GPNEBTest, OuterTrustClipMovesTowardNearestTrainingPoint)
{
    gpr::Observation training;
    training.R.resize(2, 2);
    training.R << 0.0, 0.0, 10.0, 0.0;

    gpr::TrustRadius trust;
    trust.setTrainingData(training.R);

    Eigen::VectorXd positions(2);
    positions << 2.0, 0.0;

    EXPECT_TRUE(gpr::neb::detail::clipImageToOuterTrust(
        positions, training, trust, /*trust_threshold=*/0.5));
    EXPECT_NEAR(positions(0), 0.475, 1e-12);
    EXPECT_NEAR(positions(1), 0.0, 1e-12);
}

TEST(GPNEBTest, OuterTrustClipLeavesTrustedPointUnchanged)
{
    gpr::Observation training;
    training.R.resize(1, 2);
    training.R << 0.0, 0.0;

    gpr::TrustRadius trust;
    trust.setTrainingData(training.R);

    Eigen::VectorXd positions(2);
    positions << 0.2, 0.0;
    const Eigen::VectorXd before = positions;

    EXPECT_FALSE(gpr::neb::detail::clipImageToOuterTrust(
        positions, training, trust, /*trust_threshold=*/0.5));
    EXPECT_TRUE(positions.isApprox(before));
}

TEST(GPNEBTest, PrecisionPoolingIgnoresInvalidLocalPosterior)
{
    Eigen::VectorXd global_grad(2);
    Eigen::VectorXd local_grad(2);
    global_grad << 1.0, -2.0;
    local_grad << 5.0, 6.0;

    double pooled_energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd pooled_grad;

    EXPECT_TRUE(gpr::neb::detail::precisionPoolEnergyGradient(
        /*global_energy=*/3.0, global_grad, /*global_variance=*/0.25,
        /*local_energy=*/std::numeric_limits<double>::quiet_NaN(), local_grad,
        /*local_variance=*/0.01, pooled_energy, pooled_grad));

    EXPECT_DOUBLE_EQ(pooled_energy, 3.0);
    EXPECT_TRUE(pooled_grad.isApprox(global_grad));
}

TEST(GPNEBTest, PrecisionPoolingIgnoresInvalidVariance)
{
    Eigen::VectorXd global_grad(2);
    Eigen::VectorXd local_grad(2);
    global_grad << 1.0, -2.0;
    local_grad << 5.0, 6.0;

    double pooled_energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd pooled_grad;

    EXPECT_TRUE(gpr::neb::detail::precisionPoolEnergyGradient(
        /*global_energy=*/3.0, global_grad, /*global_variance=*/0.25,
        /*local_energy=*/9.0, local_grad,
        /*local_variance=*/std::numeric_limits<double>::quiet_NaN(),
        pooled_energy, pooled_grad));

    EXPECT_DOUBLE_EQ(pooled_energy, 3.0);
    EXPECT_TRUE(pooled_grad.isApprox(global_grad));

    double pooled_variance = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(gpr::neb::detail::precisionPoolVariance(
        /*global_variance=*/0.25,
        /*local_variance=*/std::numeric_limits<double>::quiet_NaN(),
        pooled_variance));
    EXPECT_DOUBLE_EQ(pooled_variance, 0.25);
}

TEST(OCINEBControllerTest, HandoffBurstRequiresStableClimbingImage)
{
    gpr::neb::OCINEBConfig cfg;
    cfg.use_mmf = true;
    cfg.force_tolerance = 0.05;
    cfg.trigger_force = 0.5;
    cfg.trigger_factor = 3.0;
    cfg.ci_stability_count = 1;

    gpr::neb::OCINEBController controller(cfg);
    controller.initBaseline(10.0);
    controller.updateStability(4);
    EXPECT_FALSE(controller.shouldTrigger(4.0, true, 4, 16));

    controller.updateStability(4);
    EXPECT_TRUE(controller.shouldTrigger(4.0, true, 4, 16));
}

TEST(OCINEBControllerTest, RecoveryAcceptsOnlyForceImprovingBurst)
{
    EXPECT_TRUE(gpr::neb::detail::shouldAcceptMmfRecovery(
        /*pre_force=*/0.8, /*recovery_force=*/0.4,
        /*recovery_displacement=*/0.2, /*max_displacement=*/-1.0,
        /*acceptance_force_threshold=*/-1.0));

    EXPECT_FALSE(gpr::neb::detail::shouldAcceptMmfRecovery(
        /*pre_force=*/0.8, /*recovery_force=*/6.4,
        /*recovery_displacement=*/0.2, /*max_displacement=*/-1.0,
        /*acceptance_force_threshold=*/-1.0));

    EXPECT_FALSE(gpr::neb::detail::shouldAcceptMmfRecovery(
        /*pre_force=*/0.8, /*recovery_force=*/0.4,
        /*recovery_displacement=*/0.7, /*max_displacement=*/0.5,
        /*acceptance_force_threshold=*/-1.0));

    EXPECT_FALSE(gpr::neb::detail::shouldAcceptMmfRecovery(
        /*pre_force=*/227.098, /*recovery_force=*/226.86,
        /*recovery_displacement=*/0.006,
        /*max_displacement=*/0.5,
        /*acceptance_force_threshold=*/13.9597));
}

TEST(OCINEBControllerTest, DefaultMmfBudgetMatchesOciNebInternalConstant)
{
    gpr::neb::OCINEBConfig cfg;

    EXPECT_EQ(cfg.max_steps, 1000);
    EXPECT_EQ(cfg.dimer_max_phases, 1000);
    EXPECT_EQ(cfg.dimer_max_rot_iter, 10);
}

// Verifies that the OIE loop consumes a caller-supplied VarianceEstimator
// instead of the 1.0 placeholder. Stub variance is a spike at the middle
// image; under MaxVariance the first acquisition call should hit that image.
TEST(GPNEBTest, OIEUsesVarianceEstimator)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    const int n_intermediate = 3;
    const int target_idx = 1;  // middle intermediate image

    std::vector<Eigen::VectorXd> oracle_positions;
    auto recording_oracle = [&oracle_positions](const Eigen::VectorXd& x)
        -> std::pair<double, Eigen::VectorXd> {
        oracle_positions.push_back(x);
        std::vector<double> xy = {x(0), x(1)};
        auto [e, g] = gpr::potentials::muller_brown_energy_gradient(xy);
        return {e, Eigen::Map<Eigen::VectorXd>(g.data(), 2)};
    };

    auto stub_variance = [&](const Eigen::VectorXd& x) -> double {
        const double t =
            static_cast<double>(target_idx + 1) / (n_intermediate + 1);
        Eigen::VectorXd target = min1 + t * (min2 - min1);
        return (x - target).norm() < 1e-6 ? 10.0 : 0.0;
    };

    gpr::neb::GPNEBConfig cfg;
    cfg.mode = gpr::neb::NEBMode::OIE;
    cfg.max_outer_iter = 1;        // only need the first OIE pick
    cfg.conv_tol = -1.0;
    cfg.evals_per_iter = 1;
    cfg.inner_step_size = 0.0;
    cfg.acquisition = gpr::neb::AcquisitionType::MaxVariance;
    cfg.climbing_image = false;
    cfg.verbose = false;
    cfg.variance_estimator = stub_variance;

    auto result = gpr::neb::gpNEB(recording_oracle, min1, min2,
                                  n_intermediate, cfg);
    (void)result;

    ASSERT_EQ(static_cast<int>(oracle_positions.size()), 3);

    const Eigen::VectorXd& picked = oracle_positions[2];
    double target_dist = std::numeric_limits<double>::infinity();
    double best_other_dist = std::numeric_limits<double>::infinity();
    for (int idx = 0; idx < n_intermediate; ++idx) {
        const double ti = static_cast<double>(idx + 1) /
                          static_cast<double>(n_intermediate + 1);
        Eigen::VectorXd pos_i = min1 + ti * (min2 - min1);
        const double di = (picked - pos_i).norm();
        if (idx == target_idx) {
            target_dist = di;
        } else {
            best_other_dist = std::min(best_other_dist, di);
        }
    }
    EXPECT_LT(target_dist, best_other_dist)
        << "MaxVariance picked an image other than target " << target_idx
        << "; picked_pos=" << picked.transpose()
        << " target_dist=" << target_dist
        << " best_other_dist=" << best_other_dist;
}

TEST(GPNEBTest, OracleCallsOIELessThanStandard)
{
    Eigen::VectorXd min1(2), min2(2);
    min1 << gpr::potentials::MULLER_BROWN_MINIMA[0][0],
            gpr::potentials::MULLER_BROWN_MINIMA[0][1];
    min2 << gpr::potentials::MULLER_BROWN_MINIMA[1][0],
            gpr::potentials::MULLER_BROWN_MINIMA[1][1];

    int n_imgs = 5;
    int n_outer = 10;

    // Standard: evaluates all 5 intermediate images per iteration
    gpr::neb::GPNEBConfig cfg_std;
    cfg_std.mode = gpr::neb::NEBMode::Standard;
    cfg_std.max_outer_iter = n_outer;
    cfg_std.conv_tol = 0.01;
    cfg_std.inner_step_size = 0.001;
    cfg_std.climbing_image = false;
    cfg_std.verbose = false;
    auto res_std = gpr::neb::gpNEB(mb_oracle, min1, min2, n_imgs, cfg_std);

    // OIE: evaluates 1 image per iteration
    gpr::neb::GPNEBConfig cfg_oie;
    cfg_oie.mode = gpr::neb::NEBMode::OIE;
    cfg_oie.max_outer_iter = n_outer;
    cfg_oie.conv_tol = 0.01;
    cfg_oie.evals_per_iter = 1;
    cfg_oie.inner_step_size = 0.001;
    cfg_oie.climbing_image = false;
    cfg_oie.verbose = false;
    auto res_oie = gpr::neb::gpNEB(mb_oracle, min1, min2, n_imgs, cfg_oie);

    EXPECT_LT(res_oie.oracle_calls, res_std.oracle_calls)
        << "OIE should use fewer oracle calls than standard NEB";
}

class QuadraticBandObjective final
    : public gpr::neb::detail::GlobalLBFGSObjective {
public:
    QuadraticBandObjective(Eigen::VectorXd positions,
                           Eigen::VectorXd stiffness,
                           Eigen::Index image_dof)
        : positions_(std::move(positions)),
          force_(Eigen::VectorXd::Zero(positions_.size())),
          stiffness_(std::move(stiffness)), image_dof_(image_dof)
    {
        refresh(false);
    }

    Eigen::VectorXd positions() const override { return positions_; }
    Eigen::VectorXd force() const override { return force_; }
    void setPositions(const Eigen::VectorXd& positions) override
    {
        positions_ = positions;
    }
    bool refresh(bool finite_difference_step) override
    {
        ++refresh_count;
        if (finite_difference_step) ++fd_refresh_count;
        force_ = -stiffness_.cwiseProduct(positions_);
        return true;
    }
    Eigen::Index imageDof() const override { return image_dof_; }

    int refresh_count = 0;
    int fd_refresh_count = 0;

private:
    Eigen::VectorXd positions_;
    Eigen::VectorXd force_;
    Eigen::VectorXd stiffness_;
    Eigen::Index image_dof_;
};

TEST(GPNEBTest, TrustRejectedBandProposalRestoresAcceptedBand)
{
    Eigen::VectorXd accepted(2), proposed(2), stiffness(2);
    accepted << 1.0, -2.0;
    proposed << 5.0, 6.0;
    stiffness << 1.0, 1.0;
    QuadraticBandObjective objective(accepted, stiffness, 2);
    objective.setPositions(proposed);
    auto trusted = [&]() {
        return objective.positions().isApprox(accepted, 1e-12);
    };
    Eigen::VectorXd rejected_positions;

    EXPECT_FALSE(gpr::neb::detail::acceptTrustCertifiedProposal(
        objective, accepted, trusted, /*max_bisections=*/0,
        &rejected_positions));
    ASSERT_EQ(rejected_positions.size(), proposed.size());
    EXPECT_TRUE(rejected_positions.isApprox(proposed, 1e-12));
    EXPECT_TRUE(objective.positions().isApprox(accepted, 1e-12));
}

TEST(GPNEBTest, TrustRejectedProposalReportsFailedBisectionPoint)
{
    Eigen::VectorXd accepted(1), proposed(1), stiffness(1);
    accepted << 0.0;
    proposed << 1.0;
    stiffness << 1.0;
    QuadraticBandObjective objective(accepted, stiffness, 1);
    objective.setPositions(proposed);
    auto trusted = [&]() {
        return objective.positions().isApprox(accepted, 1e-12);
    };
    Eigen::VectorXd rejected_positions;

    EXPECT_FALSE(gpr::neb::detail::acceptTrustCertifiedProposal(
        objective, accepted, trusted, /*max_bisections=*/4,
        &rejected_positions));

    ASSERT_EQ(rejected_positions.size(), 1);
    EXPECT_GT(rejected_positions(0), accepted(0));
    EXPECT_LT(rejected_positions(0), proposed(0));
    EXPECT_DOUBLE_EQ(rejected_positions(0), 0.5);
    EXPECT_TRUE(objective.positions().isApprox(accepted, 1e-12));
}

TEST(GPNEBTest, TrustCertifiedBandProposalKeepsProposedPositions)
{
    Eigen::VectorXd accepted(2), proposed(2), stiffness(2);
    accepted << 1.0, -2.0;
    proposed << 0.5, -1.0;
    stiffness << 1.0, 1.0;
    QuadraticBandObjective objective(accepted, stiffness, 2);
    objective.setPositions(proposed);
    auto trusted = []() { return true; };

    EXPECT_TRUE(gpr::neb::detail::acceptTrustCertifiedProposal(
        objective, accepted, trusted, /*max_bisections=*/6));
    EXPECT_TRUE(objective.positions().isApprox(proposed, 1e-12));
}

TEST(GPNEBTest, TrustLimitedBandProposalBacktracksAlongStep)
{
    Eigen::VectorXd accepted(2), proposed(2), stiffness(2);
    accepted << 0.0, 0.0;
    proposed << 2.0, 0.0;
    stiffness << 1.0, 1.0;
    QuadraticBandObjective objective(accepted, stiffness, 2);
    objective.setPositions(proposed);
    auto trusted = [&]() {
        return objective.positions().squaredNorm() <= 0.25;
    };

    EXPECT_TRUE(gpr::neb::detail::acceptTrustCertifiedProposal(
        objective, accepted, trusted, /*max_bisections=*/20));
    EXPECT_GT(objective.positions()(0), 0.0);
    EXPECT_LE(objective.positions().squaredNorm(), 0.25 + 1e-9);
    EXPECT_LT((objective.positions() - proposed).norm(),
              (accepted - proposed).norm());
}

TEST(GPNEBTest, TrustCertificationCanRejectProposal)
{
    Eigen::VectorXd accepted(2), proposed(2), stiffness(2);
    accepted << 0.0, 0.0;
    proposed << 2.0, 0.0;
    stiffness << 1.0, 1.0;
    QuadraticBandObjective objective(accepted, stiffness, 2);
    objective.setPositions(proposed);
    bool trust_checked = false;
    auto trusted = [&]() {
        trust_checked = true;
        return false;
    };

    Eigen::VectorXd rejected_positions;
    EXPECT_FALSE(gpr::neb::detail::acceptTrustCertifiedProposal(
        objective, accepted, trusted,
        /*max_bisections=*/0, &rejected_positions));
    EXPECT_TRUE(objective.positions().isApprox(accepted, 1e-12));
    ASSERT_EQ(rejected_positions.size(), proposed.size());
    EXPECT_TRUE(rejected_positions.isApprox(proposed, 1e-12));
    EXPECT_TRUE(trust_checked);
}

TEST(GPNEBTest, GlobalLBFGSRecordsGradientChangeSign)
{
    Eigen::VectorXd r0(1), r1(1), f0(1), f1(1);
    r0 << 1.0;
    r1 << 0.9;
    f0 << -1.0;
    f1 << -0.9;

    Eigen::VectorXd stiffness(1);
    stiffness << 1.0;
    QuadraticBandObjective objective(r1, stiffness, 1);
    gpr::neb::detail::GlobalLBFGSOptimizer optimizer;

    optimizer.update(objective, r1, r0, f1, f0);

    EXPECT_EQ(optimizer.historySize(), 1);
    EXPECT_GT(optimizer.lastCurvatureDot(), 0.0);
}

TEST(GPNEBTest, GlobalLBFGSFirstStepMovesAlongForce)
{
    Eigen::VectorXd r(2), k(2);
    r << 1.0, -2.0;
    k << 1.0, 0.5;
    QuadraticBandObjective objective(r, k, 2);
    const Eigen::VectorXd force = objective.force();

    gpr::neb::detail::GlobalLBFGSOptions options;
    options.auto_scale = false;
    gpr::neb::detail::GlobalLBFGSOptimizer optimizer(options);

    ASSERT_TRUE(optimizer.step(objective, 1.0));

    EXPECT_TRUE(objective.positions().isApprox(r + 0.01 * force, 1e-12));
    EXPECT_EQ(optimizer.iteration(), 1);
    EXPECT_EQ(optimizer.historySize(), 0);
}

TEST(GPNEBTest, GlobalLBFGSAutoScaleUsesFiniteDifferenceCurvature)
{
    Eigen::VectorXd r(1), k(1);
    r << 1.0;
    k << 2.0;
    QuadraticBandObjective objective(r, k, 1);

    gpr::neb::detail::GlobalLBFGSOptions options;
    options.auto_scale = true;
    options.finite_difference = 1e-6;
    gpr::neb::detail::GlobalLBFGSOptimizer optimizer(options);

    ASSERT_TRUE(optimizer.step(objective, 10.0));

    EXPECT_NEAR(objective.positions()(0), 0.0, 1e-9);
    EXPECT_EQ(objective.fd_refresh_count, 1);
    EXPECT_GE(objective.refresh_count, 2);
}

TEST(GPNEBTest, GlobalLBFGSDistanceResetFallsBackAlongForce)
{
    Eigen::VectorXd r(1), k(1);
    r << 1.0;
    k << 1.0;
    QuadraticBandObjective objective(r, k, 1);

    gpr::neb::detail::GlobalLBFGSOptions options;
    options.auto_scale = false;
    options.distance_reset = true;
    gpr::neb::detail::GlobalLBFGSOptimizer optimizer(options);

    ASSERT_TRUE(optimizer.step(objective, 1.0));
    const Eigen::VectorXd r_after_first = objective.positions();
    ASSERT_TRUE(objective.refresh(false));
    const Eigen::VectorXd force_after_first = objective.force();
    ASSERT_TRUE(optimizer.step(objective, 0.05));

    EXPECT_EQ(optimizer.historySize(), 0);
    EXPECT_TRUE(objective.positions().isApprox(
        r_after_first + 0.01 * force_after_first, 1e-12));
}

// Build a 3-interior-image NEB path on a 1D harmonic-like surface
// and seed image energies + gradients so computeNEBForces() produces
// a deterministic non-zero band force for the band objective adapter.
static gpr::neb::NEBPath makeHarmonicBand(int n_interior, int dof = 2)
{
    Eigen::VectorXd initial = Eigen::VectorXd::Zero(dof);
    initial(0) = -1.0;
    Eigen::VectorXd final_state = Eigen::VectorXd::Zero(dof);
    final_state(0) = 1.0;
    gpr::neb::NEBPath path(initial, final_state, n_interior, 0.1);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = 0.5 *
            path.image(i).positions.squaredNorm();
        path.image(i).gradient = path.image(i).positions;
        path.image(i).evaluated = true;
    }
    path.computeNEBForces();
    return path;
}

TEST(GPNEBTest, GlobalLBFGSNEBObjectiveFirstStepUsesDefaultScaling)
{
    auto path = makeHarmonicBand(3);
    const int n_interior = path.numImages() - 2;

    std::vector<Eigen::VectorXd> F_before(n_interior);
    std::vector<Eigen::VectorXd> x_before(n_interior);
    for (int i = 1; i < path.numImages() - 1; ++i) {
        F_before[i - 1] = path.nebForce(i);
        x_before[i - 1] = path.image(i).positions;
    }

    gpr::neb::detail::GlobalLBFGSOptions options;
    options.auto_scale = false;
    gpr::neb::detail::GlobalLBFGSOptimizer optimizer(options);
    gpr::neb::detail::NEBBandObjective objective(path, []() { return true; });

    ASSERT_TRUE(optimizer.step(objective, 1.0));

    for (int i = 1; i < path.numImages() - 1; ++i) {
        const Eigen::VectorXd expected =
            x_before[i - 1] + 0.01 * F_before[i - 1];
        EXPECT_TRUE(path.image(i).positions.isApprox(expected, 1e-12))
            << "image " << i << " did not match first-step default scaling";
    }
    EXPECT_EQ(optimizer.iteration(), 1);
    EXPECT_EQ(optimizer.historySize(), 0);
}

TEST(GPNEBTest, GlobalLBFGSLimitsMolecularAtomMotion)
{
    Eigen::VectorXd step(12);
    step << 0.30, 0.0, 0.0, 0.0, 0.03, 0.04,
            0.0, 0.0, 0.50, 0.06, 0.08, 0.0;

    const Eigen::VectorXd limited =
        gpr::neb::detail::limitBandMotion(step, /*image_dof=*/6, 0.1);

    EXPECT_NEAR(gpr::neb::detail::maxBandMotion(limited, 6), 0.1, 1e-12);
    EXPECT_TRUE(limited.isApprox(step * 0.2, 1e-12));
}

}  // namespace
