// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/linalg/Backend.h"
#include "../../../gpr/linalg/TeamFactor.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/ml/PhaseTimers.h"

namespace {

using gpr::PhaseTimers;

TEST(PhaseTimersTest, RunTotalsSurviveThePerIterationReset)
{
    PhaseTimers::resetRun();
    PhaseTimers::objective_seconds = 1.5;
    PhaseTimers::objective_count = 3;
    PhaseTimers::objective_rows = 30;
    PhaseTimers::objective_channels = 6;
    PhaseTimers::assembly_seconds = 0.25;
    PhaseTimers::gradient_seconds = 0.5;
    PhaseTimers::gradient_inverse_seconds = 0.11;
    PhaseTimers::gradient_blocks_seconds = 0.12;
    PhaseTimers::gradient_accumulate_seconds = 0.13;
    PhaseTimers::gradient_count = 3;
    PhaseTimers::geometry_builds = 2;
    PhaseTimers::pair_contraction_tiles.store(7);
    PhaseTimers::chart_assembly_tiles.store(8);
    PhaseTimers::factorization_seconds = 0.75;
    PhaseTimers::factorization_count = 2;
    PhaseTimers::factorization_rows = 20;
    PhaseTimers::cholesky_seconds = 0.125;
    PhaseTimers::eigensolve_seconds = 0.375;
    PhaseTimers::setup_seconds = 0.1;
    PhaseTimers::cache_seconds = 0.2;
    PhaseTimers::descriptor_seconds = 0.3;
    PhaseTimers::posterior_seconds = 0.4;
    PhaseTimers::curvature_seconds = 0.5;
    PhaseTimers::energy_seconds = 0.6;
    PhaseTimers::schedule_seconds = 0.7;
    PhaseTimers::predict_seconds = 1.5;
    PhaseTimers::predict_count = 6;
    PhaseTimers::variance_seconds = 2.0;
    PhaseTimers::variance_count = 4;
    PhaseTimers::residual_seconds = 1.7;
    PhaseTimers::correction_seconds = 1.8;
    PhaseTimers::pair_objective_seconds = 1.9;
    PhaseTimers::pair_covariance_seconds = 2.1;
    PhaseTimers::pair_contraction_seconds = 2.2;
    PhaseTimers::pair_objective_count = 7;
    PhaseTimers::pair_max_joint_rows = 31;
    PhaseTimers::chart_objective_seconds = 2.3;
    PhaseTimers::chart_objective_count = 8;
    PhaseTimers::chart_max_joint_rows = 32;
    PhaseTimers::support_seconds = 2.4;
    PhaseTimers::support_refit_seconds = 2.5;
    PhaseTimers::support_expansions = 9;
    PhaseTimers::support_refit_count = 10;
    PhaseTimers::projection_assembly_seconds = 2.6;
    PhaseTimers::projection_factor_seconds = 2.7;
    PhaseTimers::projection_cross_seconds = 2.8;
    PhaseTimers::projection_solve_seconds = 2.9;
    PhaseTimers::projection_schur_seconds = 3.0;
    PhaseTimers::projection_count = 11;
    PhaseTimers::projection_max_anchor_rows = 33;
    PhaseTimers::condition_seconds = 3.1;
    PhaseTimers::subset_seconds = 3.2;
    PhaseTimers::oracle_seconds = 0.8;
    PhaseTimers::communication_seconds = 0.9;
    PhaseTimers::band_inner_seconds = 1.0;
    PhaseTimers::band_refit_seconds = 1.1;
    PhaseTimers::band_path_seconds = 1.2;
    PhaseTimers::band_predict_seconds = 1.25;
    PhaseTimers::band_predict_count = 5;
    PhaseTimers::band_certificate_seconds = 1.4;
    PhaseTimers::band_drift_seconds = 1.5;
    PhaseTimers::recordFit(7, true);
    PhaseTimers::recordFitRestart();
    PhaseTimers::reset();
    PhaseTimers::objective_seconds = 0.5;
    PhaseTimers::objective_count = 1;
    PhaseTimers::objective_rows = 5;
    PhaseTimers::objective_channels = 2;
    PhaseTimers::pair_contraction_tiles.store(1);
    PhaseTimers::chart_assembly_tiles.store(2);
    PhaseTimers::pair_max_joint_rows = 30;
    PhaseTimers::chart_max_joint_rows = 40;
    PhaseTimers::projection_max_anchor_rows = 32;
    PhaseTimers::predict_seconds = 0.5;
    PhaseTimers::predict_count = 2;
    PhaseTimers::variance_seconds = 1.0;
    PhaseTimers::variance_count = 1;
    PhaseTimers::band_predict_seconds = 0.25;
    PhaseTimers::band_predict_count = 1;

    const PhaseTimers::Totals totals = PhaseTimers::runTotals();
    EXPECT_EQ(totals.objective_seconds, 2.0);
    EXPECT_EQ(totals.objective_count, 4);
    EXPECT_EQ(totals.objective_rows, 35);
    EXPECT_EQ(totals.objective_channels, 8);
    EXPECT_EQ(totals.assembly_seconds, 0.25);
    EXPECT_EQ(totals.gradient_seconds, 0.5);
    EXPECT_EQ(totals.gradient_inverse_seconds, 0.11);
    EXPECT_EQ(totals.gradient_blocks_seconds, 0.12);
    EXPECT_EQ(totals.gradient_accumulate_seconds, 0.13);
    EXPECT_EQ(totals.gradient_count, 3);
    EXPECT_EQ(totals.geometry_builds, 2);
    EXPECT_EQ(totals.pair_contraction_tiles, 8);
    EXPECT_EQ(totals.chart_assembly_tiles, 10);
    EXPECT_EQ(totals.factorization_seconds, 0.75);
    EXPECT_EQ(totals.factorization_count, 2);
    EXPECT_EQ(totals.factorization_rows, 20);
    EXPECT_EQ(totals.cholesky_seconds, 0.125);
    EXPECT_EQ(totals.eigensolve_seconds, 0.375);
    EXPECT_EQ(totals.setup_seconds, 0.1);
    EXPECT_EQ(totals.cache_seconds, 0.2);
    EXPECT_EQ(totals.descriptor_seconds, 0.3);
    EXPECT_EQ(totals.posterior_seconds, 0.4);
    EXPECT_EQ(totals.curvature_seconds, 0.5);
    EXPECT_EQ(totals.energy_seconds, 0.6);
    EXPECT_EQ(totals.schedule_seconds, 0.7);
    EXPECT_EQ(totals.predict_seconds, 2.0);
    EXPECT_EQ(totals.predict_count, 8);
    EXPECT_EQ(totals.variance_seconds, 3.0);
    EXPECT_EQ(totals.variance_count, 5);
    EXPECT_EQ(totals.residual_seconds, 1.7);
    EXPECT_EQ(totals.correction_seconds, 1.8);
    EXPECT_EQ(totals.pair_objective_seconds, 1.9);
    EXPECT_EQ(totals.pair_covariance_seconds, 2.1);
    EXPECT_EQ(totals.pair_contraction_seconds, 2.2);
    EXPECT_EQ(totals.pair_objective_count, 7);
    EXPECT_EQ(totals.pair_max_joint_rows, 31);
    EXPECT_EQ(totals.chart_objective_seconds, 2.3);
    EXPECT_EQ(totals.chart_objective_count, 8);
    EXPECT_EQ(totals.chart_max_joint_rows, 40);
    EXPECT_EQ(totals.support_seconds, 2.4);
    EXPECT_EQ(totals.support_refit_seconds, 2.5);
    EXPECT_EQ(totals.support_expansions, 9);
    EXPECT_EQ(totals.support_refit_count, 10);
    EXPECT_EQ(totals.projection_assembly_seconds, 2.6);
    EXPECT_EQ(totals.projection_factor_seconds, 2.7);
    EXPECT_EQ(totals.projection_cross_seconds, 2.8);
    EXPECT_EQ(totals.projection_solve_seconds, 2.9);
    EXPECT_EQ(totals.projection_schur_seconds, 3.0);
    EXPECT_EQ(totals.projection_count, 11);
    EXPECT_EQ(totals.projection_max_anchor_rows, 33);
    EXPECT_EQ(totals.condition_seconds, 3.1);
    EXPECT_EQ(totals.subset_seconds, 3.2);
    EXPECT_EQ(totals.oracle_seconds, 0.8);
    EXPECT_EQ(totals.communication_seconds, 0.9);
    EXPECT_EQ(totals.band_inner_seconds, 1.0);
    EXPECT_EQ(totals.band_refit_seconds, 1.1);
    EXPECT_EQ(totals.band_path_seconds, 1.2);
    EXPECT_EQ(totals.band_predict_seconds, 1.5);
    EXPECT_EQ(totals.band_predict_count, 6);
    EXPECT_EQ(totals.band_certificate_seconds, 1.4);
    EXPECT_EQ(totals.band_drift_seconds, 1.5);
    EXPECT_EQ(PhaseTimers::fit_count, 1);
    EXPECT_EQ(PhaseTimers::fit_evaluations, 7);
    EXPECT_EQ(PhaseTimers::fit_restarts, 1);
    EXPECT_EQ(PhaseTimers::unmoved_fit_count, 1);
    EXPECT_EQ(PhaseTimers::unmoved_fit_evaluations, 7);

    PhaseTimers::resetRun();
    const PhaseTimers::Totals cleared = PhaseTimers::runTotals();
    EXPECT_EQ(cleared.objective_seconds, 0.0);
    EXPECT_EQ(cleared.objective_count, 0);
    EXPECT_EQ(cleared.variance_count, 0);
    EXPECT_EQ(PhaseTimers::fit_count, 0);
    EXPECT_EQ(PhaseTimers::fit_evaluations, 0);
    EXPECT_EQ(PhaseTimers::fit_restarts, 0);
}

TEST(PhaseTimersTest, DenseFactorAndSolvesAddToTheKernelWalls)
{
#ifdef GPR_LINALG_CHOLMOD
    GTEST_SKIP() << "CHOLMOD bypasses TeamFactor kernels; team wall clocks stay zero.";
#endif
    const Eigen::Index n = 256;
    gpr::EigenMatrix A = gpr::EigenMatrix::Random(n, n);
    const gpr::EigenMatrix C =
        A * A.transpose() + static_cast<double>(n) * gpr::EigenMatrix::Identity(n, n);
    gpr::linalg::teamFactorWallReset();
    gpr::linalg::teamSolveWallReset();

    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    EXPECT_GT(gpr::linalg::teamFactorWallSeconds(), 0.0);

    const double before_solve = gpr::linalg::teamSolveWallSeconds();
    const gpr::EigenMatrix X =
        gpr::linalg::forward_solve_mat(L, gpr::EigenMatrix::Identity(n, n));
    EXPECT_GT(gpr::linalg::teamSolveWallSeconds(), before_solve);
    EXPECT_EQ(X.rows(), n);

    const double before_vector = gpr::linalg::teamSolveWallSeconds();
    const Eigen::VectorXd x =
        gpr::linalg::back_solve(L, Eigen::VectorXd::Ones(n));
    EXPECT_GT(gpr::linalg::teamSolveWallSeconds(), before_vector);
    EXPECT_EQ(x.size(), n);
}

gpr::AtomsConfiguration dimerConfiguration()
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.type.resize(1, 2);
    configuration.atoms_mov.type.setZero();
    configuration.atoms_froz_active.type.resize(1, 0);
    configuration.atoms_froz_active.positions.resize(1, 0);
    configuration.pairtype.resize(1, 1);
    configuration.pairtype.setZero();
    configuration.n_pt = 1;
    configuration.cell[0] = configuration.cell[4] = configuration.cell[8] =
        100.;
    return configuration;
}

gpr::Observation dimerObservations()
{
    gpr::Observation observations;
    observations.R = gpr::Coord::Zero(6, 6);
    observations.G = gpr::Coord::Zero(6, 6);
    observations.E.resize(6, 1);
    for (Eigen::Index row = 0; row < 6; ++row) {
        const double distance = 0.75 + 0.22 * row;
        const double displacement = distance - 1.15;
        const double derivative =
            4. * std::pow(displacement, 3) + 0.4 * displacement;
        observations.R(row, 3) = distance;
        observations.E(row, 0) =
            std::pow(displacement, 4) + 0.2 * displacement * displacement;
        observations.G(row, 0) = -derivative;
        observations.G(row, 3) = derivative;
    }
    return observations;
}

gpr::InputParameters dimerParameters()
{
    gpr::InputParameters parameters;
    parameters.report_level.value = 0;
    parameters.tolerance_func.value = 1e-7;
    parameters.tolerance_sol.value = 1e-7;
    parameters.fps_history.value = 6;
    parameters.sigma2.value = 1e-5;
    parameters.jitter_sigma2.value = 1e-10;
    parameters.magnSigma2.value = 1.;
    return parameters;
}

TEST(PhaseTimersTest, FitCounterSeparatesFitsThatEndAtTheirStart)
{
    const auto configuration = dimerConfiguration();
    const auto observations = dimerObservations();
    const gpr::InputParameters parameters = dimerParameters();
    const double tolerance = parameters.tolerance_sol.value;

    const auto fit = [&](gpr::GaussianProcessRegression& model) {
        const long fits = PhaseTimers::fit_count;
        const long evaluations = PhaseTimers::fit_evaluations;
        const long unmoved = PhaseTimers::unmoved_fit_count;
        const long unmoved_evaluations = PhaseTimers::unmoved_fit_evaluations;
        const Eigen::VectorXd start = model.fittedKernelParameters();
        model.optimize(observations);
        EXPECT_TRUE(model.isDecomposedSuccessfully());
        const Eigen::VectorXd end = model.fittedKernelParameters();
        EXPECT_EQ(PhaseTimers::fit_count, fits + 1);
        if (PhaseTimers::fit_count != fits + 1) return false;
        const long spent = PhaseTimers::fit_evaluations - evaluations;
        EXPECT_EQ(spent,
                  static_cast<long>(model.lastFitEvaluationsForTesting()));
        EXPECT_GT(spent, 0);
        const bool held = (end - start).cwiseAbs().maxCoeff() <= tolerance;
        EXPECT_EQ(PhaseTimers::unmoved_fit_count - unmoved, held ? 1 : 0);
        EXPECT_EQ(PhaseTimers::unmoved_fit_evaluations - unmoved_evaluations,
                  held ? spent : 0);
        return held;
    };

    PhaseTimers::resetRun();
    gpr::GaussianProcessRegression first;
    first.initialize(parameters, configuration);
    first.setHssvdBackend(false);
    first.setHyperparameters(observations, configuration);
    EXPECT_FALSE(fit(first));

    gpr::GaussianProcessRegression second;
    second.initialize(parameters, configuration);
    second.setHssvdBackend(false);
    second.setHyperparameters(observations, configuration);
    second.setParameters(first.fittedKernelParameters());
    fit(second);
    EXPECT_EQ(PhaseTimers::fit_count, 2);
}

TEST(PhaseTimersTest, ModelPredictionsAddToThePredictTimerOnce)
{
    const auto configuration = dimerConfiguration();
    const auto observations = dimerObservations();
    gpr::GaussianProcessRegression model;
    model.initialize(dimerParameters(), configuration);
    model.setHssvdBackend(false);
    model.setHyperparameters(observations, configuration);
    model.optimize(observations);
    ASSERT_TRUE(model.isDecomposedSuccessfully());
    gpr::Observation probe = observations;
    probe.R.col(3).array() += 0.05;

    PhaseTimers::resetRun();
    model.calculatePotentialDispatched(probe);
    EXPECT_EQ(PhaseTimers::predict_count, 1);
    model.calculateVarianceDispatched(probe);
    EXPECT_EQ(PhaseTimers::predict_count, 2);
    EXPECT_GT(PhaseTimers::predict_seconds, 0.0);
    {
        gpr::ScopedPredictTimer driver;
        model.calculatePotentialDispatched(probe);
        model.calculateVarianceDispatched(probe);
    }
    EXPECT_EQ(PhaseTimers::predict_count, 3);
}

}  // namespace
