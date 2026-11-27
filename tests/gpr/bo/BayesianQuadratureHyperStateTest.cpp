// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>

#include "gpr/bo/BayesianQuadrature.h"

namespace {

using gpr::bo::BayesianQuadratureConfig;
using gpr::bo::BayesianQuadratureHyperMode;
using gpr::bo::BayesianQuadratureInferenceError;
using gpr::bo::BayesianQuadratureKernel;
using gpr::bo::BayesianQuadratureModel;

Eigen::MatrixXd designPoints()
{
    Eigen::MatrixXd points(6, 2);
    points << 0.10, 0.15, 0.85, 0.20, 0.30, 0.80, 0.70, 0.75, 0.50, 0.45, 0.05,
        0.60;
    return points;
}

Eigen::VectorXd anisotropicValues(const Eigen::MatrixXd& points)
{
    Eigen::VectorXd values(points.rows());
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        values[row] = std::sin(6.0 * points(row, 0)) + 0.2 * points(row, 1);
    }
    return values;
}

BayesianQuadratureConfig ardConfig(BayesianQuadratureHyperMode mode)
{
    BayesianQuadratureConfig config;
    config.dimension = 2;
    config.ard = true;
    config.hyper_mode = mode;
    return config;
}

}  // namespace

TEST(BayesianQuadratureHyperState, SignalVarianceKeepsTheTrainedArdLengthscales)
{
    BayesianQuadratureModel model(
        ardConfig(BayesianQuadratureHyperMode::MarginalLikelihood));
    const Eigen::MatrixXd points = designPoints();
    model.train(points, anisotropicValues(points),
                Eigen::VectorXd::Constant(points.rows(), 1e-6));
    const Eigen::VectorXd trained = model.lengthscales();
    ASSERT_EQ(trained.size(), 2);
    ASSERT_GT(std::abs(trained[0] - trained[1]), 1e-3)
        << "the fixture must train an anisotropic length-scale pair";
    model.setSignalVariance(2.5);
    const Eigen::VectorXd after = model.lengthscales();
    EXPECT_DOUBLE_EQ(after[0], trained[0]);
    EXPECT_DOUBLE_EQ(after[1], trained[1]);
    EXPECT_DOUBLE_EQ(model.signalVariance(), 2.5);
}

TEST(BayesianQuadratureHyperState, LengthscalesDoNotReprofileTheSignalVariance)
{
    BayesianQuadratureModel model(
        ardConfig(BayesianQuadratureHyperMode::MarginalLikelihood));
    const Eigen::MatrixXd points = designPoints();
    model.train(points, anisotropicValues(points),
                Eigen::VectorXd::Constant(points.rows(), 1e-6));
    const double trained_signal = model.signalVariance();
    Eigen::VectorXd pinned(2);
    pinned << 0.45, 0.9;
    model.setLengthscales(pinned);
    EXPECT_DOUBLE_EQ(model.signalVariance(), trained_signal);
    EXPECT_DOUBLE_EQ(model.lengthscales()[0], 0.45);
    EXPECT_DOUBLE_EQ(model.lengthscales()[1], 0.9);
}

TEST(BayesianQuadratureHyperState, ArdMarginalizationFailureIsATypedError)
{
    BayesianQuadratureModel model(
        ardConfig(BayesianQuadratureHyperMode::Marginalized));
    const Eigen::MatrixXd points = designPoints();
    const Eigen::VectorXd values =
        Eigen::VectorXd::Constant(points.rows(), 1.0);
    EXPECT_THROW(model.train(points, values,
                             Eigen::VectorXd::Constant(points.rows(), 1e-6)),
                 BayesianQuadratureInferenceError);
    EXPECT_EQ(model.observationCount(), 0);
}

namespace {

class TrialFaultScope {
public:
    explicit TrialFaultScope(gpr::bo::testing::HyperparameterTrialFault fault)
    {
        gpr::bo::testing::setHyperparameterTrialFault(std::move(fault));
    }
    ~TrialFaultScope()
    {
        gpr::bo::testing::setHyperparameterTrialFault({});
    }
    TrialFaultScope(const TrialFaultScope&) = delete;
    TrialFaultScope& operator=(const TrialFaultScope&) = delete;
};

BayesianQuadratureModel trainedMarginalLikelihoodModel()
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = BayesianQuadratureHyperMode::MarginalLikelihood;
    BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(5, 1);
    points << 0.0, 0.25, 0.5, 0.75, 1.0;
    Eigen::VectorXd values(5);
    values << -0.6, -0.1, 0.4, 0.9, 1.4;
    model.train(points, values, Eigen::VectorXd::Constant(points.rows(), 1e-3));
    return model;
}

}  // namespace

TEST(BayesianQuadratureHyperState, AnOrdinaryFitReportsNoFailedTrials)
{
    BayesianQuadratureModel model = trainedMarginalLikelihoodModel();
    const auto report = model.fitHyperparameters(
        BayesianQuadratureHyperMode::MarginalLikelihood);
    EXPECT_GT(report.optimizer_iterations, 0);
    EXPECT_EQ(report.failed_trials, 0);
}

TEST(BayesianQuadratureHyperState, AForcedTrialFailureIsCountedNotHidden)
{
    BayesianQuadratureModel model = trainedMarginalLikelihoodModel();
    const TrialFaultScope scope([](int trial) { return trial == 10; });
    const auto report = model.fitHyperparameters(
        BayesianQuadratureHyperMode::MarginalLikelihood);
    EXPECT_EQ(report.failed_trials, 1);
    EXPECT_GT(report.optimizer_iterations, 10);
    ASSERT_EQ(model.lengthscales().size(), 1);
    EXPECT_TRUE(std::isfinite(model.lengthscales()[0]));
    EXPECT_TRUE(std::isfinite(report.objective));
}

TEST(BayesianQuadratureHyperState, AFailureAtTheStartingPointIsATypedError)
{
    BayesianQuadratureModel model = trainedMarginalLikelihoodModel();
    const Eigen::VectorXd before = model.lengthscales();
    const TrialFaultScope scope([](int trial) { return trial == 0; });
    EXPECT_THROW((void)model.fitHyperparameters(
                     BayesianQuadratureHyperMode::MarginalLikelihood),
                 BayesianQuadratureInferenceError);
    EXPECT_EQ(model.lengthscales(), before);
}

TEST(BayesianQuadratureHyperState,
     EveryTrialFailingIsATypedErrorAndKeepsTheModel)
{
    BayesianQuadratureModel model = trainedMarginalLikelihoodModel();
    const Eigen::VectorXd before = model.lengthscales();
    const TrialFaultScope scope([](int) { return true; });
    try {
        (void)model.fitHyperparameters(
            BayesianQuadratureHyperMode::MarginalLikelihood);
        FAIL() << "a fit whose every trial failed must not succeed";
    } catch (const BayesianQuadratureInferenceError& error) {
        EXPECT_NE(std::string(error.what()).find("every hyperparameter trial"),
                  std::string::npos)
            << error.what();
    }
    EXPECT_EQ(model.lengthscales(), before);

    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = BayesianQuadratureHyperMode::MarginalLikelihood;
    BayesianQuadratureModel fresh(config);
    Eigen::MatrixXd points(3, 1);
    points << 0.0, 0.5, 1.0;
    Eigen::VectorXd values(3);
    values << 0.0, 1.0, 0.0;
    EXPECT_THROW(fresh.train(points, values, Eigen::VectorXd::Zero(3)),
                 BayesianQuadratureInferenceError);
    EXPECT_FALSE(fresh.trained());
}

namespace {

BayesianQuadratureConfig singularFixedConfig(double extra_sigma2)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.kernel = BayesianQuadratureKernel::SquaredExponential;
    config.hyper_mode = BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.5;
    config.extra_sigma2 = extra_sigma2;
    config.jitter_sigma2 = 0.0;
    config.kappa_max = 1e30;
    config.use_prior_mean = false;
    return config;
}

Eigen::MatrixXd coincidentPoints()
{
    Eigen::MatrixXd points(2, 1);
    points << 0.5, 0.5;
    return points;
}

Eigen::VectorXd coincidentValues()
{
    Eigen::VectorXd values(2);
    values << 0.0, 1.0;
    return values;
}

}  // namespace

TEST(BayesianQuadratureHyperState, SingularCovarianceThrowsTheCholeskyError)
{
    BayesianQuadratureModel model(singularFixedConfig(0.0));
    EXPECT_THROW(model.train(coincidentPoints(), coincidentValues(),
                             Eigen::VectorXd::Zero(2)),
                 gpr::bo::BayesianQuadratureCholeskyError);
    EXPECT_FALSE(model.trained());
}

TEST(BayesianQuadratureHyperState, AFailedExtraNoiseChangeKeepsTheValueAndFit)
{
    BayesianQuadratureModel model(singularFixedConfig(0.01));
    model.train(coincidentPoints(), coincidentValues(),
                Eigen::VectorXd::Zero(2));
    Eigen::MatrixXd query(1, 1);
    query << 0.4;
    Eigen::VectorXd mean_before, variance_before;
    model.predict(query, mean_before, &variance_before);
    const Eigen::VectorXd lengthscales_before = model.lengthscales();
    const double signal_before = model.signalVariance();

    EXPECT_THROW(model.setExtraNoiseVariance(0.0),
                 gpr::bo::BayesianQuadratureCholeskyError);
    EXPECT_EQ(model.extraNoiseVariance(), 0.01);
    EXPECT_EQ(model.lengthscales(), lengthscales_before);
    EXPECT_EQ(model.signalVariance(), signal_before);
    Eigen::VectorXd mean_after, variance_after;
    model.predict(query, mean_after, &variance_after);
    EXPECT_EQ(mean_after[0], mean_before[0]);
    EXPECT_EQ(variance_after[0], variance_before[0]);

    model.setExtraNoiseVariance(0.02);
    EXPECT_EQ(model.extraNoiseVariance(), 0.02);
}

namespace {

BayesianQuadratureConfig singlePointConfig(BayesianQuadratureHyperMode mode)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = mode;
    return config;
}

}  // namespace

TEST(BayesianQuadratureHyperState, OneUnboundedPointFitsInEveryPriorMode)
{
    const BayesianQuadratureHyperMode modes[] = {
        BayesianQuadratureHyperMode::MarginalLikelihood,
        BayesianQuadratureHyperMode::Map,
        BayesianQuadratureHyperMode::TpMarginal,
        BayesianQuadratureHyperMode::Marginalized,
    };
    Eigen::MatrixXd point(1, 1);
    point << 0.5;
    Eigen::VectorXd value(1);
    value << 1.0;
    for (const BayesianQuadratureHyperMode mode: modes) {
        SCOPED_TRACE(static_cast<int>(mode));
        BayesianQuadratureModel model(singlePointConfig(mode));
        ASSERT_NO_THROW(model.train(point, value, Eigen::VectorXd::Zero(1)));
        ASSERT_TRUE(model.trained());
        const Eigen::VectorXd scales = model.lengthscales();
        ASSERT_EQ(scales.size(), 1);
        EXPECT_TRUE(std::isfinite(scales[0]));
        EXPECT_GT(scales[0], 0.0);
        Eigen::VectorXd mean;
        Eigen::VectorXd variance;
        model.predict(point, mean, &variance);
        EXPECT_NEAR(mean[0], 1.0, 1e-9);
        EXPECT_TRUE(std::isfinite(variance[0]));
        EXPECT_GE(variance[0], 0.0);
    }
}

TEST(BayesianQuadratureHyperState, CoincidentUnboundedPointsFitInEveryPriorMode)
{
    const BayesianQuadratureHyperMode modes[] = {
        BayesianQuadratureHyperMode::Map,
        BayesianQuadratureHyperMode::TpMarginal,
        BayesianQuadratureHyperMode::Marginalized,
    };
    Eigen::MatrixXd points(2, 1);
    points << 0.25, 0.25;
    Eigen::VectorXd values(2);
    values << 0.9, 1.1;
    for (const BayesianQuadratureHyperMode mode: modes) {
        SCOPED_TRACE(static_cast<int>(mode));
        BayesianQuadratureModel model(singlePointConfig(mode));
        ASSERT_NO_THROW(
            model.train(points, values, Eigen::VectorXd::Constant(2, 1e-2)));
        EXPECT_TRUE(std::isfinite(model.lengthscales()[0]));
        EXPECT_GT(model.lengthscales()[0], 0.0);
    }
}

TEST(BayesianQuadratureHyperState, ArdMarginalizedFitReportsItsOwnIterations)
{
    const Eigen::MatrixXd points = designPoints();
    const Eigen::VectorXd values = anisotropicValues(points);
    const Eigen::VectorXd noise =
        Eigen::VectorXd::Constant(points.rows(), 1e-6);

    BayesianQuadratureModel reference(
        ardConfig(BayesianQuadratureHyperMode::Marginalized));
    reference.train(points, values, noise);
    const int alone =
        reference.fitHyperparameters(BayesianQuadratureHyperMode::Marginalized)
            .optimizer_iterations;

    BayesianQuadratureModel model(
        ardConfig(BayesianQuadratureHyperMode::Marginalized));
    model.train(points, values, noise);
    const int ml =
        model
            .fitHyperparameters(BayesianQuadratureHyperMode::MarginalLikelihood)
            .optimizer_iterations;
    ASSERT_GT(ml, 0);
    ASSERT_GT(alone, 0);
    ASSERT_NE(ml, alone)
        << "the two fits must differ for a stale count to show";
    const int after_ml =
        model.fitHyperparameters(BayesianQuadratureHyperMode::Marginalized)
            .optimizer_iterations;
    EXPECT_EQ(after_ml, alone);
}

TEST(BayesianQuadratureHyperState, SetLengthscalesPreservesConfiguredHyperMode)
{
    // 1D Marginalized model: pinning lengthscales updates the current
    // posterior and is kept by append(refit=false), while append(refit=true)
    // and setExtraNoiseVariance still use the configured Marginalized mode.
    {
        BayesianQuadratureConfig config;
        config.dimension = 1;
        config.hyper_mode = BayesianQuadratureHyperMode::Marginalized;
        BayesianQuadratureModel model(config);
        Eigen::MatrixXd points(5, 1);
        points << 0.0, 0.25, 0.5, 0.75, 1.0;
        Eigen::VectorXd values(5);
        values << 0.1, 0.6, 0.9, 0.4, 0.2;
        model.train(points, values, Eigen::VectorXd::Constant(5, 1e-4));

        Eigen::VectorXd lower(1);
        lower << 0.0;
        Eigen::VectorXd upper(1);
        upper << 1.0;
        ASSERT_GT(model.integrateReport(lower, upper).quadrature_models, 1);

        Eigen::VectorXd pinned(1);
        pinned << 0.35;
        model.setLengthscales(pinned);
        EXPECT_DOUBLE_EQ(model.lengthscales()[0], 0.35);
        EXPECT_EQ(model.integrateReport(lower, upper).quadrature_models, 1);

        Eigen::MatrixXd extra_no_refit(1, 1);
        extra_no_refit << 0.15;
        Eigen::VectorXd val_no_refit(1);
        val_no_refit << 0.4;
        model.append(extra_no_refit, val_no_refit,
                     Eigen::VectorXd::Constant(1, 1e-4), /*refit=*/false);
        EXPECT_DOUBLE_EQ(model.lengthscales()[0], 0.35);
        EXPECT_EQ(model.integrateReport(lower, upper).quadrature_models, 1);

        Eigen::MatrixXd extra_refit(1, 1);
        extra_refit << 0.85;
        Eigen::VectorXd val_refit(1);
        val_refit << 0.3;
        model.append(extra_refit, val_refit, Eigen::VectorXd::Constant(1, 1e-4),
                     /*refit=*/true);
        EXPECT_GT(model.integrateReport(lower, upper).quadrature_models, 1);

        model.setLengthscales(pinned);
        EXPECT_EQ(model.integrateReport(lower, upper).quadrature_models, 1);
        model.setExtraNoiseVariance(1e-3);
        EXPECT_GT(model.integrateReport(lower, upper).quadrature_models, 1);
    }

    // 2D ARD MarginalLikelihood model: pinning lengthscales does not stick in
    // Fixed mode when a later append requests a refit.
    {
        BayesianQuadratureModel model(
            ardConfig(BayesianQuadratureHyperMode::MarginalLikelihood));
        const Eigen::MatrixXd points = designPoints();
        model.train(points, anisotropicValues(points),
                    Eigen::VectorXd::Constant(points.rows(), 1e-6));
        Eigen::VectorXd pinned(2);
        pinned << 0.45, 0.9;
        model.setLengthscales(pinned);

        Eigen::MatrixXd next_point(1, 2);
        next_point << 0.25, 0.55;
        Eigen::VectorXd next_value = anisotropicValues(next_point);
        model.append(next_point, next_value, Eigen::VectorXd::Constant(1, 1e-6),
                     /*refit=*/false);
        EXPECT_DOUBLE_EQ(model.lengthscales()[0], 0.45);
        EXPECT_DOUBLE_EQ(model.lengthscales()[1], 0.9);

        Eigen::MatrixXd refit_point(1, 2);
        refit_point << 0.65, 0.35;
        Eigen::VectorXd refit_value = anisotropicValues(refit_point);
        model.append(refit_point, refit_value,
                     Eigen::VectorXd::Constant(1, 1e-6), /*refit=*/true);
        const Eigen::VectorXd refit_scales = model.lengthscales();
        EXPECT_GT((refit_scales - pinned).norm(), 1e-3);
    }

    // Fixed mode keeps updated lengthscales and signal variance across refits.
    {
        BayesianQuadratureConfig config;
        config.dimension = 1;
        config.hyper_mode = BayesianQuadratureHyperMode::Fixed;
        config.magn_sigma2 = 2.0;
        config.lengthscale = 0.5;
        BayesianQuadratureModel model(config);
        Eigen::MatrixXd points(3, 1);
        points << 0.1, 0.5, 0.9;
        Eigen::VectorXd values(3);
        values << 0.2, 1.0, 0.4;
        model.train(points, values, Eigen::VectorXd::Constant(3, 1e-4));
        Eigen::VectorXd updated(1);
        updated << 0.25;
        model.setLengthscales(updated);
        model.setSignalVariance(3.0);
        model.setExtraNoiseVariance(0.05);
        EXPECT_DOUBLE_EQ(model.lengthscales()[0], 0.25);
        EXPECT_DOUBLE_EQ(model.signalVariance(), 3.0);
    }
}

TEST(BayesianQuadratureHyperState,
     SetSignalVariancePreservesConfiguredHyperMode)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = BayesianQuadratureHyperMode::Marginalized;
    BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(5, 1);
    points << 0.0, 0.25, 0.5, 0.75, 1.0;
    Eigen::VectorXd values(5);
    values << 0.1, 0.6, 0.9, 0.4, 0.2;
    model.train(points, values, Eigen::VectorXd::Constant(5, 1e-4));

    Eigen::VectorXd lower(1);
    lower << 0.0;
    Eigen::VectorXd upper(1);
    upper << 1.0;
    ASSERT_GT(model.integrateReport(lower, upper).quadrature_models, 1);

    model.setSignalVariance(2.5);
    EXPECT_DOUBLE_EQ(model.signalVariance(), 2.5);
    EXPECT_EQ(model.integrateReport(lower, upper).quadrature_models, 1);

    Eigen::MatrixXd extra(1, 1);
    extra << 0.4;
    Eigen::VectorXd val(1);
    val << 0.8;
    model.append(extra, val, Eigen::VectorXd::Constant(1, 1e-4),
                 /*refit=*/false);
    EXPECT_DOUBLE_EQ(model.signalVariance(), 2.5);

    Eigen::MatrixXd extra2(1, 1);
    extra2 << 0.6;
    Eigen::VectorXd val2(1);
    val2 << 0.7;
    model.append(extra2, val2, Eigen::VectorXd::Constant(1, 1e-4),
                 /*refit=*/true);
    EXPECT_GT(model.integrateReport(lower, upper).quadrature_models, 1);
}

TEST(BayesianQuadratureHyperState, ReportLevelUsesTheUint8Range)
{
    auto model_at = [](int level) {
        BayesianQuadratureConfig config;
        config.report_level = level;
        return BayesianQuadratureModel(config);
    };
    EXPECT_NO_THROW(model_at(255));
    EXPECT_THROW(model_at(256), std::invalid_argument);
    EXPECT_THROW(model_at(-1), std::invalid_argument);
}
