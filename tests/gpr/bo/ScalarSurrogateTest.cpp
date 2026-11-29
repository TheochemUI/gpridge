// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gpr/bo/ScalarGaussianProcess.h"
#include "gpr/bo/ScalarHyperparameterFit.h"
#include "gpr/bo/ScalarSurrogate.h"
#include "gpr/bo/SplitMix64.h"
#include "gpr/bo/StationaryKernel.h"

namespace {

using gpr::bo::RadialKind;
using gpr::bo::ScalarHyperparameters;
using gpr::bo::ScalarLikelihoodData;

Eigen::MatrixXd uniformPoints(gpr::bo::SplitMix64& generator, int rows,
                              int columns)
{
    Eigen::MatrixXd points(rows, columns);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < columns; ++j) {
            points(i, j) = generator.uniformOpen();
        }
    }
    return points;
}

Eigen::MatrixXd signalCovariance(const Eigen::MatrixXd& x, RadialKind kind,
                                 const ScalarHyperparameters& hyper)
{
    const gpr::bo::RadialShape radial(kind, hyper.signal_variance);
    const gpr::bo::ScaledEuclideanDistance distance(hyper.length_scales);
    Eigen::MatrixXd covariance(x.rows(), x.rows());
    for (Eigen::Index i = 0; i < x.rows(); ++i) {
        for (Eigen::Index j = 0; j < x.rows(); ++j) {
            covariance(i, j) = radial(distance.squared(x.row(i), x.row(j)));
        }
    }
    return covariance;
}

/// One draw of the latent function from the prior at the rows of x.
Eigen::VectorXd priorDraw(gpr::bo::SplitMix64& generator,
                          const Eigen::MatrixXd& x, RadialKind kind,
                          const ScalarHyperparameters& hyper)
{
    Eigen::MatrixXd covariance = signalCovariance(x, kind, hyper);
    covariance.diagonal().array() += 1e-10 * hyper.signal_variance;
    const Eigen::LLT<Eigen::MatrixXd> factor(covariance);
    EXPECT_EQ(factor.info(), Eigen::Success);
    Eigen::VectorXd normal(x.rows());
    gpr::bo::fillStandardNormal(generator, normal);
    return factor.matrixL() * normal;
}

Eigen::MatrixXd affineRows(const Eigen::MatrixXd& x)
{
    Eigen::MatrixXd basis(x.rows(), x.cols() + 1);
    basis.col(0).setOnes();
    basis.rightCols(x.cols()) = x;
    return basis;
}

ScalarLikelihoodData smallProblem(RadialKind kind, bool row_noise, bool basis)
{
    gpr::bo::SplitMix64 generator(20261129ULL);
    ScalarLikelihoodData data;
    data.x = uniformPoints(generator, 14, 2);
    data.y.resize(14);
    for (int i = 0; i < 14; ++i) {
        data.y[i] = std::sin(4.0 * data.x(i, 0)) + 0.5 * data.x(i, 1) +
                    0.3 * (generator.uniformOpen() - 0.5);
    }
    if (row_noise) {
        data.noise_variances.resize(14);
        for (int i = 0; i < 14; ++i) {
            data.noise_variances[i] = 0.01 + 0.05 * generator.uniformOpen();
        }
    }
    if (basis) data.basis = affineRows(data.x);
    data.radial = kind;
    return data;
}

ScalarHyperparameters smallHyperparameters()
{
    ScalarHyperparameters hyper;
    hyper.length_scales.resize(2);
    hyper.length_scales << 0.35, 0.8;
    hyper.signal_variance = 0.7;
    hyper.noise_variance = 0.04;
    return hyper;
}

ScalarHyperparameters shifted(const ScalarHyperparameters& hyper,
                              Eigen::Index index, double step)
{
    ScalarHyperparameters moved = hyper;
    const Eigen::Index dimension = hyper.length_scales.size();
    if (index < dimension) {
        moved.length_scales[index] *= std::exp(step);
    } else if (index == dimension) {
        moved.signal_variance *= std::exp(step);
    } else {
        moved.noise_variance *= std::exp(step);
    }
    return moved;
}

}  // namespace

TEST(RadialShape, MatchesTheFixedShapes)
{
    for (double squared: {0.0, 0.3, 2.5}) {
        EXPECT_DOUBLE_EQ(
            gpr::bo::RadialShape(RadialKind::SquaredExponential, 1.7)(squared),
            gpr::bo::SquaredExponential(1.7)(squared));
        EXPECT_DOUBLE_EQ(
            gpr::bo::RadialShape(RadialKind::Matern32, 1.7)(squared),
            gpr::bo::Matern32(1.7)(squared));
        EXPECT_DOUBLE_EQ(
            gpr::bo::RadialShape(RadialKind::Matern52, 1.7)(squared),
            gpr::bo::Matern52(1.7)(squared));
        EXPECT_DOUBLE_EQ(
            gpr::bo::RadialShape(RadialKind::Matern52, 1.7).derivative(squared),
            gpr::bo::Matern52(1.7).derivative(squared));
        EXPECT_DOUBLE_EQ(
            gpr::bo::RadialShape(RadialKind::Matern32, 1.7).derivative(squared),
            gpr::bo::Matern32(1.7).derivative(squared));
        EXPECT_DOUBLE_EQ(
            gpr::bo::RadialShape(RadialKind::SquaredExponential, 1.7)
                .secondDerivative(squared),
            gpr::bo::SquaredExponential(1.7).secondDerivative(squared));
    }
    const gpr::bo::RadialShape shape(RadialKind::Matern32, 2.0);
    EXPECT_EQ(shape.kind(), RadialKind::Matern32);
    EXPECT_DOUBLE_EQ(shape.variance(), 2.0);
    EXPECT_DOUBLE_EQ(shape.secondDerivative(1.0),
                     gpr::bo::Matern32(2.0).secondDerivative(1.0));
    EXPECT_DOUBLE_EQ(
        gpr::bo::RadialShape(RadialKind::Matern52, 2.0).secondDerivative(1.0),
        gpr::bo::Matern52(2.0).secondDerivative(1.0));
    EXPECT_THROW(gpr::bo::RadialShape(RadialKind::Matern52, 0.0),
                 std::invalid_argument);
    EXPECT_THROW(gpr::bo::RadialShape(static_cast<RadialKind>(17), 1.0),
                 std::invalid_argument);
}

TEST(ScalarLogMarginalLikelihood, MatchesTheDenseFormula)
{
    const ScalarLikelihoodData data =
        smallProblem(RadialKind::SquaredExponential, false, false);
    const ScalarHyperparameters hyper = smallHyperparameters();
    Eigen::MatrixXd covariance = signalCovariance(data.x, data.radial, hyper);
    covariance.diagonal().array() += hyper.noise_variance;
    const Eigen::LLT<Eigen::MatrixXd> factor(covariance);
    const Eigen::MatrixXd lower = factor.matrixL();
    const double n = static_cast<double>(data.y.size());
    const double expected = -0.5 * data.y.dot(factor.solve(data.y)) -
                            lower.diagonal().array().log().sum() -
                            0.5 * n * std::log(2.0 * M_PI);
    EXPECT_NEAR(gpr::bo::scalarLogMarginalLikelihood(data, hyper), expected,
                1e-10);
    EXPECT_EQ(gpr::bo::scalarParameterCount(data), 4);
}

TEST(ScalarLogMarginalLikelihood, IsTheVaguePriorLimitWithABasis)
{
    // Rasmussen and Williams (2006), equations (2.43) and (2.45): with
    // beta ~ N(0, b I) the marginal is N(0, K + b H H^T), and
    // log p + p/2 log(2 pi b) tends to the basis form as b grows.
    const ScalarLikelihoodData data =
        smallProblem(RadialKind::Matern52, true, true);
    const ScalarHyperparameters hyper = smallHyperparameters();
    const double prior_variance = 1e6;
    Eigen::MatrixXd covariance = signalCovariance(data.x, data.radial, hyper);
    covariance.diagonal() += data.noise_variances;
    covariance += prior_variance * data.basis * data.basis.transpose();
    const Eigen::LLT<Eigen::MatrixXd> factor(covariance);
    ASSERT_EQ(factor.info(), Eigen::Success);
    const Eigen::MatrixXd lower = factor.matrixL();
    const double n = static_cast<double>(data.y.size());
    const double p = static_cast<double>(data.basis.cols());
    const double proper = -0.5 * data.y.dot(factor.solve(data.y)) -
                          lower.diagonal().array().log().sum() -
                          0.5 * n * std::log(2.0 * M_PI);
    const double expected =
        proper + 0.5 * p * std::log(2.0 * M_PI * prior_variance);
    EXPECT_NEAR(gpr::bo::scalarLogMarginalLikelihood(data, hyper), expected,
                1e-3);
    EXPECT_EQ(gpr::bo::scalarParameterCount(data), 3);
}

TEST(ScalarLogMarginalLikelihood, GradientMatchesCentralDifferences)
{
    const double step = 1e-5;
    for (RadialKind kind: {RadialKind::SquaredExponential, RadialKind::Matern32,
                           RadialKind::Matern52}) {
        for (bool row_noise: {false, true}) {
            for (bool basis: {false, true}) {
                const ScalarLikelihoodData data =
                    smallProblem(kind, row_noise, basis);
                const ScalarHyperparameters hyper = smallHyperparameters();
                Eigen::VectorXd gradient;
                const double value = gpr::bo::scalarLogMarginalLikelihood(
                    data, hyper, &gradient);
                ASSERT_TRUE(std::isfinite(value));
                ASSERT_EQ(gradient.size(), row_noise ? 3 : 4);
                EXPECT_DOUBLE_EQ(
                    value, gpr::bo::scalarLogMarginalLikelihood(data, hyper));
                for (Eigen::Index k = 0; k < gradient.size(); ++k) {
                    const double forward = gpr::bo::scalarLogMarginalLikelihood(
                        data, shifted(hyper, k, step));
                    const double backward =
                        gpr::bo::scalarLogMarginalLikelihood(
                            data, shifted(hyper, k, -step));
                    const double numeric = (forward - backward) / (2.0 * step);
                    EXPECT_NEAR(gradient[k], numeric,
                                1e-6 * std::max(1.0, std::abs(numeric)))
                        << "kind " << static_cast<int>(kind) << " row_noise "
                        << row_noise << " basis " << basis << " parameter "
                        << k;
                }
            }
        }
    }
}

TEST(ScalarLogMarginalLikelihood, GradientCoversACategoricalAxis)
{
    // The second axis holds three labels. Its length scale enters through
    // the indicator of unequal labels, not through their difference.
    ScalarLikelihoodData data =
        smallProblem(RadialKind::Matern52, false, false);
    for (Eigen::Index i = 0; i < data.x.rows(); ++i) {
        data.x(i, 1) = 0.5 * static_cast<double>(i % 3);
    }
    data.categorical = {false, true};
    const ScalarHyperparameters hyper = smallHyperparameters();
    Eigen::VectorXd gradient;
    const double value =
        gpr::bo::scalarLogMarginalLikelihood(data, hyper, &gradient);
    ASSERT_TRUE(std::isfinite(value));
    const double step = 1e-5;
    for (Eigen::Index k = 0; k < gradient.size(); ++k) {
        const double numeric = (gpr::bo::scalarLogMarginalLikelihood(
                                    data, shifted(hyper, k, step)) -
                                gpr::bo::scalarLogMarginalLikelihood(
                                    data, shifted(hyper, k, -step))) /
                               (2.0 * step);
        EXPECT_NEAR(gradient[k], numeric,
                    1e-6 * std::max(1.0, std::abs(numeric)))
            << "parameter " << k;
    }
    // Relabelling the categories leaves the likelihood unchanged; an
    // ordered axis would not.
    ScalarLikelihoodData relabelled = data;
    for (Eigen::Index i = 0; i < data.x.rows(); ++i) {
        relabelled.x(i, 1) = 7.0 - 3.0 * data.x(i, 1) * data.x(i, 1);
    }
    EXPECT_NEAR(gpr::bo::scalarLogMarginalLikelihood(relabelled, hyper), value,
                1e-12);
    ScalarLikelihoodData ordered = relabelled;
    ordered.categorical.clear();
    EXPECT_GT(
        std::abs(gpr::bo::scalarLogMarginalLikelihood(ordered, hyper) - value),
        1e-3);
    data.categorical = {true};
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);

    gpr::bo::ScalarSurrogate surrogate(2, RadialKind::Matern52);
    surrogate.setCategorical({false, true});
    EXPECT_EQ(surrogate.categorical().size(), 2U);
    surrogate.setHyperparameters(hyper);
    surrogate.setObservations(relabelled.x, relabelled.y);
    ASSERT_TRUE(surrogate.fit());
    ASSERT_DOUBLE_EQ(surrogate.process().effectiveNugget(), 0.0);
    EXPECT_NEAR(surrogate.logMarginalLikelihood(), value, 1e-9);
    EXPECT_THROW(surrogate.setCategorical({true}), std::invalid_argument);
}

TEST(ScalarLogMarginalLikelihood, RejectsInconsistentInputs)
{
    ScalarLikelihoodData data =
        smallProblem(RadialKind::SquaredExponential, false, false);
    ScalarHyperparameters hyper = smallHyperparameters();
    hyper.length_scales.resize(1);
    hyper.length_scales << 0.3;
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);
    hyper = smallHyperparameters();
    hyper.signal_variance = 0.0;
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);
    hyper = smallHyperparameters();
    hyper.noise_variance = -1.0;
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);
    hyper = smallHyperparameters();
    hyper.length_scales[1] = 0.0;
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);
    hyper = smallHyperparameters();
    data.noise_variances = Eigen::VectorXd::Constant(3, 0.1);
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);
    data.noise_variances.resize(0);
    data.basis = Eigen::MatrixXd::Ones(3, 1);
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);
    data.basis.resize(0, 0);
    data.y.conservativeResize(5);
    EXPECT_THROW(gpr::bo::scalarLogMarginalLikelihood(data, hyper),
                 std::invalid_argument);

    // A basis function that vanishes on every row leaves H^T K^-1 H
    // singular.
    ScalarLikelihoodData singular =
        smallProblem(RadialKind::SquaredExponential, false, false);
    singular.basis = Eigen::MatrixXd::Zero(singular.x.rows(), 2);
    singular.basis.col(0).setOnes();
    EXPECT_EQ(gpr::bo::scalarLogMarginalLikelihood(singular, hyper),
              -std::numeric_limits<double>::infinity());
}

TEST(ScalarGaussianProcess, ReportsTheLogMarginalLikelihoodOfItsFit)
{
    for (bool basis: {false, true}) {
        const ScalarLikelihoodData data =
            smallProblem(RadialKind::Matern52, true, basis);
        const ScalarHyperparameters hyper = smallHyperparameters();
        gpr::bo::ScalarGaussianProcess process(gpr::bo::stationaryKernel(
            gpr::bo::ScaledEuclideanDistance(hyper.length_scales),
            gpr::bo::Matern52(hyper.signal_variance)));
        EXPECT_THROW((void)process.logMarginalLikelihood(), std::logic_error);
        if (basis) {
            process.setMeanBasis(
                [](const Eigen::Ref<const Eigen::VectorXd>& point)
                    -> Eigen::VectorXd {
                    Eigen::VectorXd values(3);
                    values << 1.0, point[0], point[1];
                    return values;
                });
        }
        ASSERT_TRUE(process.fit(data.x, data.y, data.noise_variances));
        ASSERT_DOUBLE_EQ(process.effectiveNugget(), 0.0);
        EXPECT_NEAR(process.logMarginalLikelihood(),
                    gpr::bo::scalarLogMarginalLikelihood(data, hyper), 1e-9)
            << "basis " << basis;
    }
}

TEST(ScalarHyperparameterFit, RecoversTheHyperparametersOfAPriorDraw)
{
    // 240 rows on the unit square, squared exponential, shared noise.
    // Stated tolerance: each length scale within a factor 1.4, the signal
    // variance within a factor 2 and the noise variance within a factor
    // 1.6 of the values the draw was generated with.
    gpr::bo::SplitMix64 generator(7919ULL);
    ScalarHyperparameters truth;
    truth.length_scales.resize(2);
    truth.length_scales << 0.1, 0.2;
    truth.signal_variance = 2.0;
    truth.noise_variance = 0.05;
    ScalarLikelihoodData data;
    data.radial = RadialKind::SquaredExponential;
    data.x = uniformPoints(generator, 240, 2);
    data.y = priorDraw(generator, data.x, data.radial, truth);
    Eigen::VectorXd noise(240);
    gpr::bo::fillStandardNormal(generator, noise);
    data.y += std::sqrt(truth.noise_variance) * noise;

    ScalarHyperparameters initial;
    initial.length_scales = Eigen::VectorXd::Constant(1, 0.5);
    initial.signal_variance = 1.0;
    initial.noise_variance = 0.2;
    gpr::bo::ScalarFitConfig config;
    config.starts = 4;
    const gpr::bo::ScalarFitResult result =
        gpr::bo::fitScalarHyperparameters(data, initial, config);
    EXPECT_EQ(result.starts, 4);
    EXPECT_GE(result.converged_starts, 0);
    EXPECT_LE(result.converged_starts, result.starts);
    EXPECT_GT(result.evaluations, 4);
    const double at_truth = gpr::bo::scalarLogMarginalLikelihood(data, truth);
    EXPECT_GE(result.log_marginal_likelihood, at_truth - 1e-6);
    EXPECT_NEAR(
        result.log_marginal_likelihood,
        gpr::bo::scalarLogMarginalLikelihood(data, result.hyperparameters),
        1e-9);
    const ScalarHyperparameters& fitted = result.hyperparameters;
    ASSERT_EQ(fitted.length_scales.size(), 2);
    EXPECT_LT(std::abs(std::log(fitted.length_scales[0] / 0.1)), std::log(1.4));
    EXPECT_LT(std::abs(std::log(fitted.length_scales[1] / 0.2)), std::log(1.4));
    EXPECT_LT(std::abs(std::log(fitted.signal_variance / 2.0)), std::log(2.0));
    EXPECT_LT(std::abs(std::log(fitted.noise_variance / 0.05)), std::log(1.6));

    // The gradient is small at an interior optimum: the likelihood changes
    // by hundreds per unit of a log length scale away from it.
    Eigen::VectorXd gradient;
    gpr::bo::scalarLogMarginalLikelihood(data, fitted, &gradient);
    EXPECT_LT(gradient.cwiseAbs().maxCoeff(), 0.5);
}

TEST(ScalarHyperparameterFit, KeepsRowNoiseAndFitsTheRestUnderAConstantMean)
{
    // 200 rows on [0, 4], Matern 5/2, a constant mean of 5 and a known
    // noise variance per row. Stated tolerance: the length scale within a
    // factor 1.4 and the signal variance within a factor 2.
    gpr::bo::SplitMix64 generator(104729ULL);
    ScalarHyperparameters truth;
    truth.length_scales = Eigen::VectorXd::Constant(1, 0.1);
    truth.signal_variance = 1.5;
    ScalarLikelihoodData data;
    data.radial = RadialKind::Matern52;
    data.x = 4.0 * uniformPoints(generator, 200, 1);
    data.y = priorDraw(generator, data.x, data.radial, truth);
    data.noise_variances.resize(200);
    Eigen::VectorXd noise(200);
    gpr::bo::fillStandardNormal(generator, noise);
    for (int i = 0; i < 200; ++i) {
        data.noise_variances[i] = i % 2 == 0 ? 0.01 : 0.09;
        data.y[i] += 5.0 + std::sqrt(data.noise_variances[i]) * noise[i];
    }
    data.basis = Eigen::MatrixXd::Ones(200, 1);

    ScalarHyperparameters initial;
    initial.length_scales = Eigen::VectorXd::Constant(1, 0.4);
    initial.signal_variance = 0.5;
    initial.noise_variance = 123.0;
    gpr::bo::ScalarFitConfig config;
    config.starts = 4;
    const gpr::bo::ScalarFitResult result =
        gpr::bo::fitScalarHyperparameters(data, initial, config);
    EXPECT_GE(result.log_marginal_likelihood,
              gpr::bo::scalarLogMarginalLikelihood(data, truth) - 1e-6);
    EXPECT_LT(std::abs(std::log(result.hyperparameters.length_scales[0] / 0.1)),
              std::log(1.4));
    EXPECT_LT(std::abs(std::log(result.hyperparameters.signal_variance / 1.5)),
              std::log(2.0));
    EXPECT_DOUBLE_EQ(result.hyperparameters.noise_variance, 0.0);
}

TEST(ScalarHyperparameterFit, StaysInsideTheBox)
{
    const ScalarLikelihoodData data =
        smallProblem(RadialKind::SquaredExponential, false, false);
    gpr::bo::ScalarFitConfig config;
    config.starts = 3;
    config.bounds.length_scale_lower = Eigen::VectorXd::Constant(1, 0.5);
    config.bounds.length_scale_upper = Eigen::VectorXd::Constant(1, 0.6);
    config.bounds.signal_variance_lower = 0.2;
    config.bounds.signal_variance_upper = 0.3;
    config.bounds.noise_variance_lower = 0.01;
    config.bounds.noise_variance_upper = 0.02;
    const gpr::bo::ScalarFitResult result =
        gpr::bo::fitScalarHyperparameters(data, smallHyperparameters(), config);
    const double slack = 1e-12;
    for (int dim = 0; dim < 2; ++dim) {
        EXPECT_GE(result.hyperparameters.length_scales[dim], 0.5 - slack);
        EXPECT_LE(result.hyperparameters.length_scales[dim], 0.6 + slack);
    }
    EXPECT_GE(result.hyperparameters.signal_variance, 0.2 - slack);
    EXPECT_LE(result.hyperparameters.signal_variance, 0.3 + slack);
    EXPECT_GE(result.hyperparameters.noise_variance, 0.01 - slack);
    EXPECT_LE(result.hyperparameters.noise_variance, 0.02 + slack);

    const gpr::bo::ScalarFitBounds defaults =
        gpr::bo::defaultScalarFitBounds(data);
    EXPECT_EQ(defaults.length_scale_lower.size(), 2);
    EXPECT_GT(defaults.length_scale_upper[0], defaults.length_scale_lower[0]);
    EXPECT_GT(defaults.signal_variance_upper, defaults.signal_variance_lower);
    EXPECT_GT(defaults.noise_variance_upper, defaults.noise_variance_lower);

    gpr::bo::ScalarFitConfig invalid = config;
    invalid.starts = 0;
    EXPECT_THROW(gpr::bo::fitScalarHyperparameters(data, smallHyperparameters(),
                                                   invalid),
                 std::invalid_argument);
    invalid = config;
    invalid.bounds.signal_variance_upper = 0.1;
    EXPECT_THROW(gpr::bo::fitScalarHyperparameters(data, smallHyperparameters(),
                                                   invalid),
                 std::invalid_argument);
    invalid = config;
    invalid.bounds.length_scale_lower = Eigen::VectorXd::Constant(3, 0.5);
    EXPECT_THROW(gpr::bo::fitScalarHyperparameters(data, smallHyperparameters(),
                                                   invalid),
                 std::invalid_argument);
    invalid = config;
    invalid.bounds.noise_variance_upper = 0.001;
    EXPECT_THROW(gpr::bo::fitScalarHyperparameters(data, smallHyperparameters(),
                                                   invalid),
                 std::invalid_argument);
    invalid = config;
    invalid.bounds.length_scale_upper = Eigen::VectorXd::Constant(1, 0.1);
    EXPECT_THROW(gpr::bo::fitScalarHyperparameters(data, smallHyperparameters(),
                                                   invalid),
                 std::invalid_argument);
}

TEST(ScalarSurrogate, FitsItsHyperparametersAndPredicts)
{
    gpr::bo::SplitMix64 generator(31337ULL);
    const Eigen::MatrixXd x = uniformPoints(generator, 40, 1);
    Eigen::VectorXd y(40);
    for (int i = 0; i < 40; ++i) {
        y[i] = std::sin(6.0 * x(i, 0)) + 0.1 * (generator.uniformOpen() - 0.5);
    }
    gpr::bo::ScalarSurrogate surrogate(1, RadialKind::SquaredExponential);
    EXPECT_EQ(surrogate.dimension(), 1);
    EXPECT_EQ(surrogate.radialKind(), RadialKind::SquaredExponential);
    EXPECT_FALSE(surrogate.fitted());
    EXPECT_FALSE(surrogate.fit());
    EXPECT_THROW(surrogate.optimizeHyperparameters(), std::logic_error);
    Eigen::VectorXd mean;
    Eigen::VectorXd deviation;
    Eigen::MatrixXd queries(2, 1);
    queries << 0.25, 0.75;
    EXPECT_THROW(surrogate.predict(queries, mean, deviation), std::logic_error);

    surrogate.setObservations(x, y);
    EXPECT_EQ(surrogate.observationCount(), 40);
    EXPECT_FALSE(surrogate.hasRowNoise());
    ScalarHyperparameters initial;
    initial.length_scales = Eigen::VectorXd::Constant(1, 1.0);
    initial.signal_variance = 1.0;
    initial.noise_variance = 0.1;
    surrogate.setHyperparameters(initial);
    ASSERT_TRUE(surrogate.fit());
    const double before = surrogate.logMarginalLikelihood();
    gpr::bo::ScalarFitConfig config;
    config.starts = 4;
    const gpr::bo::ScalarFitResult result =
        surrogate.optimizeHyperparameters(config);
    ASSERT_TRUE(surrogate.fitted());
    EXPECT_GT(result.log_marginal_likelihood, before);
    EXPECT_TRUE(std::isfinite(surrogate.logMarginalLikelihood()));
    EXPECT_LT(surrogate.hyperparameters().noise_variance, 0.05);

    surrogate.predict(queries, mean, deviation);
    EXPECT_NEAR(mean[0], std::sin(1.5), 0.1);
    EXPECT_NEAR(mean[1], std::sin(4.5), 0.1);
    Eigen::VectorXd noisy_mean;
    Eigen::VectorXd noisy_deviation;
    surrogate.predictObservation(queries, Eigen::VectorXd::Constant(1, 0.04),
                                 noisy_mean, noisy_deviation);
    EXPECT_NEAR(noisy_deviation[0] * noisy_deviation[0],
                deviation[0] * deviation[0] + 0.04, 1e-12);
    EXPECT_EQ(surrogate.process().observationCount(), 40);
    EXPECT_EQ(surrogate.inputs().rows(), 40);
    EXPECT_EQ(surrogate.outputs().size(), 40);
}

TEST(ScalarSurrogate, UsesRowNoiseAndTheBuiltInBases)
{
    Eigen::MatrixXd x(5, 2);
    x << 0.0, 0.0, 0.3, 0.9, 0.5, 0.2, 0.8, 0.6, 1.0, 1.0;
    Eigen::VectorXd y(5);
    for (int i = 0; i < 5; ++i)
        y[i] = 1.0 + 2.0 * x(i, 0) - x(i, 1);
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(5, 1e-8);
    gpr::bo::ScalarSurrogate surrogate(2);
    EXPECT_EQ(surrogate.radialKind(), RadialKind::Matern52);
    ScalarHyperparameters hyper;
    hyper.length_scales = Eigen::VectorXd::Constant(1, 0.5);
    hyper.signal_variance = 1.0;
    hyper.noise_variance = 0.25;
    surrogate.setHyperparameters(hyper);
    EXPECT_EQ(surrogate.hyperparameters().length_scales.size(), 2);
    surrogate.setObservations(x, y, noise);
    EXPECT_TRUE(surrogate.hasRowNoise());
    EXPECT_EQ(surrogate.rowNoiseVariances().size(), 5);

    surrogate.setMeanBasis(gpr::bo::MeanBasisKind::Affine);
    ASSERT_TRUE(surrogate.fit());
    const Eigen::VectorXd& beta = surrogate.process().meanCoefficients();
    ASSERT_EQ(beta.size(), 3);
    EXPECT_NEAR(beta[0], 1.0, 1e-6);
    EXPECT_NEAR(beta[1], 2.0, 1e-6);
    EXPECT_NEAR(beta[2], -1.0, 1e-6);
    EXPECT_EQ(surrogate.likelihoodData().basis.cols(), 3);

    surrogate.setMeanBasis(gpr::bo::MeanBasisKind::Constant);
    ASSERT_TRUE(surrogate.fit());
    EXPECT_EQ(surrogate.process().meanCoefficients().size(), 1);
    surrogate.setMeanBasis(gpr::bo::MeanBasisKind::None);
    ASSERT_TRUE(surrogate.fit());
    EXPECT_EQ(surrogate.process().meanCoefficients().size(), 0);
    EXPECT_EQ(surrogate.likelihoodData().basis.cols(), 0);
    surrogate.setMeanBasis(
        [](const Eigen::Ref<const Eigen::VectorXd>& point) -> Eigen::VectorXd {
            return Eigen::VectorXd::Constant(1, point[0]);
        });
    ASSERT_TRUE(surrogate.fit());
    EXPECT_EQ(surrogate.process().meanCoefficients().size(), 1);

    // The shared noise variance is not fitted while rows carry their own.
    surrogate.setMeanBasis(gpr::bo::MeanBasisKind::Constant);
    gpr::bo::ScalarFitConfig config;
    config.starts = 2;
    surrogate.optimizeHyperparameters(config);
    EXPECT_DOUBLE_EQ(surrogate.hyperparameters().noise_variance, 0.25);

    surrogate.setRadialKind(RadialKind::Matern32);
    EXPECT_FALSE(surrogate.fitted());
    EXPECT_EQ(surrogate.radialKind(), RadialKind::Matern32);
    ASSERT_TRUE(surrogate.fit());
}

TEST(ScalarSurrogate, RejectsInvalidInput)
{
    EXPECT_THROW(gpr::bo::ScalarSurrogate(0), std::invalid_argument);
    gpr::bo::ScalarSurrogate surrogate(2);
    Eigen::MatrixXd x(2, 2);
    x << 0.0, 0.0, 1.0, 1.0;
    Eigen::VectorXd y(2);
    y << 0.0, 1.0;
    EXPECT_THROW(surrogate.setObservations(x.leftCols(1), y),
                 std::invalid_argument);
    EXPECT_THROW(surrogate.setObservations(x, Eigen::VectorXd::Zero(3)),
                 std::invalid_argument);
    EXPECT_THROW(surrogate.setObservations(x, y, Eigen::VectorXd::Zero(3)),
                 std::invalid_argument);
    EXPECT_THROW(
        surrogate.setObservations(x, y, Eigen::VectorXd::Constant(2, -1.0)),
        std::invalid_argument);
    Eigen::VectorXd bad = y;
    bad[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(surrogate.setObservations(x, bad), std::invalid_argument);

    ScalarHyperparameters hyper;
    hyper.length_scales = Eigen::VectorXd::Constant(3, 0.5);
    EXPECT_THROW(surrogate.setHyperparameters(hyper), std::invalid_argument);
    hyper.length_scales = Eigen::VectorXd::Constant(2, -0.5);
    EXPECT_THROW(surrogate.setHyperparameters(hyper), std::invalid_argument);
    hyper.length_scales = Eigen::VectorXd::Constant(2, 0.5);
    hyper.signal_variance = 0.0;
    EXPECT_THROW(surrogate.setHyperparameters(hyper), std::invalid_argument);
    hyper.signal_variance = 1.0;
    hyper.noise_variance = -1.0;
    EXPECT_THROW(surrogate.setHyperparameters(hyper), std::invalid_argument);
    EXPECT_THROW(surrogate.setMeanBasis(static_cast<gpr::bo::MeanBasisKind>(9)),
                 std::invalid_argument);
    EXPECT_THROW(surrogate.setRadialKind(static_cast<RadialKind>(9)),
                 std::invalid_argument);
}
