// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "FreeEnergyTestData.h"
#include "gpr/bo/FreeEnergySurrogate.h"

namespace {

using gpr::bo::FreeEnergyObservations;
using gpr::bo::FreeEnergySurrogate;
using gpr::bo::FreeEnergySurrogateConfig;

FreeEnergySurrogate trainedQuartic(const FreeEnergyObservations& data)
{
    FreeEnergySurrogate surrogate(1, FreeEnergySurrogateConfig{});
    surrogate.train(data);
    return surrogate;
}

FreeEnergySurrogate trainedWell(bool ard)
{
    FreeEnergySurrogateConfig config;
    config.ard = ard;
    FreeEnergySurrogate surrogate(2, config);
    surrogate.train(fes_test::observeWell(
        fes_test::grid2(-1.6, 1.6, 7, -1.0, 1.0, 5), 1e-6, 1e-6));
    return surrogate;
}

double rmsError(const FreeEnergySurrogate& surrogate)
{
    const Eigen::MatrixXd grid = fes_test::linspace(-1.4, 1.4, 57);
    Eigen::VectorXd mean;
    surrogate.predict(grid, mean, nullptr, nullptr);
    double squares = 0.0;
    for (Eigen::Index i = 0; i < grid.rows(); ++i) {
        const double error = mean[i] - fes_test::quartic(grid(i, 0));
        squares += error * error;
    }
    return std::sqrt(squares / static_cast<double>(grid.rows()));
}

}  // namespace

TEST(FreeEnergySurrogate, CovarianceMatchesHermiteClosedForm)
{
    const Eigen::Vector2d x(0.3, -0.7);
    const Eigen::Vector2d y(-0.4, 0.25);
    const Eigen::Vector2d lengthscales(0.8, 1.3);
    const std::vector<std::vector<int>> operands = {{},     {0},    {1},
                                                    {0, 0}, {0, 1}, {1, 1}};
    for (const auto& left: operands) {
        for (const auto& right: operands) {
            const double computed = FreeEnergySurrogate::priorCovariance(
                left, x, right, y, lengthscales, 1.7);
            const long double reference = fes_test::hermiteCovariance(
                left, x, right, y, lengthscales, 1.7);
            EXPECT_NEAR(
                computed, static_cast<double>(reference),
                1e-12 * (1.0 + std::abs(static_cast<double>(reference))))
                << "left order " << left.size() << " right order "
                << right.size();
        }
    }
    EXPECT_THROW((void)FreeEnergySurrogate::priorCovariance({0, 0, 0}, x, {}, y,
                                                            lengthscales, 1.0),
                 std::invalid_argument);
    EXPECT_THROW((void)FreeEnergySurrogate::priorCovariance({2}, x, {}, y,
                                                            lengthscales, 1.0),
                 std::invalid_argument);
}

TEST(FreeEnergySurrogate, MarginalGradientMatchesFiniteDifferences)
{
    for (const bool ard: {false, true}) {
        FreeEnergySurrogateConfig config;
        config.ard = ard;
        const FreeEnergySurrogate surrogate(2, config);
        FreeEnergyObservations data = fes_test::observeWell(
            fes_test::grid2(-1.5, 1.5, 4, -1.0, 1.0, 3), 1e-3, 1e-3);
        data.gradient_present[1] = false;
        data.gradient_present[6] = false;
        const Eigen::VectorXd w =
            ard ? Eigen::VectorXd(Eigen::Vector3d(0.4, -0.2, 0.3))
                : Eigen::VectorXd(Eigen::Vector2d(0.4, -0.1));
        Eigen::VectorXd gradient;
        const double energy = surrogate.marginalObjective(data, w, &gradient);
        ASSERT_TRUE(std::isfinite(energy));
        ASSERT_EQ(gradient.size(), w.size());
        for (Eigen::Index k = 0; k < w.size(); ++k) {
            const double step = 1e-5;
            Eigen::VectorXd plus = w;
            Eigen::VectorXd minus = w;
            plus[k] += step;
            minus[k] -= step;
            const double numeric =
                (surrogate.marginalObjective(data, plus, nullptr) -
                 surrogate.marginalObjective(data, minus, nullptr)) /
                (2.0 * step);
            EXPECT_NEAR(gradient[k], numeric, 1e-5 * (1.0 + std::abs(numeric)))
                << "ard " << ard << " parameter " << k;
        }
    }
}

TEST(FreeEnergySurrogate, FitLowersTheMarginalObjective)
{
    const FreeEnergyObservations data =
        fes_test::observeQuartic(fes_test::linspace(-1.5, 1.5, 7), 1e-4, 1e-4);
    FreeEnergySurrogateConfig fixed;
    fixed.max_iter = 0;
    FreeEnergySurrogate initial(1, fixed);
    initial.train(data);
    const FreeEnergySurrogate fitted = trainedQuartic(data);
    EXPECT_EQ(initial.fitReport().stop_reason, "fixed");
    EXPECT_GT(fitted.fitReport().iterations, 0);
    const Eigen::Vector2d start(std::log(initial.signalVariance()),
                                std::log(initial.lengthscales()[0]));
    EXPECT_EQ(initial.fitReport().objective,
              initial.fitReport().negative_log_marginal_likelihood);
    EXPECT_LT(fitted.fitReport().objective,
              fitted.mapObjective(data, start, nullptr));
    const Eigen::Vector2d w(std::log(fitted.signalVariance()),
                            std::log(fitted.lengthscales()[0]));
    EXPECT_NEAR(fitted.marginalObjective(data, w, nullptr),
                fitted.fitReport().negative_log_marginal_likelihood, 1e-9);
}

TEST(FreeEnergySurrogate, TheReportedObjectiveIsTheOneTheFitMinimised)
{
    const FreeEnergyObservations data =
        fes_test::observeQuartic(fes_test::linspace(-1.5, 1.5, 7), 1e-4, 1e-4);
    FreeEnergySurrogateConfig config;
    config.tol_func = 1e-12;
    config.tol_sol = 1e-12;
    FreeEnergySurrogate fitted(1, config);
    fitted.train(data);
    const Eigen::Vector2d w(std::log(fitted.signalVariance()),
                            std::log(fitted.lengthscales()[0]));
    Eigen::VectorXd map_gradient;
    Eigen::VectorXd marginal_gradient;
    const double map = fitted.mapObjective(data, w, &map_gradient);
    const double marginal =
        fitted.marginalObjective(data, w, &marginal_gradient);
    EXPECT_NEAR(fitted.fitReport().objective, map, 1e-9 * std::abs(map));
    EXPECT_NEAR(fitted.fitReport().negative_log_marginal_likelihood, marginal,
                1e-9 * std::abs(marginal));
    // Converged tightly, the fit stops where the penalised objective is
    // stationary, which is not where the bare marginal likelihood is.
    EXPECT_GT(std::abs(map - marginal), 1e-3);
    EXPECT_LT(map_gradient.norm(), 1e-4);
    EXPECT_GT(marginal_gradient.norm(), 10.0 * map_gradient.norm());
}

// Near-exact data make the weights large, so a predicted value carries a
// cancellation error near 1e-11. A step of 1e-3 keeps that error below 1e-7
// after differencing, while the truncation error h^2 / 6 times the third or
// fourth derivative of the well (at most 25 on these queries) stays below
// 5e-6.
TEST(FreeEnergySurrogate, PredictedGradientMatchesFiniteDifferences)
{
    constexpr double step = 1e-3;
    for (const bool ard: {false, true}) {
        const FreeEnergySurrogate surrogate = trainedWell(ard);
        Eigen::MatrixXd queries(3, 2);
        queries << 0.37, -0.21, -1.05, 0.4, 0.0, 0.0;
        Eigen::VectorXd mean;
        Eigen::MatrixXd gradient;
        surrogate.predict(queries, mean, &gradient, nullptr);
        for (Eigen::Index q = 0; q < queries.rows(); ++q) {
            for (int axis = 0; axis < 2; ++axis) {
                Eigen::MatrixXd shifted(2, 2);
                shifted.row(0) = queries.row(q);
                shifted.row(1) = queries.row(q);
                shifted(0, axis) += step;
                shifted(1, axis) -= step;
                Eigen::VectorXd values;
                surrogate.predict(shifted, values, nullptr, nullptr);
                const double numeric = (values[0] - values[1]) / (2.0 * step);
                EXPECT_NEAR(gradient(q, axis), numeric, 1e-5)
                    << "ard " << ard << " query " << q << " axis " << axis;
            }
            const Eigen::MatrixXd hessian =
                surrogate.meanHessian(queries.row(q).transpose());
            for (int axis = 0; axis < 2; ++axis) {
                Eigen::MatrixXd shifted(2, 2);
                shifted.row(0) = queries.row(q);
                shifted.row(1) = queries.row(q);
                shifted(0, axis) += step;
                shifted(1, axis) -= step;
                Eigen::VectorXd unused;
                Eigen::MatrixXd gradients;
                surrogate.predict(shifted, unused, &gradients, nullptr);
                for (int other = 0; other < 2; ++other) {
                    const double numeric =
                        (gradients(0, other) - gradients(1, other)) /
                        (2.0 * step);
                    EXPECT_NEAR(hessian(axis, other), numeric, 1e-5)
                        << "ard " << ard << " query " << q;
                }
            }
        }
        EXPECT_NEAR(gradient(2, 0), 0.0, 5e-2);
        EXPECT_NEAR(mean[2], 1.0, 2e-2);
    }
}

TEST(FreeEnergySurrogate, GradientsSharpenSparseValues)
{
    const Eigen::MatrixXd points = fes_test::linspace(-1.5, 1.5, 5);
    const double energy_only =
        rmsError(trainedQuartic(fes_test::observeQuartic(points, 1e-6, -1.0)));
    const double with_gradients =
        rmsError(trainedQuartic(fes_test::observeQuartic(points, 1e-6, 1e-6)));
    EXPECT_LT(with_gradients, 0.25 * energy_only);
    EXPECT_LT(with_gradients, 0.05);
}

TEST(FreeEnergySurrogate, MaskedGradientRowsAreNotRead)
{
    FreeEnergyObservations data =
        fes_test::observeQuartic(fes_test::linspace(-1.5, 1.5, 6), 1e-4, 1e-4);
    FreeEnergyObservations poisoned = data;
    data.gradient_present[2] = false;
    poisoned.gradient_present[2] = false;
    poisoned.gradients(2, 0) = std::nan("");
    poisoned.gradient_noise(2, 0) = -1.0;
    const Eigen::MatrixXd grid = fes_test::linspace(-1.2, 1.2, 9);
    Eigen::VectorXd clean_mean;
    Eigen::VectorXd poisoned_mean;
    trainedQuartic(data).predict(grid, clean_mean, nullptr, nullptr);
    trainedQuartic(poisoned).predict(grid, poisoned_mean, nullptr, nullptr);
    EXPECT_EQ(trainedQuartic(data).observationCount(), 6);
    for (Eigen::Index i = 0; i < grid.rows(); ++i) {
        EXPECT_DOUBLE_EQ(clean_mean[i], poisoned_mean[i]);
    }
}

TEST(FreeEnergySurrogate, RescalingACoordinateLeavesPredictionsConsistent)
{
    // y in a unit 50 times smaller: its gradients shrink by 50 and their
    // variances by 2500, and every prediction must follow exactly.
    constexpr double factor = 50.0;
    const FreeEnergyObservations data = fes_test::observeWell(
        fes_test::grid2(-1.6, 1.6, 7, -1.0, 1.0, 5), 1e-4, 1e-4);
    FreeEnergyObservations scaled = data;
    scaled.points.col(1) *= factor;
    scaled.gradients.col(1) /= factor;
    scaled.gradient_noise.col(1) /= factor * factor;
    const Eigen::MatrixXd queries = fes_test::grid2(-1.3, 1.1, 5, -0.8, 0.7, 4);
    Eigen::MatrixXd scaled_queries = queries;
    scaled_queries.col(1) *= factor;
    // Unfitted, the two surrogates differ only by rounding. A fit stops on a
    // step tolerance, and the objective is nearly flat along the y
    // lengthscale, so the two fits agree only to about 1e-5 there.
    for (const int max_iter: {0, 400}) {
        SCOPED_TRACE("max_iter " + std::to_string(max_iter));
        const double lengthscale_tolerance = max_iter == 0 ? 1e-12 : 1e-4;
        const double tolerance = max_iter == 0 ? 1e-7 : 1e-6;
        FreeEnergySurrogateConfig config;
        config.ard = true;
        config.max_iter = max_iter;
        config.tol_func = 1e-12;
        config.tol_sol = 1e-12;
        FreeEnergySurrogate original(2, config);
        FreeEnergySurrogate rescaled(2, config);
        original.train(data);
        rescaled.train(scaled);
        EXPECT_NEAR(
            rescaled.lengthscales()[1], factor * original.lengthscales()[1],
            lengthscale_tolerance * factor * original.lengthscales()[1]);
        Eigen::VectorXd mean, scaled_mean, variance, scaled_variance;
        Eigen::MatrixXd gradient, scaled_gradient;
        original.predict(queries, mean, &gradient, &variance);
        rescaled.predict(scaled_queries, scaled_mean, &scaled_gradient,
                         &scaled_variance);
        for (Eigen::Index i = 0; i < queries.rows(); ++i) {
            EXPECT_NEAR(scaled_mean[i], mean[i],
                        tolerance * (1.0 + std::abs(mean[i])))
                << "query " << i;
            EXPECT_NEAR(scaled_gradient(i, 0), gradient(i, 0),
                        tolerance * (1.0 + std::abs(gradient(i, 0))));
            EXPECT_NEAR(factor * scaled_gradient(i, 1), gradient(i, 1),
                        tolerance * (1.0 + std::abs(gradient(i, 1))));
            EXPECT_NEAR(scaled_variance[i], variance[i],
                        tolerance * original.signalVariance());
        }
    }
}

TEST(FreeEnergySurrogate, GradientNoiseIsSeparateFromValueNoise)
{
    const FreeEnergyObservations data = fes_test::observeWell(
        fes_test::grid2(-1.6, 1.6, 7, -1.0, 1.0, 5), 1e-4, 1e-4);
    FreeEnergySurrogateConfig config;
    config.max_iter = 0;
    FreeEnergySurrogate derived(2, config);
    derived.train(data);
    const Eigen::RowVectorXd centre = data.points.colwise().mean();
    const Eigen::VectorXd spread_squared =
        (data.points.rowwise() - centre).array().square().colwise().mean();
    ASSERT_EQ(derived.gradientNoiseVariance().size(), 2);
    for (int k = 0; k < 2; ++k) {
        EXPECT_DOUBLE_EQ(derived.gradientNoiseVariance()[k],
                         (config.noise_variance + config.jitter_variance) /
                             spread_squared[k]);
    }

    config.gradient_noise_variance = Eigen::Vector2d(0.5, 2e-6);
    FreeEnergySurrogate explicit_noise(2, config);
    explicit_noise.train(data);
    EXPECT_TRUE(explicit_noise.gradientNoiseVariance() ==
                config.gradient_noise_variance);
    Eigen::VectorXd derived_mean, explicit_mean;
    const Eigen::MatrixXd query = Eigen::RowVector2d(0.3, 0.2);
    derived.predict(query, derived_mean, nullptr, nullptr);
    explicit_noise.predict(query, explicit_mean, nullptr, nullptr);
    EXPECT_NE(derived_mean[0], explicit_mean[0]);

    FreeEnergySurrogate values_only(2, config);
    values_only.train(fes_test::observeWell(data.points, 1e-4, -1.0));
    EXPECT_EQ(values_only.gradientNoiseVariance().size(), 0);

    config.gradient_noise_variance = Eigen::Vector3d::Ones();
    EXPECT_THROW(FreeEnergySurrogate(2, config), std::invalid_argument);
    config.gradient_noise_variance = Eigen::Vector2d(1.0, -1.0);
    EXPECT_THROW(FreeEnergySurrogate(2, config), std::invalid_argument);
    config.gradient_noise_variance.resize(0);
    FreeEnergyObservations flat = data;
    flat.points.col(1).setConstant(0.25);
    FreeEnergySurrogate no_spread(2, config);
    EXPECT_THROW(no_spread.train(flat), std::invalid_argument);
}

TEST(FreeEnergySurrogate, NoisyValuesAreDownWeighted)
{
    FreeEnergyObservations data =
        fes_test::observeQuartic(fes_test::linspace(-1.5, 1.5, 9), 1e-4, 1e-4);
    const Eigen::Index outlier = 3;
    data.values[outlier] += 0.5;
    const double truth = fes_test::quartic(data.points(outlier, 0));
    const Eigen::MatrixXd at = data.points.row(outlier);
    Eigen::VectorXd trusted;
    trainedQuartic(data).predict(at, trusted, nullptr, nullptr);
    data.value_noise[outlier] = 10.0;
    Eigen::VectorXd discounted;
    trainedQuartic(data).predict(at, discounted, nullptr, nullptr);
    EXPECT_GT(std::abs(trusted[0] - truth), 0.25);
    EXPECT_LT(std::abs(discounted[0] - truth), 0.05);
}

TEST(FreeEnergySurrogate, VarianceCollapsesAtDataAndRecoversThePrior)
{
    const FreeEnergySurrogate surrogate = trainedQuartic(
        fes_test::observeQuartic(fes_test::linspace(-1.5, 1.5, 7), 1e-6, -1.0));
    Eigen::MatrixXd queries(3, 1);
    queries << 0.5, 0.75, 40.0;
    Eigen::VectorXd mean;
    Eigen::VectorXd variance;
    surrogate.predict(queries, mean, nullptr, &variance);
    const double prior = surrogate.signalVariance();
    EXPECT_LT(variance[0], 1e-3 * prior);
    EXPECT_GT(variance[1], variance[0]);
    EXPECT_NEAR(variance[2], prior, 1e-9 * prior);
    EXPECT_NEAR(mean[2], surrogate.priorMean(), 1e-9);
    for (Eigen::Index i = 0; i < variance.size(); ++i) {
        EXPECT_GE(variance[i], 0.0);
    }
}

TEST(FreeEnergySurrogate, NoiseFromWeightsIsScaleInvariant)
{
    const Eigen::Vector3d weights(4.0, 1.0, 1e-9);
    const Eigen::VectorXd noise =
        gpr::bo::freeEnergyNoiseFromWeights(weights, 0.01, 1e-3);
    EXPECT_DOUBLE_EQ(noise[0], 0.01);
    EXPECT_DOUBLE_EQ(noise[1], 0.04);
    EXPECT_DOUBLE_EQ(noise[2], 0.01 / 1e-3);
    const Eigen::VectorXd scaled =
        gpr::bo::freeEnergyNoiseFromWeights(1e6 * weights, 0.01, 1e-3);
    for (Eigen::Index i = 0; i < 3; ++i) {
        EXPECT_NEAR(scaled[i], noise[i], 1e-15 * noise[i]);
    }
    EXPECT_THROW(gpr::bo::freeEnergyNoiseFromWeights(Eigen::Vector2d(1.0, 0.0),
                                                     0.01, 1e-3),
                 std::invalid_argument);
    EXPECT_THROW(gpr::bo::freeEnergyNoiseFromWeights(
                     Eigen::Vector2d(1.0, std::nan("")), 0.01, 1e-3),
                 std::invalid_argument);
    EXPECT_THROW(gpr::bo::freeEnergyNoiseFromWeights(weights, 0.0, 1e-3),
                 std::invalid_argument);
    EXPECT_THROW(gpr::bo::freeEnergyNoiseFromWeights(weights, 0.01, 0.0),
                 std::invalid_argument);
    EXPECT_THROW(gpr::bo::freeEnergyNoiseFromWeights(weights, 0.01, 1.5),
                 std::invalid_argument);
}

TEST(FreeEnergySurrogate, NoiseFromWeightsDoesNotOverflowOnLargeWeights)
{
    // reference * max(w) overflows here although every variance is finite.
    const Eigen::VectorXd noise = gpr::bo::freeEnergyNoiseFromWeights(
        Eigen::Vector2d(1e10, 1e9), 1e300, 1e-3);
    EXPECT_DOUBLE_EQ(noise[0], 1e300);
    EXPECT_DOUBLE_EQ(noise[1], 1e301);
    EXPECT_THROW((void)gpr::bo::freeEnergyNoiseFromWeights(
                     Eigen::Vector2d(1.0, 1e-9), 1e300, 1e-12),
                 std::domain_error);
}

TEST(FreeEnergySurrogate, RejectsReportLevelsPastTheOptimizerRange)
{
    FreeEnergySurrogateConfig config;
    config.report_level = 255;
    EXPECT_NO_THROW(FreeEnergySurrogate(1, config));
    config.report_level = 256;
    EXPECT_THROW(FreeEnergySurrogate(1, config), std::invalid_argument);
}

TEST(FreeEnergySurrogate, RejectsInvalidTrainingAndKeepsThePosterior)
{
    const FreeEnergyObservations good =
        fes_test::observeQuartic(fes_test::linspace(-1.5, 1.5, 5), 1e-4, 1e-4);
    FreeEnergySurrogate surrogate = trainedQuartic(good);
    const Eigen::MatrixXd query = Eigen::MatrixXd::Constant(1, 1, 0.2);
    Eigen::VectorXd before;
    surrogate.predict(query, before, nullptr, nullptr);

    std::vector<FreeEnergyObservations> bad(7, good);
    bad[0].values.resize(4);
    bad[1].value_noise[0] = -1.0;
    bad[2].points(0, 0) = std::nan("");
    bad[3].gradient_present.resize(4);
    bad[4].gradients(1, 0) = std::nan("");
    bad[5].points.setConstant(0.5);
    bad[6].values.setConstant(2.0);
    bad[6].gradients.setZero();
    for (const auto& data: bad) {
        EXPECT_THROW(surrogate.train(data), std::invalid_argument);
    }
    Eigen::VectorXd after;
    surrogate.predict(query, after, nullptr, nullptr);
    EXPECT_DOUBLE_EQ(before[0], after[0]);

    FreeEnergySurrogateConfig fixed_signal;
    fixed_signal.signal_variance = 1.0;
    FreeEnergySurrogate constant(1, fixed_signal);
    EXPECT_NO_THROW(constant.train(bad[6]));

    EXPECT_THROW(FreeEnergySurrogate(0, {}), std::invalid_argument);
    FreeEnergySurrogateConfig negative;
    negative.noise_variance = -1.0;
    EXPECT_THROW(FreeEnergySurrogate(1, negative), std::invalid_argument);
    const FreeEnergySurrogate untrained(1, {});
    Eigen::VectorXd unused;
    EXPECT_THROW(untrained.predict(query, unused, nullptr, nullptr),
                 std::logic_error);
    EXPECT_THROW(surrogate.predict(Eigen::MatrixXd::Zero(1, 2), unused, nullptr,
                                   nullptr),
                 std::invalid_argument);
}
