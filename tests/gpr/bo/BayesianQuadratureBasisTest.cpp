// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"

namespace {

using gpr::bo::BayesianQuadratureBasis;
using gpr::bo::BayesianQuadratureConfig;
using gpr::bo::BayesianQuadratureHyperMode;
using gpr::bo::BayesianQuadratureMeasure;
using gpr::bo::BayesianQuadratureMeasureKind;
using gpr::bo::BayesianQuadratureModel;

constexpr double kExact = 1e-12;

BayesianQuadratureConfig fixedConfig(int dimension, double lengthscale,
                                     double signal)
{
    BayesianQuadratureConfig config;
    config.dimension = dimension;
    config.hyper_mode = BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = signal;
    config.lengthscale = lengthscale;
    return config;
}

Eigen::MatrixXd gridPoints1D(const std::vector<double>& coordinates)
{
    Eigen::MatrixXd points(static_cast<Eigen::Index>(coordinates.size()), 1);
    for (std::size_t i = 0; i < coordinates.size(); ++i) {
        points(static_cast<Eigen::Index>(i), 0) = coordinates[i];
    }
    return points;
}

Eigen::MatrixXd points2D()
{
    Eigen::MatrixXd points(7, 2);
    points << 0.10, 0.15, 0.85, 0.20, 0.30, 0.80, 0.70, 0.75, 0.50, 0.45, 0.05,
        0.60, 0.95, 0.95;
    return points;
}

Eigen::VectorXd affine2D(const Eigen::MatrixXd& points, double constant,
                         double a, double b)
{
    Eigen::VectorXd values(points.rows());
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        values[row] = constant + a * points(row, 0) + b * points(row, 1);
    }
    return values;
}

BayesianQuadratureMeasure gaussian(const Eigen::VectorXd& mean,
                                   const Eigen::MatrixXd& covariance)
{
    BayesianQuadratureMeasure measure;
    measure.kind = BayesianQuadratureMeasureKind::Gaussian;
    measure.mean = mean;
    measure.covariance = covariance;
    return measure;
}

struct BasisCase {
    BayesianQuadratureBasis basis;
    bool use_prior_mean;
};

const BasisCase kConstantCases[] = {
    {BayesianQuadratureBasis::FollowConfig, true},
    {BayesianQuadratureBasis::Constant, true},
    {BayesianQuadratureBasis::Constant, false},
    {BayesianQuadratureBasis::Affine, true},
    {BayesianQuadratureBasis::Affine, false},
};

const BasisCase kAffineCases[] = {
    {BayesianQuadratureBasis::Affine, true},
    {BayesianQuadratureBasis::Affine, false},
};

}  // namespace

TEST(BayesianQuadratureBasis, GaussianMeasureIntegratesAConstantExactly)
{
    for (const BasisCase& item: kConstantCases) {
        BayesianQuadratureConfig config = fixedConfig(2, 0.45, 1.0);
        config.basis = item.basis;
        config.use_prior_mean = item.use_prior_mean;
        BayesianQuadratureModel model(config);
        const Eigen::MatrixXd points = points2D();
        model.train(points, Eigen::VectorXd::Constant(points.rows(), 3.7),
                    Eigen::VectorXd::Zero(points.rows()));
        const auto report = model.integrateReport(gaussian(
            Eigen::Vector2d(0.4, 0.55), Eigen::Matrix2d::Identity() * 0.08));
        EXPECT_NEAR(report.mean, 3.7, kExact)
            << "basis " << static_cast<int>(item.basis) << " prior mean "
            << item.use_prior_mean;
        EXPECT_NEAR(report.measure_mass, 1.0, kExact);
    }
}

TEST(BayesianQuadratureBasis, GaussianMeasureIntegratesAnAffineFunctionExactly)
{
    for (const BasisCase& item: kAffineCases) {
        BayesianQuadratureConfig config = fixedConfig(2, 0.45, 1.0);
        config.basis = item.basis;
        config.use_prior_mean = item.use_prior_mean;
        BayesianQuadratureModel model(config);
        const Eigen::MatrixXd points = points2D();
        model.train(points, affine2D(points, 1.1, 2.5, -0.75),
                    Eigen::VectorXd::Zero(points.rows()));
        const Eigen::Vector2d mean(0.4, 0.55);
        const auto report = model.integrateReport(
            gaussian(mean, Eigen::Matrix2d::Identity() * 0.08));
        EXPECT_NEAR(report.mean, 1.1 + 2.5 * mean[0] - 0.75 * mean[1], kExact);
    }
}

TEST(BayesianQuadratureBasis, BoxMeasuresIntegrateAnAffineFunctionExactly)
{
    BayesianQuadratureConfig config = fixedConfig(2, 0.45, 1.0);
    config.basis = BayesianQuadratureBasis::Affine;
    BayesianQuadratureModel model(config);
    const Eigen::MatrixXd points = points2D();
    model.train(points, affine2D(points, 1.1, 2.5, -0.75),
                Eigen::VectorXd::Zero(points.rows()));
    const Eigen::Vector2d lower(0.1, 0.2);
    const Eigen::Vector2d upper(0.9, 0.7);
    const double volume = (upper - lower).prod();
    const Eigen::Vector2d centre = 0.5 * (lower + upper);
    const double truth = volume * (1.1 + 2.5 * centre[0] - 0.75 * centre[1]);
    EXPECT_NEAR(model.integrate(lower, upper).mean, truth, kExact);

    BayesianQuadratureMeasure box;
    box.kind = BayesianQuadratureMeasureKind::UniformBox;
    box.lower = lower;
    box.upper = upper;
    EXPECT_NEAR(model.integrateReport(box).mean, truth / volume, kExact);
}

TEST(BayesianQuadratureBasis, NoBasisDoesNotReproduceAConstant)
{
    BayesianQuadratureConfig config = fixedConfig(2, 0.45, 1.0);
    config.basis = BayesianQuadratureBasis::None;
    BayesianQuadratureModel model(config);
    const Eigen::MatrixXd points = points2D();
    model.train(points, Eigen::VectorXd::Constant(points.rows(), 3.7),
                Eigen::VectorXd::Zero(points.rows()));
    const auto report = model.integrateReport(gaussian(
        Eigen::Vector2d(0.4, 0.55), Eigen::Matrix2d::Identity() * 0.08));
    EXPECT_GT(std::abs(report.mean - 3.7), 1e-3);
}

TEST(BayesianQuadratureBasis, SetBasisAfterTrainingRebuildsThePosterior)
{
    BayesianQuadratureConfig config;
    config.dimension = 2;
    BayesianQuadratureModel model(config);
    const Eigen::MatrixXd points = points2D();
    model.train(points, affine2D(points, 1.1, 2.5, -0.75),
                Eigen::VectorXd::Zero(points.rows()));
    model.setBasis(BayesianQuadratureBasis::Affine);
    EXPECT_EQ(model.basis(), BayesianQuadratureBasis::Affine);
    const Eigen::Vector2d mean(0.4, 0.55);
    const auto report = model.integrateReport(
        gaussian(mean, Eigen::Matrix2d::Identity() * 0.08));
    EXPECT_NEAR(report.mean, 1.1 + 2.5 * mean[0] - 0.75 * mean[1], kExact);
}

TEST(BayesianQuadratureBasis,
     SetBasisRejectsAnUnderdeterminedBasisAndKeepsState)
{
    BayesianQuadratureConfig config = fixedConfig(2, 0.45, 1.0);
    BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(2, 2);
    points << 0.2, 0.2, 0.8, 0.7;
    model.train(points, Eigen::Vector2d(1.0, 2.0), Eigen::Vector2d::Zero());
    EXPECT_THROW(model.setBasis(BayesianQuadratureBasis::Affine),
                 std::invalid_argument);
    EXPECT_EQ(model.basis(), BayesianQuadratureBasis::FollowConfig);
    EXPECT_NO_THROW(
        model.integrate(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones()));
}

TEST(BayesianQuadratureBasis, PredictionReproducesAnAffineFunctionAwayFromData)
{
    for (const BasisCase& item: kAffineCases) {
        BayesianQuadratureConfig config = fixedConfig(2, 0.3, 1.0);
        config.basis = item.basis;
        config.use_prior_mean = item.use_prior_mean;
        BayesianQuadratureModel model(config);
        const Eigen::MatrixXd points = points2D();
        model.train(points, affine2D(points, 1.1, 2.5, -0.75),
                    Eigen::VectorXd::Zero(points.rows()));
        Eigen::MatrixXd queries(2, 2);
        queries << 3.0, -2.0, -1.5, 4.0;
        Eigen::VectorXd mean;
        Eigen::VectorXd variance;
        model.predict(queries, mean, &variance);
        for (Eigen::Index row = 0; row < 2; ++row) {
            EXPECT_NEAR(mean[row],
                        1.1 + 2.5 * queries(row, 0) - 0.75 * queries(row, 1),
                        1e-9);
            EXPECT_GE(variance[row], 0.0);
        }
    }
}

TEST(BayesianQuadratureBasis, AffineBasisCalibratesOnTheAffineMeanModel)
{
    BayesianQuadratureConfig config = fixedConfig(1, 4.0, 1.0);
    config.basis = BayesianQuadratureBasis::Affine;
    BayesianQuadratureModel model(config);
    const Eigen::MatrixXd points = gridPoints1D({0.0, 0.1, 0.3});
    Eigen::VectorXd values(3);
    for (int row = 0; row < 3; ++row)
        values[row] = 3.0 * points(row, 0) + 2.0;
    model.train(points, values, Eigen::VectorXd::Zero(3));
    const auto report = model.integrateReport(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_NEAR(report.mean, 3.5, 1e-9);
    EXPECT_DOUBLE_EQ(report.loo_calibration_scale, 1.0);
    EXPECT_NEAR(report.loo_predictive_scale, 0.0, 1e-9);
    EXPECT_NEAR(report.variance, report.variance_model, 1e-12);
    EXPECT_LT(report.variance, 1e-3);
}

TEST(BayesianQuadratureBasis, CumulativeCorrelationIsOneForNearlyEqualLimits)
{
    BayesianQuadratureConfig config = fixedConfig(1, 4.0, 1.0);
    config.basis = BayesianQuadratureBasis::Affine;
    BayesianQuadratureModel model(config);
    const Eigen::MatrixXd points = gridPoints1D({0.0, 0.1, 0.3});
    Eigen::VectorXd values(3);
    for (int row = 0; row < 3; ++row)
        values[row] = 3.0 * points(row, 0) + 2.0;
    model.train(points, values, Eigen::VectorXd::Zero(3));
    Eigen::MatrixXd uppers(2, 1);
    uppers << 1.0, 0.999999;
    const auto cumulative =
        model.integrateCumulative(Eigen::VectorXd::Constant(1, 0.0), uppers);
    const double correlation =
        cumulative.covariance(0, 1) /
        std::sqrt(cumulative.covariance(0, 0) * cumulative.covariance(1, 1));
    EXPECT_NEAR(correlation, 1.0, 1e-4);
}

TEST(BayesianQuadratureBasis, CumulativeDiagonalMatchesTheMarginalVariances)
{
    for (const BayesianQuadratureBasis basis:
         {BayesianQuadratureBasis::None, BayesianQuadratureBasis::Constant,
          BayesianQuadratureBasis::Affine}) {
        BayesianQuadratureConfig config = fixedConfig(1, 0.35, 1.0);
        config.basis = basis;
        BayesianQuadratureModel model(config);
        const Eigen::MatrixXd points =
            gridPoints1D({0.05, 0.2, 0.45, 0.6, 0.95});
        Eigen::VectorXd values(5);
        for (int row = 0; row < 5; ++row) {
            values[row] = std::sin(4.0 * points(row, 0)) + 0.5;
        }
        model.train(points, values, Eigen::VectorXd::Constant(5, 1e-4));
        Eigen::MatrixXd uppers(3, 1);
        uppers << 0.3, 0.6, 1.0;
        const Eigen::VectorXd lower = Eigen::VectorXd::Zero(1);
        const auto cumulative = model.integrateCumulative(lower, uppers);
        for (Eigen::Index row = 0; row < 3; ++row) {
            const auto report =
                model.integrateReport(lower, Eigen::VectorXd(uppers.row(row)));
            EXPECT_NEAR(cumulative.mean[row], report.mean, kExact);
            EXPECT_NEAR(cumulative.covariance(row, row), report.variance,
                        1e-10 * std::max(1.0, report.variance));
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(
            cumulative.covariance);
        EXPECT_GE(solver.eigenvalues().minCoeff(), -1e-12);
    }
}

TEST(BayesianQuadratureBasis, CumulativeOffDiagonalIsTheJointCovarianceOfBoxes)
{
    BayesianQuadratureConfig config = fixedConfig(1, 0.35, 1.0);
    config.basis = BayesianQuadratureBasis::Affine;
    BayesianQuadratureModel model(config);
    const Eigen::MatrixXd points = gridPoints1D({0.05, 0.2, 0.45, 0.6, 0.95});
    Eigen::VectorXd values(5);
    for (int row = 0; row < 5; ++row) {
        values[row] = std::sin(4.0 * points(row, 0)) + 0.5;
    }
    model.train(points, values, Eigen::VectorXd::Constant(5, 1e-4));
    // I[0,1] = I[0,0.4] + I[0.4,1], so Var(I[0,1]) is the sum of the two
    // block variances and twice their covariance. The cumulative covariance
    // of I[0,0.4] and I[0,1] gives that covariance through I[0,0.4].
    Eigen::MatrixXd uppers(2, 1);
    uppers << 0.4, 1.0;
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(1);
    const auto cumulative = model.integrateCumulative(zero, uppers);
    const auto total =
        model.integrateReport(zero, Eigen::VectorXd::Constant(1, 1.0));
    const auto head =
        model.integrateReport(zero, Eigen::VectorXd::Constant(1, 0.4));
    const auto tail = model.integrateReport(Eigen::VectorXd::Constant(1, 0.4),
                                            Eigen::VectorXd::Constant(1, 1.0));
    const double cov_head_total = cumulative.covariance(0, 1);
    const double cov_head_tail = cov_head_total - head.variance;
    EXPECT_NEAR(total.variance,
                head.variance + tail.variance + 2.0 * cov_head_tail,
                1e-10 * std::max(1.0, total.variance));
}

TEST(BayesianQuadratureBasis,
     CandidateReductionMatchesRefittingWithTheCandidate)
{
    for (const BayesianQuadratureBasis basis:
         {BayesianQuadratureBasis::Constant, BayesianQuadratureBasis::Affine}) {
        BayesianQuadratureConfig config = fixedConfig(1, 0.5, 1.0);
        config.basis = basis;
        const std::vector<double> coordinates = {0.05, 0.3, 0.55, 0.9};
        const auto response = [basis](double x) {
            return basis == BayesianQuadratureBasis::Affine ? 1.5 - 2.0 * x
                                                            : 2.5;
        };
        const Eigen::MatrixXd points = gridPoints1D(coordinates);
        Eigen::VectorXd values(points.rows());
        for (Eigen::Index row = 0; row < points.rows(); ++row) {
            values[row] = response(points(row, 0));
        }
        const Eigen::VectorXd noise = Eigen::VectorXd::Zero(points.rows());
        BayesianQuadratureModel model(config);
        model.train(points, values, noise);
        const Eigen::VectorXd lower = Eigen::VectorXd::Zero(1);
        const Eigen::VectorXd upper = Eigen::VectorXd::Ones(1);
        const double before = model.integrate(lower, upper).variance;
        const Eigen::MatrixXd candidates = gridPoints1D({0.15, 0.7, 0.98});
        const Eigen::VectorXd candidate_noise = Eigen::VectorXd::Zero(3);
        const Eigen::VectorXd reductions = model.candidateVarianceReduction(
            lower, upper, candidates, &candidate_noise);
        for (Eigen::Index candidate = 0; candidate < 3; ++candidate) {
            BayesianQuadratureModel grown(config);
            grown.train(points, values, noise);
            grown.append(candidates.row(candidate),
                         Eigen::VectorXd::Constant(
                             1, response(candidates(candidate, 0))),
                         Eigen::VectorXd::Zero(1), false);
            const double after = grown.integrate(lower, upper).variance;
            EXPECT_NEAR(reductions[candidate], before - after, 1e-9)
                << "basis " << static_cast<int>(basis) << " candidate "
                << candidate;
        }
    }
}

TEST(BayesianQuadratureBasis, BatchSelectionConditionsOnTheAffineBasis)
{
    BayesianQuadratureConfig config = fixedConfig(1, 0.5, 1.0);
    config.basis = BayesianQuadratureBasis::Affine;
    const Eigen::MatrixXd points = gridPoints1D({0.05, 0.3, 0.55, 0.9});
    Eigen::VectorXd values(4);
    for (int row = 0; row < 4; ++row)
        values[row] = 1.5 - 2.0 * points(row, 0);
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(1);
    const Eigen::VectorXd upper = Eigen::VectorXd::Ones(1);
    BayesianQuadratureModel model(config);
    model.train(points, values, Eigen::VectorXd::Zero(4));
    const Eigen::MatrixXd candidates = gridPoints1D({0.15, 0.7, 0.98, 0.42});
    const Eigen::VectorXd candidate_noise = Eigen::VectorXd::Zero(4);
    const Eigen::VectorXd single = model.candidateVarianceReduction(
        lower, upper, candidates, &candidate_noise);
    const auto batch = model.selectBatchCandidates(lower, upper, candidates,
                                                   &candidate_noise, 2);
    ASSERT_EQ(batch.indices.size(), 2U);
    const int first = batch.indices[0];
    EXPECT_NEAR(batch.reductions[0], single.maxCoeff(), 1e-9);
    EXPECT_EQ(first,
              static_cast<int>(std::max_element(single.data(),
                                                single.data() + single.size()) -
                               single.data()));

    BayesianQuadratureModel grown(config);
    grown.train(points, values, Eigen::VectorXd::Zero(4));
    grown.append(candidates.row(first),
                 Eigen::VectorXd::Constant(1, 1.5 - 2.0 * candidates(first, 0)),
                 Eigen::VectorXd::Zero(1), false);
    const Eigen::VectorXd second = grown.candidateVarianceReduction(
        lower, upper, candidates, &candidate_noise);
    EXPECT_NEAR(batch.reductions[1], second[batch.indices[1]], 1e-9);
    EXPECT_NEAR(batch.reductions[1], second.maxCoeff(), 1e-9);
}

TEST(BayesianQuadratureBasis, LeaveOneOutMatchesRefittingWithoutEachPoint)
{
    for (const BayesianQuadratureBasis basis:
         {BayesianQuadratureBasis::None, BayesianQuadratureBasis::Constant,
          BayesianQuadratureBasis::Affine}) {
        BayesianQuadratureConfig config = fixedConfig(1, 0.4, 1.0);
        config.basis = basis;
        const std::vector<double> coordinates = {0.0,  0.18, 0.37, 0.52,
                                                 0.71, 0.84, 1.0};
        const Eigen::MatrixXd points = gridPoints1D(coordinates);
        Eigen::VectorXd values(points.rows());
        for (Eigen::Index row = 0; row < points.rows(); ++row) {
            values[row] = std::sin(5.0 * points(row, 0)) + 0.7 * points(row, 0);
        }
        BayesianQuadratureModel model(config);
        model.train(points, values, Eigen::VectorXd::Zero(points.rows()));
        const auto calibration = model.calibrateLoo(0.9);
        ASSERT_EQ(calibration.z_scores.size(), coordinates.size());
        for (Eigen::Index held = 0; held < points.rows(); ++held) {
            Eigen::MatrixXd rest(points.rows() - 1, 1);
            Eigen::VectorXd rest_values(points.rows() - 1);
            Eigen::Index out = 0;
            for (Eigen::Index row = 0; row < points.rows(); ++row) {
                if (row == held) continue;
                rest(out, 0) = points(row, 0);
                rest_values[out++] = values[row];
            }
            BayesianQuadratureModel refit(config);
            refit.train(rest, rest_values, Eigen::VectorXd::Zero(rest.rows()));
            Eigen::VectorXd mean;
            Eigen::VectorXd variance;
            refit.predict(points.row(held), mean, &variance);
            const double expected =
                (values[held] - mean[0]) / std::sqrt(variance[0]);
            EXPECT_NEAR(calibration.z_scores[static_cast<std::size_t>(held)],
                        expected, 1e-7 * std::max(1.0, std::abs(expected)))
                << "basis " << static_cast<int>(basis) << " held " << held;
        }
    }
}

TEST(BayesianQuadratureBasis, OneObservationIsUsableAndLeaveOneOutIsRefused)
{
    for (const BayesianQuadratureBasis basis:
         {BayesianQuadratureBasis::None, BayesianQuadratureBasis::Constant}) {
        BayesianQuadratureConfig config = fixedConfig(1, 0.5, 2.0);
        config.basis = basis;
        BayesianQuadratureModel model(config);
        const Eigen::MatrixXd points = gridPoints1D({0.3});
        model.train(points, Eigen::VectorXd::Constant(1, 1.5),
                    Eigen::VectorXd::Zero(1));
        EXPECT_DOUBLE_EQ(model.signalVariance(), 2.0);
        EXPECT_DOUBLE_EQ(model.lengthscales()[0], 0.5);
        const auto report = model.integrateReport(
            Eigen::VectorXd::Zero(1), Eigen::VectorXd::Constant(1, 1.0));
        EXPECT_TRUE(std::isfinite(report.mean));
        EXPECT_TRUE(std::isfinite(report.variance));
        if (basis == BayesianQuadratureBasis::Constant) {
            EXPECT_NEAR(report.mean, 1.5, kExact);
            EXPECT_THROW(static_cast<void>(model.calibrateLoo(0.9)),
                         std::invalid_argument);
        }
    }
}
