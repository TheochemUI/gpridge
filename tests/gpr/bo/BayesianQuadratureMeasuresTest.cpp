// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"
#include "gpr/bo/BayesianQuadratureMoments.h"
#include "gpr/bo/StationaryKernel.h"

namespace {

constexpr int kCoverageReplicates = 64;
constexpr double kMinimumCoverage = 0.88;
constexpr double kRmsFactor = 1.5;
constexpr double kBumpCenter = 0.4;
constexpr double kBumpWidth = 0.35;

double twoPi()
{
    return 2.0 * std::acos(-1.0);
}

double centralQuantile(double probability)
{
    const double outside = 1.0 - probability;
    double lower = 0.0;
    double upper = 8.0;
    for (int step = 0; step < 60; ++step) {
        const double middle = 0.5 * (lower + upper);
        if (std::erfc(middle / std::sqrt(2.0)) > outside) {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    return 0.5 * (lower + upper);
}

double gaussianAxisIntegral(double lower, double upper)
{
    const double scale = kBumpWidth * std::sqrt(2.0);
    const double right = 0.5 * std::erfc(-(upper - kBumpCenter) / scale);
    const double left = 0.5 * std::erfc(-(lower - kBumpCenter) / scale);
    return kBumpWidth * std::sqrt(twoPi()) * (right - left);
}

double separableGaussianIntegral(int dimension)
{
    return std::pow(gaussianAxisIntegral(0.0, 1.0), dimension);
}

double separableGaussian(const Eigen::VectorXd& point)
{
    double value = 1.0;
    for (int dim = 0; dim < point.size(); ++dim) {
        const double delta = (point[dim] - kBumpCenter) / kBumpWidth;
        value *= std::exp(-0.5 * delta * delta);
    }
    return value;
}

gpr::bo::BayesianQuadratureModel fixedModel(
    int dimension, gpr::bo::BayesianQuadratureKernel kernel, bool ard)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = dimension;
    config.kernel = kernel;
    config.ard = ard;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.45;
    return gpr::bo::BayesianQuadratureModel(config);
}

void coverBox(int dimension, gpr::bo::BayesianQuadratureKernel kernel, bool ard)
{
    const double truth = separableGaussianIntegral(dimension);
    const double quantile = centralQuantile(0.95);
    const int side = dimension == 2 ? 5 : (dimension == 3 ? 3 : 2);
    std::vector<Eigen::VectorXd> design;
    std::vector<int> index(static_cast<std::size_t>(dimension), 0);
    const auto emit = [&](auto&& self, int axis) -> void {
        if (axis == dimension) {
            Eigen::VectorXd point(dimension);
            for (int dim = 0; dim < dimension; ++dim) {
                point[dim] =
                    dimension == 2
                        ? 0.1 + 0.8 * index[static_cast<std::size_t>(dim)] /
                                    static_cast<double>(side - 1)
                        : (index[static_cast<std::size_t>(dim)] + 0.5) /
                              static_cast<double>(side);
            }
            design.push_back(point);
            return;
        }
        for (int slot = 0; slot < side; ++slot) {
            index[static_cast<std::size_t>(axis)] = slot;
            self(self, axis + 1);
        }
    };
    emit(emit, 0);
    const Eigen::Index count = static_cast<Eigen::Index>(design.size());
    Eigen::MatrixXd points(count, dimension);
    for (Eigen::Index row = 0; row < count; ++row)
        points.row(row) = design[static_cast<std::size_t>(row)];
    Eigen::VectorXd lower = Eigen::VectorXd::Zero(dimension);
    Eigen::VectorXd upper = Eigen::VectorXd::Ones(dimension);
    int covered = 0;
    long double squared_error = 0.0L;
    long double squared_scale = 0.0L;
    for (int replicate = 0; replicate < kCoverageReplicates; ++replicate) {
        std::mt19937_64 generator(0xB0C0A11u +
                                  static_cast<unsigned>(dimension) * 1000u +
                                  static_cast<unsigned>(replicate));
        std::normal_distribution<double> normal(0.0, 1.0);
        Eigen::VectorXd values(count);
        Eigen::VectorXd noise(count);
        for (Eigen::Index row = 0; row < count; ++row) {
            const double scale = 1e-3 * (1.0 + 0.05 * static_cast<double>(row));
            noise[row] = scale * scale;
            values[row] =
                separableGaussian(points.row(row)) + scale * normal(generator);
        }
        auto model = fixedModel(dimension, kernel, ard);
        model.train(points, values, noise, lower, upper);
        if (ard) {
            Eigen::VectorXd scales(dimension);
            for (int dim = 0; dim < dimension; ++dim) {
                scales[dim] = 0.3 + 0.1 * static_cast<double>(dim);
            }
            model.setLengthscales(scales);
        }
        const auto report = model.integrateReport(lower, upper);
        const double width = quantile * std::sqrt(report.variance);
        if (std::abs(report.mean - truth) <= width) ++covered;
        const double error = report.mean - truth;
        squared_error += static_cast<long double>(error) * error;
        squared_scale += static_cast<long double>(report.variance);
    }
    EXPECT_GE(static_cast<double>(covered) / kCoverageReplicates,
              kMinimumCoverage);
    EXPECT_LE(
        std::sqrt(static_cast<double>(squared_error / kCoverageReplicates)),
        kRmsFactor * std::sqrt(static_cast<double>(squared_scale /
                                                   kCoverageReplicates)));
}

}  // namespace

TEST(BayesianQuadratureMeasures, DefaultBasisIntegratesAConstantExactly)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.4;
    gpr::bo::BayesianQuadratureModel model(config);
    EXPECT_EQ(model.basis(), gpr::bo::BayesianQuadratureBasis::FollowConfig);
    Eigen::MatrixXd points(3, 1);
    points << 0.2, 0.5, 0.8;
    Eigen::VectorXd values = Eigen::VectorXd::Constant(3, 3.0);
    Eigen::VectorXd noise = Eigen::VectorXd::Constant(3, 1e-8);
    model.train(points, values, noise);
    const auto exact = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                       Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_NEAR(exact.mean, 3.0,
                128.0 * std::numeric_limits<double>::epsilon());

    config.use_prior_mean = false;
    gpr::bo::BayesianQuadratureModel zero_mean(config);
    zero_mean.train(points, values, noise);
    const auto sag = zero_mean.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                         Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_GT(std::abs(sag.mean - exact.mean),
              128.0 * std::numeric_limits<double>::epsilon());
}

TEST(BayesianQuadratureMeasures, AffineBasisIntegratesAnAffineFunction)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.35;
    config.basis = gpr::bo::BayesianQuadratureBasis::Affine;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(4, 1);
    points << 0.1, 0.35, 0.6, 0.9;
    Eigen::VectorXd values(4);
    for (int row = 0; row < 4; ++row)
        values[row] = 1.0 + 2.0 * points(row, 0);
    Eigen::VectorXd noise = Eigen::VectorXd::Constant(4, 1e-10);
    model.train(points, values, noise);
    const auto integral = model.integrate(Eigen::VectorXd::Constant(1, 0.0),
                                          Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_NEAR(integral.mean, 2.0, 1e-8);
}

TEST(BayesianQuadratureMeasures, AffineBasisIntegratesAGaussianAffineFunction)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.35;
    config.use_prior_mean = false;
    config.basis = gpr::bo::BayesianQuadratureBasis::Affine;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(4, 1);
    points << 0.1, 0.35, 0.6, 0.9;
    Eigen::VectorXd values(4);
    for (int row = 0; row < 4; ++row)
        values[row] = 1.0 + 2.0 * points(row, 0);
    model.train(points, values, Eigen::VectorXd::Constant(4, 1e-10));

    gpr::bo::BayesianQuadratureMeasure measure;
    measure.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
    measure.mean = Eigen::VectorXd::Constant(1, 0.3);
    measure.covariance = Eigen::MatrixXd::Constant(1, 1, 0.2);
    const auto integral = model.integrateReport(measure);
    EXPECT_NEAR(integral.mean, 1.6, 1e-8);
}

TEST(BayesianQuadratureMeasures, UniformAndGaussianMeasuresCarryTheirMass)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 2;
    config.kernel = gpr::bo::BayesianQuadratureKernel::SquaredExponential;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.5;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(4, 2);
    points << 0.2, 0.2, 0.2, 0.8, 0.8, 0.2, 0.8, 0.8;
    Eigen::VectorXd values = Eigen::VectorXd::Constant(4, 4.0);
    Eigen::VectorXd noise = Eigen::VectorXd::Constant(4, 1e-8);
    model.train(points, values, noise);
    gpr::bo::BayesianQuadratureMeasure box;
    box.kind = gpr::bo::BayesianQuadratureMeasureKind::LebesgueBox;
    box.lower = Eigen::VectorXd::Zero(2);
    box.upper = Eigen::VectorXd::Ones(2);
    const auto lebesgue = model.integrateReport(box);
    EXPECT_NEAR(lebesgue.measure_mass, 1.0, 1e-15);
    EXPECT_NEAR(lebesgue.mean, 4.0, 1e-8);

    box.kind = gpr::bo::BayesianQuadratureMeasureKind::UniformBox;
    const auto uniform = model.integrateReport(box);
    EXPECT_NEAR(uniform.measure_mass, 1.0, 1e-15);
    EXPECT_NEAR(uniform.mean, lebesgue.mean / lebesgue.measure_mass, 1e-12);
    EXPECT_NEAR(
        uniform.variance,
        lebesgue.variance / (lebesgue.measure_mass * lebesgue.measure_mass),
        1e-12);

    gpr::bo::BayesianQuadratureMeasure gaussian;
    gaussian.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
    gaussian.mean = Eigen::VectorXd::Constant(2, 0.5);
    gaussian.covariance = Eigen::MatrixXd::Identity(2, 2) * 0.04;
    const auto expectation = model.integrateReport(gaussian);
    EXPECT_NEAR(expectation.measure_mass, 1.0, 1e-15);
    EXPECT_NEAR(expectation.mean, 4.0, 1e-8);
}

TEST(BayesianQuadratureMeasures, UncertaintyComponentsStaySeparateFromLoo)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.4;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(4, 1);
    points << 0.15, 0.4, 0.62, 0.88;
    Eigen::VectorXd values = Eigen::VectorXd::Constant(4, 2.0);
    Eigen::VectorXd noise = Eigen::VectorXd::Constant(4, 1e-6);
    model.train(points, values, noise);
    const auto report = model.integrateReport(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_NEAR(report.observation_noise_variance, report.aleatoric_variance,
                1e-15);
    EXPECT_NEAR(report.variance_model,
                report.observation_noise_variance + report.gp_variance +
                    report.hyperparameter_variance,
                1e-12);
    EXPECT_NEAR(report.variance,
                report.aleatoric_variance + report.epistemic_variance +
                    report.hyperparameter_variance,
                1e-12);
    EXPECT_LT(report.loo_predictive_scale, 1.0);
    EXPECT_GE(report.numerical_abs_tolerance, 0.0);
    EXPECT_NEAR(report.variance - report.variance_model, 0.0,
                std::abs(report.variance) + report.numerical_abs_tolerance);
}

TEST(BayesianQuadratureMeasures, IsotropicMaternMixtureMatchesTheClosedForm)
{
    const auto& rule = gpr::bo::matern32Mixture();
    const Eigen::VectorXd point = Eigen::VectorXd::Constant(1, 0.3);
    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 1.0);
    const Eigen::VectorXd lengthscale = Eigen::VectorXd::Constant(1, 0.4);
    const double analytic =
        gpr::bo::kernelMean1D(gpr::bo::Matern32(1.0), 0.3, 0.0, 1.0, 0.4);
    const double mixed =
        gpr::bo::maternMixtureBoxMean(rule, point, lower, upper, lengthscale);
    EXPECT_NEAR(mixed, analytic,
                1024.0 * std::numeric_limits<double>::epsilon());
    EXPECT_GT(rule.kernel_abs_error, 0.0);
    EXPECT_LT(rule.kernel_abs_error, 1e-12);
}

namespace {

double unitMatern(gpr::bo::BayesianQuadratureKernel kernel, double distance,
                  double lengthscale)
{
    const bool smooth32 =
        kernel == gpr::bo::BayesianQuadratureKernel::Matern32Product;
    const double scaled = std::abs(distance) / lengthscale;
    return smooth32
               ? (1.0 + std::sqrt(3.0) * scaled) *
                     std::exp(-std::sqrt(3.0) * scaled)
               : (1.0 + std::sqrt(5.0) * scaled + 5.0 * scaled * scaled / 3.0) *
                     std::exp(-std::sqrt(5.0) * scaled);
}

double gaussianDensity2D(double x, double y, const Eigen::Vector2d& mean,
                         const Eigen::Matrix2d& covariance)
{
    const Eigen::Vector2d delta(x - mean[0], y - mean[1]);
    const double quadratic = delta.dot(covariance.inverse() * delta);
    return std::exp(-0.5 * quadratic) /
           (twoPi() * std::sqrt(covariance.determinant()));
}

template <class Integrand>
double trapezoid2D(const Eigen::Vector2d& centre, const Eigen::Matrix2d& cov,
                   double step, Integrand&& integrand)
{
    const double span_x = 9.0 * std::sqrt(cov(0, 0));
    const double span_y = 9.0 * std::sqrt(cov(1, 1));
    const int nx = static_cast<int>(std::ceil(2.0 * span_x / step));
    const int ny = static_cast<int>(std::ceil(2.0 * span_y / step));
    long double sum = 0.0L;
    for (int i = 0; i <= nx; ++i) {
        const double x = centre[0] - span_x + 2.0 * span_x * i / nx;
        const double wx = (i == 0 || i == nx) ? 0.5 : 1.0;
        for (int j = 0; j <= ny; ++j) {
            const double y = centre[1] - span_y + 2.0 * span_y * j / ny;
            const double wy = (j == 0 || j == ny) ? 0.5 : 1.0;
            sum += static_cast<long double>(wx * wy) * integrand(x, y);
        }
    }
    return static_cast<double>(sum * (2.0 * span_x / nx) * (2.0 * span_y / ny));
}

}  // namespace

TEST(BayesianQuadratureMeasures,
     ProductMaternMatchesBruteForceUnderADenseGaussian)
{
    for (const auto kernel:
         {gpr::bo::BayesianQuadratureKernel::Matern32Product,
          gpr::bo::BayesianQuadratureKernel::Matern52Product}) {
        gpr::bo::BayesianQuadratureConfig config;
        config.dimension = 2;
        config.kernel = kernel;
        config.ard = false;
        config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
        config.basis = gpr::bo::BayesianQuadratureBasis::None;
        config.magn_sigma2 = 1.0;
        config.lengthscale = 0.4;
        gpr::bo::BayesianQuadratureModel model(config);
        Eigen::MatrixXd points(1, 2);
        points << 0.3, 0.7;
        model.train(points, Eigen::VectorXd::Ones(1), Eigen::VectorXd::Zero(1));

        Eigen::Matrix2d covariance;
        covariance << 0.05, 0.03, 0.03, 0.04;
        const Eigen::Vector2d centre(0.45, 0.55);
        gpr::bo::BayesianQuadratureMeasure gaussian;
        gaussian.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
        gaussian.mean = centre;
        gaussian.covariance = covariance;
        const auto report = model.integrateReport(gaussian);

        const double step = 0.01;
        const double kernel_mean =
            trapezoid2D(centre, covariance, step, [&](double x, double y) {
                return unitMatern(kernel, x - 0.3, 0.4) *
                       unitMatern(kernel, y - 0.7, 0.4) *
                       gaussianDensity2D(x, y, centre, covariance);
            });
        const double double_integral = trapezoid2D(
            Eigen::Vector2d::Zero(), 2.0 * covariance, step,
            [&](double x, double y) {
                return unitMatern(kernel, x, 0.4) * unitMatern(kernel, y, 0.4) *
                       gaussianDensity2D(x, y, Eigen::Vector2d::Zero(),
                                         2.0 * covariance);
            });
        EXPECT_NEAR(report.mean, kernel_mean / (1.0 + config.jitter_sigma2),
                    2e-6);
        EXPECT_NEAR(report.prior_integral_variance, double_integral, 2e-6);
        const auto& rule =
            kernel == gpr::bo::BayesianQuadratureKernel::Matern32Product
                ? gpr::bo::matern32Mixture()
                : gpr::bo::matern52Mixture();
        EXPECT_GE(report.numerical_abs_tolerance,
                  2.0 * rule.kernel_abs_error * config.magn_sigma2);
        EXPECT_LT(report.numerical_abs_tolerance, 1e-12);
    }
}

TEST(BayesianQuadratureMeasures,
     DenseProductMaternGaussianNeedsTheAxisAlignedLimit)
{
    auto model =
        fixedModel(3, gpr::bo::BayesianQuadratureKernel::Matern32Product, true);
    Eigen::MatrixXd points(3, 3);
    points << 0.2, 0.3, 0.4, 0.5, 0.5, 0.5, 0.8, 0.7, 0.6;
    Eigen::VectorXd values(3);
    values << 1.0, 0.5, 0.2;
    model.train(points, values, Eigen::VectorXd::Constant(3, 1e-6));
    gpr::bo::BayesianQuadratureMeasure gaussian;
    gaussian.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
    gaussian.mean = Eigen::VectorXd::Constant(3, 0.5);
    gaussian.covariance = Eigen::MatrixXd::Identity(3, 3) * 0.05;
    gaussian.covariance(0, 1) = gaussian.covariance(1, 0) = 0.01;
    try {
        static_cast<void>(model.integrateReport(gaussian));
        FAIL()
            << "a dense product-Matern Gaussian in three dimensions must not "
               "silently fall back";
    } catch (const std::domain_error& error) {
        EXPECT_NE(std::string(error.what()).find("joint mixture nodes"),
                  std::string::npos);
    }
    gaussian.covariance = Eigen::MatrixXd::Identity(3, 3) * 0.05;
    EXPECT_NO_THROW(static_cast<void>(model.integrateReport(gaussian)));
}

TEST(BayesianQuadratureMeasures,
     DiagonalIsotropicMaternUsesOneJointScaleMixture)
{
    auto model = fixedModel(
        2, gpr::bo::BayesianQuadratureKernel::Matern32Isotropic, false);
    Eigen::MatrixXd points(4, 2);
    points << 0.15, 0.2, 0.25, 0.85, 0.75, 0.25, 0.9, 0.8;
    Eigen::VectorXd values(4);
    values << 0.2, 1.1, -0.3, 0.7;
    model.train(points, values, Eigen::VectorXd::Constant(4, 1e-5));
    gpr::bo::BayesianQuadratureMeasure diagonal;
    diagonal.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
    diagonal.mean = Eigen::VectorXd::Constant(2, 0.5);
    diagonal.covariance = Eigen::MatrixXd::Zero(2, 2);
    diagonal.covariance.diagonal() << 0.03, 0.08;
    gpr::bo::BayesianQuadratureMeasure dense = diagonal;
    dense.covariance(0, 1) = dense.covariance(1, 0) = 1e-12;
    const auto exact_diagonal = model.integrateReport(diagonal);
    const auto dense_limit = model.integrateReport(dense);
    EXPECT_NEAR(exact_diagonal.mean, dense_limit.mean, 1e-10);
    EXPECT_NEAR(exact_diagonal.variance, dense_limit.variance, 1e-10);
    EXPECT_GE(exact_diagonal.numerical_abs_tolerance,
              gpr::bo::matern32Mixture().kernel_abs_error);
}

TEST(BayesianQuadratureMeasures, HighDimensionalIsotropicIntegralIsFinite)
{
    auto model = fixedModel(
        5, gpr::bo::BayesianQuadratureKernel::Matern52Isotropic, false);
    Eigen::MatrixXd points(2, 5);
    points.row(0).setConstant(0.3);
    points.row(1).setConstant(0.7);
    Eigen::VectorXd values = Eigen::VectorXd::Constant(2, 1.0);
    Eigen::VectorXd noise = Eigen::VectorXd::Constant(2, 1e-8);
    model.train(points, values, noise);
    const auto report = model.integrateReport(Eigen::VectorXd::Zero(5),
                                              Eigen::VectorXd::Ones(5));
    EXPECT_TRUE(std::isfinite(report.mean));
    EXPECT_NEAR(report.mean, 1.0, 1e-8);
    EXPECT_GE(report.variance, 0.0);
    EXPECT_GT(report.numerical_abs_tolerance, 0.0);
}

TEST(BayesianQuadratureMeasures, CoincidentNoisyObservationsMatchTheMergedPoint)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.5;
    Eigen::MatrixXd duplicated(3, 1);
    duplicated << 0.2, 0.2, 0.8;
    Eigen::VectorXd duplicated_values(3);
    duplicated_values << 1.0, 2.0, 0.5;
    Eigen::VectorXd duplicated_noise(3);
    duplicated_noise << 0.04, 0.01, 0.02;
    gpr::bo::BayesianQuadratureModel merged(config);
    merged.train(duplicated, duplicated_values, duplicated_noise);
    EXPECT_EQ(merged.observationCount(), 3);

    const double precision = 1.0 / 0.04 + 1.0 / 0.01;
    Eigen::MatrixXd reduced(2, 1);
    reduced << 0.2, 0.8;
    Eigen::VectorXd reduced_values(2);
    reduced_values << (1.0 / 0.04 + 2.0 / 0.01) / precision, 0.5;
    Eigen::VectorXd reduced_noise(2);
    reduced_noise << 1.0 / precision, 0.02;
    gpr::bo::BayesianQuadratureModel reference(config);
    reference.train(reduced, reduced_values, reduced_noise);
    const auto left = merged.integrateReport(Eigen::VectorXd::Constant(1, 0.0),
                                             Eigen::VectorXd::Constant(1, 1.0));
    const auto right = reference.integrateReport(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_NEAR(left.mean, right.mean, 1e-10);
    EXPECT_NEAR(left.variance, right.variance, 1e-10);
    Eigen::MatrixXd queries(2, 1);
    queries << 0.3, 0.7;
    Eigen::VectorXd merged_mean;
    Eigen::VectorXd merged_variance;
    Eigen::VectorXd reference_mean;
    Eigen::VectorXd reference_variance;
    merged.predict(queries, merged_mean, &merged_variance);
    reference.predict(queries, reference_mean, &reference_variance);
    EXPECT_TRUE(merged_mean.isApprox(reference_mean, 1e-10));
    EXPECT_TRUE(merged_variance.isApprox(reference_variance, 1e-10));
    const auto cumulative =
        merged.integrateCumulative(Eigen::VectorXd::Constant(1, 0.0), queries);
    EXPECT_EQ(cumulative.mean.size(), 2);
    EXPECT_TRUE(cumulative.covariance.allFinite());
    const Eigen::VectorXd candidate_noise =
        Eigen::VectorXd::Constant(queries.rows(), 0.01);
    const Eigen::VectorXd reductions = merged.candidateVarianceReduction(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0),
        queries, &candidate_noise);
    EXPECT_TRUE(reductions.allFinite());
    const auto selection = merged.selectBatchCandidates(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0),
        queries, &candidate_noise, 2);
    ASSERT_EQ(selection.indices.size(), 2U);
    ASSERT_EQ(selection.reductions.size(), 2);
    EXPECT_TRUE(selection.reductions.allFinite());
    const auto calibration = merged.calibrateLoo(0.9);
    ASSERT_EQ(calibration.z_scores.size(), 3U);
    for (const double score: calibration.z_scores)
        EXPECT_TRUE(std::isfinite(score));

    Eigen::MatrixXd separated(2, 1);
    separated << 0.0, 1e-8;
    Eigen::VectorXd quiet = Eigen::VectorXd::Zero(2);
    Eigen::VectorXd readings(2);
    readings << 0.0, 1.0;
    gpr::bo::BayesianQuadratureModel untouched(config);
    untouched.train(separated, readings, quiet);
    EXPECT_EQ(untouched.observationCount(), 2);
    const auto integral = untouched.integrate(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_TRUE(std::isfinite(integral.mean));
    EXPECT_GE(integral.variance, 0.0);
}

TEST(BayesianQuadratureMeasures, CoincidentObservationsEachCarryTheExtraNoise)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.5;
    config.extra_sigma2 = 0.03;
    Eigen::MatrixXd duplicated(3, 1);
    duplicated << 0.2, 0.2, 0.8;
    Eigen::VectorXd duplicated_values(3);
    duplicated_values << 1.0, 2.0, 0.5;
    Eigen::VectorXd duplicated_noise(3);
    duplicated_noise << 0.04, 0.01, 0.02;
    gpr::bo::BayesianQuadratureModel merged(config);
    merged.train(duplicated, duplicated_values, duplicated_noise);

    const double first = 0.04 + config.extra_sigma2;
    const double second = 0.01 + config.extra_sigma2;
    const double precision = 1.0 / first + 1.0 / second;
    Eigen::MatrixXd reduced(2, 1);
    reduced << 0.2, 0.8;
    Eigen::VectorXd reduced_values(2);
    reduced_values << (1.0 / first + 2.0 / second) / precision, 0.5;
    Eigen::VectorXd reduced_noise(2);
    reduced_noise << 1.0 / precision, 0.02 + config.extra_sigma2;
    gpr::bo::BayesianQuadratureConfig reduced_config = config;
    reduced_config.extra_sigma2 = 0.0;
    gpr::bo::BayesianQuadratureModel reference(reduced_config);
    reference.train(reduced, reduced_values, reduced_noise);

    // Both fits factor the same two rows, so they agree to the roundoff of
    // pooling the values in a different order.
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    Eigen::MatrixXd queries(3, 1);
    queries << 0.2, 0.5, 0.9;
    Eigen::VectorXd merged_mean;
    Eigen::VectorXd merged_variance;
    Eigen::VectorXd reference_mean;
    Eigen::VectorXd reference_variance;
    merged.predict(queries, merged_mean, &merged_variance);
    reference.predict(queries, reference_mean, &reference_variance);
    for (Eigen::Index query = 0; query < queries.rows(); ++query) {
        EXPECT_NEAR(merged_mean[query], reference_mean[query],
                    tolerance * std::max(1.0, std::abs(reference_mean[query])));
        EXPECT_NEAR(merged_variance[query], reference_variance[query],
                    tolerance * reference_variance[query]);
    }
    const auto left = merged.integrateReport(Eigen::VectorXd::Constant(1, 0.0),
                                             Eigen::VectorXd::Constant(1, 1.0));
    const auto right = reference.integrateReport(
        Eigen::VectorXd::Constant(1, 0.0), Eigen::VectorXd::Constant(1, 1.0));
    EXPECT_NEAR(left.mean, right.mean,
                tolerance * std::max(1.0, std::abs(right.mean)));
    EXPECT_NEAR(left.variance, right.variance, tolerance * right.variance);
    EXPECT_NEAR(left.aleatoric_variance, right.aleatoric_variance,
                tolerance * right.aleatoric_variance);
}

TEST(BayesianQuadratureMeasures, ArdMarginalUsesTheCentralCompositeOrItsLine)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 2;
    config.ard = true;
    config.kernel = gpr::bo::BayesianQuadratureKernel::SquaredExponential;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Marginalized;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(9, 2);
    Eigen::VectorXd values(9);
    Eigen::VectorXd noise(9);
    int row = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j, ++row) {
            points(row, 0) = 0.2 + 0.3 * i;
            points(row, 1) = 0.2 + 0.3 * j;
            values[row] = separableGaussian(points.row(row));
            noise[row] = 1e-4;
        }
    }
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(2);
    const Eigen::VectorXd upper = Eigen::VectorXd::Ones(2);
    model.train(points, values, noise, lower, upper);
    const auto report = model.integrateReport(lower, upper);
    EXPECT_TRUE(report.quadrature_models == 5 ||
                report.quadrature_models == 15);
    const double width = centralQuantile(0.95) * std::sqrt(report.variance);
    EXPECT_LE(std::abs(report.mean - separableGaussianIntegral(2)), width);

    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Map;
    gpr::bo::BayesianQuadratureModel mode(config);
    mode.train(points, values, noise, lower, upper);
    EXPECT_EQ(mode.integrateReport(lower, upper).quadrature_models, 1);
}

TEST(BayesianQuadratureMeasures, FixedAppendPreservesEveryHyperparameter)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 2;
    config.ard = true;
    config.kernel = gpr::bo::BayesianQuadratureKernel::SquaredExponential;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Map;
    config.extra_sigma2 = 2e-5;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(6, 2);
    points << 0.05, 0.1, 0.2, 0.8, 0.35, 0.3, 0.55, 0.95, 0.75, 0.45, 0.95, 0.7;
    Eigen::VectorXd values(6);
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        values[row] = std::sin(3.0 * points(row, 0)) + 0.2 * points(row, 1);
    }
    const Eigen::VectorXd noise = Eigen::VectorXd::Constant(6, 1e-5);
    model.train(points, values, noise);
    const Eigen::VectorXd lengthscales = model.lengthscales();
    ASSERT_EQ(lengthscales.size(), 2);
    ASSERT_NE(lengthscales[0], lengthscales[1]);
    const double signal = model.signalVariance();
    const double extra = model.extraNoiseVariance();

    Eigen::MatrixXd appended(1, 2);
    appended << 0.62, 0.18;
    Eigen::VectorXd appended_value(1);
    appended_value[0] = std::sin(3.0 * appended(0, 0)) + 0.2 * appended(0, 1);
    model.append(appended, appended_value, Eigen::VectorXd::Constant(1, 1e-5),
                 false);

    EXPECT_EQ(model.lengthscales(), lengthscales);
    EXPECT_EQ(model.signalVariance(), signal);
    EXPECT_EQ(model.extraNoiseVariance(), extra);
}

TEST(BayesianQuadratureMeasures, BatchReductionUsesTheConditionalCovariance)
{
    gpr::bo::BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = gpr::bo::BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 1.0;
    config.lengthscale = 0.18;
    gpr::bo::BayesianQuadratureModel model(config);
    Eigen::MatrixXd points(3, 1);
    points << 0.0, 0.5, 1.0;
    model.train(points, Eigen::VectorXd::Zero(3),
                Eigen::VectorXd::Constant(3, 1e-4));
    Eigen::MatrixXd candidates(3, 1);
    candidates << 0.25, 0.251, 0.252;
    const Eigen::VectorXd candidate_noise =
        Eigen::VectorXd::Constant(candidates.rows(), 1e-4);
    const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, 0.0);
    const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, 1.0);
    const Eigen::VectorXd independent = model.candidateVarianceReduction(
        lower, upper, candidates, &candidate_noise);
    const auto batch = model.selectBatchCandidates(lower, upper, candidates,
                                                   &candidate_noise, 2);
    ASSERT_EQ(batch.indices.size(), 2u);
    const double scale = std::max(1.0, independent[batch.indices[0]]);
    EXPECT_NEAR(batch.reductions[0], independent[batch.indices[0]],
                128.0 * std::numeric_limits<double>::epsilon() * scale);
    EXPECT_LT(batch.reductions[1], 0.99 * independent[batch.indices[1]]);
}

TEST(BayesianQuadratureMeasures, SeparableGaussianCoverageInTwoDimensions)
{
    coverBox(2, gpr::bo::BayesianQuadratureKernel::SquaredExponential, false);
}

TEST(BayesianQuadratureMeasures, SeparableGaussianCoverageInThreeDimensions)
{
    coverBox(3, gpr::bo::BayesianQuadratureKernel::Matern52Product, true);
}

TEST(BayesianQuadratureMeasures, SeparableGaussianCoverageInFiveDimensions)
{
    coverBox(5, gpr::bo::BayesianQuadratureKernel::SquaredExponential, false);
}

TEST(BayesianQuadratureMeasures, AnAsymmetricGaussianCovarianceIsRefused)
{
    auto model = fixedModel(
        2, gpr::bo::BayesianQuadratureKernel::SquaredExponential, false);
    Eigen::MatrixXd points(4, 2);
    points << 0.15, 0.2, 0.25, 0.85, 0.75, 0.25, 0.9, 0.8;
    Eigen::VectorXd values(4);
    values << 0.2, 1.1, -0.3, 0.7;
    model.train(points, values, Eigen::VectorXd::Constant(4, 1e-5));
    gpr::bo::BayesianQuadratureMeasure gaussian;
    gaussian.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
    gaussian.mean = Eigen::VectorXd::Constant(2, 0.5);
    gaussian.covariance = Eigen::MatrixXd::Identity(2, 2) * 0.05;
    const auto symmetric = model.integrateReport(gaussian);

    gaussian.covariance(0, 1) = 0.9;
    try {
        static_cast<void>(model.integrateReport(gaussian));
        FAIL() << "an asymmetric covariance must not be integrated";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("not symmetric"),
                  std::string::npos)
            << error.what();
    }
    gaussian.covariance(0, 1) = 0.0;
    gaussian.covariance(1, 0) = 0.9;
    EXPECT_THROW(static_cast<void>(model.integrateReport(gaussian)),
                 std::invalid_argument);

    gaussian.covariance = Eigen::MatrixXd::Identity(2, 2) * 0.05;
    const auto again = model.integrateReport(gaussian);
    EXPECT_EQ(again.mean, symmetric.mean);
    EXPECT_EQ(again.variance, symmetric.variance);
}

TEST(BayesianQuadratureMeasures, RoundoffAsymmetryInACovarianceIsAccepted)
{
    auto model = fixedModel(
        2, gpr::bo::BayesianQuadratureKernel::SquaredExponential, false);
    Eigen::MatrixXd points(4, 2);
    points << 0.15, 0.2, 0.25, 0.85, 0.75, 0.25, 0.9, 0.8;
    Eigen::VectorXd values(4);
    values << 0.2, 1.1, -0.3, 0.7;
    model.train(points, values, Eigen::VectorXd::Constant(4, 1e-5));
    gpr::bo::BayesianQuadratureMeasure gaussian;
    gaussian.kind = gpr::bo::BayesianQuadratureMeasureKind::Gaussian;
    gaussian.mean = Eigen::VectorXd::Constant(2, 0.5);
    gaussian.covariance = Eigen::MatrixXd::Identity(2, 2) * 0.05;
    gaussian.covariance(0, 1) = gaussian.covariance(1, 0) = 0.01;
    const auto exact = model.integrateReport(gaussian);
    gaussian.covariance(1, 0) += 1e-16;
    const auto rounded = model.integrateReport(gaussian);
    EXPECT_NEAR(rounded.mean, exact.mean, 1e-12);
    EXPECT_NEAR(rounded.variance, exact.variance, 1e-12);
}
