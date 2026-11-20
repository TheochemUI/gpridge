// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// sampleCumulative draws from the joint posterior of the cumulative
// integrals: a weighted mixture with one multivariate Student-t (amplitude
// marginalized) or Gaussian component per quadrature model. Each test
// compares seeded draws with the exact distribution function of that
// posterior, built from testing::cumulativeComponents, by the
// Kolmogorov-Smirnov distance.
//
// For n independent draws from a continuous F, the Dvoretzky-Kiefer-Wolfowitz
// inequality with Massart's constant gives
// P(sup |F_n - F| > eps) <= 2 exp(-2 n eps^2). Every check uses
// eps = sqrt(log(2 / alpha) / (2 n)) with alpha = 1e-6, so a correct sampler
// fails one for at most one seed in a million. Each test also requires the
// posterior to lie more than 2 eps from the Gaussian with its mean and
// covariance: draws from that Gaussian then fail the check with probability
// at least 1 - alpha.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gpr/bo/BayesianQuadrature.h"

namespace {

using gpr::bo::BayesianQuadratureConfig;
using gpr::bo::BayesianQuadratureHyperMode;
using gpr::bo::BayesianQuadratureModel;
using gpr::bo::testing::CumulativeComponent;

constexpr double kAlpha = 1e-6;
constexpr int kDraws = 200000;

double dkwRadius(int draws)
{
    return std::sqrt(std::log(2.0 / kAlpha) / (2.0 * draws));
}

// Continued fraction of the incomplete beta function (modified Lentz), for
// x < (a + 1) / (a + b + 2).
double betaContinuedFraction(double x, double a, double b)
{
    constexpr double tiny = 1e-300;
    const auto guard = [](double value) {
        return std::abs(value) < tiny ? tiny : value;
    };
    double c = 1.0;
    double d = 1.0 / guard(1.0 - (a + b) * x / (a + 1.0));
    double h = d;
    for (int m = 1; m <= 10000; ++m) {
        const double even =
            m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        d = 1.0 / guard(1.0 + even * d);
        c = guard(1.0 + even / c);
        h *= d * c;
        const double odd =
            -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        d = 1.0 / guard(1.0 + odd * d);
        c = guard(1.0 + odd / c);
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1.0) < 1e-15) return h;
    }
    throw std::runtime_error("incomplete beta continued fraction diverged");
}

// Regularized incomplete beta I_x(a, b).
double regularizedBeta(double x, double a, double b)
{
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double front =
        std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                 a * std::log(x) + b * std::log1p(-x));
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return front * betaContinuedFraction(x, a, b) / a;
    }
    return 1.0 - front * betaContinuedFraction(1.0 - x, b, a) / b;
}

double studentCdf(double t, double degrees)
{
    const double tail =
        0.5 * regularizedBeta(degrees / (degrees + t * t), 0.5 * degrees, 0.5);
    return t >= 0.0 ? 1.0 - tail : tail;
}

double normalCdf(double z)
{
    return 0.5 * std::erfc(-z / std::sqrt(2.0));
}

template <class Cdf>
double ksDistance(std::vector<double> values, Cdf cdf)
{
    std::sort(values.begin(), values.end());
    const double count = static_cast<double>(values.size());
    double distance = 0.0;
    for (std::size_t index = 0; index < values.size(); ++index) {
        const double value = cdf(values[index]);
        distance =
            std::max({distance, static_cast<double>(index + 1) / count - value,
                      value - static_cast<double>(index) / count});
    }
    return distance;
}

// sup |F - G| over 20001 points of [lower, upper]: a lower bound on the
// distance between the two distributions.
template <class F, class G>
double gridDistance(F first, G second, double lower, double upper)
{
    double distance = 0.0;
    for (int step = 0; step <= 20000; ++step) {
        const double x = lower + (upper - lower) * step / 20000.0;
        distance = std::max(distance, std::abs(first(x) - second(x)));
    }
    return distance;
}

std::vector<double> column(const Eigen::MatrixXd& draws, Eigen::Index index)
{
    return std::vector<double>(draws.col(index).data(),
                               draws.col(index).data() + draws.rows());
}

BayesianQuadratureModel trainedModel(const BayesianQuadratureConfig& config,
                                     const Eigen::MatrixXd& points,
                                     const Eigen::VectorXd& values)
{
    BayesianQuadratureModel model(config);
    model.train(points, values, Eigen::VectorXd::Zero(points.rows()));
    return model;
}

Eigen::MatrixXd fourPoints()
{
    Eigen::MatrixXd points(4, 1);
    points << 0.05, 0.3, 0.55, 0.8;
    return points;
}

Eigen::VectorXd fourValues()
{
    Eigen::VectorXd values(4);
    values << 0.3, 0.9, 1.1, 0.6;
    return values;
}

Eigen::MatrixXd twoLimits()
{
    Eigen::MatrixXd uppers(2, 1);
    uppers << 0.5, 1.0;
    return uppers;
}

// The mixture of the components has the mean and covariance that
// integrateCumulative reports, the covariance up to the roundoff of the sums.
void expectMixtureMoments(const BayesianQuadratureModel& model,
                          const std::vector<CumulativeComponent>& components,
                          const Eigen::VectorXd& lower,
                          const Eigen::MatrixXd& uppers)
{
    const auto cumulative = model.integrateCumulative(lower, uppers);
    Eigen::VectorXd mean = Eigen::VectorXd::Zero(uppers.rows());
    double total = 0.0;
    for (const CumulativeComponent& component: components) {
        mean += component.weight * component.mean;
        total += component.weight;
    }
    Eigen::MatrixXd covariance =
        Eigen::MatrixXd::Zero(uppers.rows(), uppers.rows());
    for (const CumulativeComponent& component: components) {
        const double factor =
            component.degrees > 0.0
                ? component.degrees / std::max(1.0, component.degrees - 2.0)
                : 1.0;
        const Eigen::VectorXd delta = component.mean - mean;
        covariance += component.weight *
                      (factor * component.scale + delta * delta.transpose());
    }
    const double roundoff = 64.0 * std::numeric_limits<double>::epsilon() *
                            covariance.cwiseAbs().maxCoeff();
    EXPECT_NEAR(total, 1.0, 64.0 * std::numeric_limits<double>::epsilon());
    for (Eigen::Index row = 0; row < uppers.rows(); ++row) {
        EXPECT_NEAR(cumulative.mean[row], mean[row],
                    64.0 * std::numeric_limits<double>::epsilon() *
                        std::abs(mean[row]));
        for (Eigen::Index col = 0; col < uppers.rows(); ++col) {
            EXPECT_NEAR(cumulative.covariance(row, col), covariance(row, col),
                        roundoff);
        }
    }
}

TEST(BayesianQuadratureSampling, ReferenceDistributionFunctionsAreExact)
{
    EXPECT_NEAR(studentCdf(1.0, 1.0), 0.75, 1e-14);
    EXPECT_NEAR(studentCdf(-1.0, 1.0), 0.25, 1e-14);
    // t_2 has F(t) = 1/2 + t / (2 sqrt(2 + t^2)).
    EXPECT_NEAR(studentCdf(1.5, 2.0), 0.5 + 1.5 / (2.0 * std::sqrt(4.25)),
                1e-14);
    // Tabulated 0.95 and 0.975 quantiles of t_7 and t_4 to seven digits.
    EXPECT_NEAR(studentCdf(1.894579, 7.0), 0.95, 1e-7);
    EXPECT_NEAR(studentCdf(2.776445, 4.0), 0.975, 1e-7);
    EXPECT_NEAR(studentCdf(0.3, 1e6), normalCdf(0.3), 1e-6);
}

TEST(BayesianQuadratureSampling, StudentTDrawsShareOneChiSquaredScale)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = BayesianQuadratureHyperMode::TpMarginal;
    const auto model = trainedModel(config, fourPoints(), fourValues());
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(1);
    const Eigen::MatrixXd uppers = twoLimits();
    const auto components =
        gpr::bo::testing::cumulativeComponents(model, lower, uppers);
    ASSERT_EQ(components.size(), 1U);
    const CumulativeComponent& component = components.front();
    // nu = 2 a + n - 1 with a = 2, four points and the constant basis.
    ASSERT_EQ(component.degrees, 7.0);
    expectMixtureMoments(model, components, lower, uppers);

    const Eigen::MatrixXd draws =
        model.sampleCumulative(lower, uppers, kDraws, 0x7a11ULL);
    const double nu = component.degrees;
    const double factor = nu / (nu - 2.0);
    const double eps = dkwRadius(kDraws);
    for (Eigen::Index index = 0; index < 2; ++index) {
        const double mu = component.mean[index];
        const double sigma = std::sqrt(component.scale(index, index));
        EXPECT_LT(ksDistance(column(draws, index),
                             [&](double x) {
                                 return studentCdf((x - mu) / sigma, nu);
                             }),
                  eps)
            << "entry " << index;
        EXPECT_GT(gridDistance([&](double t) { return studentCdf(t, nu); },
                               [&](double t) {
                                   return normalCdf(t / std::sqrt(factor));
                               },
                               -10.0, 10.0),
                  2.0 * eps);
    }

    // One chi-squared scale per row makes D^2 = r' Psi^-1 r a 2 F(2, nu)
    // variate, P(D^2 <= q) = 1 - (1 + q / nu)^(-nu / 2). Independent scales
    // per entry, or a Gaussian, give other laws.
    const Eigen::LLT<Eigen::MatrixXd> scale(component.scale);
    ASSERT_EQ(scale.info(), Eigen::Success);
    std::vector<double> radii(static_cast<std::size_t>(kDraws));
    for (int draw = 0; draw < kDraws; ++draw) {
        const Eigen::VectorXd residual =
            draws.row(draw).transpose() - component.mean;
        radii[static_cast<std::size_t>(draw)] =
            scale.matrixL().solve(residual).squaredNorm();
    }
    const auto radial = [&](double q) {
        return q <= 0.0 ? 0.0 : 1.0 - std::pow(1.0 + q / nu, -0.5 * nu);
    };
    EXPECT_LT(ksDistance(radii, radial), eps);
    EXPECT_GT(gridDistance(
                  radial,
                  [&](double q) {
                      return q <= 0.0 ? 0.0
                                      : 1.0 - std::exp(-q / (2.0 * factor));
                  },
                  0.0, 60.0),
              2.0 * eps);
}

TEST(BayesianQuadratureSampling, MarginalizedDrawsFollowTheLengthscaleMixture)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    ASSERT_EQ(config.hyper_mode, BayesianQuadratureHyperMode::Marginalized);
    const auto model = trainedModel(config, fourPoints(), fourValues());
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(1);
    const Eigen::MatrixXd uppers = twoLimits();
    const auto components =
        gpr::bo::testing::cumulativeComponents(model, lower, uppers);
    ASSERT_GT(components.size(), 1U);
    for (const CumulativeComponent& component: components) {
        ASSERT_EQ(component.degrees, 7.0);
    }
    expectMixtureMoments(model, components, lower, uppers);
    const auto cumulative = model.integrateCumulative(lower, uppers);

    const Eigen::MatrixXd draws =
        model.sampleCumulative(lower, uppers, kDraws, 0x3b5dULL);
    const double eps = dkwRadius(kDraws);
    for (Eigen::Index index = 0; index < 2; ++index) {
        const auto mixture = [&](double x) {
            double value = 0.0;
            for (const CumulativeComponent& component: components) {
                value +=
                    component.weight *
                    studentCdf((x - component.mean[index]) /
                                   std::sqrt(component.scale(index, index)),
                               component.degrees);
            }
            return value;
        };
        const double mean = cumulative.mean[index];
        const double sigma = std::sqrt(cumulative.covariance(index, index));
        EXPECT_LT(ksDistance(column(draws, index), mixture), eps)
            << "entry " << index;
        EXPECT_GT(gridDistance(
                      mixture,
                      [&](double x) { return normalCdf((x - mean) / sigma); },
                      mean - 10.0 * sigma, mean + 10.0 * sigma),
                  2.0 * eps)
            << "entry " << index;
    }
}

TEST(BayesianQuadratureSampling, FewDegreesOfFreedomKeepTheStudentTTails)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = BayesianQuadratureHyperMode::TpMarginal;
    config.tp_hyperprior_a = 0.25;
    Eigen::MatrixXd points(2, 1);
    points << 0.2, 0.7;
    Eigen::VectorXd values(2);
    values << 0.4, 1.0;
    const auto model = trainedModel(config, points, values);
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(1);
    Eigen::MatrixXd uppers(1, 1);
    uppers << 1.0;
    const auto components =
        gpr::bo::testing::cumulativeComponents(model, lower, uppers);
    ASSERT_EQ(components.size(), 1U);
    // nu = 2 a + n - 1 = 1.5: the chi-squared shape 0.75 is below one and
    // the variance is infinite.
    const CumulativeComponent& component = components.front();
    ASSERT_EQ(component.degrees, 1.5);
    const double mu = component.mean[0];
    const double sigma = std::sqrt(component.scale(0, 0));
    const double reported =
        std::sqrt(model.integrateCumulative(lower, uppers).covariance(0, 0));
    EXPECT_NEAR(reported, std::sqrt(1.5) * sigma, 1e-14 * reported);

    const Eigen::MatrixXd draws =
        model.sampleCumulative(lower, uppers, kDraws, 0x51deULL);
    const double eps = dkwRadius(kDraws);
    const auto target = [&](double x) {
        return studentCdf((x - mu) / sigma, 1.5);
    };
    EXPECT_LT(ksDistance(column(draws, 0), target), eps);
    EXPECT_GT(
        gridDistance(
            target, [&](double x) { return normalCdf((x - mu) / reported); },
            mu - 10.0 * reported, mu + 10.0 * reported),
        2.0 * eps);
}

TEST(BayesianQuadratureSampling, GaussianDrawsCarryTheLeaveOneOutFactor)
{
    BayesianQuadratureConfig config;
    config.dimension = 1;
    config.hyper_mode = BayesianQuadratureHyperMode::Fixed;
    config.magn_sigma2 = 0.05;
    config.lengthscale = 0.2;
    config.basis = gpr::bo::BayesianQuadratureBasis::None;
    Eigen::VectorXd rough(4);
    rough << 1.2, -0.8, 0.9, -1.1;
    const auto model = trainedModel(config, fourPoints(), rough);
    const Eigen::VectorXd lower = Eigen::VectorXd::Zero(1);
    const Eigen::MatrixXd uppers = twoLimits();
    const auto components =
        gpr::bo::testing::cumulativeComponents(model, lower, uppers);
    ASSERT_EQ(components.size(), 1U);
    const CumulativeComponent& component = components.front();
    ASSERT_EQ(component.degrees, 0.0);
    expectMixtureMoments(model, components, lower, uppers);
    const auto report = model.integrateReport(Eigen::VectorXd::Zero(1),
                                              Eigen::VectorXd::Ones(1));
    ASSERT_GT(report.loo_calibration_scale, 10.0);

    const Eigen::MatrixXd draws =
        model.sampleCumulative(lower, uppers, kDraws, 0x9a55ULL);
    const double eps = dkwRadius(kDraws);
    for (Eigen::Index index = 0; index < 2; ++index) {
        const double mu = component.mean[index];
        const double sigma = std::sqrt(component.scale(index, index));
        EXPECT_LT(
            ksDistance(column(draws, index),
                       [&](double x) { return normalCdf((x - mu) / sigma); }),
            eps)
            << "entry " << index;
    }
    const Eigen::LLT<Eigen::MatrixXd> covariance(component.scale);
    ASSERT_EQ(covariance.info(), Eigen::Success);
    std::vector<double> radii(static_cast<std::size_t>(kDraws));
    for (int draw = 0; draw < kDraws; ++draw) {
        radii[static_cast<std::size_t>(draw)] =
            covariance.matrixL()
                .solve(Eigen::VectorXd(draws.row(draw).transpose() -
                                       component.mean))
                .squaredNorm();
    }
    EXPECT_LT(ksDistance(radii,
                         [](double q) {
                             return q <= 0.0 ? 0.0 : 1.0 - std::exp(-0.5 * q);
                         }),
              eps);
}

}  // namespace
