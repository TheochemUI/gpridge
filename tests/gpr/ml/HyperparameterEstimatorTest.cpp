// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/ml/HyperparameterEstimator.h"
#include "../../../gpr/ml/MapObjective.h"

namespace {

Eigen::MatrixXd squaredExponential(const Eigen::VectorXd& x, double length,
                                   double variance)
{
    const Eigen::Index n = x.size();
    Eigen::MatrixXd kernel(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const double d = (x(i) - x(j)) / length;
            kernel(i, j) = variance * std::exp(-0.5 * d * d);
        }
    }
    return kernel;
}

double bruteForceBlockScore(const Eigen::MatrixXd& kernel, double sigma2,
                            const Eigen::VectorXd& y,
                            const std::vector<Eigen::Index>& held)
{
    const Eigen::Index n = y.size();
    const Eigen::Index width = static_cast<Eigen::Index>(held.size());
    std::vector<char> drop(static_cast<std::size_t>(n), 0);
    for (Eigen::Index row: held) drop[static_cast<std::size_t>(row)] = 1;
    const Eigen::Index keep = n - width;
    Eigen::MatrixXd train(keep, keep);
    Eigen::MatrixXd cross(width, keep);
    Eigen::VectorXd y_train(keep);
    Eigen::VectorXd y_held(width);
    Eigen::Index tr = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (drop[static_cast<std::size_t>(i)]) continue;
        y_train(tr) = y(i);
        Eigen::Index tc = 0;
        for (Eigen::Index j = 0; j < n; ++j) {
            if (drop[static_cast<std::size_t>(j)]) continue;
            train(tr, tc) = kernel(i, j);
            ++tc;
        }
        train(tr, tr) += sigma2;
        ++tr;
    }
    for (Eigen::Index a = 0; a < width; ++a) {
        y_held(a) = y(held[static_cast<std::size_t>(a)]);
        Eigen::Index tc = 0;
        for (Eigen::Index j = 0; j < n; ++j) {
            if (drop[static_cast<std::size_t>(j)]) continue;
            cross(a, tc) = kernel(held[static_cast<std::size_t>(a)], j);
            ++tc;
        }
    }
    Eigen::LLT<Eigen::MatrixXd> factor(train);
    EXPECT_EQ(factor.info(), Eigen::Success);
    const Eigen::VectorXd alpha = factor.solve(y_train);
    const Eigen::VectorXd mean = cross * alpha;
    Eigen::MatrixXd prior(width, width);
    for (Eigen::Index a = 0; a < width; ++a) {
        for (Eigen::Index b = 0; b < width; ++b) {
            prior(a, b) = kernel(held[static_cast<std::size_t>(a)],
                                 held[static_cast<std::size_t>(b)]);
        }
        prior(a, a) += sigma2;
    }
    const Eigen::MatrixXd solved = factor.solve(cross.transpose());
    const Eigen::MatrixXd covariance = prior - cross * solved;
    Eigen::LLT<Eigen::MatrixXd> cov(covariance);
    EXPECT_EQ(cov.info(), Eigen::Success);
    const auto triangle = cov.matrixL();
    double logdet = 0.0;
    for (Eigen::Index i = 0; i < width; ++i)
        logdet += std::log(triangle(i, i));
    logdet *= 2.0;
    const Eigen::VectorXd residual = y_held - mean;
    const double quad = residual.dot(cov.solve(residual));
    const double log_two_pi = std::log(2.0 * std::acos(-1.0));
    return 0.5 * (static_cast<double>(width) * log_two_pi + logdet + quad);
}

}  // namespace

TEST(HyperparameterEstimator, CholeskyLeaveOneOutMatchesBruteForce)
{
    Eigen::VectorXd x(4);
    x << 0.0, 0.4, 1.1, 2.0;
    Eigen::VectorXd y(4);
    y << 0.2, -0.4, 0.7, 0.1;
    const Eigen::MatrixXd kernel = squaredExponential(x, 0.8, 1.3);
    const double sigma2 = 0.05;
    const double closed = gpr::choleskyBlockLeaveOneOutScore(kernel, sigma2, y,
                                                             {});
    double brute = 0.0;
    for (Eigen::Index i = 0; i < y.size(); ++i)
        brute += bruteForceBlockScore(kernel, sigma2, y, {i});
    EXPECT_NEAR(closed, brute, 1e-9);
}

TEST(HyperparameterEstimator, ForceBlockLeaveOneOutUsesOnlyForceRows)
{
    Eigen::VectorXd x(3);
    x << 0.0, 0.7, 1.5;
    Eigen::VectorXd y(6);
    y << 1.0, 0.2, -0.4, 0.3, -0.8, 0.5;
    Eigen::MatrixXd kernel = Eigen::MatrixXd::Zero(6, 6);
    for (int block = 0; block < 2; ++block) {
        kernel.block(block * 3, block * 3, 3, 3) =
            squaredExponential(x, 0.6 + 0.2 * block, 1.0);
    }
    kernel += 0.05 * Eigen::MatrixXd::Ones(6, 6);
    const double sigma2 = 0.02;
    // Channels are stored geometry-major within a channel: energies 0..2,
    // one force component 3..5. Geometry g owns rows g and g+3.
    std::vector<std::vector<Eigen::Index>> forces = {{3}, {4}, {5}};
    const double force_score = gpr::choleskyBlockLeaveOneOutScore(
        kernel, sigma2, y, forces);
    double brute = 0.0;
    for (const auto& group: forces)
        brute += bruteForceBlockScore(kernel, sigma2, y, group);
    EXPECT_NEAR(force_score, brute, 1e-8);

    std::vector<std::vector<Eigen::Index>> joint = {{0, 3}, {1, 4}, {2, 5}};
    const double joint_score =
        gpr::choleskyBlockLeaveOneOutScore(kernel, sigma2, y, joint);
    EXPECT_GT(std::abs(force_score - joint_score), 1e-6);
}

TEST(HyperparameterEstimator, GaussianSimplifiedLaplaceFactorIsOne)
{
    EXPECT_DOUBLE_EQ(gpr::gaussianObservationThirdDerivative(), 0.0);
    EXPECT_DOUBLE_EQ(gpr::simplifiedLaplaceLatentWeightFactor(
                         gpr::gaussianObservationThirdDerivative()),
                     1.0);
    EXPECT_DOUBLE_EQ(gpr::simplifiedLaplaceLatentWeightFactor(0.4), 1.0);
}

TEST(HyperparameterEstimator, AxialCubicRecoversNodeResidual)
{
    const double radius = 2.0;
    const double gamma3 = -0.3;
    // A quartic is even and must not leak into the skewness.
    const auto residual = [&](double z) {
        return (1.0 / 6.0) * gamma3 * z * z * z + 0.01 * z * z * z * z;
    };
    double fitted3 = 0.0;
    ASSERT_TRUE(gpr::axialResidualSkewness(residual(radius), residual(-radius),
                                           radius, fitted3));
    EXPECT_NEAR(fitted3, gamma3, 1e-12);
}

TEST(HyperparameterEstimator, LogNormalLengthPriorRisesAwayFromItsMedian)
{
    funcmin::MapObjectiveConfig cfg;
    cfg.weight_mode = gpr::MapPriorWeightMode::Full;
    cfg.lengthscale_rho0 = Eigen::VectorXd::Constant(1, 2.0);
    cfg.use_lognormal_lengthscale_prior = true;
    cfg.lengthscale_lognormal_s2 = 1.0;
    cfg.use_magn_ceiling = false;
    Eigen::VectorXd at_median(2);
    at_median << 0.0, std::log(2.0);
    Eigen::VectorXd away = at_median;
    away(1) += 1.0;
    double at = 0.0;
    double off = 0.0;
    funcmin::applyMapPenalty(at_median, cfg, at, nullptr);
    funcmin::applyMapPenalty(away, cfg, off, nullptr);
    EXPECT_GT(off, at);

    cfg.use_lognormal_noise_prior = true;
    cfg.noise_prior_mu = std::log(1e-8);
    cfg.noise_prior_s2 = 1.0;
    cfg.noise_index = 2;
    Eigen::VectorXd with_noise(3);
    with_noise << 0.0, std::log(2.0), std::log(1e-8);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(3);
    double energy = 0.0;
    funcmin::applyMapPenalty(with_noise, cfg, energy, &gradient);
    EXPECT_NEAR(gradient(2), 0.0, 1e-12);
    with_noise(2) += 0.5;
    energy = 0.0;
    gradient.setZero();
    funcmin::applyMapPenalty(with_noise, cfg, energy, &gradient);
    EXPECT_GT(gradient(2), 0.0);
}

TEST(HyperparameterEstimator, PhysicsHoldReleasesAfterTheSharedCount)
{
    EXPECT_EQ(gpr::physicsLengthHoldLimit(1), 16);
    EXPECT_EQ(gpr::physicsLengthHoldLimit(4), 32);
    EXPECT_LT(15, gpr::physicsLengthHoldLimit(1));
    EXPECT_FALSE(40 < gpr::physicsLengthHoldLimit(4));
}

TEST(HyperparameterEstimator, NamesSelectTheSharedEstimator)
{
    gpr::HyperparameterEstimator estimator;
    ASSERT_TRUE(gpr::parseHyperparameterEstimator("inla-skew", estimator));
    EXPECT_EQ(estimator, gpr::HyperparameterEstimator::INLA_SKEW);
    ASSERT_TRUE(gpr::parseHyperparameterEstimator("loo-force", estimator));
    EXPECT_EQ(estimator, gpr::HyperparameterEstimator::LOO_FORCE);
    EXPECT_FALSE(gpr::parseHyperparameterEstimator("not-an-estimator",
                                                   estimator));

    gpr::GaussianProcessRegression model;
    model.setHyperparameterEstimator(gpr::HyperparameterEstimator::INLA);
    EXPECT_EQ(model.getUncertaintyMode(), gpr::UncertaintyMode::LAPLACE);
    EXPECT_EQ(model.getHyperparameterEstimator(),
              gpr::HyperparameterEstimator::INLA);
    model.setHyperparameterEstimator(gpr::HyperparameterEstimator::MARGINAL);
    EXPECT_TRUE(model.integratesSliceMean());
    EXPECT_EQ(model.getUncertaintyMode(),
              gpr::UncertaintyMode::LAPLACE_SLICE);
    model.setHyperparameterEstimator(gpr::HyperparameterEstimator::LOO_FORCE);
    EXPECT_EQ(model.getHyperparameterObjectiveMode(),
              gpr::HyperparameterObjectiveMode::LOO_FORCE);
    model.setHyperparameterEstimator(gpr::HyperparameterEstimator::MLE);
    EXPECT_FALSE(model.integratesSliceMean());
}

TEST(HyperparameterEstimator, LeaveOneOutChoosesTheLowerScore)
{
    EXPECT_STREQ(gpr::chooseKernelByLeaveOneOut(1.0, 0.4), "matern");
    EXPECT_STREQ(gpr::chooseKernelByLeaveOneOut(0.2, 0.4),
                 "squared-exponential");
    EXPECT_STREQ(
        gpr::chooseKernelByLeaveOneOut(std::numeric_limits<double>::quiet_NaN(),
                                       0.4),
        "matern");
}
