// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Log-coordinate hyperpriors. Packed hyperparameters are logarithms of the
// positive kernel scales. The analytic NLML prior gradient is the derivative
// of that log-density in those coordinates, including the change-of-variable
// from the natural scale. Central differences below stay inside the positive
// domain, including scales so small that exp(w) is subnormal.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>

#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/ml/MapObjective.h"
#include "../../../gpr/prior/PriorBase.h"

namespace {

double centralDifference(const std::function<double(double)>& value,
                         double center, double step)
{
    return (value(center + step) - value(center - step)) / (2.0 * step);
}

void configureClassicKernel(gpr::SexpatCF& kernel)
{
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    kernel.setConfInfo(conf);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setMagnSigma2(1.0);

    gpr::PriorBase sqrtt;
    sqrtt.setMu(0.25);
    sqrtt.setS2(1.3);
    sqrtt.setNu(4.0);
    kernel.setPriorParametersSqrtt(sqrtt);
    gpr::PriorBase gaussian;
    gaussian.setMu(0.1);
    gaussian.setS2(0.8);
    gaussian.setNu(4.0);
    kernel.setPriorParametersGaussian(gaussian);
    kernel.setModelProfile(gpr::GPModelProfile::CHEMGP);
}

void expectLogPriorGradient(gpr::SexpatCF& kernel, const Eigen::VectorXd& theta,
                            double step)
{
    kernel.setParameters(theta);
    const double center = kernel.calculateLogPrior();
    const gpr::FieldMatrixd analytic = kernel.calculateLogPriorGradient();
    ASSERT_EQ(analytic.size(), theta.size());
    ASSERT_TRUE(std::isfinite(center));
    ASSERT_TRUE(analytic.allFinite()) << analytic;
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        const double difference = centralDifference(
            [&](double shifted) {
                Eigen::VectorXd probe = theta;
                probe(i) = shifted;
                kernel.setParameters(probe);
                return kernel.calculateLogPrior();
            },
            theta(i), step);
        EXPECT_NEAR(analytic(0, i), difference,
                    1e-6 * (1.0 + std::abs(difference)))
            << "log-prior coordinate " << i;
    }
    kernel.setParameters(theta);
}

void expectDirectionalCurvature(gpr::SexpatCF& kernel,
                                const Eigen::VectorXd& theta,
                                Eigen::Index coordinate, double step)
{
    kernel.setParameters(theta);
    Eigen::VectorXd direction = Eigen::VectorXd::Zero(theta.size());
    direction(coordinate) = 1.0;
    const double curvature =
        kernel.calculateDirectionalLogPriorCurvature(direction);
    ASSERT_TRUE(std::isfinite(curvature)) << curvature;
    const auto component = [&](double shifted) {
        Eigen::VectorXd probe = theta;
        probe(coordinate) = shifted;
        kernel.setParameters(probe);
        return kernel.calculateLogPriorGradient()(0, coordinate);
    };
    const double difference = (component(theta(coordinate) + step) -
                               component(theta(coordinate) - step)) /
                              (2.0 * step);
    EXPECT_NEAR(curvature, difference, 1e-5 * (1.0 + std::abs(difference)))
        << "curvature coordinate " << coordinate;
    kernel.setParameters(theta);
}

void buildEnergyDesign(Eigen::MatrixXd& positions, Eigen::VectorXd& channel,
                       Eigen::VectorXd& targets)
{
    constexpr int n_obs = 3;
    constexpr int n_coords = 6;
    positions.resize(n_obs, n_coords);
    positions.row(0) << 0.0, 0.0, 0.0, 1.2, 0.0, 0.0;
    positions.row(1) << 0.0, 0.0, 0.0, 1.7, 0.0, 0.0;
    positions.row(2) << 0.0, 0.0, 0.0, 2.2, 0.0, 0.0;
    channel = Eigen::VectorXd::Zero(n_obs);
    targets.resize(n_obs);
    targets << 0.4, -0.15, 0.25;
}

void configureClassicRegression(gpr::GaussianProcessRegression& model,
                                gpr::GPModelProfile profile)
{
    auto& kernel = model.getSexpAtCovarianceFunction();
    gpr::AtomsConfiguration conf;
    conf.atoms_mov.type.resize(1, 2);
    conf.atoms_mov.type.setConstant(0);
    conf.pairtype.resize(1, 1);
    conf.pairtype(0, 0) = 0;
    conf.n_pt = 1;
    kernel.setConfInfo(conf);
    kernel.getLengthScaleRef().resize(1, 1);
    kernel.setLengthScale(1.0);
    kernel.setMagnSigma2(1.0);
    gpr::PriorBase sqrtt;
    sqrtt.setMu(0.0);
    sqrtt.setS2(1.0);
    sqrtt.setNu(4.0);
    kernel.setPriorParametersSqrtt(sqrtt);
    gpr::PriorBase gaussian;
    gaussian.setMu(0.0);
    gaussian.setS2(1.0);
    kernel.setPriorParametersGaussian(gaussian);
    model.getConstantCovarianceFunction().setConstSigma2(0.0);
    gpr::GPRSetup setup;
    setup.sigma2 = 1e-3;
    setup.jitter_sigma2 = 1e-4;
    model.setParameters(setup);
    model.getLikGaussian().setSigma2(1e-3);
    model.setModelProfile(profile);
}

void expectNlmlGradient(gpr::GaussianProcessRegression& model,
                        const Eigen::VectorXd& theta,
                        const Eigen::MatrixXd& positions,
                        const Eigen::VectorXd& channel,
                        const Eigen::VectorXd& targets, double step)
{
    double energy = 0.0;
    Eigen::VectorXd gradient;
    gpr::EnergyAndGradient result(energy, gradient);
    model.evaluateEnergyAndGradient(theta, positions, channel, targets, result);
    ASSERT_TRUE(std::isfinite(energy)) << energy;
    ASSERT_EQ(gradient.size(), theta.size());
    ASSERT_TRUE(gradient.allFinite()) << gradient;
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        const double difference = centralDifference(
            [&](double shifted) {
                Eigen::VectorXd probe = theta;
                probe(i) = shifted;
                double shifted_energy = 0.0;
                Eigen::VectorXd shifted_gradient;
                gpr::EnergyAndGradient shifted_result(shifted_energy,
                                                      shifted_gradient);
                model.evaluateEnergyAndGradient(probe, positions, channel,
                                                targets, shifted_result);
                return shifted_energy;
            },
            theta(i), step);
        EXPECT_NEAR(gradient(i), difference,
                    1e-5 * (1.0 + std::abs(difference)))
            << "NLML coordinate " << i << " analytic " << gradient(i);
    }
}

}  // namespace

TEST(LogCoordinatePriorGradient, ClassicPriorMatchesCentralDifferences)
{
    gpr::SexpatCF kernel;
    configureClassicKernel(kernel);
    Eigen::VectorXd theta(2);
    theta << 0.0, -0.4;
    expectLogPriorGradient(kernel, theta, 1e-5);
    // exp(-720) is a positive subnormal amplitude. The natural sqrt-t
    // gradient divides by that amplitude; the log-coordinate chain rule
    // must stay finite.
    theta(0) = -720.0;
    expectLogPriorGradient(kernel, theta, 1e-4);
    expectDirectionalCurvature(kernel, theta, 0, 1e-4);
    theta << -1.0, -720.0;
    expectLogPriorGradient(kernel, theta, 1e-4);
    expectDirectionalCurvature(kernel, theta, 1, 1e-4);
}

TEST(LogCoordinatePriorGradient, ConfiguredMapSqrttMatchesCentralDifferences)
{
    funcmin::MapObjectiveConfig config;
    config.weight_mode = gpr::MapPriorWeightMode::Full;
    config.barrier_strength = 0.2;
    config.use_configured_magn_prior = true;
    config.use_magn_ceiling = false;
    config.use_tail_lower_barrier = false;
    config.magn_prior.setMu(0.3);
    config.magn_prior.setS2(0.9);
    config.magn_prior.setNu(3.7);
    config.signal_variance = 0.8;

    const auto check = [&](double log_amplitude) {
        Eigen::VectorXd theta(2);
        theta << log_amplitude, -0.2;
        double energy = 1.25;
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(theta.size());
        funcmin::applyMapPenalty(theta, config, energy, &gradient);
        ASSERT_TRUE(std::isfinite(energy));
        ASSERT_TRUE(gradient.allFinite()) << gradient;
        constexpr double step = 1e-4;
        const double difference = centralDifference(
            [&](double shifted) {
                Eigen::VectorXd probe = theta;
                probe(0) = shifted;
                double value = 1.25;
                Eigen::VectorXd unused = Eigen::VectorXd::Zero(probe.size());
                funcmin::applyMapPenalty(probe, config, value, &unused);
                return value;
            },
            theta(0), step);
        EXPECT_NEAR(gradient(0), difference,
                    1e-6 * (1.0 + std::abs(difference)));
    };
    check(-0.4);
    check(-720.0);
}

TEST(LogCoordinatePriorGradient, NlmlPlusClassicPriorMatchesCentralDifferences)
{
    Eigen::MatrixXd positions;
    Eigen::VectorXd channel;
    Eigen::VectorXd targets;
    buildEnergyDesign(positions, channel, targets);
    for (const auto profile:
         {gpr::GPModelProfile::CHEMGP, gpr::GPModelProfile::GPRD_ZBL}) {
        SCOPED_TRACE(static_cast<int>(profile));
        gpr::GaussianProcessRegression model;
        configureClassicRegression(model, profile);
        Eigen::VectorXd theta(2);
        theta << std::log(0.2), std::log(0.8);
        expectNlmlGradient(model, theta, positions, channel, targets, 1e-5);
        theta(0) = -720.0;
        expectNlmlGradient(model, theta, positions, channel, targets, 1e-4);
    }
}
