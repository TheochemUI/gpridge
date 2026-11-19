// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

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
