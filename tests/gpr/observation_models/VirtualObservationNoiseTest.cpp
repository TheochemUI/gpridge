// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/ml/GaussianProcessRegression.h"

namespace {

gpr::AtomsConfiguration oneAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 1);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 1);
    cfg.atomicNrs.setConstant(1);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

gpr::Observation spreadObservation(double half_width)
{
    gpr::Observation observation;
    observation.R.resize(2, 3);
    observation.R << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    observation.E.resize(2, 1);
    observation.E << -half_width, half_width;
    observation.G = gpr::EigenMatrix::Zero(2, 3);
    return observation;
}

void fitModel(gpr::GaussianProcessRegression& model, bool raw_targets,
              double half_width)
{
    gpr::InputParameters parameters;
    parameters.sigma2.value = 1e-4;
    parameters.gp_sigma2.value = 1e-4;
    parameters.jitter_sigma2.value = 0.0;
    parameters.magnSigma2.value = 1.0;
    parameters.constSigma2.value = 0.0;
    const gpr::AtomsConfiguration config = oneAtomConfig();
    model.initialize(parameters, config);
    model.setDisableOutputNormalization(raw_targets);
    const gpr::Observation observation = spreadObservation(half_width);
    // Register the physical pin before the output scale exists, which is
    // the order a virtual row takes when it is added and the fit then
    // standardizes.
    model.getLikGaussian().setVirtualGeometryNoise(observation.R.topRows(1),
                                                   0.25);
    model.setHyperparameters(observation, config, false, false, false);
}

// Energy row of the virtual geometry, its first derivative row, and the
// energy row of a geometry that is not virtual. The last column is the
// repetitive block id.
gpr::Coord channelRows()
{
    gpr::Coord rows(3, 4);
    rows << 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0;
    return rows;
}

}  // namespace

TEST(VirtualObservationNoise, StandardizedFitScalesTheDerivativePin)
{
    // Energies -2 and 2 have unbiased variance 8, so the output scale is
    // not 1 and a physical pin must shrink by that factor.
    gpr::GaussianProcessRegression model;
    fitModel(model, false, 2.0);
    const double scale = model.outputScale();
    const double scale_sq = scale * scale;
    ASSERT_NEAR(scale_sq, 8.0, 1e-9);
    const double sigma2 = model.getLikGaussian().getSigma2();
    const Eigen::VectorXd variance =
        model.getLikGaussian().evaluateTrainingVariance(channelRows());
    ASSERT_EQ(variance.size(), 3);
    EXPECT_DOUBLE_EQ(variance(0), sigma2 + 1.0e6);
    EXPECT_DOUBLE_EQ(variance(1), sigma2 + 0.25 / scale_sq);
    EXPECT_DOUBLE_EQ(variance(2), sigma2);

    // A later fit with a different energy spread must rescale the pin
    // that is already registered.
    model.setHyperparameters(spreadObservation(4.0), oneAtomConfig(), false,
                             false, false);
    const double wider = model.outputScale();
    const double wider_sq = wider * wider;
    ASSERT_NEAR(wider_sq, 32.0, 1e-9);
    const double sigma2_wider = model.getLikGaussian().getSigma2();
    const Eigen::VectorXd again =
        model.getLikGaussian().evaluateTrainingVariance(channelRows());
    EXPECT_DOUBLE_EQ(again(0), sigma2_wider + 1.0e6);
    EXPECT_DOUBLE_EQ(again(1), sigma2_wider + 0.25 / wider_sq);
    EXPECT_DOUBLE_EQ(again(2), sigma2_wider);
}

TEST(VirtualObservationNoise, RawTargetsKeepThePhysicalPin)
{
    gpr::GaussianProcessRegression model;
    fitModel(model, true, 2.0);
    EXPECT_DOUBLE_EQ(model.outputScale(), 1.0);
    const double sigma2 = model.getLikGaussian().getSigma2();
    const Eigen::VectorXd variance =
        model.getLikGaussian().evaluateTrainingVariance(channelRows());
    ASSERT_EQ(variance.size(), 3);
    EXPECT_DOUBLE_EQ(variance(0), sigma2 + 1.0e6);
    EXPECT_DOUBLE_EQ(variance(1), sigma2 + 0.25);
    EXPECT_DOUBLE_EQ(variance(2), sigma2);
}
