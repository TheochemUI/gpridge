// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "gpr/ml/RFFModel.h"

namespace {

gpr::AtomsConfiguration farFieldConfiguration()
{
    gpr::AtomsConfiguration configuration{};
    configuration.n_pt = 1;
    configuration.pairtype = gpr::FieldMatrixi::Zero(1, 1);
    configuration.atoms_mov.type = gpr::FieldMatrixIdx::Zero(1, 1);
    configuration.atoms_mov.positions = gpr::Coord::Zero(1, 3);
    configuration.atoms_froz_active.type = gpr::FieldMatrixIdx::Zero(1, 1);
    configuration.atoms_froz_active.positions.resize(1, 3);
    configuration.atoms_froz_active.positions << 8.0, 0.0, 0.0;
    return configuration;
}

gpr::Observation trainingObservations()
{
    gpr::Observation training;
    training.R.resize(3, 3);
    training.R << -0.4, 0.1, -0.2, 0.0, -0.3, 0.2, 0.5, 0.2, 0.4;
    training.E.resize(3, 1);
    training.G = gpr::FieldMatrixd::Zero(3, 3);
    for (Eigen::Index row = 0; row < training.R.rows(); ++row) {
        const double x = training.R(row, 0);
        training.E(row, 0) = 0.5 * x * x;
        training.G(row, 0) = x;
    }
    return training;
}

TEST(FarFieldRFFModel, MeanAndVarianceUseTheKernelReferenceFeatureMap)
{
    const auto configuration = farFieldConfiguration();
    auto stale_configuration = configuration;
    stale_configuration.atoms_froz_active.positions << 0.0, 8.0, 0.0;
    gpr::SexpatCF kernel;
    kernel.setConfInfo(configuration);
    kernel.setMagnSigma2(1.0);
    kernel.setLengthScale(0.01);
    kernel.setFarFieldRadius(4.0);
    gpr::RFFModel model;
    model.build(kernel, stale_configuration, trainingObservations(), 32,
                1e-4, 1e-4);
    ASSERT_TRUE(model.isBuilt());

    gpr::Observation query;
    query.R.resize(2, 3);
    query.R << 0.25, 0.2, -0.1, 0.25, 6.0, -2.0;
    model.calculatePotential(query);
    EXPECT_EQ(query.E(0, 0), query.E(0, 1));
    EXPECT_EQ((query.G.row(0) - query.G.row(1)).norm(), 0.0);
    EXPECT_GT(std::abs(query.G(0, 0)), 1e-4);
    EXPECT_EQ(query.G.col(1).norm(), 0.0);
    EXPECT_EQ(query.G.col(2).norm(), 0.0);
    constexpr double step = 1e-5;
    gpr::Observation shifted;
    shifted.R.resize(2, 3);
    shifted.R.row(0) = query.R.row(0);
    shifted.R.row(1) = query.R.row(0);
    shifted.R(0, 0) -= step;
    shifted.R(1, 0) += step;
    model.calculatePotential(shifted);
    EXPECT_NEAR(query.G(0, 0),
                (shifted.E(0, 1) - shifted.E(0, 0)) / (2 * step), 1e-8);

    model.calculateVariance(query);
    EXPECT_EQ(query.E(0, 0), query.E(0, 1));
    EXPECT_EQ((query.G.row(0) - query.G.row(1)).norm(), 0.0);
    EXPECT_GT(query.G(0, 0), 0.0);
    EXPECT_EQ(query.G.col(1).norm(), 0.0);
    EXPECT_EQ(query.G.col(2).norm(), 0.0);
}

TEST(FarFieldRFFModel, RebuildWithZeroRadiusRestoresTheExactDescriptor)
{
    const auto configuration = farFieldConfiguration();
    const auto training = trainingObservations();
    gpr::SexpatCF kernel;
    kernel.setConfInfo(configuration);
    kernel.setMagnSigma2(1.0);
    kernel.setLengthScale(0.01);
    gpr::RFFModel exact, rebuilt;
    exact.build(kernel, configuration, training, 24, 1e-4, 1e-4);
    kernel.setFarFieldRadius(4.0);
    rebuilt.build(kernel, configuration, training, 24, 1e-4, 1e-4);
    kernel.setFarFieldRadius(0.0);
    rebuilt.build(kernel, configuration, training, 24, 1e-4, 1e-4);
    gpr::Observation a, b;
    a.R.resize(2, 3);
    a.R << 0.1, 0.2, -0.1, 0.3, -0.2, 0.4;
    b.R = a.R;
    exact.calculatePotential(a);
    rebuilt.calculatePotential(b);
    EXPECT_EQ((a.E - b.E).norm(), 0.0);
    EXPECT_EQ((a.G - b.G).norm(), 0.0);
    exact.calculateVariance(a);
    rebuilt.calculateVariance(b);
    EXPECT_EQ((a.E - b.E).norm(), 0.0);
    EXPECT_EQ((a.G - b.G).norm(), 0.0);
}

}  // namespace
