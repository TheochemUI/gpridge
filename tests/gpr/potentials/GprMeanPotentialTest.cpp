// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/potentials/GprMeanPotential.h"
#include "../support/CuH2TwoPoint.h"
#include "gpr/neb/Session.h"

namespace {

gpr::Observation twoPoint()
{
    return gpr::tests::twoPointCuH2();
}

void fitCholesky(gpr::GaussianProcessRegression& model,
                 const gpr::Observation& train)
{
    gpr::tests::fitCuH2Cholesky(model, train);
}

}  // namespace

TEST(GprMeanPotentialTest, ForceReproducesTrainingEnergies)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    pot::GprMeanPotential surface(model);
    const long N = 2;
    std::vector<double> R(6), F(6), U(1);
    for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < 6; ++i)
            R[static_cast<std::size_t>(i)] = train.R(row, i);
        surface.force(N, R.data(), nullptr, F.data(), U.data(), nullptr,
                      nullptr);
        EXPECT_NEAR(U[0], train.E(0, row), 1e-6) << "training row " << row;
    }
}

TEST(GprMeanPotentialTest, ForceMatchesDispatchedPotential)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    ASSERT_GE(model.factorEpoch(), 1u);

    gpr::Observation probe;
    probe.R = train.R.row(0);
    model.calculatePotentialDispatched(probe);

    pot::GprMeanPotential surface(model);
    EXPECT_GE(surface.surfaceEpoch(), 1u);

    const long N = 2;
    std::vector<double> R(6), F(6), U(1), var(1);
    for (int i = 0; i < 6; ++i)
        R[i] = train.R(0, i);
    surface.force(N, R.data(), nullptr, F.data(), U.data(), var.data(),
                  nullptr);
    ASSERT_EQ(probe.E.cols(), 1);
    EXPECT_NEAR(U[0], probe.E(0, 0), 1e-9);
    ASSERT_EQ(probe.G.cols(), 6);
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(F[i], -probe.G(0, i), 1e-9);

    Eigen::RowVectorXd gate;
    ASSERT_TRUE(model.tryGateEnergyVariance(probe, gate));
    EXPECT_NEAR(var[0], gate(0), 1e-9);
}

TEST(GprMeanPotentialTest, ForceBatchMatchesTwoSequentialForces)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);

    pot::GprMeanPotential surface(model);
    const long N = 2;
    std::vector<double> R(12), F(12), U(2);
    for (int i = 0; i < 6; ++i) {
        R[i] = train.R(0, i);
        R[6 + i] = train.R(1, i);
    }
    surface.forceBatch(N, 2, R.data(), nullptr, F.data(), U.data(), nullptr);

    std::vector<double> F0(6), F1(6), U0(1), U1(1);
    surface.force(N, R.data(), nullptr, F0.data(), U0.data(), nullptr, nullptr);
    surface.force(N, R.data() + 6, nullptr, F1.data(), U1.data(), nullptr,
                  nullptr);
    EXPECT_NEAR(U[0], U0[0], 1e-9);
    EXPECT_NEAR(U[1], U1[0], 1e-9);
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(F[i], F0[i], 1e-9);
        EXPECT_NEAR(F[6 + i], F1[i], 1e-9);
    }
}

TEST(GprMeanPotentialTest, WrapperExposesBatchSurface)
{
    gpr::GaussianProcessRegression model;
    fitCholesky(model, twoPoint());
    pot::GprMeanPotential surface(model);
    pot::PotentialWrapper wrapper = surface.asWrapper();
    EXPECT_TRUE(wrapper.hasForceBatch());
}

TEST(GprMeanPotentialTest, SessionEpochFollowsFactorEpoch)
{
    gpr::neb::ActiveLearningSession session;
    EXPECT_EQ(session.surfaceEpoch(), 0u);
    session.setRefitTrainingRevisions(2);
    EXPECT_EQ(session.refitTrainingRevisions(), 2u);
}
