// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <vector>

#include "../../../gpr/ml/GaussianProcessRegression.h"
#include "../../../gpr/potentials/GprMeanPotential.h"
#include "gpr/auxiliary/AdditionalFunctionality.h"
#include "gpr/neb/Session.h"

namespace {

gpr::Observation twoPoint()
{
    gpr::Observation train;
    train.R.resize(2, 6);
    train.E.resize(1, 2);
    train.G.resize(2, 6);
    train.R << 8.98237316483057, 9.93723083577204, 7.89441632385049,
        7.65248322727496, 9.95590549457398, 7.87787958998366,
        8.97856277303058, 9.93211628067229, 7.89882761414426,
        7.64888749663556, 9.95517051512886, 7.87274215046670;
    train.E << 0.0, 370.498489473903e-6;
    train.G << 22.2174753484639e-3, -22.2402530044595e-3, 18.5353722102027e-3,
        -17.3837548235882e-3, 21.9137885404279e-3, -25.8161071576406e-3,
        21.4452456338877e-3, -33.1231900862804e-3, 28.3157675762483e-3,
        -15.8030003032378e-3, 20.8628464314946e-3, -38.3251019392285e-3;
    return train;
}

gpr::AtomsConfiguration twoAtomConfig()
{
    gpr::AtomsConfiguration cfg;
    const gpr::Index_t n_atoms = 2;
    cfg.positions.resize(1, 3 * n_atoms);
    cfg.positions << 0.0, 0.0, 0.0, 0.0, 0.0, 3.5;
    cfg.is_frozen.resize(1, n_atoms);
    cfg.is_frozen.setConstant(0);
    cfg.id.resize(1, n_atoms);
    cfg.id << 0, 1;
    cfg.atomicNrs.resize(1, n_atoms);
    cfg.atomicNrs.setConstant(1);
    cfg.type.resize(1, n_atoms);
    cfg.type.setZero();
    cfg.atoms_mov.resize(n_atoms);
    cfg.atoms_mov.type.resize(1, n_atoms);
    cfg.atoms_mov.type.setZero();
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    cfg.atoms_mov.positions.resize(1, 6);
    cfg.atoms_mov.positions = cfg.positions;
    return cfg;
}

void fitCholesky(gpr::GaussianProcessRegression& model,
                 const gpr::Observation& train)
{
    gpr::InputParameters params;
    gpr::AtomsConfiguration cfg = twoAtomConfig();
    cfg.atoms_mov.positions = train.R.topRows(1);
    model.initialize(params, cfg);
    model.setHssvdBackend(false);
    model.setDisableOutputNormalization(true);
    gpr::GPRSetup setup;
    setup.jitter_sigma2 = 0.0;
    model.setParameters(setup);
    model.getLikGaussian().setSigma2(1.0e-8);
    model.getConstantCovarianceFunction().setConstSigma2(1.0);
    model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0) = 1.0155;
    model.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 1) = 0.03182;
    model.getSexpAtCovarianceFunction().setMagnSigma2(8.17e-6);
    model.getSexpAtCovarianceFunction().setConfInfo(cfg);
    model.setJitterSigma2(0.0);
    model.updateModelWithFullData(train);
}

}  // namespace

TEST(GprMeanPotentialTest, ForceMatchesDispatchedPotential)
{
    gpr::GaussianProcessRegression model;
    const gpr::Observation train = twoPoint();
    fitCholesky(model, train);
    ASSERT_TRUE(model.is_decomposed_succesfully);

    gpr::Observation probe;
    probe.R = train.R.row(0);
    model.calculatePotentialDispatched(probe);

    pot::GprMeanPotential surface(model);
    EXPECT_GE(surface.surfaceEpoch(), 1u);

    const long N = 2;
    std::vector<double> R(6), F(6), U(1), var(1);
    for (int i = 0; i < 6; ++i) R[i] = train.R(0, i);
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
