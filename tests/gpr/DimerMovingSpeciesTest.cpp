// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../gpr/AtomicDimer.h"
#include "../../gpr/potentials/GprMeanPotential.h"
#include "support/CuH2TwoPoint.h"

TEST(DimerMovingSpeciesTest, FrozenSlabHookPassesMovingHydrogen)
{
    const gpr::Observation train = gpr::tests::twoPointCuH2();
    gpr::GaussianProcessRegression model;
    gpr::tests::fitCuH2Cholesky(model, train);
    gpr::AtomsConfiguration full = model.getAtomsConfig();
    gpr::tests::setCuH2FullSlabSpecies(full);
    model.updateConfiguration(full);

    pot::GprMeanPotential surface(model);
    pot::PotentialWrapper wrapped = surface.asWrapper();
    atmd::AtomicDimer dimer;
    dimer.setAtomsConfiguration(full);

    gpr::Observation middle;
    middle.R = train.R.row(0);
    const auto& cell = model.getAtomsConfig().cell;
    gpr::vector3_reg box[3];
    box[0] = Eigen::Vector3d(cell[0], cell[1], cell[2]);
    box[1] = Eigen::Vector3d(cell[3], cell[4], cell[5]);
    box[2] = Eigen::Vector3d(cell[6], cell[7], cell[8]);

    ASSERT_NO_THROW(dimer.callGeneralPotentialFromEON(box, middle, wrapped));
    ASSERT_EQ(middle.E.size(), 1);
    EXPECT_NEAR(middle.E(0, 0), train.E(0, 0), 1e-6);
}
