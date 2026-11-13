// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <cmath>
#include <vector>

#include "rgpot/ReducedPair/ReducedPair.hpp"

#include "../../../gpr/prior/RgpotLjPriorMean.h"

namespace {

gpr::AtomsConfiguration h2()
{
    gpr::AtomsConfiguration cfg;
    cfg.atoms_mov.type.resize(1, 2);
    cfg.atoms_mov.type.setZero();
    cfg.atomicNrs.resize(1, 2);
    cfg.atomicNrs.setConstant(1);
    cfg.pairtype.resize(1, 1);
    cfg.pairtype(0, 0) = 0;
    cfg.n_pt = 1;
    return cfg;
}

Eigen::RowVectorXd placed(double distance)
{
    Eigen::RowVectorXd positions(6);
    positions << 0.0, 0.0, 0.0, distance, 0.0, 0.0;
    return positions;
}

}  // namespace

TEST(RgpotLjPriorMean, KernelAgreesWithTheArithmeticCluster)
{
    const gpr::priors::RgpotLjPriorMean prior(h2());
    ASSERT_TRUE(prior.active());
    const double sigma = gpr::priors::RgpotLjPriorMean::atomSigma(1);
    ASSERT_GT(sigma, 0.0);
    gpr::Coord positions(3, 6);
    Eigen::VectorXd energies(3);
    for (Eigen::Index row = 0; row < 3; ++row) {
        const double distance = 0.5 + 0.3 * static_cast<double>(row);
        positions.row(row) = placed(distance);
        double energy = 0.0;
        double gradient[6];
        const double sigmas[2] = {sigma, sigma};
        ASSERT_EQ(rgpot_lj_arithmetic_gradient(sigmas, -1.0, 2,
                                               positions.row(row).data(),
                                               &energy, gradient),
                  0);
        energies(row) = energy;
    }
    gpr::priors::RgpotLjPriorMean fitted = prior;
    fitted.fitScale(positions, 3, energies);
    EXPECT_NEAR(fitted.scale(), 1.0, 1.0e-12);

    const auto at = placed(0.7);
    double reference = 0.0;
    double reference_gradient[6];
    const double sigmas[2] = {sigma, sigma};
    ASSERT_EQ(rgpot_lj_arithmetic_gradient(sigmas, -1.0, 2, at.data(),
                                           &reference, reference_gradient),
              0);
    const auto evaluation = fitted.evaluate(at);
    EXPECT_NEAR(evaluation.energy, reference, 1.0e-12);
    for (int k = 0; k < 6; ++k)
        EXPECT_NEAR(evaluation.gradient(k), reference_gradient[k], 1.0e-12);

    const double step = 1.0e-6;
    Eigen::RowVectorXd shifted = at;
    shifted(3) += step;
    const double ahead = fitted.energy(shifted);
    shifted(3) -= 2.0 * step;
    const double behind = fitted.energy(shifted);
    EXPECT_NEAR(evaluation.gradient(3), (ahead - behind) / (2.0 * step),
                1.0e-6);
}
