// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <limits>

#include "gpr/md/LongStrideMode.h"

namespace {

TEST(LongStrideMode, AugmentsTimeReverseAndCorrectsComMomentum)
{
    gpr::md::LongStrideGP::Config gp;
    gp.length_scale = 10.0;
    gp.noise_variance = std::numeric_limits<double>::epsilon();
    gpr::md::LongStrideMode mode({1.0, 4.0}, {.gp = gp});
    Eigen::VectorXd positions_before(6), velocities_before(6);
    Eigen::VectorXd positions_after(6), velocities_after(6);
    positions_before << 0, 0, 0, 2, 0, 0;
    velocities_before << 0.2, 0, 0, -0.05, 0, 0;
    positions_after << 0.1, 0, 0, 1.975, 0, 0;
    velocities_after << 0.3, 0, 0, -0.075, 0, 0;
    mode.observe(positions_before, velocities_before, positions_after,
                 velocities_after);
    EXPECT_EQ(mode.trainingSize(), 2u);
    mode.fit();

    Eigen::VectorXd predicted_positions, predicted_velocities;
    double variance = 0.0;
    mode.predict(positions_before, velocities_before, predicted_positions,
                 predicted_velocities, variance);
    const double momentum =
        predicted_velocities(0) + 4.0 * predicted_velocities(3);
    const double com_displacement =
        (predicted_positions(0) - positions_before(0)) +
        4.0 * (predicted_positions(3) - positions_before(3));
    const double tolerance = std::numeric_limits<double>::epsilon() * 4096.0;
    EXPECT_NEAR(momentum, 0.0, tolerance);
    EXPECT_NEAR(com_displacement, 0.0, tolerance);
    EXPECT_GE(variance, 0.0);
}

TEST(LongStrideMode, OptionalRescalingRestoresRequestedEnergy)
{
    gpr::md::LongStrideGP::Config gp;
    gp.noise_variance = std::numeric_limits<double>::epsilon();
    gpr::md::LongStrideMode mode({1.0, 1.0},
                                 {.gp = gp, .rescale_energy = true});
    Eigen::VectorXd positions(6), velocities(6), future_positions(6),
        future_velocities(6);
    positions << 0, 0, 0, 1, 0, 0;
    velocities << 0.1, 0, 0, -0.1, 0, 0;
    future_positions << 0.1, 0, 0, 0.9, 0, 0;
    future_velocities << 0.2, 0, 0, -0.2, 0, 0;
    mode.observe(positions, velocities, future_positions, future_velocities);
    mode.fit();
    Eigen::VectorXd predicted_positions, predicted_velocities;
    double variance = 0.0;
    constexpr double target_kinetic = 0.5;
    mode.predict(positions, velocities, predicted_positions,
                 predicted_velocities, variance, target_kinetic, 0.0);
    constexpr double acceleration = 9648.533212331001;
    const double kinetic = predicted_velocities.squaredNorm() /
                           (2.0 * acceleration);
    const double tolerance = std::numeric_limits<double>::epsilon() * 4096.0;
    EXPECT_NEAR(kinetic, target_kinetic, tolerance);
}

}  // namespace
