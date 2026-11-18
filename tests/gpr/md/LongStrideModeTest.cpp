// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "gpr/md/DynamicsError.h"
#include "gpr/md/LongStrideMode.h"

namespace {

gpr::md::LongStrideGP::Config tightKernel()
{
    return gpr::md::LongStrideGP::Config::defaults()
        .with_length_scale(10.0)
        .with_noise_variance(std::numeric_limits<double>::epsilon());
}

double tolerance(double scale)
{
    return std::numeric_limits<double>::epsilon() * 4096.0 * (1.0 + scale);
}

Eigen::Vector3d momentum(const Eigen::VectorXd& velocities,
                         const std::vector<double>& masses)
{
    Eigen::Vector3d total = Eigen::Vector3d::Zero();
    for (std::size_t atom = 0; atom < masses.size(); ++atom)
        total += masses[atom] * velocities.segment<3>(3 * atom);
    return total;
}

Eigen::Vector3d comDisplacement(const Eigen::VectorXd& before,
                                const Eigen::VectorXd& after,
                                const std::vector<double>& masses)
{
    double total_mass = 0.0;
    Eigen::Vector3d moment = Eigen::Vector3d::Zero();
    for (std::size_t atom = 0; atom < masses.size(); ++atom) {
        total_mass += masses[atom];
        moment += masses[atom] *
                  (after.segment<3>(3 * atom) - before.segment<3>(3 * atom));
    }
    return moment / total_mass;
}

TEST(LongStrideMode, AugmentsTimeReverseAndKeepsIncomingMomentum)
{
    const std::vector<double> masses = {1.0, 4.0};
    gpr::md::LongStrideMode mode(
        masses, gpr::md::LongStrideMode::Config::defaults().with_gp(tightKernel()));
    Eigen::VectorXd positions_before(6), velocities_before(6);
    Eigen::VectorXd positions_after(6), velocities_after(6);
    positions_before << 0, 0, 0, 2, 0, 0;
    velocities_before << 0.2, 0, 0, -0.05, 0, 0;
    positions_after << 0.1, 0, 0, 1.975, 0, 0;
    velocities_after << 0.3, 0, 0, -0.075, 0, 0;
    constexpr double duration = 0.5;
    mode.observe(positions_before, velocities_before, positions_after,
                 velocities_after, duration);
    EXPECT_EQ(mode.trainingSize(), 2u);
    mode.fit();

    Eigen::VectorXd predicted_positions, predicted_velocities;
    double variance = 0.0;
    mode.predict(positions_before, velocities_before, duration,
                 predicted_positions, predicted_velocities, variance);
    const double scale = positions_after.cwiseAbs().maxCoeff() +
                         velocities_after.cwiseAbs().maxCoeff();
    const double bound = tolerance(scale);
    EXPECT_NEAR((predicted_positions - positions_after).norm(), 0.0, bound);
    EXPECT_NEAR((predicted_velocities - velocities_after).norm(), 0.0, bound);
    EXPECT_NEAR(momentum(predicted_velocities, masses).norm(), 0.0, bound);
    EXPECT_NEAR(comDisplacement(positions_before, predicted_positions, masses)
                    .norm(),
                0.0, bound);
    EXPECT_GE(variance, 0.0);

    Eigen::VectorXd reversed_positions, reversed_velocities;
    mode.predict(positions_after, -velocities_after, duration,
                 reversed_positions, reversed_velocities, variance);
    EXPECT_NEAR((reversed_positions - positions_before).norm(), 0.0, bound);
    EXPECT_NEAR((reversed_velocities + velocities_before).norm(), 0.0, bound);
}

TEST(LongStrideMode, RestoresANonzeroCentreOfMassVelocity)
{
    const std::vector<double> masses = {1.0, 1.0};
    gpr::md::LongStrideMode mode(
        masses, gpr::md::LongStrideMode::Config::defaults().with_gp(
                    gpr::md::LongStrideGP::Config::defaults()
                        .with_length_scale(30.0)
                        .with_noise_variance(
                            std::numeric_limits<double>::epsilon())));
    constexpr double duration = 0.2;
    const Eigen::Vector3d boost(0.3, -0.1, 0.2);
    Eigen::VectorXd positions(6), velocities(6), future_positions(6),
        future_velocities(6);
    positions << 0, 0, 0, 1, 0, 0;
    velocities << 0.1, 0, 0, -0.1, 0, 0;
    future_positions = positions + duration * velocities;
    future_velocities = velocities;
    for (int atom = 0; atom < 2; ++atom) {
        velocities.segment<3>(3 * atom) += boost;
        future_velocities.segment<3>(3 * atom) += boost;
        future_positions.segment<3>(3 * atom) += duration * boost;
    }
    mode.observe(positions, velocities, future_positions, future_velocities,
                 duration);
    mode.fit();

    const Eigen::Vector3d shift(5.0, -2.0, 1.0);
    Eigen::VectorXd shifted = positions;
    shifted.segment<3>(0) += shift;
    shifted.segment<3>(3) += shift;
    Eigen::VectorXd predicted_positions, predicted_velocities;
    double variance = 0.0;
    mode.predict(shifted, velocities, duration, predicted_positions,
                 predicted_velocities, variance);
    const double bound = tolerance(10.0);
    EXPECT_NEAR((predicted_positions - shifted -
                 (future_positions - positions))
                    .norm(),
                0.0, bound);
    EXPECT_NEAR((predicted_velocities - future_velocities).norm(), 0.0, bound);
    EXPECT_NEAR(
        (momentum(predicted_velocities, masses) - momentum(velocities, masses))
            .norm(),
        0.0, bound);
    EXPECT_NEAR((comDisplacement(shifted, predicted_positions, masses) -
                 duration * boost)
                    .norm(),
                0.0, bound);
}

TEST(LongStrideMode, OptionalRescalingRestoresRequestedEnergy)
{
    gpr::md::LongStrideMode mode(
        {1.0, 1.0}, gpr::md::LongStrideMode::Config::defaults()
                        .with_gp(tightKernel())
                        .with_rescale_energy(true));
    Eigen::VectorXd positions(6), velocities(6), future_positions(6),
        future_velocities(6);
    positions << 0, 0, 0, 1, 0, 0;
    velocities << 0.1, 0, 0, -0.1, 0, 0;
    future_positions << 0.1, 0, 0, 0.9, 0, 0;
    future_velocities << 0.2, 0, 0, -0.2, 0, 0;
    constexpr double duration = 0.25;
    mode.observe(positions, velocities, future_positions, future_velocities,
                 duration);
    mode.fit();
    Eigen::VectorXd predicted_positions, predicted_velocities;
    double variance = 0.0;
    constexpr double target_kinetic = 0.5;
    mode.predict(positions, velocities, duration, predicted_positions,
                 predicted_velocities, variance, target_kinetic, 0.0);
    constexpr double acceleration = 9648.533212331001;
    const double kinetic =
        predicted_velocities.squaredNorm() / (2.0 * acceleration);
    EXPECT_NEAR(kinetic, target_kinetic, tolerance(target_kinetic));
    EXPECT_NEAR(momentum(predicted_velocities, {1.0, 1.0}).norm(), 0.0,
                tolerance(1.0));
}

TEST(LongStrideMode, RejectsRescalingThatNeedsNegativeKineticEnergy)
{
    gpr::md::LongStrideMode mode(
        {1.0, 1.0},
        gpr::md::LongStrideMode::Config::defaults().with_rescale_energy(true));
    Eigen::VectorXd velocities(6);
    velocities << 1, 0, 0, 1, 0, 0;
    EXPECT_THROW(mode.rescaleVelocities(velocities, 1.0, 0.0),
                 gpr::md::FlowConstraintError);
    velocities.setZero();
    EXPECT_THROW(mode.rescaleVelocities(velocities, -1.0, 0.0),
                 gpr::md::FlowConstraintError);
}

}  // namespace
