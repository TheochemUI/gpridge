// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include "../../../gpr/auxiliary/ForceNorm.h"

TEST(ForceNorm, DualNormBoundsEveryCartesianCorner)
{
    Eigen::VectorXd direction(6);
    direction << 0.3, -0.4, 0.0, -0.5, 0.7, 0.2;
    double largest = 0.0;
    for (unsigned corner = 0; corner < 64; ++corner) {
        Eigen::VectorXd force(6);
        for (Eigen::Index i = 0; i < force.size(); ++i)
            force(i) = (corner & (1u << i)) ? 0.2 : -0.2;
        largest = std::max(largest, std::abs(direction.dot(force)));
        EXPECT_LE(
            std::abs(direction.dot(force)),
            gpr::forceDualNorm(direction, gpr::ConvergenceNormType::LINF_NORM) *
                    gpr::forceNorm(force, gpr::ConvergenceNormType::LINF_NORM) +
                1e-15);
    }
    EXPECT_NEAR(largest, 0.42, 1e-15);
    EXPECT_NEAR(
        gpr::forceDualNorm(direction, gpr::ConvergenceNormType::LINF_NORM), 2.1,
        1e-15);
}

TEST(ForceNorm, CollectiveModeUsesTheSumOfAtomDirectionLengths)
{
    for (const Eigen::Index atoms: {1, 2, 8, 37}) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(3 * atoms);
        for (Eigen::Index i = 0; i < atoms; ++i)
            direction(3 * i) = 1.0 / std::sqrt(static_cast<double>(atoms));
        const double dual = gpr::forceDualNorm(
            direction, gpr::ConvergenceNormType::MAX_FORCE_ON_ATOM);
        EXPECT_NEAR(direction.norm(), 1.0, 1e-14);
        EXPECT_NEAR(dual, std::sqrt(static_cast<double>(atoms)), 1e-14);
        const double projected_target = 0.002;
        const double atom_target = projected_target / dual;
        Eigen::VectorXd force = Eigen::VectorXd::Zero(3 * atoms);
        for (Eigen::Index i = 0; i < atoms; ++i)
            force(3 * i) = atom_target;
        EXPECT_NEAR(
            gpr::forceNorm(force, gpr::ConvergenceNormType::MAX_FORCE_ON_ATOM),
            atom_target, 1e-15);
        EXPECT_NEAR(direction.dot(force), projected_target, 1e-15);
    }
}

TEST(ForceNorm, AtomAndEuclideanBoundsAreAttainedByAlignedForces)
{
    Eigen::VectorXd direction(6);
    direction << 3.0, -4.0, 0.0, 0.0, 0.0, 12.0;
    Eigen::VectorXd atom_force(6);
    atom_force << 0.3, -0.4, 0.0, 0.0, 0.0, 0.5;
    EXPECT_DOUBLE_EQ(
        gpr::forceDualNorm(direction,
                           gpr::ConvergenceNormType::MAX_FORCE_ON_ATOM),
        17.0);
    EXPECT_DOUBLE_EQ(direction.dot(atom_force), 8.5);
    const Eigen::VectorXd global_force = 0.5 * direction / direction.norm();
    EXPECT_NEAR(
        gpr::forceDualNorm(direction, gpr::ConvergenceNormType::L2_NORM), 13.0,
        1e-15);
    EXPECT_NEAR(direction.dot(global_force), 6.5, 1e-14);
    EXPECT_TRUE(std::isinf(gpr::forceDualNorm(
        direction.head(5), gpr::ConvergenceNormType::MAX_FORCE_ON_ATOM)));
}
