// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../gpr/ml/TrustRadius.h"
#include "../../../gpr/Enums.h"
#include "../../../backend/Macros.h"

namespace gpr {
namespace tests {

class TrustRadiusTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        // Two training points in 3D
        R_train.resize(2, 3);
        R_train.row(0) << 0.0, 0.0, 0.0;
        R_train.row(1) << 1.0, 0.0, 0.0;

        tr.setTrainingData(R_train);
    }

    EigenMatrix R_train;
    TrustRadius tr;
};

TEST_F(TrustRadiusTest, DistanceToTrainingZeroAtTrainingPoint)
{
    // Query at a training point should give distance zero
    Eigen::Vector3d x_at_train(0.0, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(tr.distanceToTraining(x_at_train), 0.0);

    Eigen::Vector3d x_at_train2(1.0, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(tr.distanceToTraining(x_at_train2), 0.0);
}

TEST_F(TrustRadiusTest, DistanceToTrainingPositiveAway)
{
    // A point away from training data should have positive distance
    Eigen::Vector3d x_away(0.0, 1.0, 0.0);
    double d = tr.distanceToTraining(x_away);
    EXPECT_GT(d, 0.0);
    EXPECT_NEAR(d, 1.0, 1e-12);  // distance to origin is 1.0
}

TEST_F(TrustRadiusTest, DistanceToTrainingPicksNearest)
{
    // Point at (0.5, 0, 0) is equidistant from both training points
    Eigen::Vector3d x_mid(0.5, 0.0, 0.0);
    double d = tr.distanceToTraining(x_mid);
    EXPECT_NEAR(d, 0.5, 1e-12);

    // Point at (0.2, 0, 0) is closer to origin
    Eigen::Vector3d x_near(0.2, 0.0, 0.0);
    d = tr.distanceToTraining(x_near);
    EXPECT_NEAR(d, 0.2, 1e-12);
}

TEST_F(TrustRadiusTest, IsWithinTrustAtTrainingPoint)
{
    Eigen::Vector3d x_at_train(0.0, 0.0, 0.0);
    EXPECT_TRUE(tr.isWithinTrust(x_at_train, 1.0));
    EXPECT_TRUE(tr.isWithinTrust(x_at_train, 0.0));  // zero radius, zero distance
}

TEST_F(TrustRadiusTest, IsWithinTrustFarAway)
{
    Eigen::Vector3d x_far(10.0, 10.0, 10.0);
    EXPECT_FALSE(tr.isWithinTrust(x_far, 1.0));
}

TEST_F(TrustRadiusTest, ClipToTrustPreservesDirection)
{
    // Reference at origin, new point along x-axis at distance 2.0
    Eigen::Vector3d x_ref(0.0, 0.0, 0.0);
    Eigen::Vector3d x_new(2.0, 0.0, 0.0);
    double radius = 1.0;

    Eigen::VectorXd clipped = tr.clipToTrust(x_new, x_ref, radius);

    // Should be scaled to 0.95 * radius along x-axis
    EXPECT_NEAR(clipped(0), 0.95 * radius, 1e-12);
    EXPECT_NEAR(clipped(1), 0.0, 1e-12);
    EXPECT_NEAR(clipped(2), 0.0, 1e-12);

    // Direction should be preserved (positive x)
    Eigen::VectorXd direction = clipped - x_ref;
    EXPECT_GT(direction(0), 0.0);
}

TEST_F(TrustRadiusTest, ClipToTrustNoOpWithinRadius)
{
    // Point within trust radius should not be clipped
    Eigen::Vector3d x_ref(0.0, 0.0, 0.0);
    Eigen::Vector3d x_new(0.3, 0.0, 0.0);
    double radius = 1.0;

    Eigen::VectorXd clipped = tr.clipToTrust(x_new, x_ref, radius);

    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(clipped(i), x_new(i));
    }
}

TEST_F(TrustRadiusTest, ProjectLineToTrustBoundaryClipsEuclideanCrossing)
{
    Eigen::Vector3d current(0.2, 0.0, 0.0);
    Eigen::Vector3d trial(2.0, 0.0, 0.0);
    Eigen::VectorXd projected;

    ASSERT_TRUE(tr.projectLineToTrustBoundary(current, trial, 0.5,
                                              projected));
    EXPECT_LE(tr.distanceToTraining(projected), 0.5);
    EXPECT_GT((projected - current).norm(), 0.0);
    EXPECT_LT((projected - trial).norm(), (current - trial).norm());

    const Eigen::VectorXd step = trial - current;
    const Eigen::VectorXd projected_step = projected - current;
    const double alpha = projected_step.dot(step) / step.squaredNorm();
    EXPECT_GT(alpha, 0.0);
    EXPECT_LT(alpha, 1.0);
    EXPECT_TRUE(projected_step.isApprox(alpha * step, 1e-12));
}

TEST_F(TrustRadiusTest, ProjectLineToTrustBoundaryLeavesTrustedTrial)
{
    Eigen::Vector3d current(0.0, 0.0, 0.0);
    Eigen::Vector3d trial(0.3, 0.0, 0.0);
    Eigen::VectorXd projected;

    EXPECT_FALSE(tr.projectLineToTrustBoundary(current, trial, 0.5,
                                               projected));
    EXPECT_TRUE(projected.isApprox(trial));
}

TEST_F(TrustRadiusTest, EmptyTrainingDataReturnsInfinity)
{
    TrustRadius empty_tr;
    EigenMatrix empty(0, 3);
    empty_tr.setTrainingData(empty);

    Eigen::Vector3d x(1.0, 2.0, 3.0);
    EXPECT_TRUE(std::isinf(empty_tr.distanceToTraining(x)));
    EXPECT_FALSE(empty_tr.isWithinTrust(x, 100.0));
}

TEST(TrustRadiusAtomicDistanceTest, EMDTrustIsPermutationInvariant)
{
    EigenMatrix R_train(1, 9);
    R_train.row(0) << 0.0, 0.0, 0.0,
                      1.0, 0.0, 0.0,
                      1.0, 1.0, 0.0;

    Eigen::VectorXd query(9);
    query << 1.0, 1.0, 0.0,
             1.0, 0.0, 0.0,
             0.0, 0.0, 0.0;

    AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 3);
    atoms_config.atoms_mov.type(0, 0) = 0;
    atoms_config.atoms_mov.type(0, 1) = 1;
    atoms_config.atoms_mov.type(0, 2) = 0;

    TrustRadius tr;
    tr.setTrainingData(R_train);
    tr.setAtomsConfiguration(atoms_config);
    tr.setDistanceMetric(DistanceMetricType::EMD);

    EXPECT_NEAR(tr.distanceToTraining(query), 0.0, 1e-9);
    EXPECT_TRUE(tr.isWithinTrust(query, 1e-12));
}

TEST(TrustRadiusAtomicDistanceTest, ProjectLineToTrustBoundaryUsesEMDMetric)
{
    EigenMatrix R_train(1, 9);
    R_train.row(0) << 0.0, 0.0, 0.0,
                      1.0, 0.0, 0.0,
                      1.0, 1.0, 0.0;

    AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 3);
    atoms_config.atoms_mov.type(0, 0) = 0;
    atoms_config.atoms_mov.type(0, 1) = 1;
    atoms_config.atoms_mov.type(0, 2) = 0;

    TrustRadius tr;
    tr.setTrainingData(R_train);
    tr.setAtomsConfiguration(atoms_config);
    tr.setDistanceMetric(DistanceMetricType::EMD);

    Eigen::VectorXd current = R_train.row(0).transpose();
    current(2) += 0.05;
    Eigen::VectorXd trial = R_train.row(0).transpose();
    trial(2) += 1.0;

    Eigen::VectorXd projected;
    ASSERT_TRUE(tr.projectLineToTrustBoundary(current, trial, 0.2,
                                              projected));
    EXPECT_LE(tr.distanceToTraining(projected), 0.2);
    EXPECT_GT((projected - current).norm(), 0.0);
    EXPECT_LT((projected - trial).norm(), (current - trial).norm());
}

}  // namespace tests
}  // namespace gpr
