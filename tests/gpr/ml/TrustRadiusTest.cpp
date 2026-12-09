// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>

#include "../../../backend/Macros.h"
#include "../../../gpr/Enums.h"
#include "../../../gpr/ml/TrustRadius.h"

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
    EXPECT_TRUE(
        tr.isWithinTrust(x_at_train, 0.0));  // zero radius, zero distance
}

TEST_F(TrustRadiusTest, IsWithinTrustFarAway)
{
    Eigen::Vector3d x_far(10.0, 10.0, 10.0);
    EXPECT_FALSE(tr.isWithinTrust(x_far, 1.0));
}

TEST_F(TrustRadiusTest, ProjectLineToTrustBoundaryClipsEuclideanCrossing)
{
    Eigen::Vector3d current(0.2, 0.0, 0.0);
    Eigen::Vector3d trial(2.0, 0.0, 0.0);
    Eigen::VectorXd projected;

    ASSERT_TRUE(tr.projectLineToTrustBoundary(current, trial, 0.5, projected));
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

    EXPECT_FALSE(tr.projectLineToTrustBoundary(current, trial, 0.5, projected));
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
    R_train.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;

    Eigen::VectorXd query(9);
    query << 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0;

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
    R_train.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;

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
    ASSERT_TRUE(tr.projectLineToTrustBoundary(current, trial, 0.2, projected));
    EXPECT_LE(tr.distanceToTraining(projected), 0.2);
    EXPECT_GT((projected - current).norm(), 0.0);
    EXPECT_LT((projected - trial).norm(), (current - trial).norm());
}

TEST_F(TrustRadiusTest, CertifiedLineStepFiniteEuclideanFraction)
{
    Eigen::Vector3d from(0.0, 0.0, 0.0);
    Eigen::Vector3d to(1.0, 0.0, 0.0);
    EXPECT_DOUBLE_EQ(tr.certifiedLineStep(from, to, 0.5), 0.5);
    EXPECT_DOUBLE_EQ(tr.certifiedLineStep(from, from, 0.5), 1.0);
}

TEST_F(TrustRadiusTest, CertifiedLineStepNanEndpointIsZero)
{
    // A trailing NaN makes the Euclidean norm NaN, and std::clamp keeps it.
    Eigen::Vector3d from(0.0, 0.0, 0.0);
    Eigen::Vector3d to(0.0, 0.0, 0.0);
    to(2) = std::numeric_limits<double>::quiet_NaN();
    const double alpha = tr.certifiedLineStep(from, to, 0.5);
    EXPECT_TRUE(std::isfinite(alpha));
    EXPECT_DOUBLE_EQ(alpha, 0.0);
}

TEST_F(TrustRadiusTest, CertifiedLineStepOverflowStepKeepsSignedZero)
{
    // The squared norm overflows. clamp of a negative numerator over +inf
    // keeps the sign of zero.
    Eigen::Vector3d from(-2.0, 0.0, 0.0);
    Eigen::Vector3d to(1e200, 0.0, 0.1);
    const double alpha = tr.certifiedLineStep(from, to, 0.0);
    EXPECT_EQ(alpha, 0.0);
    EXPECT_TRUE(std::signbit(alpha));

    Eigen::Vector3d outside(2.0, 0.0, 0.0);
    Eigen::Vector3d far = outside;
    far(0) += 1e300;
    const double alpha_300 = tr.certifiedLineStep(outside, far, 0.5);
    EXPECT_EQ(alpha_300, 0.0);
    EXPECT_TRUE(std::signbit(alpha_300));

    Eigen::Vector3d at_max = outside;
    at_max(0) = std::numeric_limits<double>::max();
    const double alpha_max = tr.certifiedLineStep(outside, at_max, 0.5);
    EXPECT_EQ(alpha_max, 0.0);
    EXPECT_TRUE(std::signbit(alpha_max));

    // Training on the largest finite coordinate, offset on another axis.
    // The step overflows and the numerator is negative, so the clamp is -0.
    const double big = std::numeric_limits<double>::max();
    EigenMatrix R_big(1, 3);
    R_big.row(0) << big, 0.0, 0.0;
    TrustRadius far_train;
    far_train.setTrainingData(R_big);
    Eigen::Vector3d from_big(big, 10.0, 0.0);
    Eigen::Vector3d to_neg(-big, 10.0, 0.0);
    const double alpha_big = far_train.certifiedLineStep(from_big, to_neg, 0.0);
    EXPECT_EQ(alpha_big, 0.0);
    EXPECT_TRUE(std::signbit(alpha_big));
}

TEST(TrustRadiusAtomicDistanceTest, CertifiedLineStepFiniteEmdFraction)
{
    EigenMatrix R_train(1, 9);
    R_train.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;

    AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 3);
    atoms_config.atoms_mov.type(0, 0) = 0;
    atoms_config.atoms_mov.type(0, 1) = 1;
    atoms_config.atoms_mov.type(0, 2) = 0;

    TrustRadius tr;
    tr.setTrainingData(R_train);
    tr.setAtomsConfiguration(atoms_config);
    tr.setDistanceMetric(DistanceMetricType::EMD);

    Eigen::VectorXd from = R_train.row(0).transpose();
    Eigen::VectorXd to = from;
    to(0) += 2.0;
    EXPECT_DOUBLE_EQ(tr.certifiedLineStep(from, to, 0.5), 0.5);
    EXPECT_DOUBLE_EQ(tr.certifiedLineStep(from, from, 0.5), 1.0);
}

TEST(TrustRadiusAtomicDistanceTest, CertifiedLineStepNanEmdEndpointIsZero)
{
    // std::max keeps the finite value when the other is NaN, so a NaN
    // atom displacement would leave the rate at 0.
    EigenMatrix R_train(1, 9);
    R_train.row(0) << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0;

    AtomsConfiguration atoms_config;
    atoms_config.atoms_mov.type.resize(1, 3);
    atoms_config.atoms_mov.type(0, 0) = 0;
    atoms_config.atoms_mov.type(0, 1) = 1;
    atoms_config.atoms_mov.type(0, 2) = 0;

    TrustRadius tr;
    tr.setTrainingData(R_train);
    tr.setAtomsConfiguration(atoms_config);
    tr.setDistanceMetric(DistanceMetricType::EMD);

    Eigen::VectorXd from = R_train.row(0).transpose();
    Eigen::VectorXd to = from;
    to(8) = std::numeric_limits<double>::quiet_NaN();
    const double alpha = tr.certifiedLineStep(from, to, 0.5);
    EXPECT_TRUE(std::isfinite(alpha));
    EXPECT_DOUBLE_EQ(alpha, 0.0);
}

}  // namespace tests
}  // namespace gpr
