// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <vector>

#include "../../../gpr/neb/AcquisitionStrategy.h"

namespace {

TEST(AcquisitionStrategyTest, PerpendicularSigmaProjectsAwayTangentDirection)
{
    Eigen::VectorXd gradient_variance(3);
    gradient_variance << 4.0, 9.0, 16.0;
    Eigen::VectorXd tangent(3);
    tangent << 1.0, 0.0, 0.0;

    EXPECT_NEAR(gpr::neb::perpendicularSigma(gradient_variance, tangent), 5.0,
                1e-15);
}

TEST(AcquisitionStrategyTest, PerpendicularSigmaClampsNegativeVariance)
{
    Eigen::VectorXd gradient_variance(2);
    gradient_variance << -4.0, 9.0;
    Eigen::VectorXd tangent(2);
    tangent << 0.0, 1.0;

    EXPECT_NEAR(gpr::neb::perpendicularSigma(gradient_variance, tangent), 0.0,
                1e-15);
}

TEST(AcquisitionStrategyTest, MaxVarianceSkipsAlreadyEvaluatedImages)
{
    std::vector<Eigen::VectorXd> forces(3, Eigen::VectorXd::Zero(2));
    std::vector<double> variances = {2.0, 100.0, 5.0};
    std::vector<Eigen::VectorXd> tangents(3, Eigen::VectorXd::Zero(2));
    std::vector<bool> evaluated = {false, true, false};

    EXPECT_EQ(gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                        gpr::neb::AcquisitionType::MaxVariance),
              2);
}

TEST(AcquisitionStrategyTest, IMSPEReducesToVarianceRankingWithMarginals)
{
    std::vector<Eigen::VectorXd> forces(3, Eigen::VectorXd::Zero(2));
    forces[0] << 100.0, 0.0;
    forces[1] << 1.0, 0.0;
    forces[2] << 2.0, 0.0;
    std::vector<double> variances = {2.0, 9.0, 5.0};
    std::vector<Eigen::VectorXd> tangents(3, Eigen::VectorXd::Zero(2));
    std::vector<bool> evaluated(3, false);

    EXPECT_EQ(gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                        gpr::neb::AcquisitionType::IMSPE),
              1);
}

TEST(AcquisitionStrategyTest, ExpectedImprovementUsesVarianceRankingWithoutMean)
{
    std::vector<Eigen::VectorXd> forces(3, Eigen::VectorXd::Zero(2));
    forces[0] << 100.0, 0.0;
    forces[1] << 1.0, 0.0;
    forces[2] << 2.0, 0.0;
    std::vector<double> variances = {2.0, 9.0, 5.0};
    std::vector<Eigen::VectorXd> tangents(3, Eigen::VectorXd::Zero(2));
    std::vector<bool> evaluated(3, false);

    EXPECT_EQ(gpr::neb::selectNextImage(
                  forces, variances, tangents, evaluated,
                  gpr::neb::AcquisitionType::ExpectedImprovement),
              1);
}

TEST(AcquisitionStrategyTest, MaxForceUsesForceNorm)
{
    std::vector<Eigen::VectorXd> forces(3, Eigen::VectorXd::Zero(2));
    forces[0] << 3.0, 0.0;
    forces[1] << 0.0, 4.0;
    forces[2] << 1.0, 1.0;
    std::vector<double> variances(3, 0.0);
    std::vector<Eigen::VectorXd> tangents(3, Eigen::VectorXd::Zero(2));
    std::vector<bool> evaluated(3, false);

    EXPECT_EQ(gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                        gpr::neb::AcquisitionType::MaxForce),
              1);
}

TEST(AcquisitionStrategyTest, MaxForceTieKeepsFirstUnevaluatedImage)
{
    std::vector<Eigen::VectorXd> forces(3, Eigen::VectorXd::Zero(2));
    forces[0] << 2.0, 0.0;
    forces[1] << 0.0, 2.0;
    forces[2] << 0.5, 0.0;
    std::vector<double> variances(3, 0.0);
    std::vector<Eigen::VectorXd> tangents(3, Eigen::VectorXd::Zero(2));
    std::vector<bool> evaluated(3, false);

    EXPECT_EQ(gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                        gpr::neb::AcquisitionType::MaxForce),
              0);
}

TEST(AcquisitionStrategyTest, UCBCombinesForceAndUncertainty)
{
    std::vector<Eigen::VectorXd> forces(2, Eigen::VectorXd::Zero(1));
    forces[0] << 0.1;
    forces[1] << 2.0;
    std::vector<double> variances = {16.0, 0.0};
    std::vector<Eigen::VectorXd> tangents(2, Eigen::VectorXd::Zero(1));
    std::vector<bool> evaluated(2, false);

    EXPECT_EQ(gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                        gpr::neb::AcquisitionType::UCB, 1.0),
              0);
}

TEST(AcquisitionStrategyTest, UCBClampsNegativeVarianceToForceOnly)
{
    std::vector<Eigen::VectorXd> forces(2, Eigen::VectorXd::Zero(1));
    forces[0] << 1.0;
    forces[1] << 2.0;
    std::vector<double> variances = {100.0, -100.0};
    std::vector<Eigen::VectorXd> tangents(2, Eigen::VectorXd::Zero(1));
    std::vector<bool> evaluated = {true, false};

    EXPECT_EQ(gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                        gpr::neb::AcquisitionType::UCB, 10.0),
              1);
}

TEST(AcquisitionStrategyTest, ThompsonSamplingWithoutRngFallsBackToForceNorm)
{
    std::vector<Eigen::VectorXd> forces(2, Eigen::VectorXd::Zero(1));
    forces[0] << 1.0;
    forces[1] << 3.0;
    std::vector<double> variances = {100.0, 0.0};
    std::vector<Eigen::VectorXd> tangents(2, Eigen::VectorXd::Zero(1));
    std::vector<bool> evaluated(2, false);

    EXPECT_EQ(
        gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                  gpr::neb::AcquisitionType::ThompsonSampling),
        1);
}

TEST(AcquisitionStrategyTest, ReturnsNegativeOneWhenEveryImageEvaluated)
{
    std::vector<Eigen::VectorXd> forces(2, Eigen::VectorXd::Ones(1));
    std::vector<double> variances = {1.0, 2.0};
    std::vector<Eigen::VectorXd> tangents(2, Eigen::VectorXd::Zero(1));
    std::vector<bool> evaluated = {true, true};

    EXPECT_EQ(gpr::neb::selectNextImage(forces, variances, tangents, evaluated,
                                        gpr::neb::AcquisitionType::MaxVariance),
              -1);
}

TEST(AcquisitionStrategyTest, ExpandToTripletClipsAtEndpointNeighbors)
{
    EXPECT_EQ(gpr::neb::expandToTriplet(1, 5), std::vector<int>({1, 2}));
    EXPECT_EQ(gpr::neb::expandToTriplet(2, 5), std::vector<int>({1, 2, 3}));
    EXPECT_EQ(gpr::neb::expandToTriplet(3, 5), std::vector<int>({2, 3}));
}

TEST(AcquisitionStrategyTest, ExpandToTripletReturnsEmptyWithoutInteriorImages)
{
    EXPECT_TRUE(gpr::neb::expandToTriplet(0, 2).empty());
}

}  // namespace
