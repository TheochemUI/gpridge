// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// Unit tests for the posterior-function draw used by action-level PS-BAX.
// Cheng et al. NeurIPS 2024 (arXiv:2410.20596) draws one posterior function,
// executes the base algorithm on that function, and queries its output set.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../../gpr/ml/ObservationAcquisition.h"
#include "../../../gpr/neb/oie/AcquisitionPolicy.h"

namespace {

using gpr::neb::oie::drawPosteriorObservationSample;

TEST(PsBaxAcquisitionTest, JointVarianceReductionUsesEnergyAndForceChannels)
{
    // Derivative-major ordering for two one-dimensional queries:
    // [E0, E1, G0, G1]. Query 1 is acquired and query 0 is the target.
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(4, 4);
    covariance.diagonal() << 4.0, 9.0, 16.0, 25.0;
    covariance(0, 1) = covariance(1, 0) = 2.0;
    covariance(0, 3) = covariance(3, 0) = 1.0;
    covariance(2, 1) = covariance(1, 2) = 0.5;
    covariance(2, 3) = covariance(3, 2) = 3.0;

    const auto reduction = gpr::jointObservationVarianceReduction(
        covariance, /*query_count=*/2, /*dimensions=*/1,
        /*candidate_query=*/1, std::vector<Eigen::Index>{0},
        /*noise_variance=*/1.0);

    ASSERT_TRUE(reduction.has_value());
    EXPECT_DOUBLE_EQ(reduction->target_variance, 20.0);
    EXPECT_NEAR(reduction->variance_reduction,
                (4.0 + 0.25) / 10.0 + (1.0 + 9.0) / 26.0, 1.0e-14);
    EXPECT_GT(reduction->variance_reduction, 4.0 / 10.0);
}

TEST(PsBaxAcquisitionTest,
     JointForceVarianceReductionConditionsOnTheCompleteOracleAtom)
{
    // Derivative-major ordering for two one-dimensional queries:
    // [E0, E1, G0, G1]. Query 1 supplies both E1 and G1, while the target
    // trace contains only G0 so the acquisition score has force-variance
    // units throughout.
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(4, 4);
    covariance.diagonal() << 4.0, 9.0, 16.0, 25.0;
    covariance(0, 1) = covariance(1, 0) = 2.0;
    covariance(0, 3) = covariance(3, 0) = 1.0;
    covariance(2, 1) = covariance(1, 2) = 0.5;
    covariance(2, 3) = covariance(3, 2) = 3.0;

    const auto reduction = gpr::jointObservationForceVarianceReduction(
        covariance, /*query_count=*/2, /*dimensions=*/1,
        /*candidate_query=*/1, std::vector<Eigen::Index>{0},
        /*noise_variance=*/1.0);

    ASSERT_TRUE(reduction.has_value());
    EXPECT_DOUBLE_EQ(reduction->target_variance, 16.0);
    EXPECT_NEAR(reduction->variance_reduction,
                0.25 / 10.0 + 9.0 / 26.0, 1.0e-14);
    // The complete E/G observation is strictly more informative than using
    // only the candidate force channel for this covariance.
    EXPECT_GT(reduction->variance_reduction, 9.0 / 26.0);
}

TEST(PsBaxAcquisitionTest, CovarianceBlocksPreserveSingularCandidateReduction)
{
    Eigen::MatrixXd candidate(2, 2), cross(3, 2);
    candidate << 1.0, 1.0, 1.0, 1.0;
    cross << 0.5, 0.5, -0.25, -0.25, 0.0, 0.0;
    const auto reduction = gpr::jointObservationVarianceReduction(
        candidate, cross, 3.0, 0.0);
    ASSERT_TRUE(reduction);
    EXPECT_NEAR(reduction->variance_reduction, 0.3125, 1e-14);
    EXPECT_DOUBLE_EQ(reduction->target_variance, 3.0);
    EXPECT_FALSE(gpr::jointObservationVarianceReduction(
        candidate, cross, 3.0, -1.0));
    candidate(1, 1) = -1.0;
    EXPECT_FALSE(gpr::jointObservationVarianceReduction(
        candidate, cross, 3.0, 0.0));
}

TEST(PsBaxAcquisitionTest, DrawsOneJointPosteriorRealization)
{
    Eigen::VectorXd mean(4);
    mean << 0.2, -0.4, 1.1, 0.7;
    Eigen::MatrixXd covariance(4, 4);
    covariance << 0.8, 0.3, 0.0, -0.1,
                  0.3, 0.6, 0.2, 0.0,
                  0.0, 0.2, 0.5, 0.15,
                  -0.1, 0.0, 0.15, 0.4;

    const Eigen::VectorXd sample =
        drawPosteriorObservationSample(mean, covariance, 17ULL);

    ASSERT_EQ(sample.size(), mean.size());
    EXPECT_TRUE(sample.allFinite());
    EXPECT_FALSE(sample.isApprox(mean));
}

TEST(PsBaxAcquisitionTest, DeterministicForFixedSeed)
{
    const Eigen::VectorXd mean = Eigen::VectorXd::LinSpaced(5, -1.0, 1.0);
    const Eigen::MatrixXd covariance =
        Eigen::MatrixXd::Identity(mean.size(), mean.size());

    const Eigen::VectorXd first =
        drawPosteriorObservationSample(mean, covariance, 2024ULL);
    const Eigen::VectorXd second =
        drawPosteriorObservationSample(mean, covariance, 2024ULL);
    const Eigen::VectorXd other =
        drawPosteriorObservationSample(mean, covariance, 2025ULL);

    EXPECT_EQ(first, second);
    EXPECT_FALSE(first.isApprox(other));
}

TEST(PsBaxAcquisitionTest, ZeroCovarianceReturnsPosteriorMean)
{
    Eigen::VectorXd mean(3);
    mean << -0.5, 0.25, 1.5;
    const Eigen::MatrixXd covariance =
        Eigen::MatrixXd::Zero(mean.size(), mean.size());

    const Eigen::VectorXd sample =
        drawPosteriorObservationSample(mean, covariance, 9ULL);

    EXPECT_EQ(sample, mean);
}

TEST(PsBaxAcquisitionTest, SingularCovarianceProducesFiniteSample)
{
    const Eigen::VectorXd mean = Eigen::VectorXd::Zero(4);
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Identity(4, 4);
    covariance(1, 2) = 1.0;
    covariance(2, 1) = 1.0;
    ASSERT_NEAR(covariance.determinant(), 0.0, 1.0e-12);

    const Eigen::VectorXd sample =
        drawPosteriorObservationSample(mean, covariance, 7ULL);

    ASSERT_EQ(sample.size(), mean.size());
    EXPECT_TRUE(sample.allFinite());
}

TEST(PsBaxAcquisitionTest, RejectsInvalidPosteriorMoments)
{
    const Eigen::VectorXd mean = Eigen::VectorXd::Zero(3);
    const Eigen::MatrixXd wrong_shape = Eigen::MatrixXd::Identity(2, 2);
    EXPECT_EQ(drawPosteriorObservationSample(mean, wrong_shape, 0ULL).size(),
              0);

    Eigen::MatrixXd indefinite = Eigen::MatrixXd::Identity(3, 3);
    indefinite(0, 0) = -1.0;
    EXPECT_EQ(drawPosteriorObservationSample(mean, indefinite, 0ULL).size(),
              0);

    Eigen::VectorXd nonfinite = mean;
    nonfinite(1) = std::numeric_limits<double>::infinity();
    EXPECT_EQ(drawPosteriorObservationSample(nonfinite,
                                             Eigen::MatrixXd::Identity(3, 3),
                                             0ULL)
                  .size(),
              0);
}

}  // namespace
