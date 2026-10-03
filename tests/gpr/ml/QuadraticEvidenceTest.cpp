// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#include <gtest/gtest.h>

#include "gpr/ml/gp/QuadraticEvidence.h"

namespace gpr::tests {

TEST(QuadraticEvidenceTest, PositiveCurvatureIntervalCanStraddleTheEvidenceCost)
{
    // g=4 and h in [1,8] imply gain in [1,8], spanning cost=2.
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 1.0, 8.0, 2.0, -8.0, 8.0),
              detail::EvidenceScreen::Unresolved);
    EXPECT_EQ(detail::screenQuadraticEvidence(-4.0, 1.0, 8.0, 2.0, -8.0, 8.0),
              detail::EvidenceScreen::Unresolved);
}

TEST(QuadraticEvidenceTest, OnlyAnEntireGainIntervalCanSettleTheScreen)
{
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 1.0, 2.0, 3.0, -8.0, 8.0),
              detail::EvidenceScreen::Pass);
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 4.0, 8.0, 3.0, -8.0, 8.0),
              detail::EvidenceScreen::Reject);
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 2.0, 4.0, 2.0, -8.0, 8.0),
              detail::EvidenceScreen::Unresolved);
}

TEST(QuadraticEvidenceTest, UncertainCurvatureSignNeedsADirectProbe)
{
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, -1.0, 8.0, 2.0, -8.0, 8.0),
              detail::EvidenceScreen::Unresolved);
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 0.0, 8.0, 2.0, -8.0, 8.0),
              detail::EvidenceScreen::Unresolved);
}

TEST(QuadraticEvidenceTest, PredictedDecreaseHonoursTheOptimizerBox)
{
    EXPECT_DOUBLE_EQ(detail::quadraticEvidenceGain(4.0, 1.0, -1.0, 1.0), 3.5);
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 1.0, 2.0, 3.75, -1.0, 1.0),
              detail::EvidenceScreen::Reject);
    EXPECT_DOUBLE_EQ(detail::quadraticEvidenceGain(4.0, 1.0, -8.0, 8.0), 8.0);
}

TEST(QuadraticEvidenceTest, NegativeCurvatureCanSupportAFeasibleRelease)
{
    EXPECT_DOUBLE_EQ(detail::quadraticEvidenceGain(0.0, -2.0, -1.0, 1.0), 1.0);
    EXPECT_EQ(detail::screenQuadraticEvidence(0.0, -3.0, -2.0, 0.5, -1.0, 1.0),
              detail::EvidenceScreen::Pass);
    EXPECT_DOUBLE_EQ(detail::quadraticEvidenceGain(2.0, 0.0, -1.0, 1.0), 2.0);
}

TEST(QuadraticEvidenceTest, AFixedParameterOffersNoDecrease)
{
    EXPECT_DOUBLE_EQ(detail::quadraticEvidenceGain(4.0, 1.0, 0.0, 0.0), 0.0);
    EXPECT_DOUBLE_EQ(detail::quadraticEvidenceGain(4.0, -1.0, 0.0, 0.0), 0.0);
}

}  // namespace gpr::tests
