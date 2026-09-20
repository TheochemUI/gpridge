// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#include <gtest/gtest.h>

#include "gpr/ml/gp/QuadraticEvidence.h"

namespace gpr::tests {

TEST(QuadraticEvidenceTest, PositiveCurvatureIntervalCanStraddleTheEvidenceCost)
{
    // g=4 and h in [1,8] imply gain in [1,8], spanning cost=2.
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 1.0, 8.0, 2.0),
              detail::EvidenceScreen::Unresolved);
    EXPECT_EQ(detail::screenQuadraticEvidence(-4.0, 1.0, 8.0, 2.0),
              detail::EvidenceScreen::Unresolved);
}

TEST(QuadraticEvidenceTest, OnlyAnEntireGainIntervalCanSettleTheScreen)
{
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 1.0, 2.0, 3.0),
              detail::EvidenceScreen::Pass);
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 4.0, 8.0, 3.0),
              detail::EvidenceScreen::Reject);
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 2.0, 4.0, 2.0),
              detail::EvidenceScreen::Unresolved);
}

TEST(QuadraticEvidenceTest, UncertainCurvatureSignNeedsADirectProbe)
{
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, -1.0, 8.0, 2.0),
              detail::EvidenceScreen::Unresolved);
    EXPECT_EQ(detail::screenQuadraticEvidence(4.0, 0.0, 8.0, 2.0),
              detail::EvidenceScreen::Unresolved);
}

}  // namespace gpr::tests
