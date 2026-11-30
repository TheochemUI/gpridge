// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <limits>
#include <vector>

#include "../../../gpr/neb/GPNEB.h"
#include "../../../gpr/numerics/DecisionBand.h"

namespace {

int acquisitionIndex(double leading, double trailing)
{
    std::vector<double> scores{-std::numeric_limits<double>::infinity(),
                               leading, trailing};
    std::vector<char> eligible{0, 1, 1};
    std::vector<Eigen::VectorXd> positions(3);
    positions[1].resize(1);
    positions[1] << 1.0;
    positions[2].resize(1);
    positions[2] << 2.0;
    const gpr::Observation training;
    return gpr::neb::detail::selectUnobservedAcquisitionIndex(
        scores, eligible, positions, training, /*current_idx=*/0);
}

}  // namespace

// A hard `score > best` sends the oracle to image 2 when that score is
// 1e-12 above image 1, and back to image 1 when it is 1e-12 below.
// The band keeps the lower index for both.
TEST(DecisionBand, TinyPerturbationKeepsTheAcquisitionIndex)
{
    const double kick = 1e-12;
    EXPECT_NE(1.0 + kick > 1.0, 1.0 - kick > 1.0);
    const int above = acquisitionIndex(1.0, 1.0 + kick);
    const int below = acquisitionIndex(1.0, 1.0 - kick);
    EXPECT_EQ(above, below);
    EXPECT_EQ(above, 1);
}

// Travel of one last bit past the trust radius used to end the inner
// step. A step that clears the band still does.
TEST(DecisionBand, RelativeNoiseSnapsToTheSamePosterior)
{
    const double above =
        gpr::numerics::quantizeToPosteriorBand(1.0 * (1.0 + 1e-12));
    const double below =
        gpr::numerics::quantizeToPosteriorBand(1.0 * (1.0 - 1e-12));
    EXPECT_DOUBLE_EQ(above, below);
}

TEST(DecisionBand, TinyDriftDoesNotOpenATrustBreak)
{
    EXPECT_FALSE(
        gpr::neb::detail::cumulativeTrustTravelExceeded({1.0}, {1e-12}, 1.0));
    EXPECT_TRUE(
        gpr::neb::detail::cumulativeTrustTravelExceeded({1.0}, {1e-6}, 1.0));
    EXPECT_TRUE(gpr::numerics::withinThreshold(1.0 + 1e-12, 1.0));
    EXPECT_FALSE(gpr::numerics::withinThreshold(1.0 + 1e-6, 1.0));
}

TEST(DecisionBand, OverflowingTravelExceedsAFiniteTrustRadius)
{
    const double maximum = std::numeric_limits<double>::max();
    EXPECT_TRUE(gpr::neb::detail::cumulativeTrustTravelExceeded(
        {maximum}, {maximum}, maximum));
}
