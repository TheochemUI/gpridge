// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "../../../gpr/linalg/SafeMath.h"
#include "../../../gpr/quantum/HarmonicBeadCorrection.h"

namespace {

TEST(SafeMathTest, FpContractionGuardPasses)
{
    EXPECT_TRUE(gpr::safemath::verifyNoFpContraction());
}

TEST(SafeMathTest, KahanAcuteAxisAnglePreservesTinyAnglesAndAntiparallelParity)
{
    Eigen::Vector3d a(1.0, 0.0, 0.0);
    // 1e-12 rad: std::acos(cos(theta)) collapses completely to 0.0, whereas
    // Kahan §12 2*atan2(||u-v||, ||u+v||) retains full double precision.
    const double tiny = 1e-12;
    Eigen::Vector3d b(std::cos(tiny), std::sin(tiny), 0.0);
    const double angle = gpr::safemath::kahanAcuteAxisAngle(a, b);
    EXPECT_NEAR(angle, tiny, 1e-26);

    // Unsigned axis invariance: antiparallel vector gives the same acute angle.
    const double anti_angle = gpr::safemath::kahanAcuteAxisAngle(a, -b);
    EXPECT_NEAR(anti_angle, tiny, 1e-26);

    // Orthogonal vectors give pi/2.
    Eigen::Vector3d c(0.0, 1.0, 0.0);
    EXPECT_NEAR(gpr::safemath::kahanAcuteAxisAngle(a, c), M_PI / 2.0, 1e-15);

    // Degenerate / non-finite vectors return NaN.
    Eigen::Vector3d zero = Eigen::Vector3d::Zero();
    EXPECT_TRUE(std::isnan(gpr::safemath::kahanAcuteAxisAngle(a, zero)));
    Eigen::Vector3d nan_v(1.0, std::numeric_limits<double>::quiet_NaN(), 0.0);
    EXPECT_TRUE(std::isnan(gpr::safemath::kahanAcuteAxisAngle(a, nan_v)));
}

TEST(SafeMathTest, MachlerLog1mexpMatchesExactAcrossThreshold)
{
    // Near 0 (small a), log1p(-exp(-a)) loses precision while log(-expm1(-a))
    // is exact.
    const double small_a = 1e-12;
    EXPECT_NEAR(gpr::safemath::machlerLog1mexp(small_a),
                std::log(small_a) - 0.5 * small_a, 1e-14);

    // Across ln(2) boundary, both branches agree smoothly.
    const double ln2 = std::log(2.0);
    EXPECT_NEAR(gpr::safemath::machlerLog1mexp(ln2), -ln2, 1e-15);

    // Large a: exp(-a) << 1, log1p(-exp(-a)) ~ -exp(-a).
    const double large_a = 30.0;
    EXPECT_NEAR(gpr::safemath::machlerLog1mexp(large_a), -std::exp(-large_a),
                1e-26);
}

TEST(SafeMathTest, HarmonicBeadCorrectionEliminatesSmallXCancellation)
{
    // Small u / (2N) = 1e-5: naive u/2 - N*asinh(x) loses ~10 digits.
    const double u = 2e-3;
    const int beads = 100;
    const auto corr = gpr::quantum::beadcorrection::harmonic(u, beads);
    const double expected_deficit =
        (u * u * u) / (48.0 * beads * beads) -
        3.0 * std::pow(u, 5) /
            (1280.0 * std::pow(static_cast<double>(beads), 4));
    EXPECT_TRUE(corr.certifiedRegime);
    EXPECT_NEAR(corr.phaseDeficit, expected_deficit, 1e-20);
    EXPECT_TRUE(std::isfinite(corr.logPartitionCorrection));
}

TEST(SafeMathTest, Sum2AndDot2SurviveCatastrophicCancellation)
{
    Eigen::VectorXd v(4);
    v << 1e16, 1.0, -1e16, 2.5;
    EXPECT_DOUBLE_EQ(gpr::safemath::sum2(v), 3.5);

    Eigen::VectorXd a(3), b(3);
    a << 1e8, 1.0, -1e8;
    b << 1e8, 3.25, 1e8;
    EXPECT_DOUBLE_EQ(gpr::safemath::dot2(a, b), 3.25);
}

TEST(SafeMathTest, LogSumExpIsOverflowFreeAndExact)
{
    Eigen::VectorXd v(3);
    v << 1000.0, 1000.0, 1000.0;
    EXPECT_NEAR(gpr::safemath::logSumExp(v), 1000.0 + std::log(3.0), 1e-13);

    Eigen::VectorXd tiny(2);
    tiny << -1000.0, -1000.0;
    EXPECT_NEAR(gpr::safemath::logSumExp(tiny), -1000.0 + std::log(2.0), 1e-13);
}

TEST(SafeMathTest, ReproSumAndReproDotAreExactAndPermutationInvariant)
{
    std::vector<double> vals = {1e16, 1.0, -1e16, 0.25, 1e-12, -1e-12, 0.75};
    const double forward = gpr::safemath::reproSum(vals.data(), vals.size());
    EXPECT_NEAR(forward, 2.0, 1e-15);

    std::vector<double> reversed(vals.rbegin(), vals.rend());
    const double backward =
        gpr::safemath::reproSum(reversed.data(), reversed.size());
#ifdef GPR_HAS_RGSAFEMATH
    // Exact radix-2^32 superaccumulator gives bit-identical output under any
    // permutation.
    EXPECT_DOUBLE_EQ(forward, 2.0);
    EXPECT_DOUBLE_EQ(forward, backward);
#else
    EXPECT_NEAR(backward, 2.0, 1e-15);
#endif

    Eigen::VectorXd x(3), y(3);
    x << 1e8, 2.0, -1e8;
    y << 1e8, 4.0, 1e8;
    EXPECT_DOUBLE_EQ(gpr::safemath::reproDot(x, y), 8.0);
}

}  // namespace
