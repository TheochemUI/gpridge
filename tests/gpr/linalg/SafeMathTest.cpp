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

TEST(SafeMathTest, BlueNorm2AvoidsOverflowAndUnderflow)
{
    const double huge[2] = {3.0e200, 4.0e200};
    EXPECT_NEAR(gpr::safemath::blueNorm2(huge, 2), 5.0e200, 1e186);

    const double tiny[2] = {3.0e-200, 4.0e-200};
    EXPECT_NEAR(gpr::safemath::blueNorm2(tiny, 2), 5.0e-200, 1e-214);
}

TEST(SafeMathTest, KahanFullAnglePreservesPrecisionNearZeroAndPi)
{
    const Eigen::Vector3d a(1.0, 0.0, 0.0);
    const double tiny = 1e-12;
    const Eigen::Vector3d near_zero(std::cos(tiny), std::sin(tiny), 0.0);
    EXPECT_NEAR(gpr::safemath::kahanAngle(a, near_zero), tiny, 1e-26);

    // Near pi (linear bonded triplet regime): acos loses half its mantissa.
    const Eigen::Vector3d near_pi(-std::cos(tiny), std::sin(tiny), 0.0);
    EXPECT_NEAR(gpr::safemath::kahanAngle(a, near_pi), M_PI - tiny, 1e-15);
    EXPECT_NEAR(M_PI - gpr::safemath::kahanAngle(a, near_pi), tiny, 1e-15);

    // Exact orthogonal and antiparallel.
    EXPECT_NEAR(gpr::safemath::kahanAngle(a, Eigen::Vector3d(0.0, 1.0, 0.0)),
                M_PI / 2.0, 1e-15);
    EXPECT_NEAR(gpr::safemath::kahanAngle(a, -a), M_PI, 1e-15);
    EXPECT_TRUE(
        std::isnan(gpr::safemath::kahanAngle(a, Eigen::Vector3d::Zero())));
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

TEST(SafeMathTest, MachlerLog1mexpAndLogSinhPositiveAndLogAddExp)
{
    const double small_a = 1e-12;
    EXPECT_NEAR(gpr::safemath::machlerLog1mexp(small_a),
                std::log(small_a) - 0.5 * small_a, 1e-14);

    const double ln2 = std::log(2.0);
    EXPECT_NEAR(gpr::safemath::machlerLog1mexp(ln2), -ln2, 1e-15);

    const double large_a = 30.0;
    EXPECT_NEAR(gpr::safemath::machlerLog1mexp(large_a), -std::exp(-large_a),
                1e-26);

    // log(sinh(x)) across tiny, moderate, and large x without overflow.
    EXPECT_NEAR(gpr::safemath::logSinhPositive(1e-8), std::log(1e-8), 1e-14);
    EXPECT_NEAR(gpr::safemath::logSinhPositive(2.5), std::log(std::sinh(2.5)),
                1e-14);
    EXPECT_NEAR(gpr::safemath::logSinhPositive(1000.0), 1000.0 - ln2, 1e-12);

    // logAddExp avoids overflow at +/-1000.
    EXPECT_NEAR(gpr::safemath::logAddExp(1000.0, 1000.0), 1000.0 + ln2, 1e-12);
    EXPECT_NEAR(gpr::safemath::logAddExp(-1000.0, -1000.0), -1000.0 + ln2,
                1e-12);
    EXPECT_DOUBLE_EQ(
        gpr::safemath::logAddExp(-std::numeric_limits<double>::infinity(), 3.0),
        3.0);
}

TEST(SafeMathTest, CertifiedSpecialFunctionsAndPiTrig)
{
    // Exact zeros for sinpi / cospi at integers and half-integers.
    EXPECT_DOUBLE_EQ(gpr::safemath::sinpi(0.0), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::sinpi(1.0), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::sinpi(1000.0), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::sinpi(0.5), 1.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::cospi(0.5), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::cospi(1.5), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::cospi(1.0), -1.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::cospi(2.0), 1.0);

    const auto [s, c] = gpr::safemath::sincospi(0.25);
    EXPECT_NEAR(s, std::sqrt(0.5), 1e-15);
    EXPECT_NEAR(c, std::sqrt(0.5), 1e-15);

    // Certified erfc / erf / erfcx (erfcx(100) overflows naive
    // exp(x^2)*erfc(x)).
    EXPECT_NEAR(gpr::safemath::erfcCertified(0.0), 1.0, 1e-15);
    EXPECT_NEAR(
        gpr::safemath::erfCertified(1.0) + gpr::safemath::erfcCertified(1.0),
        1.0, 1e-15);
    const double ex100 = gpr::safemath::erfcxCertified(100.0);
    EXPECT_TRUE(std::isfinite(ex100));
    EXPECT_NEAR(ex100, 1.0 / (std::sqrt(M_PI) * 100.0), 1e-6);

    // sinhcPair, asinc (= arccos(x)/sqrt(1-x^2)), phi1, phi2, Lambert W,
    // and certified elementary primitives.
    const auto [sh0, e0] = gpr::safemath::sinhcPair(0.0);
    EXPECT_DOUBLE_EQ(sh0, 1.0);
    EXPECT_NEAR(e0, 1.0 / 3.0, 1e-15);
    EXPECT_NEAR(gpr::safemath::asincCertified(1.0), 1.0, 1e-15);
    EXPECT_NEAR(gpr::safemath::asincCertified(0.0), 0.5 * M_PI, 1e-15);
    EXPECT_NEAR(gpr::safemath::asincDerivCertified(1.0), -1.0 / 3.0, 1e-15);
    EXPECT_TRUE(std::isinf(gpr::safemath::asincDerivCertified(-1.0)) &&
                gpr::safemath::asincDerivCertified(-1.0) < 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::phi1Certified(0.0), 1.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::phi2Certified(0.0), 0.5);
    EXPECT_NEAR(gpr::safemath::lambertW0Certified(std::exp(1.0)), 1.0, 1e-14);
    EXPECT_NEAR(gpr::safemath::lambertWm1Certified(-2.0 * std::exp(-2.0)), -2.0,
                1e-14);
    EXPECT_NEAR(gpr::safemath::lnCertified(std::exp(2.0)), 2.0, 1e-15);
    EXPECT_NEAR(gpr::safemath::ln1pCertified(1e-12), 1e-12, 1e-23);
    EXPECT_NEAR(gpr::safemath::expCertified(1.0), std::exp(1.0), 1e-15);
    EXPECT_NEAR(gpr::safemath::expm1Certified(1e-12), 1e-12, 1e-23);
    EXPECT_NEAR(gpr::safemath::atanCertified(1.0), 0.25 * M_PI, 1e-15);
    EXPECT_NEAR(gpr::safemath::halfMinusAtanOverPi(1.0e8), 1.0 / (M_PI * 1.0e8),
                1e-20);
    const double eps_prob = std::ldexp(1.0, -50);
    const double probs[3] = {0.5, 0.25, 0.25 - eps_prob};
    EXPECT_DOUBLE_EQ(gpr::safemath::oneMinusSum(probs, 3), eps_prob);

    // Batched SIMD slice helpers match scalar certified results.
    const double xs[4] = {0.0, 0.25, 0.5, 1.0};
    double s_buf[4] = {};
    double c_buf[4] = {};
    double e_buf[4] = {};
    double ex_buf[4] = {};
    double p1_buf[4] = {};
    double p2_buf[4] = {};
    gpr::safemath::sincospiSlice(xs, 4, s_buf, c_buf);
    gpr::safemath::expSlice(xs, e_buf, 4);
    gpr::safemath::erfcxSlice(xs, ex_buf, 4);
    gpr::safemath::phi1Slice(xs, p1_buf, 4);
    gpr::safemath::phi2Slice(xs, p2_buf, 4);
    EXPECT_DOUBLE_EQ(s_buf[3], 0.0);
    EXPECT_DOUBLE_EQ(c_buf[2], 0.0);
    EXPECT_NEAR(e_buf[3], std::exp(1.0), 1e-14);
    EXPECT_NEAR(ex_buf[0], 1.0, 1e-14);
    EXPECT_DOUBLE_EQ(p1_buf[0], 1.0);
    EXPECT_DOUBLE_EQ(p2_buf[0], 0.5);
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

TEST(SafeMathTest, Sum2Dot2FastAccFabOzakiAndExactSign)
{
    Eigen::VectorXd v(4);
    v << 1e16, 1.0, -1e16, 2.5;
    EXPECT_DOUBLE_EQ(gpr::safemath::sum2(v), 3.5);
    EXPECT_DOUBLE_EQ(gpr::safemath::fastAccSum(v), 3.5);
    EXPECT_EQ(gpr::safemath::exactSumSign(v), 1);

    Eigen::VectorXd zero_sum(3);
    zero_sum << 1e16, 1.0, -1e16;
    EXPECT_EQ(gpr::safemath::exactSumSign(zero_sum), 1);

    Eigen::VectorXd cancel(4);
    cancel << 1e16, -1e16, 1e-12, -1e-12;
    EXPECT_EQ(gpr::safemath::exactSumSign(cancel), 0);

    Eigen::VectorXd a(3), b(3);
    a << 1e8, 1.0, -1e8;
    b << 1e8, 3.25, 1e8;
    EXPECT_DOUBLE_EQ(gpr::safemath::dot2(a, b), 3.25);

    const auto oz = gpr::safemath::ozaki2Dot(a, b);
    EXPECT_NEAR(oz.value, 3.25, 1e-12);
    EXPECT_GE(oz.error_bound, 0.0);

    Eigen::VectorXd block_data = Eigen::VectorXd::Ones(128);
    EXPECT_DOUBLE_EQ(gpr::safemath::fabSum(block_data, 16), 128.0);
}

TEST(SafeMathTest, WelfordVarianceSurvivesLargeOffset)
{
    Eigen::VectorXd shifted(3);
    shifted << 1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0;
    const auto pop = gpr::safemath::welfordVariancePop(shifted);
    EXPECT_NEAR(pop.mean, 1.0e9 + 2.0, 1e-6);
    EXPECT_NEAR(pop.variance, 2.0 / 3.0, 1e-12);
    EXPECT_NEAR(gpr::safemath::welfordSampleVariance(shifted), 1.0, 1e-12);
}

TEST(SafeMathTest, QuadraticGivensHornerClenshawMgs2AndRuiz)
{
    // b^2 >> 4ac: standard formula loses the smaller root x = 1e-8.
    const auto roots = gpr::safemath::solveQuadraticReal(1.0, -1.0e8, 1.0);
    ASSERT_TRUE(roots.has_value());
    EXPECT_NEAR(roots->first, 1.0e-8, 1e-22);
    EXPECT_NEAR(roots->second, 1.0e8, 1e-6);
    EXPECT_FALSE(gpr::safemath::solveQuadraticReal(1.0, 0.0, 1.0).has_value());
    // Extreme coefficient scaling: 1e250 * (x - 1)(x - 2) = 0.
    const auto scaled_roots =
        gpr::safemath::solveQuadraticReal(1.0e250, -3.0e250, 2.0e250);
    ASSERT_TRUE(scaled_roots.has_value());
    EXPECT_NEAR(scaled_roots->first, 1.0, 1e-14);
    EXPECT_NEAR(scaled_roots->second, 2.0, 1e-14);

    // Overflow-safe Givens rotation at 1e200 and NaN propagation.
    const auto gvn = gpr::safemath::safeGivens(3.0e200, 4.0e200);
    EXPECT_TRUE(std::isfinite(gvn.c) && std::isfinite(gvn.s) &&
                std::isfinite(gvn.r));
    EXPECT_NEAR(gvn.c * gvn.c + gvn.s * gvn.s, 1.0, 1e-14);
    EXPECT_NEAR(std::abs(gvn.r), 5.0e200, 1e186);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const auto gvn_nan = gpr::safemath::safeGivens(qnan, 0.0);
    EXPECT_TRUE(std::isnan(gvn_nan.c) && std::isnan(gvn_nan.s) &&
                std::isnan(gvn_nan.r));

    // Compensated Horner on (x - 1)^3 = x^3 - 3x^2 + 3x - 1 near x = 1 + 2^-17.
    const double poly[4] = {1.0, -3.0, 3.0, -1.0};
    const double dx = std::ldexp(1.0, -17);
    const double x = 1.0 + dx;
    EXPECT_NEAR(gpr::safemath::compHorner(poly, 4, x), dx * dx * dx, 1e-30);

    // Compensated Clenshaw on T_0(x) + 2 T_1(x) + 3 T_2(x) at x = 0.5:
    // 1 + 2*(0.5) + 3*(2*0.25 - 1) = 1 + 1 - 1.5 = 0.5.
    const double cheb[3] = {1.0, 2.0, 3.0};
    const auto cl = gpr::safemath::compClenshaw(cheb, 3, 0.5);
    EXPECT_NEAR(cl.value, 0.5, 1e-14);

    // DGKS two-pass MGS2 on near-collinear columns yields orthonormal Q.
    Eigen::MatrixXd q(4, 3);
    q << 1.0, 1.0, 1.0, 1.0e-7, 0.0, 0.0, 0.0, 1.0e-7, 0.0, 0.0, 0.0, 1.0e-7;
    const std::size_t rank = gpr::safemath::mgs2Reorthogonalize(q);
    EXPECT_EQ(rank, 3u);
    EXPECT_LT((q.transpose() * q - Eigen::Matrix3d::Identity()).norm(), 1e-13);

    // Ruiz equilibration balances wildly scaled rows/columns to unit inf-norm.
    Eigen::MatrixXd a(2, 2);
    a << 1.0e6, 1.0e2, 1.0e-2, 1.0e-6;
    Eigen::VectorXd dr, dc;
    gpr::safemath::ruizEquilibrate(a, dr, dc, 50, 1e-9);
    EXPECT_NEAR(a.cwiseAbs().rowwise().maxCoeff().maxCoeff(), 1.0, 1e-6);
    EXPECT_NEAR(a.cwiseAbs().colwise().maxCoeff().maxCoeff(), 1.0, 1e-6);
}

TEST(SafeMathTest, LogSumExpIsOverflowFreeAndExact)
{
    Eigen::VectorXd v(3);
    v << 1000.0, 1000.0, 1000.0;
    EXPECT_NEAR(gpr::safemath::logSumExp(v), 1000.0 + std::log(3.0), 1e-13);

    Eigen::VectorXd tiny(2);
    tiny << -1000.0, -1000.0;
    EXPECT_NEAR(gpr::safemath::logSumExp(tiny), -1000.0 + std::log(2.0), 1e-13);

    // Shift-invariant softmaxWeights preserves exact 0.5/0.5 even at -1e20
    // where max + ln(2) would absorb ln(2).
    const double huge_neg[2] = {-1.0e20, -1.0e20};
    double weights[2] = {};
    ASSERT_TRUE(gpr::safemath::softmaxWeights(huge_neg, 2, weights));
    EXPECT_NEAR(weights[0], 0.5, 1e-15);
    EXPECT_NEAR(weights[1], 0.5, 1e-15);

    // Finite maximum with a -inf entry zeroes the -inf weight cleanly.
    const double with_ninf[2] = {-std::numeric_limits<double>::infinity(),
                                 -5.0};
    ASSERT_TRUE(gpr::safemath::softmaxWeights(with_ninf, 2, weights));
    EXPECT_DOUBLE_EQ(weights[0], 0.0);
    EXPECT_DOUBLE_EQ(weights[1], 1.0);

    // Double-double denominator division keeps 0.5-ULP normalization accuracy
    // when small weights perturb the low-order bits of the total sum.
    const double skewed[5] = {0.0, -0.37, -1.19, -2.41, -35.0};
    double skewed_w[5] = {};
    ASSERT_TRUE(gpr::safemath::softmaxWeights(skewed, 5, skewed_w));
    long double ref_total = 0.0L;
    for (double lw: skewed)
        ref_total += std::exp(lw);
    for (int i = 0; i < 5; ++i) {
        const double ref = static_cast<double>(std::exp(skewed[i]) / ref_total);
        EXPECT_DOUBLE_EQ(skewed_w[i], ref);
    }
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

    // Streaming ReproAccumulator merges partitions with identical result.
    gpr::safemath::ReproAccumulator left;
    left.add(1e16);
    left.add(1.0);
    left.addProd(2.0, 3.0);
    gpr::safemath::ReproAccumulator right;
    const double tail[2] = {-1e16, 0.5};
    right.addSlice(tail, 2);
    left.merge(right);
    EXPECT_DOUBLE_EQ(left.finalize(), 7.5);
}

TEST(SafeMathTest, SubspaceAnglesTriangleComplexDivAndCompensatedBlas)
{
    // Principal angles between two 2D subspaces rotated by tiny angle 1e-10.
    const double theta = 1e-10;
    Eigen::MatrixXd qa(3, 2), qb(3, 2);
    qa << 1.0, 0.0, 0.0, 1.0, 0.0, 0.0;
    qb << 1.0, 0.0, 0.0, std::cos(theta), 0.0, std::sin(theta);
    const Eigen::VectorXd angles = gpr::safemath::subspaceAngles(qa, qb);
    ASSERT_EQ(angles.size(), 2);
    EXPECT_NEAR(angles(0), 0.0, 1e-15);
    EXPECT_NEAR(angles(1), theta, 1e-22);

    // Needle triangle area where naive Heron suffers catastrophic cancellation.
    EXPECT_NEAR(gpr::safemath::kahanTriangleArea(1.0e8, 1.0e8, 2.0), 1.0e8,
                1.0e-6);

    // Overflow-safe complex division at 1e250 and NaN propagation.
    const auto [re, im] =
        gpr::safemath::robustComplexDiv(1.0e250, 2.0e250, 1.0e250, 1.0e250);
    EXPECT_NEAR(re, 1.5, 1e-14);
    EXPECT_NEAR(im, 0.5, 1e-14);
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const auto [nre, nim] =
        gpr::safemath::robustComplexDiv(0.0, qnan, 1.0, 0.0);
    EXPECT_TRUE(std::isnan(nre) && std::isnan(nim));

    // SumK / DotK / gemvDot2 / gemmDot2 / ozaki2Gemm survive cancellation.
    const double sum_vals[4] = {1e16, 1.0, -1e16, 2.5};
    EXPECT_DOUBLE_EQ(gpr::safemath::sumK(sum_vals, 4, 3), 3.5);
    const double da[3] = {1e8, 1.0, -1e8};
    const double db[3] = {1e8, 3.25, 1e8};
    EXPECT_DOUBLE_EQ(gpr::safemath::dotK(da, db, 3, 3), 3.25);

    Eigen::MatrixXd mat_a(2, 3);
    mat_a << 1e8, 1.0, -1e8, 2.0, 3.0, 4.0;
    Eigen::VectorXd vec_x(3);
    vec_x << 1e8, 3.25, 1e8;
    const Eigen::VectorXd mv = gpr::safemath::gemvDot2(mat_a, vec_x);
    EXPECT_NEAR(mv(0), 3.25, 1e-12);
    EXPECT_NEAR(mv(1), 6.0e8 + 9.75, 1e-6);

    Eigen::MatrixXd mat_b(3, 2);
    mat_b << 1e8, 0.0, 3.25, 1.0, 1e8, 0.0;
    const Eigen::MatrixXd mm = gpr::safemath::gemmDot2(mat_a, mat_b);
    EXPECT_NEAR(mm(0, 0), 3.25, 1e-12);
    EXPECT_NEAR(mm(0, 1), 1.0, 1e-14);
    const auto oz_mm = gpr::safemath::ozaki2Gemm(mat_a, mat_b);
    EXPECT_NEAR(oz_mm.value(0, 0), 3.25, 1e-12);
    EXPECT_NEAR(oz_mm.value(0, 1), 1.0, 1e-14);
    EXPECT_GE(oz_mm.error_bound.minCoeff(), 0.0);
}

}  // namespace
