// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

#include "../../../gpr/linalg/CertifiedVarianceGate.h"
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

    // Fixed-size contiguous vectors, contiguous columns, strided rows, and
    // expression templates all agree without overflow.
    const Eigen::Vector3d v3(3.0e200, 4.0e200, 0.0);
    EXPECT_NEAR(gpr::safemath::blueNorm2(v3), 5.0e200, 1e186);
    Eigen::MatrixXd m(2, 3);
    m << 3.0e200, 4.0e200, 0.0, 0.0, 3.0e-200, 4.0e-200;
    EXPECT_NEAR(gpr::safemath::blueNorm2(m.row(0)), 5.0e200, 1e186);
    EXPECT_NEAR(gpr::safemath::blueNorm2(m.row(1)), 5.0e-200, 1e-214);
    Eigen::MatrixXd mc(3, 2);
    mc.col(0) = v3;
    mc.col(1) = Eigen::Vector3d(0.0, 3.0e-200, 4.0e-200);
    EXPECT_NEAR(gpr::safemath::blueNorm2(mc.col(0)), 5.0e200, 1e186);
    EXPECT_NEAR(gpr::safemath::blueNorm2(mc.col(1)), 5.0e-200, 1e-214);
    EXPECT_NEAR(gpr::safemath::blueNorm2(v3 + Eigen::Vector3d::Zero()), 5.0e200,
                1e186);
}

TEST(SafeMathTest, MatrixNormAndAnglesExcludePaddingAndMatchCoordinates)
{
    using namespace gpr::safemath;
    using Rows =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Rows padded = Rows::Constant(2, 5, std::numeric_limits<double>::infinity());
    auto a = padded.middleCols(1, 3);
    a << 3.0e200, 0, 0, 0, 0, 4.0e200;
    Eigen::MatrixXd b(2, 3);
    b << 0, 4.0e-200, 0, 0, 0, 0;
    EXPECT_NEAR(blueNorm2(a), 5.0e200, 1e186);
    EXPECT_NEAR(blueNorm2(b + b), 8.0e-200, 1e-214);
    EXPECT_NEAR(kahanAngle(a, b), M_PI / 2, 1e-15);
    EXPECT_NEAR(kahanAcuteAxisAngle(b, -a), M_PI / 2, 1e-15);

    b = a;
    EXPECT_DOUBLE_EQ(kahanAngle(a, b), 0.0);
    EXPECT_DOUBLE_EQ(kahanAcuteAxisAngle(a, -b), 0.0);
    EXPECT_TRUE(std::isnan(kahanAngle(a, b.transpose())));
    EXPECT_TRUE(std::isnan(kahanAcuteAxisAngle(b.transpose(), a)));

    b << 1, 2, 3, 4, 5, 6;
    const Rows row_major = b;
    EXPECT_DOUBLE_EQ(kahanAngle(b, row_major), 0.0);
    EXPECT_DOUBLE_EQ(kahanAcuteAxisAngle(b, -row_major), 0.0);
    EXPECT_DOUBLE_EQ(blueNorm2(b.block(0, 1, 2, 1)), std::sqrt(29.0));
    EXPECT_DOUBLE_EQ(kahanAngle(b.row(0), Eigen::Vector3f(1, 2, 3)), 0.0);
    EXPECT_DOUBLE_EQ(kahanAcuteAxisAngle(row_major.row(1), -b.row(1)), 0.0);
}

TEST(SafeMathTest, RowNormChecksExtentsBeforeReading)
{
    using gpr::safemath::blueNorm2Rows;
    double output[2] = {1.0, 2.0};
    blueNorm2Rows(nullptr, 2, 0, output);
    EXPECT_EQ(output[0], 0.0);
    EXPECT_EQ(output[1], 0.0);
    const double x = 1.0;
    EXPECT_THROW(
        blueNorm2Rows(&x, 2, std::numeric_limits<std::size_t>::max(), output),
        std::invalid_argument);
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

TEST(SafeMathTest, ReproducibleSumsRetainTheLastBitAcrossAllSplits)
{
    const double tiny = std::numeric_limits<double>::denorm_min();
    std::vector<double> terms{0x1p1000, 0x1p200, tiny, -0x1p200, -0x1p1000};
    std::sort(terms.begin(), terms.end());
    do {
        ASSERT_EQ(gpr::safemath::reproSum(terms.data(), terms.size()), tiny);
        ASSERT_EQ(gpr::safemath::exactSumSign(terms.data(), terms.size()), 1);
        for (std::size_t cut = 0; cut <= terms.size(); ++cut) {
            gpr::safemath::ReproAccumulator left, right;
            left.addSlice(terms.data(), cut);
            right.addSlice(terms.data() + cut, terms.size() - cut);
            left.merge(right);
            ASSERT_EQ(left.finalize(), tiny);
        }
    } while (std::next_permutation(terms.begin(), terms.end()));
}

TEST(SafeMathTest, ReproducibleProductsCancelOutsideBinary64)
{
    const double big = std::numeric_limits<double>::max();
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double x[] = {big, tiny, -big, tiny};
    const double y[] = {big, 0.5, big, 0.5};
    EXPECT_EQ(gpr::safemath::reproDot(x, y, 4), tiny);
    gpr::safemath::ReproAccumulator parts[2];
    for (int i = 0; i < 4; ++i)
        parts[i / 2].addProd(x[i], y[i]);
    parts[0].merge(parts[1]);
    EXPECT_EQ(parts[0].finalize(), tiny);
}

TEST(SafeMathTest, ReproSumAndReproDotAreExactAndPermutationInvariant)
{
    std::vector<double> vals = {1e16, 1.0, -1e16, 0.25, 1e-12, -1e-12, 0.75};
    const double forward = gpr::safemath::reproSum(vals.data(), vals.size());
    EXPECT_NEAR(forward, 2.0, 1e-15);

    std::vector<double> reversed(vals.rbegin(), vals.rend());
    const double backward =
        gpr::safemath::reproSum(reversed.data(), reversed.size());
    // Exact radix-2^32 superaccumulator gives bit-identical output under any
    // permutation.
    EXPECT_EQ(forward, 2.0);
    EXPECT_EQ(forward, backward);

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

TEST(SafeMathTest, V070FallbackEdgesAndWrappers)
{
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    const double sub[2] = {3.0e-320, 4.0e-320};
    const long double sub_ref = std::hypot(static_cast<long double>(sub[0]),
                                           static_cast<long double>(sub[1]));
    EXPECT_NEAR(gpr::safemath::blueNorm2(sub, 2), static_cast<double>(sub_ref),
                std::abs(static_cast<double>(sub_ref)) * 1e-8);

    const double tiny_v[3] = {1.0, 1.0e-200, 0.0};
    const double axis_v[3] = {1.0, 0.0, 0.0};
    EXPECT_NEAR(gpr::safemath::kahanAcuteAxisAngle(tiny_v, axis_v, 3), 1.0e-200,
                1.0e-210);

    EXPECT_TRUE(std::isnan(gpr::safemath::machlerLog1mexp(-1.0)));
    EXPECT_TRUE(std::isinf(gpr::safemath::machlerLog1mexp(0.0)) &&
                gpr::safemath::machlerLog1mexp(0.0) < 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::machlerLog1mexp(inf), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::erfcCertified(inf), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::erfcCertified(-inf), 2.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::erfcCertified(30.0), 0.0);
    EXPECT_TRUE(std::isinf(gpr::safemath::phi1Certified(inf)));
    EXPECT_DOUBLE_EQ(gpr::safemath::phi1Certified(-inf), 0.0);
    EXPECT_DOUBLE_EQ(gpr::safemath::phi2Certified(-inf), 0.0);
    const auto [sh, e] = gpr::safemath::sinhcPair(720.0);
    EXPECT_TRUE(std::isinf(sh));
    EXPECT_TRUE(std::isfinite(e) && e > 0.0);

    const double deficit = gpr::safemath::harmonicPhaseDeficit(2e-3, 100);
    EXPECT_NEAR(gpr::safemath::harmonicPhaseDeficit(-2e-3, 100), -deficit,
                1e-24);
    EXPECT_TRUE(std::isnan(gpr::safemath::harmonicPhaseDeficit(1.0, 0)));

    const auto zroots = gpr::safemath::solveQuadraticReal(1.0, 0.0, -0.0);
    ASSERT_TRUE(zroots.has_value());
    EXPECT_DOUBLE_EQ(zroots->first, 0.0);
    EXPECT_DOUBLE_EQ(zroots->second, 0.0);
    EXPECT_FALSE(std::signbit(zroots->first));
    const auto c0 = gpr::safemath::solveQuadraticReal(1.0e200, 2.0e200, 0.0);
    ASSERT_TRUE(c0.has_value());
    EXPECT_NEAR(c0->first, -2.0, 1e-12);
    EXPECT_DOUBLE_EQ(c0->second, 0.0);

    const auto ginf = gpr::safemath::safeGivens(inf, 1.0);
    EXPECT_TRUE(std::isnan(ginf.c) && std::isnan(ginf.s) && std::isnan(ginf.r));
    const auto gneg = gpr::safemath::safeGivens(-3.0, 4.0);
    EXPECT_LT(gneg.r, 0.0);
    EXPECT_GT(gneg.c, 0.0);
    EXPECT_NEAR(gneg.c * -3.0 + gneg.s * 4.0, gneg.r, 1e-12);

    EXPECT_TRUE(std::isfinite(
        gpr::safemath::kahanTriangleArea(1.0e150, 1.0e150, 1.0e150)));
    EXPECT_GT(gpr::safemath::kahanTriangleArea(1.0e-150, 1.0e-150, 1.0e-150),
              0.0);
    EXPECT_TRUE(std::isnan(gpr::safemath::kahanTriangleArea(1.0, 1.0, 3.0)));

    const double lse_nan[1] = {qnan};
    EXPECT_TRUE(std::isnan(gpr::safemath::logSumExp(lse_nan, 1)));
    const double lse_mix[2] = {-inf, 4.0};
    EXPECT_DOUBLE_EQ(gpr::safemath::logSumExp(lse_mix, 2), 4.0);

    const double sum_vals[4] = {1e16, 1.0, -1e16, 2.5};
    EXPECT_DOUBLE_EQ(gpr::safemath::sumK(sum_vals, 4, 2), 3.5);
    EXPECT_DOUBLE_EQ(gpr::safemath::sumK(sum_vals, 4, 1), 2.5);

    Eigen::MatrixXd a(2, 2);
    a << 1.0e16, 1.0, 2.0, 3.0;
    Eigen::MatrixXd b(2, 2);
    b << 1.0, 0.0, -1.0e16, 1.0;
    const Eigen::MatrixXd prod = gpr::safemath::exactGemm(
        a, b, gpr::safemath::ExactGemmBackend::SparsePanel);
    EXPECT_DOUBLE_EQ(prod(0, 0), 0.0);
    EXPECT_FALSE(std::signbit(prod(0, 0)));
    EXPECT_DOUBLE_EQ(prod(0, 1), 1.0);
    EXPECT_DOUBLE_EQ(prod(1, 1), 3.0);
    const Eigen::MatrixXd eye = Eigen::MatrixXd::Identity(2, 2);
    const Eigen::MatrixXd residual =
        gpr::safemath::gemmExactResidual(eye, a, a);
    EXPECT_DOUBLE_EQ(residual(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(residual(1, 1), 0.0);
    EXPECT_THROW(gpr::safemath::exactGemm(
                     a, b, static_cast<gpr::safemath::ExactGemmBackend>(9)),
                 std::invalid_argument);

    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(2, 2);
    k(0, 0) = 4.0;
    k(1, 1) = 4.0;
    Eigen::MatrixXd rhs = k;
    Eigen::MatrixXd x = Eigen::MatrixXd::Identity(2, 2);
    Eigen::VectorXd noise(2);
    noise << 1.0, 1.0;
    Eigen::VectorXd kstar(1);
    kstar << 4.0;
    const auto post =
        gpr::safemath::goalCertGpPosterior(k, rhs, x, noise, kstar);
    EXPECT_NEAR(post.mean_half_width(0), 0.0, 1e-12);
    EXPECT_NEAR(post.var_hi(0), 0.0, 1e-12);
    EXPECT_EQ(post.unfinished[0], 0);
    Eigen::MatrixXd ell = Eigen::MatrixXd::Zero(2, 2);
    ell(0, 0) = 2.0;
    ell(1, 1) = 2.0;
    const auto refined = gpr::safemath::goalCertPcgRefine(k, noise, ell, rhs,
                                                          kstar, 0.0, 0.0, 3);
    EXPECT_TRUE(refined.converged);
    EXPECT_EQ(refined.rounds_used, 0u);
    ell(0, 0) = 0.0;
    try {
        (void)gpr::safemath::goalCertPcgRefine(k, noise, ell, rhs, kstar, 0.0,
                                               0.0, 1);
        FAIL();
    } catch (const gpr::safemath::PivotBreakdown& err) {
        if (gpr::safemath::hasRgsafemath()) {
            EXPECT_EQ(err.index(), std::numeric_limits<std::size_t>::max());
        } else {
            EXPECT_EQ(err.index(), 0u);
        }
        EXPECT_EQ(err.code(), gpr::safemath::kStatusPivot);
    }

    auto left = gpr::safemath::OrderedReduction::create(
        7, 2, gpr::safemath::OrderedOp::Sum);
    auto right = gpr::safemath::OrderedReduction::create(
        7, 2, gpr::safemath::OrderedOp::Sum);
    ASSERT_TRUE(left.has_value() && right.has_value());
    EXPECT_EQ(left->push(0, 1.0), 0);
    EXPECT_EQ(right->push(1, 2.0), 0);
    EXPECT_EQ(left->merge(*right), 0);
    const auto three = left->finish();
    ASSERT_TRUE(three.has_value());
    EXPECT_DOUBLE_EQ(*three, 3.0);
    const auto wire = left->toWire();
    ASSERT_TRUE(wire.has_value());
    EXPECT_EQ(wire->at(0), 'R');
    EXPECT_EQ(wire->at(1), 'G');
    EXPECT_EQ(wire->at(2), 'O');
    EXPECT_EQ(wire->at(3), '1');
    EXPECT_FALSE(gpr::safemath::OrderedReduction::create(
                     0, 0, gpr::safemath::OrderedOp::Difference)
                     .has_value());

    const auto topo = gpr::safemath::hardwareTopology();
    EXPECT_GE(topo.logical_cpus, 1u);
    EXPECT_LE(topo.source, 2u);
    EXPECT_FALSE(gpr::safemath::dispatcherSetPolicy(
        gpr::safemath::DispatchPolicy::BayesianLcb, -1.0));
    EXPECT_TRUE(gpr::safemath::dispatcherSetPolicy(
        gpr::safemath::DispatchPolicy::Thompson));
    gpr::safemath::dispatcherReset();
    EXPECT_EQ(gpr::safemath::dispatcherPolicy(),
              gpr::safemath::DispatchPolicy::BayesianLcb);
    EXPECT_DOUBLE_EQ(gpr::safemath::dispatcherBeta(), 0.25);
}

TEST(SafeMath, CertifiedSymGevAndSpdRefine)
{
    // Exact Rayleigh quotient + residual + Kato-Temple rounding regression:
    // A = diag(1, 2), B = diag(3, 1), x = e1 -> exact lambda = 1/3, rounded
    // binary64 error is ~1.85e-17; Kato-Temple bound must not underreport it.
    Eigen::MatrixXd a_diag = Eigen::MatrixXd::Zero(2, 2);
    a_diag(0, 0) = 1.0;
    a_diag(1, 1) = 2.0;
    Eigen::MatrixXd b_diag = Eigen::MatrixXd::Zero(2, 2);
    b_diag(0, 0) = 3.0;
    b_diag(1, 1) = 1.0;
    Eigen::VectorXd e1(2);
    e1 << 1.0, 0.0;
    const auto rq = gpr::safemath::symGevExactRayleigh(a_diag, b_diag, e1);
    EXPECT_DOUBLE_EQ(rq.xax, 1.0);
    EXPECT_DOUBLE_EQ(rq.xbx, 3.0);
    EXPECT_DOUBLE_EQ(rq.lambda, 1.0 / 3.0);

    Eigen::MatrixXd x_diag = Eigen::MatrixXd::Identity(2, 2);
    x_diag(0, 0) = 1.0 / std::sqrt(3.0);
    Eigen::VectorXd lam_diag(2);
    lam_diag << 1.0 / 3.0, 2.0;
    const auto full_diag = gpr::safemath::ogitaAishimaSygevRefine(
        a_diag, b_diag, x_diag, lam_diag, 4, 1e-15);
    EXPECT_GE(full_diag.kato_temple_bounds(0), 1.0e-17);
    EXPECT_LE(full_diag.kato_temple_bounds(0), full_diag.weyl_eig_bounds(0));
    EXPECT_NEAR(lam_diag(0), 1.0 / 3.0, 1e-15);
    EXPECT_NEAR(lam_diag(1), 2.0, 1e-15);

    // Non-diagonal SPD pencil (A, B) with perturbed starting eigenvectors.
    Eigen::MatrixXd a(3, 3);
    a << 4.0, 1.0, 0.2, 1.0, 3.0, 0.5, 0.2, 0.5, 2.0;
    Eigen::MatrixXd b(3, 3);
    b << 2.0, 0.3, 0.1, 0.3, 1.5, 0.2, 0.1, 0.2, 1.2;
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> ref(a, b);
    ASSERT_EQ(ref.info(), Eigen::Success);

    Eigen::MatrixXd x_sub = ref.eigenvectors().leftCols(2);
    x_sub(0, 0) += 1e-3;
    x_sub(2, 1) -= 1e-3;
    const double orth_err = gpr::safemath::symGevBOrthonormalize(b, x_sub);
    EXPECT_LT(orth_err, 1e-14);

    Eigen::VectorXd lam_sub = ref.eigenvalues().head(2);
    lam_sub(0) += 1e-3;
    const auto sub_res =
        gpr::safemath::symGevSubsetRefine(a, b, x_sub, lam_sub, 8, 1e-13);
    EXPECT_LT(sub_res.max_rel_residual, 1e-12);
    EXPECT_NEAR(lam_sub(0), ref.eigenvalues()(0), 1e-12);
    EXPECT_NEAR(lam_sub(1), ref.eigenvalues()(1), 1e-12);
    const Eigen::MatrixXd resid =
        gpr::safemath::symGevExactResidual(a, b, x_sub, lam_sub);
    EXPECT_LT(resid.norm(), 1e-12);

    // Block-2 GEV: B = blkdiag(S11, S11), n = 4.
    Eigen::MatrixXd s11(2, 2);
    s11 << 4.0, 0.5, 0.5, 9.0;
    Eigen::VectorXd d_scale(2);
    d_scale << 1.0 / std::sqrt(s11(0, 0)), 1.0 / std::sqrt(s11(1, 1));
    Eigen::MatrixXd s_eq = d_scale.asDiagonal() * s11 * d_scale.asDiagonal();
    Eigen::MatrixXd l11 =
        Eigen::LLT<Eigen::MatrixXd>(s_eq).matrixL().toDenseMatrix();
    Eigen::MatrixXd b2 = Eigen::MatrixXd::Zero(4, 4);
    b2.topLeftCorner(2, 2) = s11;
    b2.bottomRightCorner(2, 2) = s11;
    Eigen::MatrixXd a2(4, 4);
    a2 << 5.0, 0.4, 0.2, 0.1, 0.4, 7.0, 0.3, 0.2, 0.2, 0.3, 6.0, 0.5, 0.1, 0.2,
        0.5, 8.0;
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> ref2(a2, b2);
    ASSERT_EQ(ref2.info(), Eigen::Success);
    Eigen::MatrixXd x2 = ref2.eigenvectors().leftCols(2);
    x2(1, 0) += 1e-3;
    Eigen::VectorXd lam2 = ref2.eigenvalues().head(2);
    const auto blk_res = gpr::safemath::symGevSubsetRefineBlock2(
        a2, s11, l11, d_scale, x2, lam2, 8, 1e-13);
    EXPECT_LT(blk_res.max_rel_residual, 1e-12);
    EXPECT_NEAR(lam2(0), ref2.eigenvalues()(0), 1e-12);
    EXPECT_NEAR(lam2(1), ref2.eigenvalues()(1), 1e-12);

    // Equilibrated SPD iterative refinement on a badly scaled matrix.
    Eigen::MatrixXd spd(3, 3);
    spd << 1e8, 1e4, 1.0, 1e4, 2.0, 1e-4, 1.0, 1e-4, 1e-8;
    spd = spd * spd.transpose() +
          Eigen::Vector3d(1e8, 1.0, 1e-8).asDiagonal().toDenseMatrix();
    Eigen::MatrixXd rhs(3, 2);
    rhs << 1.0, 2.0, -3.0, 4.0, 5.0, -6.0;
    Eigen::MatrixXd sol = Eigen::MatrixXd::Zero(3, 2);
    const auto spd_res = gpr::safemath::spdSolveRefine(spd, rhs, sol, 8, 1e-14);
    EXPECT_LT(spd_res.max_backward_err, 1e-13);

    // Exercise actual iterative refinement steps (tol = 0 forces refinement
    // whenever initial backward error is non-zero) on an ill-conditioned 6x6
    // Hilbert SPD system so a residual-sign bug diverges instead of refining.
    Eigen::MatrixXd hilb(6, 6);
    for (Eigen::Index i = 0; i < 6; ++i)
        for (Eigen::Index j = 0; j < 6; ++j)
            hilb(i, j) = 1.0 / static_cast<double>(i + j + 1);
    Eigen::MatrixXd x_true(6, 1);
    x_true << 1.0, -2.0, 3.0, -4.0, 5.0, -6.0;
    const Eigen::MatrixXd hilb_rhs = hilb * x_true;
    Eigen::MatrixXd hilb_sol = Eigen::MatrixXd::Zero(6, 1);
    const auto hilb_res =
        gpr::safemath::spdSolveRefine(hilb, hilb_rhs, hilb_sol, 4, 0.0);
    EXPECT_GE(hilb_res.iters_used, 1u);
    EXPECT_LT(hilb_res.max_backward_err, 1e-14);
    EXPECT_LT((hilb_sol - x_true).lpNorm<Eigen::Infinity>(), 1e-7);

    EXPECT_THROW((void)gpr::safemath::spdSolveRefine(spd, rhs, rhs, 4, 1e-14),
                 std::invalid_argument);
}

TEST(SafeMathTest, V010SimdCmAndSubnormalEdges)
{
    // Kahan Sec. 12 sub-1.5e-154 chord underflow: ||u - v||^2 < 2^-1022
    // underflows naive/unscaled chord norms (5.57e-6 error at 1e-160, 0.0 at
    // 1e-220/1e-290). v0.10.0 recovers exact theta to machine precision.
    const double u_unit[2] = {1.0, 0.0};
    for (const double theta: {1.0e-160, 1.0e-220, 1.0e-290}) {
        const double v_pos[2] = {1.0, theta};
        const double v_neg[2] = {-1.0, theta};
        EXPECT_NEAR(gpr::safemath::kahanAngle(u_unit, v_pos, 2), theta,
                    theta * 1.0e-14);
        EXPECT_NEAR(gpr::safemath::kahanAcuteAxisAngle(u_unit, v_neg, 2), theta,
                    theta * 1.0e-14);
    }

    // Row-batched Blue norm across extreme scales (3e200 and 3e-200).
    const double rows_data[6] = {3.0e200,  4.0e200,  0.0,
                                 3.0e-200, 4.0e-200, 0.0};
    double rows_out[2] = {0.0, 0.0};
    gpr::safemath::blueNorm2Rows(rows_data, 2, 3, rows_out);
    EXPECT_NEAR(rows_out[0], 5.0e200, 1.0e186);
    EXPECT_NEAR(rows_out[1], 5.0e-200, 1.0e-214);

    // Inline roundBarrier-guarded softmaxWeights on large shifted logits.
    const double logits[4] = {1000.0, 999.0, 998.0, 997.0};
    double weights[4] = {0.0, 0.0, 0.0, 0.0};
    ASSERT_TRUE(gpr::safemath::softmaxWeights(logits, 4, weights));
    EXPECT_NEAR(gpr::safemath::sum2(weights, 4), 1.0, 1e-14);
    EXPECT_GT(weights[0], weights[1]);
    EXPECT_GT(weights[1], weights[2]);
}

TEST(SafeMathTest, CertifiedVarianceGateTier1EnclosureAndFastSelection)
{
    using namespace gpr::linalg;
    Eigen::MatrixXd a(4, 4);
    a << 4.0, 0.6, 0.2, 0.1, 0.6, 3.5, 0.3, 0.2, 0.2, 0.3, 5.0, 0.4, 0.1, 0.2,
        0.4, 4.5;
    Eigen::MatrixXd k(4, 3);
    k << 0.8, 1.5, 0.4, 0.3, 0.9, 1.2, 0.5, 0.2, 0.7, 0.2, 0.6, 0.3;
    Eigen::VectorXd d(3);
    d << 2.0, 2.5, 2.2;

    const Eigen::MatrixXd x = a.llt().solve(k);
    const auto cache = CertifiedVarianceRowCache::build(a);
    ASSERT_TRUE(cache.validFor(a));

    Eigen::MatrixXd r_fma;
    Eigen::MatrixXd e_fma;
    ASSERT_TRUE(residualBoundFma(a, x, k, cache, r_fma, e_fma));

    // Verify FMA residual intervals enclose exact single-rounding residuals.
    const Eigen::MatrixXd r_exact = gpr::safemath::gemmExactResidual(a, x, k);
    for (Eigen::Index j = 0; j < k.cols(); ++j) {
        for (Eigen::Index i = 0; i < k.rows(); ++i) {
            const double diff = std::abs(r_fma(i, j) - r_exact(i, j));
            EXPECT_LE(diff, e_fma(i, j))
                << "entry (" << i << ", " << j << ") escaped FMA radius";
        }
    }

    // Verified Gershgorin lower bound on lambda_min(A).
    const double g = 2.4;
    const auto res = certifiedVarianceArgmax(a, x, k, d, g, &cache);
    EXPECT_EQ(res.status, VarianceGateStatus::Certified);
    EXPECT_EQ(res.tier, VarianceGateTier::FastFma);
    EXPECT_EQ(res.winner, 0);
    EXPECT_GT(res.margin, 0.0);

    // Check true posterior variances lie inside [lower, upper].
    const Eigen::VectorXd true_var =
        d - (k.array() * x.array()).colwise().sum().transpose().matrix();
    for (Eigen::Index j = 0; j < d.size(); ++j) {
        EXPECT_LE(res.lower(j), true_var(j));
        EXPECT_GE(res.upper(j), true_var(j));
    }
}

TEST(SafeMathTest, CertifiedVarianceGateEscalatesToExactResidualAndExactCenter)
{
    using namespace gpr::linalg;
    // Construct a well-conditioned 3x3 SPD matrix and two candidates with
    // near-identical posterior variances, where Tier 1 FMA overlaps because
    // of a coarse FMA residual radius, forcing Tier 2 exact residual.
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(4, 4);
    a(0, 1) = a(1, 0) = 0.25;
    a(1, 2) = a(2, 1) = 0.25;
    a(2, 3) = a(3, 2) = 0.25;

    Eigen::MatrixXd k(4, 2);
    k << 1.0, 1.0, 0.5, 0.5, -0.25, -0.25, 0.125, 0.125;
    // Give candidate 1 a 1e-13 higher prior diagonal; exact solve makes
    // Tier 1 FMA radius (~4e-15 * ||A||) potentially wider or close to gap,
    // and adding a large-magnitude orthogonal perturbation ensures Tier 1
    // widens enough to require Tier 2.
    Eigen::MatrixXd a_big = a * 1.0e4;
    const double g_big = 0.4e4;
    Eigen::MatrixXd k_big = k * 1.0e2;
    Eigen::MatrixXd x_big = a_big.llt().solve(k_big);
    Eigen::VectorXd d_big(2);
    const double base_quad = k_big.col(0).dot(x_big.col(0));
    d_big << base_quad + 1.0, base_quad + 1.0 + 5.0e-13;

    const auto res_tier2 =
        certifiedVarianceArgmax(a_big, x_big, k_big, d_big, g_big);
    EXPECT_EQ(res_tier2.status, VarianceGateStatus::Certified);
    EXPECT_EQ(res_tier2.winner, 1);
    EXPECT_GE(static_cast<int>(res_tier2.tier),
              static_cast<int>(VarianceGateTier::FastFma));

    // Severe cancellation near-tie: d_j and k_j^T x_j are O(1) while true
    // posterior variance is O(1e-15), requiring Tier 3 exact single-rounding
    // center d_j - [k_j; x_j]^T [x_j; r_j].
    Eigen::MatrixXd a_cancel = Eigen::MatrixXd::Identity(4, 4);
    Eigen::MatrixXd k_cancel(4, 2);
    k_cancel << 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5;
    // Exact solve X = K => R = 0 exactly, k^T x = 1.0 exactly.
    Eigen::MatrixXd x_cancel = k_cancel;
    Eigen::VectorXd d_cancel(2);
    // Difference is 1 ULP at 1.0 (2^-52 ~ 2.22e-16): FMA dot-product error
    // radius (~4.44e-16) overlaps in Tier 1 & Tier 2, while Tier 3 exact
    // single-rounding center cancels down to O(2^-52) with radius O(2^-104)
    // and cleanly separates 2^-52 from 2^-51.
    d_cancel << 1.0 + std::ldexp(1.0, -52), 1.0 + std::ldexp(1.0, -51);
    const auto res_tier3 =
        certifiedVarianceArgmax(a_cancel, x_cancel, k_cancel, d_cancel, 1.0);
    EXPECT_EQ(res_tier3.status, VarianceGateStatus::Certified);
    EXPECT_EQ(res_tier3.tier, VarianceGateTier::ExactCenter);
    EXPECT_EQ(res_tier3.winner, 1);
    EXPECT_GT(res_tier3.margin, 0.0);
}

TEST(SafeMathTest, CertifiedVarianceGateRefusesDuplicatesAndInvalidInputs)
{
    using namespace gpr::linalg;
    Eigen::MatrixXd a = Eigen::MatrixXd::Identity(3, 3) * 2.0;
    Eigen::MatrixXd k(3, 2);
    k << 1.0, 1.0, 0.5, 0.5, -0.25, -0.25;
    Eigen::MatrixXd x = 0.5 * k;
    Eigen::VectorXd d(2);
    d << 2.0, 2.0;

    const auto dup = certifiedVarianceArgmax(a, x, k, d, 2.0);
    EXPECT_EQ(dup.status, VarianceGateStatus::Ambiguous);
    EXPECT_EQ(dup.tier, VarianceGateTier::ExactCenter);
    EXPECT_EQ(dup.winner, -1);
    EXPECT_FALSE(dup.certified());

    // Non-positive floor or NaN must be rejected as Invalid.
    const auto bad_floor = certifiedVarianceArgmax(a, x, k, d, 0.0);
    EXPECT_EQ(bad_floor.status, VarianceGateStatus::Invalid);

    Eigen::VectorXd d_nan = d;
    d_nan(0) = std::numeric_limits<double>::quiet_NaN();
    const auto bad_nan = certifiedVarianceArgmax(a, x, k, d_nan, 2.0);
    EXPECT_EQ(bad_nan.status, VarianceGateStatus::Invalid);
}

TEST(SafeMathTest, CertifiedElementaryAndSpecialFunctions)
{
    using namespace gpr::safemath;

    EXPECT_DOUBLE_EQ(log2Certified(8.0), 3.0);
    EXPECT_NEAR(log10Certified(1000.0), 3.0, 1e-15);
    EXPECT_NEAR(erfcxDerivCertified(0.0), -2.0 / std::sqrt(M_PI), 1e-15);
    EXPECT_LT(erfcxDerivCertified(2.0), 0.0);

    const double theta = 0.7;
    EXPECT_NEAR(sinCertified(theta), std::sin(theta), 1e-15);
    EXPECT_NEAR(cosCertified(theta), std::cos(theta), 1e-15);
    EXPECT_NEAR(tanCertified(theta), std::tan(theta), 1e-15);
    const auto [s_val, c_val] = sincosCertified(theta);
    EXPECT_DOUBLE_EQ(s_val, sinCertified(theta));
    EXPECT_DOUBLE_EQ(c_val, cosCertified(theta));

    EXPECT_NEAR(sinhCertified(theta), std::sinh(theta), 1e-15);
    EXPECT_NEAR(coshCertified(theta), std::cosh(theta), 1e-15);
    EXPECT_NEAR(tanhCertified(theta), std::tanh(theta), 1e-15);
    const auto [sh_val, ch_val] = sinhcoshCertified(theta);
    EXPECT_DOUBLE_EQ(sh_val, sinhCertified(theta));
    EXPECT_DOUBLE_EQ(ch_val, coshCertified(theta));

    EXPECT_NEAR(asinhCertified(std::sinh(theta)), theta, 1e-15);
    EXPECT_NEAR(acoshCertified(std::cosh(theta)), theta, 1e-15);
    EXPECT_NEAR(atanhCertified(std::tanh(theta)), theta, 1e-15);

    EXPECT_DOUBLE_EQ(powCertified(2.0, 10.0), 1024.0);
    EXPECT_NEAR(hypotCertified(3.0e200, 4.0e200), 5.0e200, 1e186);
    EXPECT_DOUBLE_EQ(cbrtCertified(-27.0), -3.0);
}

TEST(SafeMathTest, CertifiedStatisticalDistributions)
{
    using namespace gpr::safemath;

    // Gamma(5) = 24 -> ln(24).
    EXPECT_NEAR(lnGammaCertified(5.0), std::log(24.0), 1e-15);

    EXPECT_DOUBLE_EQ(normalCdfCertified(0.0), 0.5);
    EXPECT_DOUBLE_EQ(normalSfCertified(0.0), 0.5);
    EXPECT_NEAR(normalPdfCertified(0.0), 1.0 / std::sqrt(2.0 * M_PI), 1e-15);
    EXPECT_NEAR(normalCdfCertified(2.5) + normalSfCertified(2.5), 1.0, 1e-15);
    // Extreme tail remains strictly positive and accurate.
    const double tail_q = normalSfCertified(8.0);
    EXPECT_GT(tail_q, 0.0);
    EXPECT_NEAR(normalIsfCertified(tail_q), 8.0, 1e-12);
    EXPECT_NEAR(normalQuantileCertified(normalCdfCertified(-3.5)), -3.5, 1e-13);

    // Beta(2, 3) = 1! * 2! / 4! = 1 / 12.
    EXPECT_NEAR(lnBetaCertified(2.0, 3.0), -std::log(12.0), 1e-14);
    const auto [b_lo, b_hi] = betaIncCertified(2.0, 3.0, 0.25, 0.75);
    EXPECT_NEAR(b_lo + b_hi, 1.0, 1e-15);
    const auto [bx, by] = betaQuantileCertified(2.0, 3.0, b_lo, b_hi);
    EXPECT_NEAR(bx, 0.25, 1e-13);
    EXPECT_NEAR(by, 0.75, 1e-13);

    const auto [g_lo, g_hi] = gammaIncCertified(2.0, 1.5);
    EXPECT_NEAR(g_lo + g_hi, 1.0, 1e-15);
    // Q(2, x) = (1 + x) * exp(-x).
    EXPECT_NEAR(g_hi, 2.5 * std::exp(-1.5), 1e-14);

    // Student-t with nu = 1 is Cauchy: CDF(1) = 0.75, SF(1) = 0.25.
    EXPECT_NEAR(studentTCdfCertified(1.0, 1.0), 0.75, 1e-15);
    EXPECT_NEAR(studentTSfCertified(1.0, 1.0), 0.25, 1e-15);
    EXPECT_NEAR(studentTQuantileCertified(0.75, 1.0), 1.0, 1e-14);
}

TEST(SafeMathTest, FusedNormDotRowDotsAnglesAndSlices)
{
    using namespace gpr::safemath;

    Eigen::VectorXd x(4);
    Eigen::VectorXd y(4);
    x << 1.0e8, 1.0, -1.0e8, 2.0;
    y << 1.0e8, 3.0, 1.0e8, 4.0;
    const auto fnd = fusedNormDot(x, y);
    EXPECT_DOUBLE_EQ(fnd.norm_x, blueNorm2(x));
    EXPECT_DOUBLE_EQ(fnd.norm_y, blueNorm2(y));
    EXPECT_DOUBLE_EQ(fnd.dot, dot2(x, y));
    EXPECT_DOUBLE_EQ(fnd.dot, 11.0);

    const double rx[6] = {1.0e8, 1.0, -1.0e8, 2.0, 3.0, 4.0};
    const double ry[6] = {1.0e8, 5.0, 1.0e8, 1.0, 2.0, 3.0};
    double rdots[2] = {0.0, 0.0};
    dot2Rows(rx, ry, 2, 3, rdots);
    EXPECT_DOUBLE_EQ(rdots[0], 5.0);
    EXPECT_DOUBLE_EQ(rdots[1], 20.0);

    const auto awn = kahanAngleWithNorms(x, y);
    EXPECT_DOUBLE_EQ(awn.angle, kahanAngle(x, y));
    EXPECT_DOUBLE_EQ(awn.norm_x, blueNorm2(x));
    EXPECT_DOUBLE_EQ(awn.norm_y, blueNorm2(y));

    const auto aawn = kahanAcuteAxisAngleWithNorms(x, -x);
    EXPECT_DOUBLE_EQ(aawn.angle, 0.0);
    EXPECT_DOUBLE_EQ(aawn.norm_x, blueNorm2(x));
    EXPECT_DOUBLE_EQ(aawn.norm_y, blueNorm2(x));

    const double pos[3] = {0.5, 1.0, 2.5};
    const double xs[3] = {-0.75, 0.25, 1.25};
    const double ys[3] = {0.5, -1.0, 0.75};
    double out[3] = {};
    double out2[3] = {};

    lnSlice(pos, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], lnCertified(pos[i]));

    ln1pSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], ln1pCertified(xs[i]));

    expm1Slice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], expm1Certified(xs[i]));

    erfSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], erfCertified(xs[i]));

    erfcSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], erfcCertified(xs[i]));

    erfcxDerivSlice(pos, out, 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(out[i], erfcxDerivCertified(pos[i]));
    }

    atanSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], atanCertified(xs[i]));

    atan2Slice(ys, xs, out, 3);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(out[i], std::atan2(ys[i], xs[i]), 1e-15);
    }

    sinSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], sinCertified(xs[i]));

    cosSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], cosCertified(xs[i]));

    sincosSlice(xs, 3, out, out2);
    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(out[i], sinCertified(xs[i]));
        EXPECT_DOUBLE_EQ(out2[i], cosCertified(xs[i]));
    }

    sinhSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], sinhCertified(xs[i]));

    coshSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], coshCertified(xs[i]));

    sinhcoshSlice(xs, 3, out, out2);
    for (int i = 0; i < 3; ++i) {
        EXPECT_DOUBLE_EQ(out[i], sinhCertified(xs[i]));
        EXPECT_DOUBLE_EQ(out2[i], coshCertified(xs[i]));
    }

    tanhSlice(xs, out, 3);
    for (int i = 0; i < 3; ++i)
        EXPECT_DOUBLE_EQ(out[i], tanhCertified(xs[i]));
}

TEST(SafeMathTest, Layer1CertifiedEnclosuresAndSpdTrsm)
{
    using namespace gpr::safemath;

    const double cut = divisionCutoffGe(1.0, 3.0);
    EXPECT_GE(cut / 3.0, 1.0);
    EXPECT_LT(std::nextafter(cut, 0.0) / 3.0, 1.0);

    const Eigen::Vector3d p(3.0, 4.0, 0.0);
    const Eigen::Vector3d q(0.0, 0.0, 0.0);
    const Eigen::Matrix3d h = Eigen::Matrix3d::Identity();
    const Eigen::Vector3i shift(0, 0, 0);
    EXPECT_EQ(affineNormSqCmp(p, q, h, shift, 5.0), 0);
    EXPECT_EQ(affineNormSqCmp(p, q, h, shift, 5.1), -1);
    EXPECT_EQ(affineNormSqCmp(p, q, h, shift, 4.9), 1);

    Eigen::VectorXd wa(3), wb(3), ww(3);
    wa << 1.0e8, 1.0, -1.0e8;
    wb << 1.0e8, 2.0, 1.0e8;
    ww << 1.0, 3.0, 1.0;
    EXPECT_DOUBLE_EQ(exactWeightedDot(wa, wb, ww), 6.0);

    const auto ld_iv = logdetMomentBounds(0.1, 0.1, 0.01, 0.01, 0.2);
    ASSERT_TRUE(ld_iv.has_value());
    EXPECT_LE(ld_iv->lo, ld_iv->hi);
    EXPECT_FALSE(logdetMomentBounds(0.1, 0.1, 0.01, 0.01, 1.5).has_value());

    const auto moments = erfcxMomentsCertified(1.25, 8);
    ASSERT_EQ(moments.lo.size(), 9u);
    ASSERT_EQ(moments.hi.size(), 9u);
    for (std::size_t j = 0; j <= 8; ++j) {
        EXPECT_GT(moments.lo[j], 0.0);
        EXPECT_LE(moments.lo[j], moments.hi[j]);
    }
    EXPECT_LE(moments.lo[0], erfcxCertified(1.25));
    EXPECT_GE(moments.hi[0], erfcxCertified(1.25));

    const auto gap = erfcxGapCertified(1.25);
    EXPECT_LT(gap.interval.hi, 0.0);
    EXPECT_LE(gap.interval.lo, gap.interval.hi);

    Eigen::MatrixXd a(2, 2);
    a << 4.0, 1.0, 1.0, 3.0;
    Eigen::MatrixXd z(2, 2);
    z << 3.0 / 11.0, -1.0 / 11.0, -1.0 / 11.0, 4.0 / 11.0;
    const Eigen::VectorXd row_abs = rowAbsUpperCm(a);
    EXPECT_GE(row_abs(0), 5.0);
    EXPECT_GE(row_abs(1), 4.0);

    Eigen::MatrixXd r_out;
    Eigen::MatrixXd e_out;
    const Eigen::MatrixXd eye2 = Eigen::MatrixXd::Identity(2, 2);
    fmaResidualBoundCm(a, z, eye2, row_abs, r_out, e_out);
    for (Eigen::Index j = 0; j < 2; ++j) {
        for (Eigen::Index i = 0; i < 2; ++i) {
            EXPECT_LE(std::abs(r_out(i, j)), e_out(i, j) + 1e-15);
        }
    }

    const auto inv_bound = inverseResidualBound(a, z);
    ASSERT_TRUE(inv_bound.has_value());
    EXPECT_LT(inv_bound->r_inf, 1e-13);
    EXPECT_LT(inv_bound->inv_error, 1e-13);
    EXPECT_FALSE(
        inverseResidualBound(a, Eigen::MatrixXd::Zero(2, 2)).has_value());

    EXPECT_TRUE(provesPositiveDefinite(a));
    EXPECT_FALSE(provesPositiveDefinite(-a));
    EXPECT_TRUE(provesPositiveDefinite(-a, 10.0));

    SpdFactor factor(a.data(), 2, SpdFactor::col_major);
    EXPECT_EQ(factor.dimension(), 2u);
    EXPECT_DOUBLE_EQ(factor.shift(), 0.0);
    EXPECT_NEAR(factor.log_det(), std::log(11.0), 1e-14);
    Eigen::VectorXd rhs(2);
    rhs << 5.0, 4.0;
    Eigen::VectorXd sol(2);
    factor.solve(rhs.data(), sol.data(), 1, SpdFactor::col_major);
    EXPECT_NEAR(sol(0), 1.0, 1e-14);
    EXPECT_NEAR(sol(1), 1.0, 1e-14);

    const double eq = equilibratePow2(10.0);
    EXPECT_GT(eq, 0.0);
    EXPECT_TRUE(std::isfinite(eq));

    Eigen::MatrixXd lower(3, 3);
    lower << 2.0, 0.0, 0.0, 1.0, 3.0, 0.0, -0.5, 2.0, 4.0;
    Eigen::MatrixXd x_true(3, 2);
    x_true << 1.0, -2.0, 0.5, 3.0, -1.5, 0.25;
    Eigen::MatrixXd b_mat = lower * x_true;
    trsmDot2Cm(false, false, false, false, lower, b_mat);
    EXPECT_LT((b_mat - x_true).norm(), 1e-14);
}

TEST(SafeMathTest, ExpHeaderLnFastCsrAndGthPrimitives)
{
    using namespace gpr::safemath;

    // Header-only expScalar and expArray match expCertified bit-for-bit.
    const double exp_xs[8] = {-800.0, -710.0, -12.5, -0.5,
                              0.0,    0.5,    12.5,  800.0};
    double exp_out[8] = {};
    expArray(exp_xs, exp_out, 8);
    for (int i = 0; i < 8; ++i) {
        const double ref = expCertified(exp_xs[i]);
        EXPECT_DOUBLE_EQ(expScalar(exp_xs[i]), ref);
        EXPECT_DOUBLE_EQ(exp_out[i], ref);
    }
    double inplace[8] = {};
    std::copy(std::begin(exp_xs), std::end(exp_xs), inplace);
    expArray(inplace, inplace, 8);
    for (int i = 0; i < 8; ++i) {
        EXPECT_DOUBLE_EQ(inplace[i], exp_out[i]);
    }
    EXPECT_THROW(expArray(nullptr, exp_out, 1), std::invalid_argument);

    // Single-rounding software/hardware FMA preserves 2^-104 cancellation.
    const double eps = std::ldexp(1.0, -52);
    EXPECT_DOUBLE_EQ(fmaScalar(1.0 + eps, 1.0 - eps, -1.0),
                     -std::ldexp(1.0, -104));

    // Fast logarithm and its batched slice agree bit-for-bit and stay within
    // 1 ULP of lnCertified.
    const double ln_xs[4] = {0.125, 0.75, 1.5, 42.25};
    double ln_out[4] = {};
    lnFastSlice(ln_xs, ln_out, 4);
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(ln_out[i], lnFast(ln_xs[i]));
        const double ref = lnCertified(ln_xs[i]);
        const double ulp = std::abs(std::nextafter(ref, 1e300) - ref);
        EXPECT_LE(std::abs(ln_out[i] - ref), ulp);
    }

    // NUMA page placement preserves buffer values cleanly.
    std::vector<double> page_buf(1024, 3.25);
    (void)placeLocal(page_buf.data(), page_buf.size());
    EXPECT_DOUBLE_EQ(page_buf.front(), 3.25);
    EXPECT_DOUBLE_EQ(page_buf.back(), 3.25);
    EXPECT_FALSE(placeLocal(nullptr, 4));

    // Compensated CSR residual b - A*x survives 1e16 cancellation.
    const std::size_t indptr[3] = {0, 3, 5};
    const std::size_t indices[5] = {0, 1, 2, 1, 2};
    const double data[5] = {1.0e8, 1.0, -1.0e8, 2.0, 3.0};
    const double x_vec[3] = {1.0e8, 3.25, 1.0e8};
    const double b_vec[2] = {4.0, 3.0e8 + 10.0};
    double r_vec[2] = {};
    double abs_vec[2] = {};
    csrDot2Residual(indptr, indices, data, 5, x_vec, b_vec, 2, 3, 1, r_vec,
                    abs_vec);
    EXPECT_DOUBLE_EQ(r_vec[0], 0.75);
    EXPECT_DOUBLE_EQ(r_vec[1], 3.5);
    EXPECT_DOUBLE_EQ(abs_vec[0], 2.0e16 + 3.25);
    EXPECT_DOUBLE_EQ(abs_vec[1], 3.0e8 + 6.5);

    // Subtraction-free dense GTH front elimination and forward/adjoint solves.
    double low[6] = {0.0, 2.0, 1.0, 3.0, 0.0, 4.0};
    double up[4] = {1.0, 2.0, 1.0, 1.0};
    double piv[2] = {};
    double next[2] = {};
    gthEliminateFront(low, up, 2, 1, 2, 1, piv, next);
    EXPECT_GT(piv[0], 0.0);
    EXPECT_GT(piv[1], 0.0);
    double rhs[2] = {1.0, 1.0};
    gthSolveCm(low, 2, 3, piv, rhs, 1, 2, false);
    EXPECT_GT(rhs[0], 0.0);
    EXPECT_GT(rhs[1], 0.0);
    double adj[2] = {1.0, 0.0};
    gthSolveCm(low, 2, 3, piv, adj, 1, 2, true);
    EXPECT_GT(adj[0], 0.0);
    EXPECT_GE(adj[1], 0.0);

    // Subtraction-free symmetric conductance LDL^T GTH elimination and solve.
    double slow[6] = {0.0, 2.5, 1.0, 0.0, 0.0, 3.5};
    double sup[4] = {1.0, 2.0, 0.5, 0.5};
    double spiv[2] = {};
    double snlow[1] = {};
    double snup[2] = {};
    gthSymEliminateFront(slow, sup, 2, 1, 2, 1, spiv, snlow, snup);
    EXPECT_GT(spiv[0], 0.0);
    EXPECT_GT(spiv[1], 0.0);
    EXPECT_DOUBLE_EQ(snlow[0], 0.0);
    double srhs[2] = {0.5, 0.5};
    gthSymSolveCm(slow, 2, 3, spiv, srhs, 1, 2);
    EXPECT_GT(srhs[0], 0.0);
    EXPECT_GT(srhs[1], 0.0);
}

TEST(SafeMathTest, PackedCholeskyBorderAndCertifiedGreedyDpp)
{
    using namespace gpr::safemath;

    // 5x5 SPD matrix split into 3x3 prefix + 2x2 border.
    Eigen::MatrixXd a(5, 5);
    a << 4.0, 1.0, 0.5, 0.25, -0.5,  //
        1.0, 5.0, 0.75, 0.5, 0.25,   //
        0.5, 0.75, 6.0, 1.0, 0.5,    //
        0.25, 0.5, 1.0, 7.0, 1.25,   //
        -0.5, 0.25, 0.5, 1.25, 8.0;

    EXPECT_EQ(spdPackedLen(5), 15u);
    const std::vector<double> full_packed = packLowerRowMajor(a);
    ASSERT_EQ(full_packed.size(), 15u);

    SpdFactor full_dense(a.data(), 5, SpdFactor::col_major);
    SpdFactor full_from_packed = SpdFactor::from_packed(full_packed.data(), 5);
    EXPECT_EQ(full_dense.lower(SpdFactor::col_major),
              full_from_packed.lower(SpdFactor::col_major));

    // Border via SpdFactor::border (col-major cross + packed diag) matches
    // full factorization bit-for-bit.
    const Eigen::MatrixXd a_prefix = a.topLeftCorner(3, 3);
    const Eigen::MatrixXd cross = a.bottomLeftCorner(2, 3);
    const Eigen::MatrixXd diag = a.bottomRightCorner(2, 2);
    SpdFactor bordered(a_prefix.data(), 3, SpdFactor::col_major);
    bordered.border(cross.data(), packLowerRowMajor(diag).data(), 2,
                    SpdFactor::col_major);
    EXPECT_EQ(bordered.dimension(), 5u);
    EXPECT_EQ(bordered.lower(SpdFactor::col_major),
              full_dense.lower(SpdFactor::col_major));
    EXPECT_DOUBLE_EQ(bordered.log_det(), full_dense.log_det());

    // Border via packed tail matches bit-for-bit as well.
    const std::size_t old_len = spdPackedLen(3);
    SpdFactor tailed = SpdFactor::from_packed(full_packed.data(), 3);
    tailed.border_packed_tail(full_packed.data() + old_len, 2);
    EXPECT_EQ(tailed.lower(SpdFactor::col_major),
              full_dense.lower(SpdFactor::col_major));

    // Rollback guarantee: failed pivot leaves factor unchanged.
    Eigen::MatrixXd bad_diag(1, 1);
    bad_diag << -1.0;
    Eigen::MatrixXd bad_cross = Eigen::MatrixXd::Zero(1, 5);
    EXPECT_THROW(bordered.border(bad_cross.data(),
                                 packLowerRowMajor(bad_diag).data(), 1,
                                 SpdFactor::col_major),
                 std::runtime_error);
    EXPECT_EQ(bordered.dimension(), 5u);
    EXPECT_EQ(bordered.lower(SpdFactor::col_major),
              full_dense.lower(SpdFactor::col_major));

    // Compensated packed triangular solve matches dense solve.
    const std::vector<double> l_packed = full_dense.lower_packed();
    Eigen::MatrixXd x_true(5, 2);
    x_true << 1.0, -0.5, 2.0, 0.25, -1.5, 3.0, 0.75, -2.0, 1.25, 0.5;
    const std::vector<double> l_dense_vec =
        full_dense.lower(SpdFactor::col_major);
    const Eigen::Map<const Eigen::MatrixXd> l_dense(l_dense_vec.data(), 5, 5);
    Eigen::MatrixXd rhs = l_dense * x_true;
    packedTrsmDot2(false, l_packed.data(), 5, rhs);
    EXPECT_LT((rhs - x_true).norm(), 1e-13);

    // Certified rank-1 Schur residual stays non-negative under exact
    // cancellation and matches dppGreedyMapCertified / conditioned MAP-DPP.
    const double c_row[2] = {1.0, 0.0};
    EXPECT_DOUBLE_EQ(schurRank1ResidualCertified(1.0, c_row, 2), 0.0);

    // 4-point RBF kernel with rows 0 and 1 identical duplicates, rows 2 and 3
    // well separated. Unconditioned and conditioned MAP-DPP must never pick
    // the exact duplicate row 1 while rows 2 and 3 remain.
    const double xs[4] = {0.0, 0.0, 2.0, 5.0};
    Eigen::MatrixXd k_dpp(4, 4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const double d = xs[i] - xs[j];
            k_dpp(i, j) = expScalar(-0.5 * d * d);
        }
    }
    const DppMapResult greedy = dppGreedyMapCertified(k_dpp, 3, 1e-12);
    ASSERT_EQ(greedy.selected.size(), 3u);
    EXPECT_TRUE(std::find(greedy.selected.begin(), greedy.selected.end(), 1u) ==
                greedy.selected.end());
    EXPECT_TRUE(std::isfinite(greedy.log_det));

    // Conditioned on required row {2}, still selects 3 unique distinct points
    // and rejects duplicate row 1.
    const DppMapResult cond =
        dppConditionedGreedyMapCertified(k_dpp, {2u}, 3, 1e-12);
    ASSERT_EQ(cond.selected.size(), 3u);
    EXPECT_EQ(cond.selected[0], 2u);
    EXPECT_TRUE(std::find(cond.selected.begin(), cond.selected.end(), 1u) ==
                cond.selected.end());
    // Both greedy and conditioned select the exact same 3-element set {0, 2, 3}
    // so their log-determinants agree to floating-point precision.
    EXPECT_NEAR(cond.log_det, greedy.log_det, 1e-12);

    // Conditioned on duplicate anchors {0, 1} still keeps both required rows
    // without throwing and picks distinct rows 2 and 3 next.
    const DppMapResult dup_anchors =
        dppConditionedGreedyMapCertified(k_dpp, {0u, 1u}, 4, 1e-12);
    ASSERT_EQ(dup_anchors.selected.size(), 4u);
    EXPECT_EQ(dup_anchors.selected[0], 0u);
    EXPECT_EQ(dup_anchors.selected[1], 1u);
    EXPECT_DOUBLE_EQ(dup_anchors.gains[1], 0.0);
}

TEST(SafeMathTest, AdaptiveSpdQueriesNoiseFloorAndDualGate)
{
    using namespace gpr::safemath;

    // 1. provesNoiseFloor: strictly SPD diagonal subtraction proves; tight or
    //    overstated floor does not prove; shape mismatch throws.
    Eigen::MatrixXd a_diag(3, 3);
    a_diag << 4.0, 1.0, 0.5, 1.0, 10.0, 0.25, 0.5, 0.25, 100.0;
    Eigen::VectorXd good_floor(3);
    good_floor << 0.5, 2.0, 50.0;
    EXPECT_TRUE(provesNoiseFloor(a_diag, good_floor));

    Eigen::VectorXd tight_floor(3);
    tight_floor << 4.0, 2.0, 50.0;
    EXPECT_FALSE(provesNoiseFloor(a_diag, tight_floor));

    EXPECT_THROW((void)provesNoiseFloor(a_diag, Eigen::VectorXd::Ones(2)),
                 std::invalid_argument);

    // 2. compensatedSpdResidual: survives 1e16 cancellation and keeps outputs
    //    untouched on invalid input.
    Eigen::MatrixXd a_res(2, 2);
    a_res << 1.0e8, 1.0, 1.0, 2.0;
    Eigen::VectorXd x_res(2);
    x_res << 1.0e8, 3.25;
    Eigen::VectorXd b_res(2);
    b_res << 1.0e16 + 4.0, 1.0e8 + 10.0;
    Eigen::VectorXd hi, lo, rad;
    ASSERT_EQ(compensatedSpdResidual(a_res, b_res, x_res, hi, lo, rad),
              SolveStatus::certified);
    ASSERT_EQ(hi.size(), 2);
    EXPECT_DOUBLE_EQ(hi(0) + lo(0), 0.75);
    EXPECT_DOUBLE_EQ(hi(1) + lo(1), 3.5);
    EXPECT_LE(rad(0), 1e-12);
    EXPECT_LE(rad(1), 1e-12);

    Eigen::MatrixXd asym = a_res;
    asym(0, 1) = 2.0;
    const Eigen::VectorXd saved_hi = hi;
    EXPECT_EQ(compensatedSpdResidual(asym, b_res, x_res, hi, lo, rad),
              SolveStatus::invalid_input);
    EXPECT_EQ(hi, saved_hi);

    // 3. roundedSpdQueries on ill-conditioned A = I + u u^T where the exact
    //    solution x = b - u (u^T b) / (1 + u^T u) is known in closed form.
    const int n = 8;
    Eigen::VectorXd u(n);
    for (int i = 0; i < n; ++i) u(i) = 1.0e4 * static_cast<double>(i + 1);
    const Eigen::MatrixXd a_sm =
        Eigen::MatrixXd::Identity(n, n) + u * u.transpose();
    Eigen::VectorXd b_sm(n);
    for (int i = 0; i < n; ++i) b_sm(i) = static_cast<double>((i + 1) * (i + 1));
    Eigen::MatrixXd q_sm(n, 3);
    for (int i = 0; i < n; ++i) {
        q_sm(i, 0) = static_cast<double>(i + 1);
        q_sm(i, 1) = (i % 2 == 0) ? 1.0 : -0.5;
        q_sm(i, 2) = static_cast<double>(n - i);
    }

    const Eigen::LLT<Eigen::MatrixXd> llt_sm(a_sm);
    ASSERT_EQ(llt_sm.info(), Eigen::Success);
    auto solve_sm = [&](std::span<double> rhs) -> bool {
        Eigen::Map<Eigen::VectorXd> v(rhs.data(), n);
        v = llt_sm.solve(v);
        return v.allFinite();
    };

    AdaptiveQueryOptions opts;
    opts.verify_floor = true;
    AdaptiveQueryStats stats{};
    Eigen::VectorXd out_sm;
    ASSERT_EQ(roundedSpdQueries(a_sm, b_sm, q_sm, out_sm, 0.5, solve_sm, opts,
                                &stats),
              SolveStatus::certified);
    EXPECT_GE(stats.steps, 1u);
    EXPECT_EQ(stats.undecided, 0u);
    ASSERT_EQ(out_sm.size(), 3);

    // Exact integer Sherman-Morrison formula without cancellation:
    //   q^T A^{-1} b = ((2 q^T b)(1 + u^T u) - (2 q^T u)(u^T b)) /
    //                  (2 (1 + u^T u)).
    // Both numerator and denominator are exact integers with magnitude < 2^53,
    // so binary64 division produces the exact nearest-even IEEE 754 result.
    std::int64_t uu = 0;
    std::int64_t ub = 0;
    for (int i = 0; i < n; ++i) {
        const std::int64_t ui = 10000LL * static_cast<std::int64_t>(i + 1);
        const std::int64_t bi =
            static_cast<std::int64_t>(i + 1) * static_cast<std::int64_t>(i + 1);
        uu += ui * ui;
        ub += ui * bi;
    }
    const std::int64_t denom = 1 + uu;
    const std::int64_t denom2 = 2 * denom;
    ASSERT_LT(denom2, std::int64_t{1} << 53);
    for (int j = 0; j < 3; ++j) {
        std::int64_t qb2 = 0;
        std::int64_t qu2 = 0;
        for (int i = 0; i < n; ++i) {
            const std::int64_t ui = 10000LL * static_cast<std::int64_t>(i + 1);
            const std::int64_t bi = static_cast<std::int64_t>(i + 1) *
                                    static_cast<std::int64_t>(i + 1);
            const std::int64_t q2i =
                static_cast<std::int64_t>(std::llround(2.0 * q_sm(i, j)));
            qb2 += q2i * bi;
            qu2 += q2i * ui;
        }
        const std::int64_t num2 = qb2 * denom - qu2 * ub;
        ASSERT_LT(std::abs(num2), std::int64_t{1} << 53);
        const double expected =
            static_cast<double>(num2) / static_cast<double>(denom2);
        EXPECT_EQ(out_sm(j), expected) << "query=" << j;
    }

    // Overstated floor rejected under verify_floor = true without clobbering.
    const Eigen::VectorXd saved_out = out_sm;
    EXPECT_EQ(roundedSpdQueries(a_sm, b_sm, q_sm, out_sm, 10.0, solve_sm, opts,
                                &stats),
              SolveStatus::inconclusive);
    EXPECT_EQ(out_sm, saved_out);

    // 4. roundedSpdQueriesDiag on a heteroscedastic matrix A = diag(d) + v v^T.
    Eigen::VectorXd d_het(4);
    d_het << 1.0e-6, 1.0, 1.0e3, 1.0e6;
    Eigen::VectorXd v_het(4);
    v_het << 0.25, -0.5, 1.5, -2.0;
    const Eigen::MatrixXd a_het =
        Eigen::MatrixXd(d_het.asDiagonal()) + v_het * v_het.transpose();
    Eigen::VectorXd b_het(4);
    b_het << 1.0, -2.0, 3.0, 4.0;
    Eigen::MatrixXd q_het = Eigen::MatrixXd::Identity(4, 4);
    const Eigen::LLT<Eigen::MatrixXd> llt_het(a_het);
    ASSERT_EQ(llt_het.info(), Eigen::Success);
    auto solve_het = [&](std::span<double> rhs) -> bool {
        Eigen::Map<Eigen::VectorXd> v(rhs.data(), 4);
        v = llt_het.solve(v);
        return v.allFinite();
    };
    const Eigen::VectorXd diag_floor = 0.9 * d_het;
    Eigen::VectorXd out_het;
    AdaptiveQueryStats het_stats{};
    ASSERT_EQ(roundedSpdQueriesDiag(a_het, b_het, q_het, out_het, diag_floor,
                                    solve_het, opts, &het_stats),
              SolveStatus::certified);
    EXPECT_EQ(het_stats.undecided, 0u);
    EXPECT_GE(het_stats.steps, 1u);

    // Cross-check against roundedSpdQueries with scalar floor on same matrix.
    Eigen::VectorXd out_het_scalar;
    ASSERT_EQ(roundedSpdQueries(a_het, b_het, q_het, out_het_scalar,
                                0.9 * d_het.minCoeff(), solve_het, opts),
              SolveStatus::certified);
    for (int j = 0; j < 4; ++j) {
        EXPECT_DOUBLE_EQ(out_het(j), out_het_scalar(j)) << "het query=" << j;
    }

    // 5. certifySpdQueriesDual: sharp signed dual-residual contraction bound.
    //    Choose A = diag(2, 2), b = (2, 0), q = (2, 0), x = (1 - e, 0),
    //    z = (1 - e, 0) with e = 2^-28. Then r = s = (2e, 0), r^T s = 4e^2 > 0,
    //    and exact q^T A^-1 b = 2. Center q^T x + z^T r = 2 - 2e^2, exact
    //    remainder s^T A^-1 r = 2e^2 > 0, and signed interval for g = 2 is
    //    [0, 2e^2], which lies strictly inside (2 - 2^-52, 2 + 2^-52) -> 2.0.
    const Eigen::MatrixXd a_dual = 2.0 * Eigen::MatrixXd::Identity(2, 2);
    const Eigen::VectorXd b_dual = (Eigen::VectorXd(2) << 2.0, 0.0).finished();
    const double e = std::ldexp(1.0, -28);
    const Eigen::VectorXd x_dual =
        (Eigen::VectorXd(2) << 1.0 - e, 0.0).finished();
    const Eigen::MatrixXd q_dual = b_dual;
    const Eigen::MatrixXd z_dual = x_dual;
    Eigen::VectorXd out_dual;
    ASSERT_EQ(certifySpdQueriesDual(a_dual, b_dual, x_dual, q_dual, z_dual,
                                    out_dual, 1.5, /*verify_floor=*/true),
              SolveStatus::certified);
    ASSERT_EQ(out_dual.size(), 1);
    EXPECT_DOUBLE_EQ(out_dual(0), 2.0);

    // Overstated floor rejected under verify_floor = true without modifying
    // out.
    EXPECT_EQ(certifySpdQueriesDual(a_dual, b_dual, x_dual, q_dual, z_dual,
                                    out_dual, 2.5, /*verify_floor=*/true),
              SolveStatus::inconclusive);
    EXPECT_DOUBLE_EQ(out_dual(0), 2.0);
}

}  // namespace
