#ifdef USE_HIGHWAY
#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <vector>

#include "../../../gpr/covariance_functions/SexpatCFHwy.h"

// Every element must be produced by the same exp implementation, whether it
// lands in the vectorised body or in the tail. The body uses hn::Exp; a
// scalar std::exp tail disagrees with it in the last bit on a measurable
// fraction of inputs, which made the result depend on count % Lanes. The GP
// solve amplifies a 1-ulp difference by orders of magnitude, so this is
// asserted as exact equality across the width boundary rather than with a
// tolerance that would hide it.
TEST(SexpatCFHwy, TailAgreesWithBodyAcrossTheWidthBoundary)
{
    const double magnSigma2 = 1.75;
    const double eps = 0.0;  // no truncation, so only the exp path is compared

    // Values that are not exact binary fractions, so two implementations of
    // exp are unlikely to coincide by luck.
    auto sample = [](size_t i) {
        return 0.1 + 1.0 / (3.0 + static_cast<double>(i % 17));
    };

    // A long run establishes the body's values; each prefix must reproduce
    // them exactly, whatever mix of body and tail that prefix happens to use.
    const size_t kMax = 64;
    std::vector<double> d(kMax);
    for (size_t i = 0; i < kMax; ++i)
        d[i] = sample(i);

    std::vector<double> full(kMax, 0.0);
    gpr::hwy_kernels::se_kernel_exp_truncate_sq(
        d.data(), full.data(), magnSigma2, eps, static_cast<int64_t>(kMax));

    for (size_t count = 1; count <= kMax; ++count) {
        std::vector<double> got(count, 0.0);
        gpr::hwy_kernels::se_kernel_exp_truncate_sq(
            d.data(), got.data(), magnSigma2, eps, static_cast<int64_t>(count));
        for (size_t i = 0; i < count; ++i) {
            EXPECT_EQ(got[i], full[i])
                << "count=" << count << " index=" << i
                << ": element changed value depending on how many elements "
                   "were requested";
        }
    }
}

TEST(SexpatCFHwy, SquaredTailAgreesWithBodyForNonSquaredKernel)
{
    const double magnSigma2 = 0.5;
    const double eps = 0.0;
    const size_t kMax = 48;
    std::vector<double> d(kMax);
    for (size_t i = 0; i < kMax; ++i)
        d[i] = 0.05 + 1.0 / (7.0 + static_cast<double>(i % 13));

    std::vector<double> full(kMax, 0.0);
    gpr::hwy_kernels::se_kernel_exp_truncate(d.data(), full.data(), magnSigma2,
                                             eps, static_cast<int64_t>(kMax));

    for (size_t count = 1; count <= kMax; ++count) {
        std::vector<double> got(count, 0.0);
        gpr::hwy_kernels::se_kernel_exp_truncate(
            d.data(), got.data(), magnSigma2, eps, static_cast<int64_t>(count));
        for (size_t i = 0; i < count; ++i) {
            EXPECT_EQ(got[i], full[i]) << "count=" << count << " index=" << i;
        }
    }
}

TEST(SexpatCFHwy, HwyExpTruncateBasic)
{
    std::vector<double> d = {0.0, 0.5, 1.0, 2.0, 3.0, 0.1, 0.8, 1.5, 2.5, 0.3};
    std::vector<double> C(d.size(), 0.0);
    double magnSigma2 = 2.0;
    double eps = 1e-15;

    gpr::hwy_kernels::se_kernel_exp_truncate(
        d.data(), C.data(), magnSigma2, eps, static_cast<int64_t>(d.size()));

    for (size_t i = 0; i < d.size(); ++i) {
        double expected = magnSigma2 * std::exp(-0.5 * d[i] * d[i]);
        EXPECT_NEAR(C[i], expected, 1e-14)
            << "Mismatch at index " << i << " with d=" << d[i];
    }
}

TEST(SexpatCFHwy, HwyExpTruncateTruncation)
{
    std::vector<double> d = {100.0, 50.0, 30.0, 200.0};
    std::vector<double> C(d.size(), 999.0);
    double magnSigma2 = 1.0;
    double eps = DBL_EPSILON;

    gpr::hwy_kernels::se_kernel_exp_truncate(
        d.data(), C.data(), magnSigma2, eps, static_cast<int64_t>(d.size()));

    for (size_t i = 0; i < d.size(); ++i) {
        EXPECT_EQ(C[i], 0.0)
            << "Expected truncation to 0 at index " << i << " with d=" << d[i];
    }
}

TEST(SexpatCFHwy, HwyExpTruncateSqBasic)
{
    std::vector<double> d_sq = {0.0,  0.25, 1.0,  4.0, 0.01,
                                0.64, 2.25, 6.25, 9.0, 0.09};
    std::vector<double> C(d_sq.size(), 0.0);
    double magnSigma2 = 3.0;
    double eps = 1e-15;

    gpr::hwy_kernels::se_kernel_exp_truncate_sq(
        d_sq.data(), C.data(), magnSigma2, eps,
        static_cast<int64_t>(d_sq.size()));

    for (size_t i = 0; i < d_sq.size(); ++i) {
        double expected = magnSigma2 * std::exp(-0.5 * d_sq[i]);
        EXPECT_NEAR(C[i], expected, 1e-14)
            << "Mismatch at index " << i << " with d_sq=" << d_sq[i];
    }
}

TEST(SexpatCFHwy, HwyScalarTail)
{
    // count=3 is smaller than any SIMD width, exercising the scalar tail path
    std::vector<double> d = {0.5, 1.0, 2.0};
    std::vector<double> C(3, 0.0);
    double magnSigma2 = 2.0;
    double eps = 1e-15;

    gpr::hwy_kernels::se_kernel_exp_truncate(d.data(), C.data(), magnSigma2,
                                             eps, 3);

    for (size_t i = 0; i < 3; ++i) {
        double expected = magnSigma2 * std::exp(-0.5 * d[i] * d[i]);
        EXPECT_NEAR(C[i], expected, 1e-14)
            << "se_kernel_exp_truncate scalar tail mismatch at index " << i;
    }

    // Also test the squared-distance variant
    std::vector<double> d_sq = {0.25, 1.0, 4.0};
    std::vector<double> C_sq(3, 0.0);
    double magnSigma2_sq = 3.0;

    gpr::hwy_kernels::se_kernel_exp_truncate_sq(d_sq.data(), C_sq.data(),
                                                magnSigma2_sq, eps, 3);

    for (size_t i = 0; i < 3; ++i) {
        double expected = magnSigma2_sq * std::exp(-0.5 * d_sq[i]);
        EXPECT_NEAR(C_sq[i], expected, 1e-14)
            << "se_kernel_exp_truncate_sq scalar tail mismatch at index " << i;
    }
}

#endif  // USE_HIGHWAY
