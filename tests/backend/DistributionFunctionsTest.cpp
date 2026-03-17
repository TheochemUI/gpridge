// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../backend/DistributionFunctions.h"

namespace {

class DistributionFunctionsTest : public ::testing::Test {
protected:
    math::DistributionFunctions df;
    double threshold = 1e-6;
};

TEST_F(DistributionFunctionsTest, erfinv_zero)
{
    EXPECT_DOUBLE_EQ(df.erfinv(0.0), 0.0);
}

TEST_F(DistributionFunctionsTest, erfinv_small_values)
{
    // erfinv(erf(x)) should return x for small x
    double x = 0.5;
    double result = df.erfinv(std::erf(x));
    EXPECT_NEAR(result, x, threshold);
}

TEST_F(DistributionFunctionsTest, erfinv_positive)
{
    double result = df.erfinv(0.5);
    // Known: erfinv(0.5) ~= 0.4769362762
    EXPECT_NEAR(result, 0.4769362762, threshold);
}

TEST_F(DistributionFunctionsTest, erfinv_negative)
{
    double pos = df.erfinv(0.3);
    double neg = df.erfinv(-0.3);
    EXPECT_NEAR(pos, -neg, threshold)
        << "erfinv should be an odd function.";
}

TEST_F(DistributionFunctionsTest, erfinv_near_one)
{
    // For x close to 1, erfinv should be large and positive
    double result = df.erfinv(0.99);
    EXPECT_GT(result, 1.0);
}

TEST_F(DistributionFunctionsTest, erfinv_out_of_range)
{
    EXPECT_TRUE(std::isnan(df.erfinv(1.5)));
    EXPECT_TRUE(std::isnan(df.erfinv(-1.5)));
}

TEST_F(DistributionFunctionsTest, normalCDF_mean)
{
    // CDF at mean should be 0.5
    EXPECT_NEAR(df.normalCDF(0.0, 0.0, 1.0), 0.5, threshold);
    EXPECT_NEAR(df.normalCDF(5.0, 5.0, 2.0), 0.5, threshold);
}

TEST_F(DistributionFunctionsTest, normalCDF_known_values)
{
    // Standard normal: CDF(1) ~= 0.8413
    EXPECT_NEAR(df.normalCDF(1.0, 0.0, 1.0), 0.8413447, threshold);
    // CDF(-1) ~= 0.1587
    EXPECT_NEAR(df.normalCDF(-1.0, 0.0, 1.0), 0.1586553, threshold);
}

TEST_F(DistributionFunctionsTest, normalCDFInverse_roundtrip)
{
    double mu = 2.0, sigma = 3.0;
    double x = 4.5;
    double p = df.normalCDF(x, mu, sigma);
    double x_recovered = df.normalCDFInverse(p, mu, sigma);
    EXPECT_NEAR(x_recovered, x, threshold);
}

TEST_F(DistributionFunctionsTest, normalCDFInverse_median)
{
    // Inverse CDF at 0.5 should return the mean
    double mu = 7.0, sigma = 2.0;
    EXPECT_NEAR(df.normalCDFInverse(0.5, mu, sigma), mu, threshold);
}

} /* anonymous namespace */
