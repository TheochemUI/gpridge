// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include <gtest/gtest.h>

#include <cstdlib>

#include "../../../gpr/linalg/CompensatedSum.h"
#include "../../../gpr/linalg/OzakiScheme.h"
#include "../../../gpr/linalg/OzakiSchemeII.h"

namespace {

double throughSum(const double* left, const double* right, int length)
{
    gpr::linalg::CompensatedSum sum;
    for (int i = 0; i < length; ++i)
        sum.addProduct(left[i], right[i]);
    return sum.value();
}

}  // namespace

TEST(PredictProduct, SelectorMatchesCompensatedAndNamesEachMode)
{
    const double left[] = {1.0, -2.0, 0.5, 4.0};
    const double right[] = {3.0, 0.5, -8.0, 0.25};
    const int length = 4;

    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::Compensated);
    gpr::linalg::CompensatedSum shipped;
    for (int i = 0; i < length; ++i)
        shipped.addProduct(left[i], right[i]);
    EXPECT_EQ(throughSum(left, right, length), shipped.value());

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme1"));
    EXPECT_EQ(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeI);
    Eigen::Map<const Eigen::VectorXd> left_terms(left, length);
    Eigen::Map<const Eigen::VectorXd> right_terms(right, length);
    EXPECT_EQ(throughSum(left, right, length),
              gpr::linalg::schemeIProduct(left_terms, right_terms));

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme2"));
    EXPECT_EQ(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeII);
    EXPECT_EQ(throughSum(left, right, length),
              gpr::linalg::schemeIIProductRaw(left, right, length));

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("kernel_float"));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::KernelFloat);
    EXPECT_NE(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::Compensated);
    EXPECT_NE(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeI);
    EXPECT_NE(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeII);

    EXPECT_FALSE(gpr::linalg::selectPredictProduct("no-such-product"));
    ASSERT_TRUE(gpr::linalg::selectPredictProduct("compensated"));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::Compensated);
    EXPECT_EQ(throughSum(left, right, length), shipped.value());
}

TEST(PredictProduct, TrainingPartsRemainValidInEveryPredictionMode)
{
    for (const char* mode:
         {"compensated", "scheme1", "scheme2", "kernel_float"}) {
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(mode));
        gpr::linalg::CompensatedSum first, second, combined;
        first.addProduct(0x1.0000000000001p0, 0x1.ffffffffffffep-1);
        second.addProduct(-1.0, 1.0);
        combined.add(first.sum);
        combined.add(second.sum);
        combined.add(first.corr);
        combined.add(second.corr);
        EXPECT_EQ(first.sum, 1.0) << mode;
        EXPECT_EQ(first.corr, -0x1p-104) << mode;
        EXPECT_EQ(combined.value(), -0x1p-104) << mode;
    }
    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
}

TEST(PredictProduct, ExplicitCompensatedEvaluationIgnoresPredictionSelector)
{
    const double left[] = {1.0, 2.0};
    const double right[] = {3.0, 4.0};
    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme2"));
    EXPECT_EQ(gpr::linalg::evaluateStoredProduct(
                  left, right, 2, gpr::linalg::ProductMode::Compensated),
              11.0);
    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
}

TEST(PredictProduct, PredictionCapturesModeAndRetainsProductResiduals)
{
    for (const char* mode: {"scheme1", "scheme2"}) {
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(mode));
        gpr::linalg::PredictProduct product;
        product.addProduct(0x1.0000000000001p0, 0x1.ffffffffffffep-1);
        product.addProduct(-1.0, 1.0);
        ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
        EXPECT_EQ(product.value(), -0x1p-104) << mode;
        product.clear();
        product.addProduct(2.0, 3.0);
        EXPECT_EQ(product.value(), 6.0) << mode;
    }
}
