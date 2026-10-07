// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include <gtest/gtest.h>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "../../../gpr/linalg/CertifiedProduct.h"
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
    // 2^54 + 1 - 2^54. A plain dot returns 0. The compensated sum returns 1.
    const double left[] = {0x1p54, 1.0, -0x1p54};
    const double right[] = {1.0, 1.0, 1.0};
    const int length = 3;
    std::cout << std::setprecision(17);
    gpr::linalg::CompensatedSum neumaier;
    for (int i = 0; i < length; ++i)
        neumaier.addProduct(left[i], right[i]);
    const double expected = neumaier.value();

    const auto evaluate = [&](const char* label) {
        double result = 0.0;
        gpr::linalg::contractPredictionMatrix(
            left, length, 1, right, &result, gpr::linalg::productMode());
        std::cout << label << result << std::endl;
        return result;
    };

    ASSERT_TRUE(gpr::linalg::selectPredictProduct(nullptr));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::Compensated);
    const double unset = evaluate("unset_mode=compensated unset_result=");
    EXPECT_EQ(unset, expected);

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme1"));
    EXPECT_EQ(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeI);
    EXPECT_EQ(evaluate("scheme1_result="), expected);

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("scheme2"));
    EXPECT_EQ(gpr::linalg::productMode(), gpr::linalg::ProductMode::SchemeII);
    EXPECT_EQ(evaluate("scheme2_result="), expected);

    ASSERT_TRUE(gpr::linalg::selectPredictProduct("kernel_float"));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::KernelFloat);
    EXPECT_EQ(evaluate("kernel_float_result="), expected);

    EXPECT_FALSE(gpr::linalg::selectPredictProduct("no-such-product"));
    ASSERT_TRUE(gpr::linalg::selectPredictProduct("compensated"));
    EXPECT_EQ(gpr::linalg::productMode(),
              gpr::linalg::ProductMode::Compensated);
    EXPECT_EQ(evaluate("compensated_result="), expected);
    EXPECT_EQ(unset, expected);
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

TEST(PredictProduct, BatchesKeepIndependentLengthsAndCancellation)
{
    using namespace gpr::linalg;
    const double a[] = {0x1p54, 1.0, -0x1p54};
    const double b[] = {1.0, 1.0, 1.0};
    const double c[] = {2.0, 4.0};
    const double d[] = {3.0, 5.0};
    const StoredProduct inputs[] = {
        {a, b, 3}, {nullptr, nullptr, 0}, {c, d, 2}};
    for (auto mode: {ProductMode::Compensated, ProductMode::SchemeI,
                     ProductMode::SchemeII}) {
        double values[] = {-10.0, -20.0, -30.0};
        evaluateStoredProducts(inputs, 3, mode, values);
        EXPECT_EQ(values[0], 1.0);
        EXPECT_EQ(values[1], 0.0);
        EXPECT_EQ(values[2], 26.0);
    }
}

TEST(PredictProduct, BatchedPredictionsPreserveEachSelectedArithmetic)
{
    using namespace gpr::linalg;
    PredictProduct rounded(ProductMode::Compensated),
        exact(ProductMode::SchemeII);
    for (auto* product: {&rounded, &exact}) {
        product->addProduct(0x1.0000000000001p0, 0x1.ffffffffffffep-1);
        product->addProduct(-1.0, 1.0);
    }
    std::vector<double> values;
    PredictProduct::evaluateTogether({&rounded, &exact}, values);
    ASSERT_EQ(values.size(), 2);
    EXPECT_EQ(values[0], 0.0);
    EXPECT_EQ(values[1], -0x1p-104);
    PredictProduct::evaluateTogether({}, values);
    EXPECT_TRUE(values.empty());
}

TEST(PredictProduct, InvalidBatchDoesNotOverwriteOutputs)
{
    using namespace gpr::linalg;
    const double a[] = {2.0};
    const StoredProduct inputs[] = {{a, a, 1}, {nullptr, a, 1}};
    double values[] = {11.0, 13.0};
    EXPECT_THROW(
        evaluateStoredProducts(inputs, 2, ProductMode::SchemeII, values),
        std::invalid_argument);
    EXPECT_EQ(values[0], 11.0);
    EXPECT_EQ(values[1], 13.0);
    EXPECT_THROW(
        evaluateStoredProducts(nullptr, -1, ProductMode::SchemeII, values),
        std::invalid_argument);
}

TEST(PredictProduct, RoundingCertificateAcceptsAnInteriorResult)
{
    const double a[] = {0x1.0000000000001p0, 1.0};
    const double b[] = {0x1.ffffffffffffep-1, 1.0};
    double result = -123.0;
    ASSERT_TRUE(gpr::linalg::tryCertifiedProduct(a, b, 2, result));
    EXPECT_EQ(result, 2.0);
}

TEST(PredictProduct, RoundingCertificateLeavesMidpointsToExactReconstruction)
{
    const double a[] = {0x1.0000000000001p0, 1.5};
    const double b[] = {0x1.0000000000001p0, 2.0};
    double result = -123.0;
    EXPECT_FALSE(gpr::linalg::tryCertifiedProduct(a, b, 2, result));
    EXPECT_EQ(result, -123.0);
    for (auto mode: {gpr::linalg::ProductMode::SchemeI,
                     gpr::linalg::ProductMode::SchemeII})
        EXPECT_EQ(gpr::linalg::evaluateStoredProduct(a, b, 2, mode),
                  0x1.0000000000001p2);
}

TEST(PredictProduct, RoundingCertificateRejectsWideExponents)
{
    const double a[] = {0x1p1023, -0x1p1023, 0x1p-537, 0x1p-537};
    const double b[] = {0x1p1023, 0x1p1023, 0x1p-538, 0x1p-538};
    double result = -123.0;
    EXPECT_FALSE(gpr::linalg::tryCertifiedProduct(a, b, 4, result));
    EXPECT_EQ(result, -123.0);
    for (auto mode: {gpr::linalg::ProductMode::SchemeI,
                     gpr::linalg::ProductMode::SchemeII})
        EXPECT_EQ(gpr::linalg::evaluateStoredProduct(a, b, 4, mode), 0x1p-1074);
}
