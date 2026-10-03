// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "gpr/linalg/Backend.h"
#include "gpr/ml/gp/Helpers.h"

namespace {

gpr::EigenMatrix symmetricPart(const gpr::EigenMatrix& covariance)
{
    return 0.5 * (covariance + covariance.transpose());
}

bool factor(const gpr::EigenMatrix& covariance, gpr::EigenMatrix& lower)
{
    return gpr::linalg::cholesky(covariance, lower);
}

}  // namespace

// Lower triangle is indefinite; the explicit average is positive definite.
TEST(SymmetricCovarianceCholesky, NearlySymmetricPositiveFactorsAfterAverage)
{
    gpr::EigenMatrix covariance(2, 2);
    covariance << 1.0, 0.997, 1.001, 1.0;
    const gpr::EigenMatrix averaged = symmetricPart(covariance);

    gpr::EigenMatrix lower;
    ASSERT_FALSE(factor(covariance, lower));
    ASSERT_TRUE(factor(averaged, lower));

    gpr::EigenMatrix attempt = covariance;
    ASSERT_TRUE(gpr::detail::factorCovarianceOrSymmetricPart(
        attempt, [&](const gpr::EigenMatrix& matrix) {
            return factor(matrix, lower);
        }));
    EXPECT_LT((attempt - averaged).norm(), 1e-15);
}

// The average of an indefinite matrix stays indefinite and still fails.
TEST(SymmetricCovarianceCholesky, IndefiniteSymmetricPartStillFails)
{
    gpr::EigenMatrix covariance(2, 2);
    covariance << 1.0, 3.0, 0.2, 1.0;
    const gpr::EigenMatrix averaged = symmetricPart(covariance);

    gpr::EigenMatrix lower;
    ASSERT_FALSE(factor(averaged, lower));

    gpr::EigenMatrix attempt = covariance;
    EXPECT_FALSE(gpr::detail::factorCovarianceOrSymmetricPart(
        attempt, [&](const gpr::EigenMatrix& matrix) {
            return factor(matrix, lower);
        }));
    EXPECT_LT((attempt - averaged).norm(), 1e-15);

    gpr::EigenMatrix symmetric_indefinite(2, 2);
    symmetric_indefinite << 1.0, 2.0, 2.0, 1.0;
    gpr::EigenMatrix unchanged = symmetric_indefinite;
    EXPECT_FALSE(gpr::detail::factorCovarianceOrSymmetricPart(
        unchanged, [&](const gpr::EigenMatrix& matrix) {
            return factor(matrix, lower);
        }));
    EXPECT_LT((unchanged - symmetric_indefinite).norm(), 1e-15);
}
