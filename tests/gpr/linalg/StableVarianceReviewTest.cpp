// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Review fixes for the stable posterior variance: an extreme-scale geometric
// mean, a triple product whose binary64 intermediate overflows, and a Schur
// allowance that must not treat a lower bound on ||L^-1||_1 as the error.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>

#include "../../../gpr/linalg/ExactSchur.h"
#include "../../../gpr/linalg/ExactSum.h"
#include "../../../gpr/ml/gp/StableBasis.h"

namespace {

class StableScope {
public:
    explicit StableScope(bool enabled)
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(enabled);
    }
    ~StableScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }
    StableScope(const StableScope&) = delete;
    StableScope& operator=(const StableScope&) = delete;

private:
    bool previous_;
};

TEST(StabilizePosteriorCovariance, ExtremeScaleGeometricMeanStaysFinite)
{
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(3, 3);
    covariance(0, 0) = 1.0e200;
    covariance(1, 1) = 1.0e250;
    covariance(2, 2) = 1.0e300;
    ASSERT_TRUE(gpr::stabilizePosteriorCovariance(covariance));
    EXPECT_TRUE(covariance.allFinite());
    EXPECT_DOUBLE_EQ(covariance(0, 0), 1.0e200);
    EXPECT_DOUBLE_EQ(covariance(1, 1), 1.0e250);
    EXPECT_DOUBLE_EQ(covariance(2, 2), 1.0e300);
    EXPECT_DOUBLE_EQ(covariance(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(covariance(0, 2), 0.0);
    EXPECT_DOUBLE_EQ(covariance(1, 2), 0.0);
}

TEST(ExactSum, TripleProductOverflowAtFiniteScale)
{
    // sigma2 - sigma2 * sigma2 * q is finite. Forming sigma2 * sigma2 in
    // binary64 overflows, and the exact sum rounds to this value.
    const double sigma2 = 1.0e200;
    const double q = 1.0e-200;
    gpr::linalg::ExactSum accumulated;
    accumulated.add(sigma2);
    accumulated.addTripleProduct(-sigma2, sigma2, q);
    const double latent = accumulated.value();
    EXPECT_TRUE(std::isfinite(latent));
    EXPECT_DOUBLE_EQ(latent, 0x1.2231b7a00d43cp+610);

    gpr::linalg::ExactSum moderate;
    moderate.addTripleProduct(3.0, 5.0, 7.0);
    EXPECT_DOUBLE_EQ(moderate.value(), 105.0);

    const double a = 0.1;
    const double b = 0.2;
    const double c = 0.3;
    const double ab = a * b;
    gpr::linalg::ExactSum split;
    split.addProduct(ab, c);
    split.addProduct(std::fma(a, b, -ab), c);
    gpr::linalg::ExactSum direct;
    direct.addTripleProduct(a, b, c);
    EXPECT_DOUBLE_EQ(direct.value(), split.value());
}

TEST(CholeskySchurTolerance, ALowerInverseNormDoesNotRejectAValidPivot)
{
    // Hager's estimate misses a column of this inverse and is several times
    // too small. A pivot between that lower-bound allowance and the allowance
    // of the true 1-norm is valid roundoff; rejecting it treats the lower
    // bound as an error bound.
    Eigen::MatrixXd factor = Eigen::MatrixXd::Zero(4, 4);
    factor.diagonal().setOnes();
    factor(1, 0) = 1.0;
    factor(2, 0) = 1.0;
    factor(2, 1) = -1.0;
    factor(3, 0) = 1.0;
    factor(3, 1) = 1.0;
    factor(3, 2) = 1.0;

    const Eigen::MatrixXd inverse = factor.triangularView<Eigen::Lower>().solve(
        Eigen::MatrixXd::Identity(4, 4));
    const double exact = inverse.cwiseAbs().colwise().sum().maxCoeff();
    const double estimate = gpr::linalg::estimateLowerInverseNorm1(
        4,
        [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            return factor.triangularView<Eigen::Lower>().solve(v);
        },
        [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            return factor.transpose().triangularView<Eigen::Upper>().solve(v);
        });
    ASSERT_LT(estimate * 2.0, exact);

    const double low =
        gpr::linalg::choleskySchurRelativeError(4, factor.norm(), estimate);
    const double high =
        gpr::linalg::choleskySchurRelativeError(4, factor.norm(), exact);
    ASSERT_GT(low, 0.0);
    ASSERT_LT(low, high);
    ASSERT_LT(high, 1.0);

    const double alpha = 0.5 * (low + high);
    Eigen::MatrixXd whitened(4, 1);
    whitened.setOnes();
    Eigen::VectorXd prior(1);
    prior(0) = whitened.squaredNorm() / (1.0 + alpha);
    gpr::linalg::ExactSum pivot;
    pivot.add(prior(0));
    for (Eigen::Index row = 0; row < whitened.rows(); ++row)
        pivot.addProduct(-whitened(row, 0), whitened(row, 0));
    const double value = pivot.value();
    ASSERT_LT(value, 0.0);
    ASSERT_GT(-value, low * prior(0));
    ASSERT_LT(-value, high * prior(0));

    const StableScope stable(true);
    EXPECT_NO_THROW(
        (void)gpr::linalg::borderedCholeskyDiagonal(prior, whitened, factor));
}

}  // namespace
