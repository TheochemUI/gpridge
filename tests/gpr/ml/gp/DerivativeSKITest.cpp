// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// D-SKI / D-SKIP (Eriksson et al., NeurIPS 2018,
// DOI 10.48550/arxiv.1810.12283). The interpolation has to reproduce the kernel
// and its derivatives, and it has to converge as the grid refines; the product
// form has to report honestly whether its rank stays bounded.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>

#include "gpr/ml/gp/DerivativeSKI.h"

namespace {

Eigen::VectorXd linspace(double lo, double hi, Eigen::Index n)
{
    Eigen::VectorXd v(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        v(i) = lo +
               (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
    }
    return v;
}

}  // namespace

TEST(DerivativeSKI, CubicWeightsArePartitionOfUnity)
{
    // Keys' kernel reproduces constants: the four weights straddling any offset
    // sum to one. Without this the interpolated kernel loses its own scale.
    for (double frac = 0.0; frac < 1.0; frac += 0.05) {
        double sum = 0.0;
        for (int k = -1; k <= 2; ++k) {
            sum +=
                gpr::ski::cubicConvolutionWeight(frac - static_cast<double>(k));
        }
        EXPECT_NEAR(sum, 1.0, 1e-12) << "offset " << frac;
    }
}

TEST(DerivativeSKI, CubicWeightDerivativeMatchesFiniteDifference)
{
    // The whole of D-SKI is that dW is the derivative of W. If that is wrong
    // the gradient blocks are wrong and nothing downstream notices.
    const double h = 1e-6;
    for (double s = -1.95; s <= 1.95; s += 0.05) {
        if (std::fabs(std::fabs(s) - 1.0) < 1e-9) continue;  // kink at |s| = 1
        const double fd = (gpr::ski::cubicConvolutionWeight(s + h) -
                           gpr::ski::cubicConvolutionWeight(s - h)) /
                          (2.0 * h);
        EXPECT_NEAR(gpr::ski::cubicConvolutionWeightDerivative(s), fd, 1e-5)
            << "s = " << s;
    }
}

TEST(DerivativeSKI, WeightsSumToOneOnInteriorPoints)
{
    const Eigen::VectorXd x = linspace(0.0, 1.0, 17);
    const gpr::ski::UniformGrid grid(0.0, 1.0, 40);
    const gpr::ski::InterpolationWeights w = gpr::ski::interpolate(grid, x);
    EXPECT_EQ(w.out_of_grid, 0);
    for (Eigen::Index i = 0; i < w.W.rows(); ++i) {
        EXPECT_NEAR(w.W.row(i).sum(), 1.0, 1e-10) << "row " << i;
        // A constant has zero derivative, so the derivative weights cancel.
        EXPECT_NEAR(w.dW.row(i).sum(), 0.0, 1e-6) << "row " << i;
    }
}

TEST(DerivativeSKI, ToeplitzMultiplyMatchesDenseGridKernel)
{
    const Eigen::VectorXd x = linspace(0.0, 2.0, 9);
    const gpr::ski::DerivativeSKI ski(x, 0.4, 32);
    const Eigen::Index m = ski.gridSize();
    Eigen::MatrixXd kuu(m, m);
    for (Eigen::Index i = 0; i < m; ++i)
        for (Eigen::Index j = 0; j < m; ++j)
            kuu(i, j) = ski.gridKernelRow()(std::abs(i - j));

    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    Eigen::VectorXd v(m);
    for (Eigen::Index i = 0; i < m; ++i)
        v(i) = dist(rng);

    const Eigen::VectorXd fast = ski.applyGridKernel(v);
    const Eigen::VectorXd slow = kuu * v;
    EXPECT_LT((fast - slow).norm() / slow.norm(), 1e-12);
}

TEST(DerivativeSKI, ApproximationConvergesAsTheGridRefines)
{
    // The claim that makes D-SKI usable: refine the grid and the joint
    // value/derivative matrix approaches the exact one.
    const Eigen::VectorXd x = linspace(0.0, 1.0, 12);
    const double lengthscale = 0.35;
    double previous = std::numeric_limits<double>::infinity();
    for (Eigen::Index m: {24, 48, 96, 192}) {
        const gpr::ski::DerivativeSKI ski(x, lengthscale, m);
        const double err = ski.approximationError();
        EXPECT_LT(err, previous) << "grid " << m << " did not improve";
        previous = err;
    }
    // At the finest grid the interpolant is a faithful stand-in.
    const gpr::ski::DerivativeSKI fine(x, lengthscale, 384);
    EXPECT_LT(fine.approximationError(), 1e-3);
}

TEST(DerivativeSKI, JointBlocksReproduceTheAnalyticDerivatives)
{
    // Compare the interpolated blocks against the closed-form SE derivatives,
    // not just against each other.
    const Eigen::VectorXd x = linspace(0.2, 0.8, 8);
    const double l = 0.3;
    const gpr::ski::DerivativeSKI ski(x, l, 320);
    const Eigen::MatrixXd approx = ski.denseJoint();
    const Eigen::MatrixXd exact = gpr::ski::DerivativeSKI::exactJoint(x, l);
    ASSERT_EQ(approx.rows(), exact.rows());
    const Eigen::Index n = x.size();
    // value block, gradient block and the second-derivative block each
    // individually, so an error cannot hide in the norm of the whole.
    EXPECT_LT((approx.topLeftCorner(n, n) - exact.topLeftCorner(n, n)).norm() /
                  exact.topLeftCorner(n, n).norm(),
              5e-3);
    EXPECT_LT(
        (approx.bottomLeftCorner(n, n) - exact.bottomLeftCorner(n, n)).norm() /
            exact.bottomLeftCorner(n, n).norm(),
        5e-2);
    EXPECT_LT((approx.bottomRightCorner(n, n) - exact.bottomRightCorner(n, n))
                      .norm() /
                  exact.bottomRightCorner(n, n).norm(),
              5e-2);
}

TEST(DerivativeSKI, OutOfGridInputsAreReportedNotClamped)
{
    Eigen::VectorXd x(3);
    x << 0.0, 0.5, 1.0;
    const gpr::ski::UniformGrid grid(0.0, 1.0, 16);
    Eigen::VectorXd far(2);
    far << -50.0, 50.0;
    const gpr::ski::InterpolationWeights w = gpr::ski::interpolate(grid, far);
    EXPECT_EQ(w.out_of_grid, 2);
    EXPECT_NEAR(w.W.sum(), 0.0, 1e-15);
}

TEST(DerivativeSKI, RejectsDegenerateConfiguration)
{
    const Eigen::VectorXd x = linspace(0.0, 1.0, 5);
    EXPECT_THROW(gpr::ski::DerivativeSKI(x, 0.0, 32), std::invalid_argument);
    EXPECT_THROW(gpr::ski::DerivativeSKI(x, 0.3, 2), std::invalid_argument);
}

TEST(DerivativeSKI, PositiveSpanWithNoInteriorIntervalIsRejected)
{
    // Five grid points leave m - 5 = 0 steps between the padded endpoints.
    // Dividing a positive span by that is Inf, and the index of a finite
    // input is then NaN.
    EXPECT_THROW(gpr::ski::UniformGrid(0.0, 1.0, 5), std::invalid_argument);
    const gpr::ski::UniformGrid collapsed(2.0, 2.0, 5);
    EXPECT_TRUE(std::isfinite(collapsed.spacing()));
    EXPECT_EQ(collapsed.spacing(), 1.0);
    const gpr::ski::UniformGrid six(0.0, 1.0, 6);
    EXPECT_EQ(six.spacing(), 1.0);
    EXPECT_EQ(six.at(2), 0.0);
    EXPECT_EQ(six.at(3), 1.0);
}

TEST(DSkipProduct, ReportsWhetherTheProductRankStaysBounded)
{
    // A short lengthscale relative to the spread gives a near-flat spectrum,
    // the regime this kernel actually sits in. The report says what the rank
    // does; the test asserts the report is self-consistent rather than
    // asserting a verdict.
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const Eigen::Index n = 40, d = 4;
    Eigen::MatrixXd x(n, d);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < d; ++j)
            x(i, j) = dist(rng);

    const Eigen::VectorXd ls = Eigen::VectorXd::Constant(d, 0.15);
    const gpr::ski::DSkipReport r = gpr::ski::dskipProduct(x, ls, 1e-8, 0);

    ASSERT_EQ(static_cast<Eigen::Index>(r.rank_after_product.size()), d);
    for (Eigen::Index k: r.rank_after_product) {
        EXPECT_GT(k, 0);
        EXPECT_LE(k, n);
    }
    // Compressing to a trace tolerance must keep the product close.
    EXPECT_LT(r.relative_error, 1e-3);
    EXPECT_GT(r.exact_rank, 0);
    EXPECT_LE(r.exact_rank, n);
}

TEST(DSkipProduct, RankGrowsWithEachDimensionOnAShortLengthscale)
{
    // The mechanism that decides whether D-SKIP pays: every product of factors
    // raises the rank needed to represent the result. If it reaches n the
    // representation costs the same as the exact matrix.
    std::mt19937_64 rng(3);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const Eigen::Index n = 48, d = 6;
    Eigen::MatrixXd x(n, d);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < d; ++j)
            x(i, j) = dist(rng);

    const Eigen::VectorXd ls = Eigen::VectorXd::Constant(d, 0.12);
    const gpr::ski::DSkipReport r = gpr::ski::dskipProduct(x, ls, 1e-10, 0);
    ASSERT_EQ(static_cast<Eigen::Index>(r.rank_after_product.size()), d);
    // Non-decreasing: a Hadamard product cannot reduce the numerical rank at a
    // fixed trace tolerance.
    for (std::size_t i = 1; i < r.rank_after_product.size(); ++i) {
        EXPECT_GE(r.rank_after_product[i], r.rank_after_product[i - 1])
            << "dimension " << i;
    }
}
