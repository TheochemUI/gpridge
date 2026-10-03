// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Derivative-aware Vecchia (TERA, DOI 10.48550/arxiv.2606.02909).
// The anchor is exactness: conditioning on every predecessor is the joint
// density itself, so it must reproduce the exact log-determinant and quadratic
// form. Anything else separates an approximation error from a bug.

#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "gpr/ml/gp/DerivativeVecchia.h"

namespace {

Eigen::MatrixXd samplePoints(Eigen::Index n, Eigen::Index d, unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Eigen::MatrixXd x(n, d);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < d; ++j)
            x(i, j) = u(rng);
    return x;
}

Eigen::VectorXd sampleObservations(Eigen::Index rows, unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    Eigen::VectorXd y(rows);
    for (Eigen::Index i = 0; i < rows; ++i)
        y(i) = g(rng);
    return y;
}

}  // namespace

TEST(DerivativeVecchia, JointBlockMatchesTheAnalyticDerivatives)
{
    // The building block, checked against finite differences of the kernel in
    // both arguments before anything is built on top of it.
    const Eigen::Index d = 3;
    Eigen::VectorXd a(d), b(d);
    a << 0.2, -0.1, 0.4;
    b << -0.3, 0.25, 0.1;
    const double l = 0.7, h = 1e-6;
    const Eigen::MatrixXd B = gpr::vecchia::jointBlock(a, b, l);

    auto k = [&](const Eigen::VectorXd& p, const Eigen::VectorXd& q) {
        return std::exp(-0.5 * (p - q).squaredNorm() / (l * l));
    };
    EXPECT_NEAR(B(0, 0), k(a, b), 1e-14);
    for (Eigen::Index p = 0; p < d; ++p) {
        Eigen::VectorXd ap = a, am = a;
        ap(p) += h;
        am(p) -= h;
        EXPECT_NEAR(B(1 + p, 0), (k(ap, b) - k(am, b)) / (2 * h), 1e-6);
        Eigen::VectorXd bp = b, bm = b;
        bp(p) += h;
        bm(p) -= h;
        EXPECT_NEAR(B(0, 1 + p), (k(a, bp) - k(a, bm)) / (2 * h), 1e-6);
    }
    // Mixed second derivative, one component.
    Eigen::VectorXd ap = a, am = a, bp = b, bm = b;
    ap(0) += h;
    am(0) -= h;
    bp(1) += h;
    bm(1) -= h;
    const double mixed =
        (k(ap, bp) - k(ap, bm) - k(am, bp) + k(am, bm)) / (4 * h * h);
    EXPECT_NEAR(B(1, 2), mixed, 1e-4);
}

TEST(DerivativeVecchia, FullConditioningIsExact)
{
    // With every predecessor kept, the factorization is the joint density and
    // both quantities must agree with the global solve.
    const Eigen::Index n = 12, d = 2;
    const Eigen::MatrixXd x = samplePoints(n, d, 3);
    const Eigen::VectorXd y = sampleObservations(n * (1 + d), 4);
    const double l = 0.6, noise = 1e-4;

    const gpr::vecchia::VecchiaResult full =
        gpr::vecchia::evaluate(x, y, l, noise, static_cast<int>(n));
    const gpr::vecchia::VecchiaResult exact =
        gpr::vecchia::evaluateExact(x, y, l, noise);
    ASSERT_TRUE(full.valid);
    ASSERT_TRUE(exact.valid);
    EXPECT_NEAR(full.log_determinant, exact.log_determinant,
                1e-8 * std::fabs(exact.log_determinant));
    EXPECT_NEAR(full.quadratic_form, exact.quadratic_form,
                1e-8 * std::fabs(exact.quadratic_form));
}

TEST(DerivativeVecchia, ApproximationImprovesWithMoreNeighbours)
{
    const Eigen::Index n = 16, d = 2;
    const Eigen::MatrixXd x = samplePoints(n, d, 5);
    const Eigen::VectorXd y = sampleObservations(n * (1 + d), 6);
    const double l = 0.5, noise = 1e-4;
    const gpr::vecchia::VecchiaResult exact =
        gpr::vecchia::evaluateExact(x, y, l, noise);
    ASSERT_TRUE(exact.valid);

    double previous = std::numeric_limits<double>::infinity();
    for (int m: {1, 2, 4, 8, 15}) {
        const gpr::vecchia::VecchiaResult v =
            gpr::vecchia::evaluate(x, y, l, noise, m);
        ASSERT_TRUE(v.valid) << "m=" << m;
        const double err =
            std::fabs(v.log_determinant - exact.log_determinant) /
            std::fabs(exact.log_determinant);
        EXPECT_LE(err, previous + 1e-12) << "m=" << m;
        previous = err;
    }
    EXPECT_LT(previous, 1e-8) << "full conditioning should be exact";
}

TEST(DerivativeVecchia, LocalSolvesStayBoundedByTheNeighbourCount)
{
    // The point of the method: the largest system solved is set by m, not by n.
    const Eigen::Index n = 40, d = 3;
    const Eigen::MatrixXd x = samplePoints(n, d, 7);
    const Eigen::VectorXd y = sampleObservations(n * (1 + d), 8);
    const int m = 5;
    const gpr::vecchia::VecchiaResult v =
        gpr::vecchia::evaluate(x, y, 0.5, 1e-4, m);
    ASSERT_TRUE(v.valid);
    const std::size_t block = static_cast<std::size_t>(1 + d);
    EXPECT_LE(v.largest_local_solve, (static_cast<std::size_t>(m) + 1) * block);

    const gpr::vecchia::VecchiaResult exact =
        gpr::vecchia::evaluateExact(x, y, 0.5, 1e-4);
    ASSERT_TRUE(exact.valid);
    EXPECT_LT(v.largest_local_solve, exact.largest_local_solve);
}

TEST(DerivativeVecchia, NeighbourSetsArePredecessorsNearestFirst)
{
    const Eigen::MatrixXd x = samplePoints(10, 2, 9);
    const auto nb = gpr::vecchia::nearestPredecessors(x, 3);
    ASSERT_EQ(nb.size(), 10u);
    EXPECT_TRUE(nb[0].empty()) << "the first point has no predecessor";
    for (std::size_t i = 0; i < nb.size(); ++i) {
        EXPECT_LE(nb[i].size(), 3u);
        double previous = -1.0;
        for (int j: nb[i]) {
            EXPECT_LT(j, static_cast<int>(i)) << "neighbour must precede";
            const double dist =
                (x.row(static_cast<Eigen::Index>(i)) - x.row(j)).squaredNorm();
            EXPECT_GE(dist, previous - 1e-15) << "not nearest-first";
            previous = dist;
        }
    }
}

TEST(DerivativeVecchia, QuadraticFormIsNonNegativeForAnyNeighbourCount)
{
    // Each conditional contributes r^T Sigma^{-1} r with Sigma positive
    // definite, so the total cannot be negative however aggressive the
    // truncation.
    const Eigen::Index n = 20, d = 2;
    const Eigen::MatrixXd x = samplePoints(n, d, 11);
    const Eigen::VectorXd y = sampleObservations(n * (1 + d), 12);
    for (int m: {0, 1, 3, 6, 19}) {
        const gpr::vecchia::VecchiaResult v =
            gpr::vecchia::evaluate(x, y, 0.45, 1e-4, m);
        ASSERT_TRUE(v.valid) << "m=" << m;
        EXPECT_GE(v.quadratic_form, 0.0) << "m=" << m;
    }
}

TEST(DerivativeVecchia, RejectsMismatchedInput)
{
    const Eigen::MatrixXd x = samplePoints(5, 2, 13);
    const Eigen::VectorXd wrong = Eigen::VectorXd::Ones(4);
    EXPECT_THROW(gpr::vecchia::evaluate(x, wrong, 0.5, 1e-4, 2),
                 std::invalid_argument);
    const Eigen::VectorXd y = sampleObservations(5 * 3, 14);
    EXPECT_THROW(gpr::vecchia::evaluate(x, y, 0.0, 1e-4, 2),
                 std::invalid_argument);
}
