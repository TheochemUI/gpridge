// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// IterGP (Wenger et al., NeurIPS 2022, DOI 10.48550/arxiv.2205.15449).
// The guarantee under test is one-sided: a run that has not converged must
// report MORE uncertainty than the exact posterior, never less. A method that
// merely converges is not enough -- an ill-conditioned kernel with a truncated
// solve is exactly where confident extrapolation comes from.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <random>

#include "gpr/ml/gp/IterGP.h"

namespace {

/// Squared-exponential kernel matrix on n points in [0,1], plus noise. A short
/// lengthscale relative to the spacing makes it as ill-conditioned as the
/// kernels this codebase actually solves.
Eigen::MatrixXd seKernel(Eigen::Index n, double lengthscale, double noise,
                         Eigen::VectorXd& x)
{
    x.resize(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        x(i) = static_cast<double>(i) / static_cast<double>(n - 1);
    }
    Eigen::MatrixXd K(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const double d = (x(i) - x(j)) / lengthscale;
            K(i, j) = std::exp(-0.5 * d * d);
        }
    }
    K.diagonal().array() += noise;
    return K;
}

Eigen::VectorXd crossCovariance(const Eigen::VectorXd& x, double xstar,
                                double lengthscale)
{
    Eigen::VectorXd k(x.size());
    for (Eigen::Index i = 0; i < x.size(); ++i) {
        const double d = (x(i) - xstar) / lengthscale;
        k(i) = std::exp(-0.5 * d * d);
    }
    return k;
}

}  // namespace

TEST(IterGP, ConvergesToTheExactPosteriorAtFullRank)
{
    Eigen::VectorXd x;
    const Eigen::Index n = 24;
    const double l = 0.25, noise = 1e-6;
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::sin(4.0 * x(i));

    gpr::itergp::IterGP gp;
    gp.run(K, y, static_cast<int>(n), gpr::itergp::Policy::Unit);

    const Eigen::LDLT<Eigen::MatrixXd> exact(K);
    const Eigen::VectorXd v_exact = exact.solve(y);
    EXPECT_LT((gp.representerWeights() - v_exact).norm() / v_exact.norm(),
              1e-8);

    const Eigen::VectorXd kx = crossCovariance(x, 0.37, l);
    const double var_exact = 1.0 - kx.dot(exact.solve(kx));
    EXPECT_NEAR(gp.combinedVariance(1.0, kx), var_exact, 1e-8);
    EXPECT_LT(gp.relativeResidual(K, y), 1e-8);
}

TEST(IterGP, NeverReportsLessUncertaintyThanTheExactPosterior)
{
    // The one-sided guarantee, swept over every iteration count and several
    // test locations. C_i <= K^{-1} means the explained variance can only be
    // an under-estimate, so the reported variance can only be an over-estimate.
    Eigen::VectorXd x;
    const Eigen::Index n = 32;
    const double l = 0.12, noise = 1e-8;  // deliberately ill-conditioned
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::cos(7.0 * x(i));
    const Eigen::LDLT<Eigen::MatrixXd> exact(K);

    for (int iters = 1; iters <= static_cast<int>(n); ++iters) {
        gpr::itergp::IterGP gp;
        gp.run(K, y, iters);
        for (double xs: {0.05, 0.31, 0.5, 0.77, 0.99}) {
            const Eigen::VectorXd kx = crossCovariance(x, xs, l);
            const double var_exact = 1.0 - kx.dot(exact.solve(kx));
            const double var_iter = gp.combinedVariance(1.0, kx);
            // A tolerance only for rounding, not for slack.
            EXPECT_GE(var_iter, var_exact - 1e-9)
                << "iters=" << iters << " x*=" << xs;
        }
    }
}

TEST(IterGP, ComputationalUncertaintyIsNonNegativeAndShrinks)
{
    Eigen::VectorXd x;
    const Eigen::Index n = 28;
    const double l = 0.2, noise = 1e-7;
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::sin(3.0 * x(i));
    const Eigen::LDLT<Eigen::MatrixXd> exact(K);
    const Eigen::VectorXd kx = crossCovariance(x, 0.43, l);

    double previous = std::numeric_limits<double>::infinity();
    for (int iters = 1; iters <= static_cast<int>(n); ++iters) {
        gpr::itergp::IterGP gp;
        gp.run(K, y, iters, gpr::itergp::Policy::Unit);
        const double comp = gp.computationalVariance(exact, kx);
        EXPECT_GE(comp, -1e-12) << "iters=" << iters;
        // Adding a direction cannot un-explain what an earlier one explained.
        // The tolerance is relative to the prior variance because comp is a
        // difference of two O(1) quadratic forms, so once it decays to ~1e-9
        // the remaining wobble is the subtraction's own rounding.
        EXPECT_LE(comp, previous + 1e-8) << "iters=" << iters;
        previous = comp;
    }
    EXPECT_LT(previous, 1e-8) << "computational uncertainty should vanish";
}

TEST(IterGP, UncertaintySplitIsAdditive)
{
    // combined = mathematical + computational, exactly.
    Eigen::VectorXd x;
    const Eigen::Index n = 20;
    const double l = 0.18, noise = 1e-6;
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = x(i) * x(i);
    const Eigen::LDLT<Eigen::MatrixXd> exact(K);

    for (int iters: {1, 3, 7, 12}) {
        gpr::itergp::IterGP gp;
        gp.run(K, y, iters);
        const Eigen::VectorXd kx = crossCovariance(x, 0.61, l);
        const double mathematical = 1.0 - kx.dot(exact.solve(kx));
        const double computational = gp.computationalVariance(exact, kx);
        EXPECT_NEAR(gp.combinedVariance(1.0, kx), mathematical + computational,
                    1e-9)
            << "iters=" << iters;
    }
}

TEST(IterGP, InverseApproximationIsDominatedByTheTrueInverse)
{
    // C_i <= K^{-1} in the Loewner order: every eigenvalue of K^{-1} - C_i is
    // non-negative. This is the statement the variance guarantee rests on.
    Eigen::VectorXd x;
    const Eigen::Index n = 18;
    const double l = 0.22, noise = 1e-7;
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::exp(-x(i));
    const Eigen::MatrixXd Kinv = K.inverse();

    for (int iters: {1, 2, 5, 9, 14}) {
        gpr::itergp::IterGP gp;
        gp.run(K, y, iters);
        const Eigen::MatrixXd diff = Kinv - gp.inverseApproximation();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(diff);
        ASSERT_EQ(es.info(), Eigen::Success);
        const double scale = Kinv.cwiseAbs().maxCoeff();
        EXPECT_GE(es.eigenvalues().minCoeff(), -1e-8 * scale)
            << "iters=" << iters;
    }
}

TEST(IterGP, ProjectsExactlyOntoTheDirectionsItExplored)
{
    // With unit actions on the first i coordinates, the run must reproduce the
    // exact solve restricted to that block -- no more, no less.
    Eigen::VectorXd x;
    const Eigen::Index n = 16;
    const double l = 0.3, noise = 1e-6;
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = static_cast<double>(i % 5);

    const int iters = 6;
    gpr::itergp::IterGP gp;
    gp.run(K, y, iters, gpr::itergp::Policy::Unit);
    const Eigen::MatrixXd Kblk = K.topLeftCorner(iters, iters);
    const Eigen::VectorXd yblk = y.head(iters);
    const Eigen::VectorXd vblk = Kblk.ldlt().solve(yblk);

    EXPECT_LT((gp.representerWeights().head(iters) - vblk).norm() / vblk.norm(),
              1e-9);
    EXPECT_LT(gp.representerWeights().tail(n - iters).norm(), 1e-12);
}

TEST(IterGP, ExplainedEnergyGrowsAsDirectionsAreAdded)
{
    // The projection minimizes the K_hat-norm error over span(S), not the
    // Euclidean residual, so ||K_hat v - y|| is free to grow on an
    // ill-conditioned kernel while the method is behaving. The quantity that
    // must not go backwards is the explained energy y^T C_i y, which is the
    // K_hat-norm of the part of the solution the run has actually recovered.
    Eigen::VectorXd x;
    const Eigen::Index n = 30;
    const double l = 0.15, noise = 1e-8;
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    std::mt19937_64 rng(5);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = d(rng);

    double previous = -std::numeric_limits<double>::infinity();
    for (int iters: {1, 2, 4, 8, 16, 30}) {
        gpr::itergp::IterGP gp;
        gp.run(K, y, iters);
        const double explained = y.dot(gp.inverseApproximation() * y);
        EXPECT_GE(explained, previous - 1e-8 * std::fabs(previous))
            << "iters=" << iters;
        previous = explained;
    }
    // It may not exceed what the exact inverse explains.
    const double exact_energy = y.dot(K.ldlt().solve(y));
    EXPECT_LE(previous, exact_energy * (1.0 + 1e-6));
}

TEST(IterGP, ResidualDecreasesOnAWellConditionedKernel)
{
    // Where the K_hat-norm and the Euclidean norm are comparable, the ordinary
    // convergence view holds too.
    Eigen::VectorXd x;
    const Eigen::Index n = 24;
    const double l = 0.5, noise = 1e-2;  // well conditioned
    const Eigen::MatrixXd K = seKernel(n, l, noise, x);
    Eigen::VectorXd y(n);
    for (Eigen::Index i = 0; i < n; ++i)
        y(i) = std::sin(2.0 * x(i));

    // Two regimes, and only one of them is a statement about the algorithm.
    // While the residual is meaningfully above the solver's convergence floor
    // it must decrease; once it reaches that floor the remaining movement is
    // rounding, and an absolute tolerance there asserts something about noise.
    // That is not academic: comparing against previous + 1e-9 passed on one
    // machine and failed on another at 1.2e-09 against a previous of ~3e-15,
    // both of which are converged.
    constexpr double kConverged = 1e-8;
    double previous = std::numeric_limits<double>::infinity();
    for (int iters: {1, 2, 4, 8, 16, 24}) {
        gpr::itergp::IterGP gp;
        gp.run(K, y, iters);
        const double r = gp.relativeResidual(K, y);
        if (previous > kConverged) {
            EXPECT_LE(r, previous * (1.0 + 1e-6) + 1e-12) << "iters=" << iters;
        } else {
            EXPECT_LT(r, kConverged)
                << "residual must stay converged, iters=" << iters;
        }
        previous = std::min(previous, r);
    }
    EXPECT_LT(previous, kConverged);
}

TEST(IterGP, ZeroIterationsIsThePriorAndRejectsBadShapes)
{
    Eigen::VectorXd x;
    const Eigen::MatrixXd K = seKernel(8, 0.3, 1e-6, x);
    const Eigen::VectorXd y = Eigen::VectorXd::Ones(8);
    gpr::itergp::IterGP gp;
    gp.run(K, y, 0);
    EXPECT_EQ(gp.iterations(), 0);
    // Having explored nothing, the model must claim the full prior variance.
    const Eigen::VectorXd kx = crossCovariance(x, 0.5, 0.3);
    EXPECT_NEAR(gp.combinedVariance(1.0, kx), 1.0, 1e-15);
    EXPECT_NEAR(gp.posteriorMean(kx), 0.0, 1e-15);

    const Eigen::VectorXd wrong = Eigen::VectorXd::Ones(3);
    EXPECT_THROW(gp.run(K, wrong, 2), std::invalid_argument);
}
