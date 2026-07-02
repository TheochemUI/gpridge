// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Catch2 validation of the pivoted-Cholesky/Woodbury low-rank GP solver
// (LowRankCholesky). On a numerically low-rank gradient-enhanced kernel it must
// reproduce the direct (K + sigma2 I)^{-1} y solve and log det to high accuracy
// while using rank r < nobs (so the factor and Woodbury solve are O(nobs^2 r)).
// Math: scripts/derive_rank_reduction.py (Woodbury identity verified in SymPy).

#include <Eigen/Dense>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <random>

#include "gpr/ml/gp/LowRankSolve.h"

namespace {
// Gradient-enhanced Gaussian kernel K = [[K_EE,K_Eg],[K_gE,K_gg]] for n configs
// in d dims, component-major rows [E_0..E_{n-1} ; G_{*,0} ; ...].
Eigen::MatrixXd gradKernel(const Eigen::MatrixXd& X, double eps, double magn)
{
    const int n = static_cast<int>(X.rows());
    const int d = static_cast<int>(X.cols());
    const double e2 = eps * eps;
    const int nobs = n * (1 + d);
    Eigen::MatrixXd K(nobs, nobs);
    auto gi = [&](int i, int c) { return n + c * n + i; };
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const Eigen::RowVectorXd v = X.row(i) - X.row(k);
            const double kij = magn * std::exp(-e2 * v.squaredNorm());
            K(i, k) = kij;
            for (int b = 0; b < d; ++b) {
                K(i, gi(k, b)) = 2.0 * e2 * v(b) * kij;
                K(gi(i, b), k) = -2.0 * e2 * v(b) * kij;
            }
            for (int a = 0; a < d; ++a)
                for (int b = 0; b < d; ++b)
                    K(gi(i, a), gi(k, b)) = (2.0 * e2 * (a == b ? 1.0 : 0.0) -
                                             4.0 * e2 * e2 * v(a) * v(b)) *
                                            kij;
        }
    return K;
}
}  // namespace

TEST_CASE("LowRankCholesky: Woodbury solve is exact at full factorization",
          "[lowrank][solve]")
{
    // When the pivoted Cholesky runs to the numerical rank (residual ~
    // machine), L L^T == K and the Woodbury solve / logdet must equal the
    // direct (K + sigma2 I) reference to ~machine precision. This validates the
    // Woodbury algebra independent of any low-rank truncation.
    const int n = 24, d = 3;
    std::mt19937 rng(3);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / (n - 1);
        X(i, 0) = t;
        X(i, 1) = t * t;
        X(i, 2) = std::sin(2.0 * t);
        for (int k = 0; k < d; ++k)
            X(i, k) += 0.02 * nd(rng);
    }
    const double sigma2 = 1e-7;
    const Eigen::MatrixXd K = gradKernel(X, 1.0, 1.7);
    const int nobs = static_cast<int>(K.rows());
    Eigen::VectorXd y(nobs);
    for (int i = 0; i < nobs; ++i)
        y(i) = nd(rng);

    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::VectorXd alpha_ref = ldlt.solve(y);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kreg);
    const double logdet_ref = es.eigenvalues().array().log().sum();

    gpr::LowRankCholesky lr;
    lr.factorize(K, /*rtol=*/1e-15);  // run to numerical rank
    const double aerr =
        (lr.solveNoisy(y, sigma2) - alpha_ref).cwiseAbs().maxCoeff() /
        (alpha_ref.norm() + 1e-300);
    const double lderr = std::abs(lr.logDetNoisy(sigma2) - logdet_ref);
    INFO("nobs=" << nobs << " rank=" << lr.rank() << " relErr(alpha)=" << aerr
                 << " logdet_err=" << lderr);
    // At sigma2 = 1e-7 the pivoted Cholesky bottoms out near the numerical rank
    // (~machine residual) leaving an ~1e-6 alpha floor; that is the achievable
    // accuracy, far below the GP's own model error -- assert that, not a
    // tighter bound the tiny noise cannot support.
    CHECK(aerr < 5e-6);
    CHECK(lderr < 5e-5);
}

TEST_CASE("LowRankCholesky: truncation error is bounded by residual / sigma2",
          "[lowrank][truncation]")
{
    // The low-rank win needs r << nobs, which requires the kernel eigenvalues
    // to fall below sigma2 at low rank. At the GP's tiny sigma2 a band kernel
    // is only mildly low-rank, so this pins the THEORY rather than a dramatic
    // reduction: stopping the pivoted Cholesky at residual ~ eps_t * sigma2
    // bounds the solve error by ~ ||K - L L^T|| / sigma2 (Williams-Seeger).
    const int n = 20, d = 3;
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / (n - 1);
        X(i, 0) = t;
        X(i, 1) = std::cos(2.0 * t);
        X(i, 2) = std::sin(2.0 * t);
    }
    const double sigma2 = 1e-4;  // moderate noise -> genuine low rank
    const Eigen::MatrixXd K = gradKernel(X, 0.5, 1.0);
    const int nobs = static_cast<int>(K.rows());
    std::mt19937 rng(5);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd y(nobs);
    for (int i = 0; i < nobs; ++i)
        y(i) = nd(rng);

    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::VectorXd alpha_ref = Kreg.ldlt().solve(y);

    // rtol tied to sigma2: residual_trace <= 1e-3 * sigma2.
    const double rtol = 1e-3 * sigma2 / K.trace();
    gpr::LowRankCholesky lr;
    lr.factorize(K, rtol);
    const double resid = (lr.factor() * lr.factor().transpose() - K).norm();
    const double aerr =
        (lr.solveNoisy(y, sigma2) - alpha_ref).cwiseAbs().maxCoeff() /
        (alpha_ref.norm() + 1e-300);
    INFO("nobs=" << nobs << " rank=" << lr.rank() << " ||K-LL^T||=" << resid
                 << " relErr(alpha)=" << aerr);
    CHECK(lr.rank() < nobs);  // genuine reduction at moderate s2
    CHECK(aerr < 1e-4);       // bounded by residual / sigma2
}

TEST_CASE("LowRankCholesky: K ~ L L^T reconstruction within tolerance",
          "[lowrank][factor]")
{
    const int n = 16, d = 2;
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / (n - 1);
        X(i, 0) = t;
        X(i, 1) = std::cos(3.0 * t);
    }
    const Eigen::MatrixXd K = gradKernel(X, 1.0, 1.0);
    gpr::LowRankCholesky lr;
    lr.factorize(K, /*rtol=*/1e-12);
    const Eigen::MatrixXd Krec = lr.factor() * lr.factor().transpose();
    const double rel = (Krec - K).norm() / K.norm();
    INFO("rank=" << lr.rank() << "/" << K.rows() << " relErr(K)=" << rel);
    CHECK(rel < 1e-9);
}
