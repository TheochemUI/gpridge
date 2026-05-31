// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// Catch2 validation of the pivoted-Cholesky/Woodbury low-rank GP solver
// (LowRankCholesky). On a numerically low-rank gradient-enhanced kernel it must
// reproduce the direct (K + sigma2 I)^{-1} y solve and log det to high accuracy
// while using rank r < nobs (so the factor and Woodbury solve are O(nobs^2 r)).
// Math: scripts/derive_rank_reduction.py (Woodbury identity verified in SymPy).

#include "gpr/ml/gp/LowRankSolve.h"

#include <catch2/catch_test_macros.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <random>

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
                    K(gi(i, a), gi(k, b)) =
                        (2.0 * e2 * (a == b ? 1.0 : 0.0) -
                         4.0 * e2 * e2 * v(a) * v(b)) * kij;
        }
    return K;
}
}  // namespace

TEST_CASE("LowRankCholesky: Woodbury solve matches direct on low-rank K",
          "[lowrank][solve]")
{
    // Smooth correlated band -> numerically low-rank kernel (the NEB/dimer
    // regime; uncorrelated random data would be ~full rank, no reduction).
    const int n = 24, d = 3;
    std::mt19937 rng(3);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd X(n, d);
    for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / (n - 1);
        X(i, 0) = t;
        X(i, 1) = t * t;
        X(i, 2) = std::sin(2.0 * t);
        for (int k = 0; k < d; ++k) X(i, k) += 0.02 * nd(rng);
    }
    const double eps = 1.0, magn = 1.7, sigma2 = 1e-7;
    const Eigen::MatrixXd K = gradKernel(X, eps, magn);
    const int nobs = static_cast<int>(K.rows());

    Eigen::VectorXd y(nobs);
    for (int i = 0; i < nobs; ++i) y(i) = nd(rng);

    Eigen::MatrixXd Kreg = K;
    Kreg.diagonal().array() += sigma2;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(Kreg);
    const Eigen::VectorXd alpha_ref = ldlt.solve(y);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Kreg);
    const double logdet_ref = es.eigenvalues().array().log().sum();

    gpr::LowRankCholesky lr;
    lr.factorize(K, /*rtol=*/1e-12);
    const double aerr =
        (lr.solveNoisy(y, sigma2) - alpha_ref).cwiseAbs().maxCoeff() /
        (alpha_ref.norm() + 1e-300);
    const double lderr = std::abs(lr.logDetNoisy(sigma2) - logdet_ref);

    INFO("nobs=" << nobs << " rank=" << lr.rank() << " relErr(alpha)=" << aerr
                 << " logdet_err=" << lderr);
    CHECK(lr.rank() < nobs);      // reduction actually happens on low-rank K
    CHECK(aerr < 1e-8);           // Woodbury reproduces the direct solve
    CHECK(lderr < 1e-6);          // matrix determinant lemma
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
