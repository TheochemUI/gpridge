// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Marchildon & Zingg principled-nugget conditioning (arXiv:2307.05855):
// data-driven nugget eta = n_x (d+1) / (kappa_max - 1) bounds
// cond(K_tilde + eta I) <= kappa_max on a unit-diagonal correlation matrix.

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/SVD>
#include <cmath>
#include <limits>

#include "../../../gpr/ml/gp/Helpers.h"

namespace {

using gpr::EigenMatrix;

double conditionNumber(const EigenMatrix& M)
{
    Eigen::JacobiSVD<EigenMatrix> svd(M);
    const auto& s = svd.singularValues();
    if (s.size() == 0 || s(s.size() - 1) <= 0.0)
        return std::numeric_limits<double>::infinity();
    return s(0) / s(s.size() - 1);
}

// Deliberately ill-conditioned SPD kernel: squared-exponential Gram with a
// near-duplicate row (1e-6 separation -> cond ~ 1e13) and widely varying
// per-point amplitudes so the diagonal is non-unit and P = sqrt(diag(K))
// is a non-trivial preconditioner.
EigenMatrix illConditionedKernel(int n)
{
    Eigen::VectorXd xs(n), amp(n);
    for (int i = 0; i < n; ++i) {
        xs(i) = static_cast<double>(i);
        amp(i) = std::pow(10.0, i % 3);  // {1, 10, 100}
    }
    xs(n - 1) = xs(n - 2) + 1e-6;  // near-duplicate -> near-singular
    EigenMatrix K(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double r = xs(i) - xs(j);
            K(i, j) = amp(i) * amp(j) * std::exp(-0.5 * r * r);
        }
    return K;
}

}  // namespace

TEST(PrincipledNugget, KappaMaxDefaultDerivedFromEps)
{
    const double kappa = gpr::detail::principledKappaMaxDefault();
    EXPECT_GT(kappa, 1.0e7);
    EXPECT_LT(kappa, 1.0e9);
    EXPECT_NEAR(kappa, 1.0 / std::sqrt(std::numeric_limits<double>::epsilon()),
                1.0);
}

TEST(PrincipledNugget, EtaScalesLinearlyWithNxAndDPlusOne)
{
    const double kappa = 1.0e8;
    const double e1 = gpr::detail::computePrincipledNugget(10, 3, kappa, true);
    const double e2 = gpr::detail::computePrincipledNugget(20, 3, kappa, true);
    EXPECT_NEAR(e2 / e1, 2.0, 1e-12);  // linear in n_x

    const double e3 = gpr::detail::computePrincipledNugget(10, 7, kappa, true);
    EXPECT_NEAR(e3 / e1, 2.0, 1e-12);  // linear in (d+1): 8/4 = 2

    const double ef = gpr::detail::computePrincipledNugget(10, 3, kappa, false);
    EXPECT_NEAR(e1 / ef, 4.0, 1e-12);  // gradient-enhanced carries (d+1) = 4
}

TEST(PrincipledNugget, BoundsConditionNumber)
{
    const int n = 12;
    const double kappa_max = 1.0e8;
    EigenMatrix K = illConditionedKernel(n);

    const double cond_raw = conditionNumber(K);
    ASSERT_GT(cond_raw, 1.0e3 * kappa_max);  // >> kappa_max without nugget

    EigenMatrix K_reg = K;
    const double eta = gpr::detail::applyPrincipledDiagonalNugget(
        K_reg, /*n_x=*/n, /*d=*/0, kappa_max, /*gradient_enhanced=*/false);
    EXPECT_GT(eta, 0.0);
    EXPECT_NEAR(eta, static_cast<double>(n) / (kappa_max - 1.0), 1e-18);

    // The Marchildon-Zingg bound is on the symmetrically preconditioned
    // matrix K_tilde + eta I. Forming it explicitly must satisfy it.
    EigenMatrix K_tilde;
    Eigen::VectorXd P;
    ASSERT_TRUE(gpr::detail::symmetricJacobiPrecondition(K, K_tilde, P));
    EXPECT_NEAR(K_tilde.diagonal().maxCoeff(), 1.0, 1e-12);  // unit diagonal
    EXPECT_NEAR(K_tilde.diagonal().minCoeff(), 1.0, 1e-12);
    K_tilde.diagonal().array() += eta;
    const double cond_reg = conditionNumber(K_tilde);
    EXPECT_LE(cond_reg, kappa_max * (1.0 + 1e-6));
}

TEST(PrincipledNugget, CeilingShiftBoundsEverySmallerOrder)
{
    const double kappa_max = gpr::detail::principledKappaMaxDefault();
    const int n_ceiling = 48;
    const double eta = static_cast<double>(n_ceiling) / (kappa_max - 1.0);
    for (const int n: {4, 12, 24, 48}) {
        EigenMatrix K = illConditionedKernel(n);
        EigenMatrix K_tilde;
        Eigen::VectorXd P;
        ASSERT_TRUE(gpr::detail::symmetricJacobiPrecondition(K, K_tilde, P));
        K_tilde.diagonal().array() += eta;
        EXPECT_LE(conditionNumber(K_tilde), kappa_max * (1.0 + 1e-8))
            << "n=" << n;
    }
}

TEST(PrincipledNugget, BarelyChangesWellConditionedMean)
{
    const int n = 8;
    Eigen::VectorXd xs(n);
    for (int i = 0; i < n; ++i)
        xs(i) = 2.0 * i;  // well separated
    EigenMatrix K(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double r = xs(i) - xs(j);
            K(i, j) = std::exp(-0.5 * r * r);
        }
    K.diagonal().array() += 1e-6;  // small noise
    const double cond_raw = conditionNumber(K);
    ASSERT_LT(cond_raw, 1.0e6);  // already well conditioned

    const Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    const Eigen::VectorXd alpha_raw = K.ldlt().solve(y);

    EigenMatrix K_reg = K;
    const double eta = gpr::detail::applyPrincipledDiagonalNugget(
        K_reg, /*n_x=*/n, /*d=*/0, 1.0e8, /*gradient_enhanced=*/false);
    const Eigen::VectorXd alpha_reg = K_reg.ldlt().solve(y);

    EXPECT_GT(eta, 0.0);
    EXPECT_LT(eta, 1.0e-6);  // tiny when cond is already small
    EXPECT_LT((alpha_reg - alpha_raw).norm() / alpha_raw.norm(), 1.0e-5);
}
