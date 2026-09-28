// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <random>

#include "gpr/linalg/TwoStageEigen.h"

namespace {

/// Symmetric matrix with a spread spectrum, built from a fixed seed so a
/// failure is reproducible.
Eigen::MatrixXd symmetricFixture(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    Eigen::MatrixXd m(n, n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            m(i, j) = gauss(rng);
    Eigen::MatrixXd sym = 0.5 * (m + m.transpose());
    sym.diagonal().array() += static_cast<double>(n);
    return sym;
}

class TwoStageEigenTest : public ::testing::Test {
protected:
    gpr::linalg::TwoStageEigenLib& lib =
        gpr::linalg::TwoStageEigenLib::instance();
};

// A matrix below min_order must be declined rather than answered, so the
// caller's own fallback decides what runs at small sizes.
TEST_F(TwoStageEigenTest, DeclinesBelowMinOrder)
{
    if (!lib.available()) GTEST_SKIP() << "LAPACK symbols not resolvable";
    const Eigen::MatrixXd sym = symmetricFixture(64, 7u);
    Eigen::VectorXd evals;
    Eigen::MatrixXd evecs;
    EXPECT_FALSE(lib.allEigenpairs(sym, 256, evals, evecs));
}

// The panel width is 64 reflectors. dormqr takes its blocked path only
// when ILAENV's block size is strictly below that, so an order that
// spans several panels is what distinguishes a correct block reflector
// from one applied with the wrong triangular factor.
TEST_F(TwoStageEigenTest, MatchesSelfAdjointAcrossSeveralPanels)
{
    if (!lib.available()) GTEST_SKIP() << "LAPACK symbols not resolvable";
    for (int n: {257, 300, 400}) {
        const Eigen::MatrixXd sym = symmetricFixture(n, 11u + n);

        Eigen::VectorXd evals;
        Eigen::MatrixXd evecs;
        ASSERT_TRUE(lib.allEigenpairs(sym, 256, evals, evecs))
            << "declined at n=" << n;
        ASSERT_EQ(evals.size(), n);
        ASSERT_EQ(evecs.rows(), n);
        ASSERT_EQ(evecs.cols(), n);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ref(sym);
        ASSERT_EQ(ref.info(), Eigen::Success);

        const double scale = sym.cwiseAbs().maxCoeff();
        const double tol = 1e-9 * scale * n;

        for (int i = 0; i < n; ++i) {
            EXPECT_NEAR(evals(i), ref.eigenvalues()(i), tol)
                << "eigenvalue " << i << " at n=" << n;
        }
        // Ascending order is part of the contract the callers rely on.
        for (int i = 1; i < n; ++i) {
            EXPECT_LE(evals(i - 1), evals(i) + tol) << "unsorted at n=" << n;
        }

        // Eigenvectors are only defined up to sign, so check the residual
        // and the orthonormality rather than comparing against ref's basis.
        const Eigen::MatrixXd residual =
            sym * evecs - evecs * evals.asDiagonal();
        EXPECT_LE(residual.cwiseAbs().maxCoeff(), tol)
            << "A V != V L at n=" << n;

        const Eigen::MatrixXd gram = evecs.transpose() * evecs;
        EXPECT_LE(
            (gram - Eigen::MatrixXd::Identity(n, n)).cwiseAbs().maxCoeff(),
            1e-10 * n)
            << "eigenvectors not orthonormal at n=" << n;
    }
}

}  // namespace
