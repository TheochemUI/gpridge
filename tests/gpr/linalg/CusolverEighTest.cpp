// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Tests for the runtime-dlopen'd cuSOLVER syevd eigensolver (CusolverEigh).
//
// This wrapper GPU-accelerates the rank-N dual-kernel HS-SVD eigensolve, the
// per-outer campaign bottleneck. It is dlopen-based: where the
// CUDA runtime + a device are present (build-gpu-scalapack on an A100 node)
// available() is true and allEigenpairs() runs on the GPU; on a CPU-only host
// Without a device, available() is false and allEigenpairs()
// returns false so the caller falls through to LAPACK MRRR / Eigen.
//
// The numeric correctness assertions (eigenvalues + eigenvectors vs Eigen
// SelfAdjointEigenSolver to 1e-9) run only where available() is true; on a
// CPU-only host the test asserts the clean-unavailability contract instead, so
// the suite stays green in both regimes while still proving the GPU path on
// hardware that has it.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <random>

#include "../../../gpr/linalg/CusolverEigh.h"

namespace {

// Symmetric fixture K = A A^T + jitter I, mt19937(7) -- deterministic so a
// regression shows up as a numeric mismatch, not a reseed.
Eigen::MatrixXd makeSymFixture(int n)
{
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd A(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = nd(rng);
    Eigen::MatrixXd K = A * A.transpose();
    K.diagonal().array() += 1e-2;
    return 0.5 * (K + K.transpose());
}

// Compares a computed ascending eigendecomposition against Eigen's, invariant
// to per-eigenvector sign (eigenvector sign is arbitrary). Reconstructing
// sym = V diag(w) V^T sidesteps the sign ambiguity entirely.
void expectMatchesReference(const Eigen::MatrixXd& sym,
                            const Eigen::VectorXd& evals,
                            const Eigen::MatrixXd& evecs, double tol)
{
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ref(sym);
    ASSERT_EQ(ref.info(), Eigen::Success);
    ASSERT_EQ(evals.size(), ref.eigenvalues().size());
    ASSERT_EQ(evecs.rows(), sym.rows());
    ASSERT_EQ(evecs.cols(), sym.rows());

    // Ascending eigenvalues match elementwise.
    for (Eigen::Index i = 0; i < evals.size(); ++i)
        EXPECT_NEAR(evals(i), ref.eigenvalues()(i), tol) << "eigenvalue " << i;

    // Reconstruction is sign-invariant and orthogonality-aware.
    const Eigen::MatrixXd recon =
        evecs * evals.asDiagonal() * evecs.transpose();
    EXPECT_LT((recon - sym).norm(), tol * std::max(1.0, sym.norm()));

    // Columns are orthonormal.
    const Eigen::MatrixXd gram = evecs.transpose() * evecs;
    EXPECT_LT(
        (gram - Eigen::MatrixXd::Identity(gram.rows(), gram.cols())).norm(),
        tol * std::sqrt(static_cast<double>(gram.rows())));
}

TEST(CusolverEighTest, DispatchAccountsForRightHandSides)
{
    using Dispatch = gpr::linalg::DenseDeviceDispatch;
    EXPECT_FALSE(Dispatch::factor(8));
    EXPECT_FALSE(Dispatch::solve(12, 12));
    EXPECT_FALSE(Dispatch::solve(32, 32));
    EXPECT_TRUE(Dispatch::factor(128));
    EXPECT_FALSE(Dispatch::solve(128, 4));
    EXPECT_TRUE(Dispatch::solve(128, 128));
    EXPECT_TRUE(Dispatch::solve(512, 1));
    EXPECT_FALSE(Dispatch::solve(512, 0));
    EXPECT_FALSE(Dispatch::solve(511, 1));
    EXPECT_FALSE(Dispatch::solve(63, 128));
    EXPECT_TRUE(Dispatch::solve(64, 64));
    EXPECT_FALSE(Dispatch::solve(75, 60));
    EXPECT_FALSE(Dispatch::solve(128, 47));
    EXPECT_TRUE(Dispatch::solve(128, 48));
    EXPECT_FALSE(Dispatch::solve(204, 30));
    EXPECT_TRUE(Dispatch::solve(205, 30));
    constexpr auto largest = std::numeric_limits<Eigen::Index>::max();
    EXPECT_FALSE(Dispatch::solve(0, largest));
    EXPECT_FALSE(Dispatch::solve(-1, largest));
    EXPECT_FALSE(Dispatch::solve(largest, -1));
    EXPECT_TRUE(Dispatch::solve(largest, largest));
}

TEST(CusolverEighTest, InstanceDoesNotCrash)
{
    // Constructing the singleton dlopens libcudart / libcusolver (or fails
    // cleanly). available() must return without throwing in both regimes.
    auto& lib = gpr::linalg::CusolverEighLib::instance();
    const bool avail = lib.available();
    SUCCEED() << "CusolverEighLib available() = " << (avail ? "true" : "false");
}

TEST(CusolverEighTest, EmptyMatrix)
{
    auto& lib = gpr::linalg::CusolverEighLib::instance();
    if (!lib.available()) {
        GTEST_SKIP() << "no CUDA device; CPU fallback path covered elsewhere";
    }
    Eigen::MatrixXd sym(0, 0);
    Eigen::VectorXd evals;
    Eigen::MatrixXd evecs;
    EXPECT_TRUE(lib.allEigenpairs(sym, evals, evecs));
    EXPECT_EQ(evals.size(), 0);
    EXPECT_EQ(evecs.size(), 0);
}

TEST(CusolverEighTest, UnavailableReturnsFalse)
{
    auto& lib = gpr::linalg::CusolverEighLib::instance();
    if (lib.available()) {
        GTEST_SKIP() << "CUDA device present; GPU correctness covered by "
                        "MatchesEigenReference";
    }
    // Clean-unavailability contract: no GPU -> GPU routines return false so
    // callers fall through to CPU paths.
    const Eigen::MatrixXd sym = makeSymFixture(16);
    Eigen::VectorXd evals;
    Eigen::MatrixXd evecs;
    Eigen::MatrixXd L;
    Eigen::MatrixXd C;
    EXPECT_FALSE(lib.allEigenpairs(sym, evals, evecs));
    EXPECT_FALSE(lib.allEigenvalues(sym, evals));
    EXPECT_FALSE(lib.choleskyLower(sym, L));
    EXPECT_FALSE(lib.syrkAAt(sym, C));
    EXPECT_EQ(lib.peakScratchBytes(), 0u);
}

TEST(CusolverEighTest, MatchesEigenReference)
{
    gpr::linalg::CusolverEighLib::setVerbose(true);
    auto& lib = gpr::linalg::CusolverEighLib::instance();
    if (!lib.available()) {
        GTEST_SKIP() << "no CUDA device; GPU eigensolve not exercisable here";
    }
    // Only sizes at or above the GPU dispatch floor reach
    // the device path; below it allEigenpairs correctly returns false so the
    // caller routes to CPU, which is the intended contract, not a failure.
    for (int n: {128, 256}) {
        const Eigen::MatrixXd sym = makeSymFixture(n);
        Eigen::VectorXd evals;
        Eigen::MatrixXd evecs;
        ASSERT_TRUE(lib.allEigenpairs(sym, evals, evecs))
            << "matrix size " << n;
        expectMatchesReference(sym, evals, evecs, 1e-9);

        // Eigenvalues-only mode must agree with full eigenpairs.
        Eigen::VectorXd evals_only;
        ASSERT_TRUE(lib.allEigenvalues(sym, evals_only))
            << "eigenvalues-only size " << n;
        ASSERT_EQ(evals_only.size(), evals.size());
        for (Eigen::Index i = 0; i < evals.size(); ++i)
            EXPECT_NEAR(evals_only(i), evals(i), 1e-9) << "eigenvalue " << i;

        // Dense Cholesky lower factor must agree with Eigen::LLT.
        Eigen::MatrixXd L;
        ASSERT_TRUE(lib.choleskyLower(sym, L)) << "cholesky size " << n;
        Eigen::LLT<Eigen::MatrixXd> llt_ref(sym);
        ASSERT_EQ(llt_ref.info(), Eigen::Success);
        const Eigen::MatrixXd L_ref = llt_ref.matrixL();
        EXPECT_LT((L - L_ref).norm(), 1e-10 * std::max(1.0, L_ref.norm()));
        EXPECT_LT((L * L.transpose() - sym).norm(),
                  1e-10 * std::max(1.0, sym.norm()));

        // Symmetric rank-k product C = A A^T (square).
        Eigen::MatrixXd C;
        ASSERT_TRUE(lib.syrkAAt(sym, C)) << "syrk square size " << n;
        const Eigen::MatrixXd C_ref = sym * sym.transpose();
        EXPECT_LT((C - C_ref).norm(), 1e-10 * std::max(1.0, C_ref.norm()));
    }

    // Rectangular n x k (n != k) syrkAAt: below dispatch floor returns false;
    // at or above the product threshold run on GPU and match A * A^T.
    {
        const Eigen::MatrixXd full = makeSymFixture(256);
        const Eigen::MatrixXd rect_small = full.topLeftCorner(128, 64);
        Eigen::MatrixXd C_small;
        EXPECT_FALSE(lib.syrkAAt(rect_small, C_small));

        const Eigen::MatrixXd rect = full.leftCols(128);
        Eigen::MatrixXd C_rect;
        ASSERT_TRUE(lib.syrkAAt(rect, C_rect)) << "syrk rect 256x128";
        const Eigen::MatrixXd C_rect_ref = rect * rect.transpose();
        EXPECT_LT((C_rect - C_rect_ref).norm(),
                  1e-10 * std::max(1.0, C_rect_ref.norm()));
    }
    EXPECT_GT(lib.peakScratchBytes(), 0u);

    // Non-SPD matrix must cleanly return false from choleskyLower.
    Eigen::MatrixXd indef = -Eigen::MatrixXd::Identity(128, 128);
    Eigen::MatrixXd L_bad;
    EXPECT_FALSE(lib.choleskyLower(indef, L_bad));
}

}  // namespace
