// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/linalg/Backend.h"

namespace {

// Known 3x3 SPD matrix: C = {{4,2,1},{2,5,3},{1,3,6}}
gpr::EigenMatrix make_spd_3x3()
{
    gpr::EigenMatrix C(3, 3);
    C << 4, 2, 1, 2, 5, 3, 1, 3, 6;
    return C;
}

#ifdef GPR_LINALG_SCALAPACK
gpr::EigenMatrix gather_cached_L_root()
{
    auto& st = gpr::linalg::ScalapackState::instance();
    gpr::EigenMatrix L = st.gather(st.cached_L(), st.cached_L_desc(),
                                   st.cached_n(), st.cached_n(), false);
    if (L.size() != 0) {
        for (int j = 1; j < L.cols(); ++j)
            for (int i = 0; i < j; ++i)
                L(i, j) = 0.0;
    }
    return L;
}
#endif

}  // namespace

TEST(ScalapackBackendTest, CholeskyPD)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;

    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L_root();
    if (L.size() == 0) GTEST_SKIP() << "Root-only dense verification";
#endif

    // Verify L * L^T = C
    gpr::EigenMatrix reconstructed = L * L.transpose();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(reconstructed(i, j), C(i, j), 1e-12);
        }
    }
}

TEST(ScalapackBackendTest, CholeskyNonPD)
{
    gpr::EigenMatrix M(2, 2);
    M << 1, 0, 0, -1;

    gpr::EigenMatrix L;
    EXPECT_FALSE(gpr::linalg::cholesky(M, L));
}

TEST(ScalapackBackendTest, ForwardSolve)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L_root();
    if (L.size() == 0) GTEST_SKIP() << "Root-only dense verification";
#endif

    Eigen::VectorXd b(3);
    b << 1, 2, 3;

    Eigen::VectorXd x = gpr::linalg::forward_solve(L, b);

    // Verify L * x = b
    Eigen::VectorXd Lx = L * x;
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(Lx(i), b(i), 1e-12);
    }
}

TEST(ScalapackBackendTest, BackSolve)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L_root();
    if (L.size() == 0) GTEST_SKIP() << "Root-only dense verification";
#endif

    Eigen::VectorXd b(3);
    b << 1, 2, 3;

    Eigen::VectorXd x = gpr::linalg::back_solve(L, b);

    // Verify L^T * x = b
    Eigen::VectorXd LTx = L.transpose() * x;
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(LTx(i), b(i), 1e-12);
    }
}

TEST(ScalapackBackendTest, ForwardSolveMat)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L_root();
    if (L.size() == 0) GTEST_SKIP() << "Root-only dense verification";
#endif

    gpr::EigenMatrix B(3, 2);
    B << 1, 4, 2, 5, 3, 6;

    gpr::EigenMatrix X = gpr::linalg::forward_solve_mat(L, B);

    // Verify L * X = B
    gpr::EigenMatrix LX = L * X;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            EXPECT_NEAR(LX(i, j), B(i, j), 1e-12);
        }
    }
}

TEST(ScalapackBackendTest, ForwardSolveMatColumnSquaredNorm)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L_root();
    if (L.size() == 0) GTEST_SKIP() << "Root-only dense verification";
#endif

    gpr::EigenMatrix B(3, 2);
    B << 1, 4, 2, 5, 3, 6;

    const gpr::EigenMatrix X = gpr::linalg::forward_solve_mat(L, B);
    const Eigen::VectorXd expected = X.colwise().squaredNorm().transpose();
    const Eigen::VectorXd actual =
        gpr::linalg::forward_solve_mat_colwise_squared_norm(L, B);

    ASSERT_EQ(actual.size(), expected.size());
    for (int i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual(i), expected(i), 1e-12);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, ForwardSolveMatColumnSquaredNormDistributedBuffer)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

    gpr::EigenMatrix L_dense = gather_cached_L_root();
    if (L_dense.size() == 0) GTEST_SKIP() << "Root-only dense verification";

    gpr::EigenMatrix B(3, 2);
    B << 1, 4, 2, 5, 3, 6;

    auto& st = gpr::linalg::ScalapackState::instance();
    int desc_b[9];
    std::vector<double> b_buf = st.scatter(B, 3, 2, desc_b);

    const gpr::EigenMatrix X_dense =
        L_dense.triangularView<Eigen::Lower>().solve(B);
    const Eigen::VectorXd expected =
        X_dense.colwise().squaredNorm().transpose();
    const Eigen::VectorXd actual =
        gpr::linalg::forward_solve_mat_colwise_squared_norm_distributed(
            L, std::move(b_buf), desc_b, 3, 2);

    ASSERT_EQ(actual.size(), expected.size());
    for (int i = 0; i < actual.size(); ++i)
        EXPECT_NEAR(actual(i), expected(i), 1e-12);
}
#endif

TEST(ScalapackBackendTest, CholeskyInverse)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L_root();
    if (L.size() == 0) GTEST_SKIP() << "Root-only dense verification";
#endif

    gpr::EigenMatrix Cinv = gpr::linalg::cholesky_inverse(L);

    // Verify Cinv * C = I
    gpr::EigenMatrix I = Cinv * C;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double expected = (i == j) ? 1.0 : 0.0;
            EXPECT_NEAR(I(i, j), expected, 1e-12);
        }
    }
}

TEST(ScalapackBackendTest, TraceProduct)
{
    gpr::EigenMatrix A(2, 2);
    A << 1, 2, 3, 4;

    gpr::EigenMatrix B(2, 2);
    B << 5, 6, 7, 8;

    // sum(A .* B) = 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
    EXPECT_DOUBLE_EQ(gpr::linalg::trace_product(A, B), 70.0);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, DefaultGridUsesSquareFactorization)
{
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(1, 4), 1);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(2, 4), 1);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(4, 4), 2);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(8, 4), 2);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(12, 4), 3);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(16, 4), 4);
}

TEST(ScalapackBackendTest, InitializeCanReconfigureBlockSize)
{
    auto& st = gpr::linalg::ScalapackState::instance();
    st.initialize();

    const int initial_block = st.block_size();
    const int requested_block = (initial_block == 7) ? 8 : 7;

    st.initialize(requested_block);
    EXPECT_EQ(st.block_size(), requested_block);

    st.initialize(initial_block);
    EXPECT_EQ(st.block_size(), initial_block);
}

TEST(ScalapackBackendTest, ConfigureOverridesCallSiteBlockSize)
{
    auto& st = gpr::linalg::ScalapackState::instance();
    st.configure(11, 0);
    st.initialize(7);
    EXPECT_EQ(st.block_size(), 11);

    st.configure(0, 0);
    st.initialize(7);
    EXPECT_EQ(st.block_size(), 7);
}
#endif

TEST(ScalapackBackendTest, TraceCholeskySolveMatchesDenseInverse)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
#ifdef GPR_LINALG_SCALAPACK
    L = gather_cached_L_root();
    if (L.size() == 0) GTEST_SKIP() << "Root-only dense verification";
#endif

    gpr::EigenMatrix B(3, 3);
    B << 2, 1, 0, 1, 3, 1, 0, 1, 4;

    const gpr::EigenMatrix Cinv = C.inverse();
    const double dense_trace = (Cinv * B).trace();
    const double solve_trace =
        gpr::linalg::trace_cholesky_solve_scalapack(L, B);

    EXPECT_NEAR(solve_trace, dense_trace, 1e-12);
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, CachedInverseSymmetricTraceMatchesSolveTrace)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

    gpr::EigenMatrix B(3, 3);
    B << 2, 1, 0, 1, 3, 1, 0, 1, 4;

    auto& st = gpr::linalg::ScalapackState::instance();
    int desc_b[9];
    std::vector<double> b_buf = st.scatter(B, 3, 3, desc_b);

    const double solve_trace =
        gpr::linalg::trace_cholesky_solve_scalapack_distributed(
            L, b_buf.data(), desc_b, 3, 3);

    gpr::linalg::cache_cholesky_inverse(L);
    const double cached_inverse_trace =
        gpr::linalg::trace_cached_inverse_times_symmetric_distributed(
            b_buf.data(), desc_b, 3);

    EXPECT_NEAR(cached_inverse_trace, solve_trace,
                1e-12 * std::max(1.0, std::fabs(solve_trace)));
}
#endif

TEST(ScalapackBackendTest, LogDetCholesky)
{
#ifdef GPR_LINALG_SCALAPACK
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    gpr::EigenMatrix L_dense = gather_cached_L_root();
    if (L_dense.size() == 0) GTEST_SKIP() << "Root-only dense verification";
    double expected = 0.0;
    for (int i = 0; i < L_dense.rows(); ++i)
        expected += std::log(L_dense(i, i));
    EXPECT_NEAR(gpr::linalg::log_det_cholesky(L), expected, 1e-12);
#endif
#ifndef GPR_LINALG_SCALAPACK
    gpr::EigenMatrix L = gpr::EigenMatrix::Zero(3, 3);
    L(0, 0) = 2.0;
    L(1, 1) = 3.0;
    L(2, 2) = 5.0;

    // sum(ln(diag)) = ln(2) + ln(3) + ln(5)
    double expected = std::log(2.0) + std::log(3.0) + std::log(5.0);
    EXPECT_NEAR(gpr::linalg::log_det_cholesky(L), expected, 1e-15);
#endif
}

#ifdef GPR_LINALG_SCALAPACK
TEST(ScalapackBackendTest, RecommendedBlockSizeIsStableAcrossRanks)
{
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_block_size(7, 1), 7);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_block_size(7, 2), 7);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_block_size(7, 8), 7);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_block_size(7, 16), 7);
}

TEST(ScalapackBackendTest, RecommendedProcessGridStaysCloseToSquare)
{
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(2, 7), 1);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(4, 7), 2);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(8, 7), 2);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(16, 14), 4);
    EXPECT_EQ(gpr::linalg::ScalapackState::recommended_nprow(16, 129), 4);
}
#endif

#ifdef GPR_LINALG_SCALAPACK
#include <Eigen/SVD>
// Distributed thin SVD (pdgesvd) must reproduce the serial Eigen SVD: same
// singular values and a reconstruction U S V^T == A. Runs at np=1 and np=4
// (the harness wires both); the result is gathered to replicated, so every rank
// asserts the same. This is the HS-SVD strong-scaling kernel (#89).
TEST(ScalapackBackendTest, DistributedThinSvdMatchesSerial)
{
    const int m = 12, n = 30;  // short-fat design (nobs x N modes)
    gpr::EigenMatrix A(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = std::sin(0.3 * i + 1) * std::cos(0.2 * j + 0.5) +
                      0.01 * (i - j);

    gpr::EigenMatrix U, V;
    Eigen::VectorXd S;
    ASSERT_TRUE(gpr::linalg::distributed_thin_svd(A, U, S, V));

    Eigen::BDCSVD<gpr::EigenMatrix> ref(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int k = std::min(m, n);
    ASSERT_EQ(S.size(), k);
    // Singular values match (descending order, both libraries).
    for (int i = 0; i < k; ++i)
        EXPECT_NEAR(S(i), ref.singularValues()(i), 1e-10);
    // Reconstruction U S V^T == A (sign-robust: tests the product, not factors).
    const gpr::EigenMatrix rec = U * S.asDiagonal() * V.transpose();
    EXPECT_LT((rec - A).norm() / A.norm(), 1e-10);
    // Left factor orthonormal (cond(Psi)=1, the HS-SVD invariant).
    const gpr::EigenMatrix UtU = U.transpose() * U;
    EXPECT_LT((UtU - gpr::EigenMatrix::Identity(k, k)).norm(), 1e-10);
}

// Mode-distributed thin SVD (#89 strong-scaling entry): each rank passes ONLY
// the contiguous column block it owns (col_block_range) -- the full m x n design
// is never formed on one rank -- and the Cpdgemr2d redistribution + pdgesvd must
// reproduce the serial Eigen SVD identically. At np=1 one rank owns all columns
// (degenerate-but-valid); at np=4 the four ranks own disjoint contiguous mode
// blocks.
TEST(ScalapackBackendTest, DistributedThinSvdColblockMatchesSerial)
{
    const int m = 12, n = 30;  // short-fat design (nobs x N modes)
    auto column = [](int i, int j) {
        return std::sin(0.3 * i + 1) * std::cos(0.2 * j + 0.5) +
               0.01 * (i - j);
    };

    auto& st = gpr::linalg::ScalapackState::instance();
    st.initialize();
    int start = 0, count = 0;
    st.col_block_range(n, start, count);

    // This rank builds ONLY its contiguous column slice [start, start+count).
    gpr::EigenMatrix A_local(m, count);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < count; ++j)
            A_local(i, j) = column(i, start + j);

    gpr::EigenMatrix U, V;
    Eigen::VectorXd S;
    ASSERT_TRUE(
        gpr::linalg::distributed_thin_svd_colblock(A_local, m, n, U, S, V));

    // Reference: full design assembled serially, Eigen SVD.
    gpr::EigenMatrix A(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) A(i, j) = column(i, j);
    Eigen::BDCSVD<gpr::EigenMatrix> ref(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const int k = std::min(m, n);
    ASSERT_EQ(S.size(), k);
    for (int i = 0; i < k; ++i)
        EXPECT_NEAR(S(i), ref.singularValues()(i), 1e-10);
    const gpr::EigenMatrix rec = U * S.asDiagonal() * V.transpose();
    EXPECT_LT((rec - A).norm() / A.norm(), 1e-10);
    const gpr::EigenMatrix UtU = U.transpose() * U;
    EXPECT_LT((UtU - gpr::EigenMatrix::Identity(k, k)).norm(), 1e-10);
}
#endif
