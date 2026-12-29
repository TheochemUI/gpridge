// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <optional>

#include "../../../gpr/capi/gpridge_c.h"
#include "../../../gpr/linalg/Backend.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../../../gpr/linalg/DistributedState.h"
#include "../../../gpr/linalg/MpiStart.h"
#include "../../support/MappedFiles.h"
#endif

namespace {

// Known 3x3 SPD matrix: C = {{4,2,1},{2,5,3},{1,3,6}}
gpr::EigenMatrix make_spd_3x3()
{
    gpr::EigenMatrix C(3, 3);
    C << 4, 2, 1, 2, 5, 3, 1, 3, 6;
    return C;
}

// Materialise a dense lower-triangular factor that is API-equivalent
// across backends. The Eigen backend writes L directly during cholesky();
// the ScaLAPACK backend keeps L distributed to avoid a per-factorization
// bandwidth hub. On the latter we gather the cached L on rank 0 and zero the
// strict upper triangle so the pdpotrf_ scratch on the upper half does not
// pollute downstream identity checks.
gpr::EigenMatrix dense_L_for_test(const gpr::EigenMatrix& L_from_cholesky)
{
#ifdef GPR_LINALG_SCALAPACK
    auto& st = gpr::linalg::DistributedState::instance();
    if (!st.has_cached_L()) return L_from_cholesky;
    const int n = st.cached_n();
    gpr::EigenMatrix L_dense = st.gather(st.cached_L(), st.cached_L_desc(), n,
                                         n, /*broadcast_result=*/true);
    if (L_dense.rows() == n && L_dense.cols() == n) {
        for (int j = 1; j < n; ++j)
            for (int i = 0; i < j; ++i)
                L_dense(i, j) = 0.0;
    }
    return L_dense;
#else
    return L_from_cholesky;
#endif
}

}  // namespace

#ifdef GPR_LINALG_SCALAPACK
// The library starts MPI for a caller that has not. Without a launcher there
// is no peer, and a shared segment would stay in /dev/shm after the process.
TEST(EigenBackendTest, TheLibraryStartsMpiWithoutASharedSegment)
{
    gpr::linalg::DistributedState::instance().initialize();
    if (!gpr::linalg::startsAlone() || std::getenv("OMPI_MCA_btl") != nullptr)
        return;
    const std::optional<bool> mapped = gpr_test::mapsFile("sm_segment");
    if (!mapped) GTEST_SKIP() << "this system has no /proc/self/maps";
    EXPECT_FALSE(*mapped);
}
#endif

TEST(EigenBackendTest, CholeskyPD)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;

    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

    // Verify L * L^T = C against the dense factor (gathered from the
    // ScaLAPACK cache when the SCALAPACK backend is active; identity on
    // the Eigen backend).
    const gpr::EigenMatrix L_dense = dense_L_for_test(L);
    gpr::EigenMatrix reconstructed = L_dense * L_dense.transpose();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            EXPECT_NEAR(reconstructed(i, j), C(i, j), 1e-12);
        }
    }
}

TEST(EigenBackendTest, BackendNameMatchesCompileBackend)
{
#ifdef GPR_LINALG_SLATE
    EXPECT_STREQ(gpr_backend_name(), "slate");
    EXPECT_EQ(gpr_backend_requires_mpi(), 1);
#elif defined(GPR_LINALG_SCALAPACK)
    EXPECT_STREQ(gpr_backend_name(), "scalapack");
    EXPECT_EQ(gpr_backend_requires_mpi(), 1);
#elif defined(GPR_LINALG_KOKKOS)
    EXPECT_STREQ(gpr_backend_name(), "kokkos");
    EXPECT_EQ(gpr_backend_requires_mpi(), 0);
#elif defined(GPR_LINALG_CUSOLVER)
    EXPECT_STREQ(gpr_backend_name(), "cusolver");
    EXPECT_EQ(gpr_backend_requires_mpi(), 0);
#elif defined(GPR_LINALG_CHOLMOD)
    EXPECT_STREQ(gpr_backend_name(), "cholmod");
    EXPECT_EQ(gpr_backend_requires_mpi(), 0);
#elif defined(GPR_LINALG_STDPAR)
    EXPECT_STREQ(gpr_backend_name(), "stdpar");
    EXPECT_EQ(gpr_backend_requires_mpi(), 0);
#else
    EXPECT_STREQ(gpr_backend_name(), "eigen");
    EXPECT_EQ(gpr_backend_requires_mpi(), 0);
#endif
}

TEST(EigenBackendTest, CholeskyReadsTheSelectedLowerTriangle)
{
    const gpr::EigenMatrix expected = make_spd_3x3();
    gpr::EigenMatrix input = expected;
    input(0, 1) = 40.0;
    input(0, 2) = -30.0;
    input(1, 2) = 20.0;
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(input, factor));
    const gpr::EigenMatrix lower = dense_L_for_test(factor);
    EXPECT_LT((lower * lower.transpose() - expected).norm(), 1e-11);
}

TEST(EigenBackendTest, CholeskyNonPD)
{
    gpr::EigenMatrix M(2, 2);
    M << 1, 0, 0, -1;

    gpr::EigenMatrix L;
    EXPECT_FALSE(gpr::linalg::cholesky(M, L));
}

TEST(EigenBackendTest, ExplicitFactorSurvivesOtherSameSizeFactorizations)
{
    const gpr::EigenMatrix covariance = make_spd_3x3();
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    gpr::EigenMatrix lower = dense_L_for_test(factor);
    gpr::EigenMatrix other = covariance;
    other.diagonal().array() += 3.0;
    const auto replace_cached_factor = [&] {
        gpr::EigenMatrix temporary;
        ASSERT_TRUE(gpr::linalg::cholesky(other, temporary));
#ifdef GPR_LINALG_SCALAPACK
        gpr::linalg::cache_cholesky_inverse(temporary);
#endif
    };
    Eigen::Vector3d b(1.0, -2.0, 0.5);
    gpr::EigenMatrix rhs(3, 2);
    rhs << 1.0, -1.0, 0.5, 2.0, 3.0, 0.25;

    replace_cached_factor();
    EXPECT_LT((lower * gpr::linalg::forward_solve(lower, b) - b).norm(), 1e-12);
    replace_cached_factor();
    EXPECT_LT(
        (lower.transpose() * gpr::linalg::back_solve(lower, b) - b).norm(),
        1e-12);
    replace_cached_factor();
    EXPECT_LT((lower * gpr::linalg::forward_solve_mat(lower, rhs) - rhs).norm(),
              1e-12);
    replace_cached_factor();
    EXPECT_LT(
        (lower.transpose() * gpr::linalg::back_solve_mat(lower, rhs) - rhs)
            .norm(),
        1e-12);
    replace_cached_factor();
    EXPECT_LT((covariance * gpr::linalg::cholesky_inverse(lower) -
               gpr::EigenMatrix::Identity(3, 3))
                  .norm(),
              1e-12);

    lower *= 2.0;
    EXPECT_LT((lower * gpr::linalg::forward_solve(lower, b) - b).norm(), 1e-12);
}

TEST(EigenBackendTest, ForwardSolve)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    const gpr::EigenMatrix L_dense = dense_L_for_test(L);

    Eigen::VectorXd b(3);
    b << 1, 2, 3;

    Eigen::VectorXd x = gpr::linalg::forward_solve(L, b);

    // Verify L * x = b (using the dense factor)
    Eigen::VectorXd Lx = L_dense * x;
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(Lx(i), b(i), 1e-12);
    }
}

TEST(EigenBackendTest, BackSolve)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    const gpr::EigenMatrix L_dense = dense_L_for_test(L);

    Eigen::VectorXd b(3);
    b << 1, 2, 3;

    Eigen::VectorXd x = gpr::linalg::back_solve(L, b);

    // Verify L^T * x = b (using the dense factor)
    Eigen::VectorXd LTx = L_dense.transpose() * x;
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(LTx(i), b(i), 1e-12);
    }
}

TEST(EigenBackendTest, ForwardSolveMat)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    const gpr::EigenMatrix L_dense = dense_L_for_test(L);

    gpr::EigenMatrix B(3, 2);
    B << 1, 4, 2, 5, 3, 6;

    gpr::EigenMatrix X = gpr::linalg::forward_solve_mat(L, B);

    // Verify L * X = B (using the dense factor)
    gpr::EigenMatrix LX = L_dense * X;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 2; ++j) {
            EXPECT_NEAR(LX(i, j), B(i, j), 1e-12);
        }
    }
}

TEST(EigenBackendTest, ForwardSolveMatColumnSquaredNorm)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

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

TEST(EigenBackendTest, CholeskyInverse)
{
    gpr::EigenMatrix C = make_spd_3x3();
    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));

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

TEST(EigenBackendTest, RankLocalDenseFactorTraceUsesEigen)
{
    // The SVGD particle gradient holds a dense LLT on this rank.
    // With EIGEN_USE_BLAS, trace_solve_product uses two rank-local
    // dtrsm calls. The default build solves with Eigen's triangular
    // view, and that path is the reference. dense_factor_inverse_trace
    // solves with Eigen. Under ScaLAPACK the backend solve scatters
    // the factor into the distributed cache, so this rank keeps the
    // factor.
    const gpr::EigenMatrix covariance = make_spd_3x3();
    const Eigen::LLT<gpr::EigenMatrix> factor(covariance);
    ASSERT_EQ(factor.info(), Eigen::Success);
    const gpr::EigenMatrix lower = factor.matrixL();
    ASSERT_GT(lower.size(), 0);
    gpr::EigenMatrix derivative(3, 3);
    derivative << 0.4, 0.1, 0.0, 0.1, -0.2, 0.05, 0.0, 0.05, 0.3;

    const double traced = gpr::linalg::trace_solve_product(lower, derivative);
    const double reference = (covariance.inverse() * derivative).trace();
    EXPECT_NEAR(traced, reference, 1e-10);

    const double inverse_trace = gpr::linalg::dense_factor_inverse_trace(lower);
    EXPECT_NEAR(inverse_trace, covariance.inverse().trace(), 1e-10);
    const gpr::EigenMatrix identity = gpr::EigenMatrix::Identity(3, 3);
    EXPECT_DOUBLE_EQ(
        inverse_trace,
        lower.triangularView<Eigen::Lower>().solve(identity).squaredNorm());

    const gpr::EigenMatrix dense_inv = gpr::linalg::dense_factor_inverse(lower);
    ASSERT_EQ(dense_inv.rows(), 3);
    ASSERT_EQ(dense_inv.cols(), 3);
    EXPECT_NEAR((dense_inv * covariance - identity).norm(), 0.0, 1e-12);
    EXPECT_NEAR(dense_inv.cwiseProduct(derivative).sum(), traced, 1e-12);
    EXPECT_NEAR(dense_inv.trace(), inverse_trace, 1e-12);
}

TEST(EigenBackendTest, TraceProduct)
{
    gpr::EigenMatrix A(2, 2);
    A << 1, 2, 3, 4;

    gpr::EigenMatrix B(2, 2);
    B << 5, 6, 7, 8;

    // sum(A .* B) = 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
    EXPECT_DOUBLE_EQ(gpr::linalg::trace_product(A, B), 70.0);
}

TEST(EigenBackendTest, SquaredNormRetainsSubnormalProducts)
{
    const auto L = gpr::EigenMatrix::Identity(3, 3).eval();
    gpr::EigenMatrix rhs(3, 3);
    // Each square is a quarter of the smallest subnormal. The three
    // columns lie below, at and above the first rounding midpoint.
    rhs << 0x1p-538, 0x1p-538, 0x1p-538, 0.0, 0x1p-538, -0x1p-538, 0.0, 0.0,
        0x1p-538;
    const auto values =
        gpr::linalg::forward_solve_mat_colwise_squared_norm(L, rhs);
    ASSERT_EQ(values.size(), 3);
    EXPECT_EQ(values(0), 0.0);
    EXPECT_EQ(values(1), 0.0);
    EXPECT_EQ(values(2), 0x1p-1074);
}

TEST(EigenBackendTest, DiagonalLogsCancelWithoutLosingASmallPivotChange)
{
    gpr::EigenMatrix L = gpr::EigenMatrix::Zero(3, 3);
    L.diagonal() << 0x1p500, 0x1.0000000000001p0, 0x1p-500;
    // log(1 + 2^-52) rounds to the binary64 predecessor of 2^-52.
    for (int i = 0; i < L.rows(); ++i) {
        EXPECT_EQ(gpr::linalg::log_det_cholesky(L), 0x1.fffffffffffffp-53);
        std::swap(L(0, 0), L(1, 1));
        std::swap(L(1, 1), L(2, 2));
    }
}

TEST(EigenBackendTest, LogDetCholesky)
{
    gpr::EigenMatrix L = gpr::EigenMatrix::Zero(3, 3);
    L(0, 0) = 2.0;
    L(1, 1) = 3.0;
    L(2, 2) = 5.0;

    // sum(ln(diag)) = ln(2) + ln(3) + ln(5)
    double expected = std::log(2.0) + std::log(3.0) + std::log(5.0);
    EXPECT_NEAR(gpr::linalg::log_det_cholesky(L), expected, 1e-15);
}

TEST(EigenBackendTest, NoncommutingFactorsRemainIndependentAcrossNestedSolves)
{
    gpr::EigenMatrix expected_a = gpr::EigenMatrix::Zero(3, 3);
    expected_a << 2.0, 0.0, 0.0, 1.0, 2.0, 0.0, -1.0, 0.5, 4.0;
    gpr::EigenMatrix expected_b = gpr::EigenMatrix::Zero(3, 3);
    expected_b << 1.0, 0.0, 0.0, 2.0, 4.0, 0.0, 0.5, -1.0, 2.0;
    const gpr::EigenMatrix covariance_a = expected_a * expected_a.transpose();
    const gpr::EigenMatrix covariance_b = expected_b * expected_b.transpose();
    ASSERT_GT(
        (covariance_a * covariance_b - covariance_b * covariance_a).norm(),
        1.0);

    gpr::EigenMatrix result;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance_a, result));
    const gpr::EigenMatrix lower_a = dense_L_for_test(result);
    EXPECT_EQ((lower_a - expected_a).squaredNorm(), 0.0);
    EXPECT_EQ((lower_a * lower_a.transpose() - covariance_a).squaredNorm(),
              0.0);
    const Eigen::Vector3d rhs(1.0, -2.0, 0.5);
    const gpr::EigenMatrix matrix_rhs = gpr::EigenMatrix::Identity(3, 3);
    const auto check_factor = [&](const gpr::EigenMatrix& lower,
                                  const gpr::EigenMatrix& covariance) {
        EXPECT_LT((lower * gpr::linalg::forward_solve(lower, rhs) - rhs).norm(),
                  1e-12);
        EXPECT_LT(
            (lower.transpose() * gpr::linalg::back_solve(lower, rhs) - rhs)
                .norm(),
            1e-12);
        EXPECT_LT((lower * gpr::linalg::forward_solve_mat(lower, matrix_rhs) -
                   matrix_rhs)
                      .norm(),
                  1e-12);
        EXPECT_LT((lower.transpose() *
                       gpr::linalg::back_solve_mat(lower, matrix_rhs) -
                   matrix_rhs)
                      .norm(),
                  1e-12);
        EXPECT_LT(
            (covariance * gpr::linalg::cholesky_inverse(lower) - matrix_rhs)
                .norm(),
            1e-12);
    };
    {
        gpr::EigenMatrix nested;
        ASSERT_TRUE(gpr::linalg::cholesky(covariance_b, nested));
        const gpr::EigenMatrix lower_b = dense_L_for_test(nested);
        EXPECT_EQ((lower_b - expected_b).squaredNorm(), 0.0);
        EXPECT_EQ((lower_b * lower_b.transpose() - covariance_b).squaredNorm(),
                  0.0);
        for (int repetition = 0; repetition < 3; ++repetition) {
            check_factor(lower_a, covariance_a);
            check_factor(lower_b, covariance_b);
        }
        EXPECT_DOUBLE_EQ(gpr::linalg::trace_product(covariance_a, covariance_b),
                         covariance_a.cwiseProduct(covariance_b).sum());
    }
    check_factor(lower_a, covariance_a);
    EXPECT_NEAR(gpr::linalg::log_det_cholesky(lower_a), std::log(16.0), 1e-15);
}

TEST(EigenBackendTest, OneFactorHandlesNarrowAndWideSolves)
{
    // Distinct exact pivots reveal orientation, stale factors and stale RHS.
    constexpr int n = 128;
    gpr::EigenMatrix covariance = gpr::EigenMatrix::Identity(n, n);
    covariance(0, 0) = 4.0;
    covariance(1, 0) = covariance(0, 1) = 2.0;
    covariance(1, 1) = 5.0;
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    const gpr::EigenMatrix lower = dense_L_for_test(factor);
    for (int columns: {4, n, 1}) {
        const gpr::EigenMatrix rhs = gpr::EigenMatrix::NullaryExpr(
            n, columns, [](Eigen::Index row, Eigen::Index col) {
                return static_cast<double>(row - 3 * col + 1);
            });
        const auto y = gpr::linalg::forward_solve_mat(lower, rhs);
        const auto x = gpr::linalg::back_solve_mat(lower, y);
        EXPECT_EQ((lower * y - rhs).squaredNorm(), 0.0);
        EXPECT_EQ((covariance * x - rhs).squaredNorm(), 0.0);
    }
}

TEST(EigenBackendTest, FailedFactorizationPreservesSuppliedOutput)
{
    gpr::EigenMatrix output = gpr::EigenMatrix::Constant(3, 2, 17.0);
    const gpr::EigenMatrix saved = output;
    gpr::EigenMatrix indefinite(2, 2);
    indefinite << 1.0, 2.0, 2.0, 1.0;
    EXPECT_FALSE(gpr::linalg::cholesky(indefinite, output));
    ASSERT_EQ(output.rows(), saved.rows());
    ASSERT_EQ(output.cols(), saved.cols());
    EXPECT_EQ((output - saved).squaredNorm(), 0.0);
}
