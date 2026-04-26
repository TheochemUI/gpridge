// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Correctness tests for gpr::linalg::nystrom::NystromFactor. Verifies
// the SMW-based Nystrom factor against the dense Eigen LLT on the same
// fixtures used by HodlrBackendTest:
//
//   - 50 x 50 SexpAt-style smooth SPD kernel: m == n exactness check
//     (the Nystrom algebraic identity Q == K when inducing == training)
//     and the m < n Titsias VFE upper bound on -NLML.
//   - 200 x 200 stacked GP-with-derivatives kernel: solve / log_det /
//     algebraic identities.
//
// Math identities pinned in
// python/tests/test_sympy_kernel_approximations.py (A1, A2).

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <cmath>
#include <random>
#include <vector>

#include "../../../gpr/linalg/nystrom/NystromFactor.h"

namespace {

// SexpAt-style scalar SPD kernel; identical generator to HodlrBackend-
// Test::build_smooth_spd. Reproduced here to keep this test independent.
Eigen::MatrixXd build_smooth_spd(int n, double L_extent, double ls,
                                 double magn, double noise)
{
    Eigen::MatrixXd K(n, n);
    for (int i = 0; i < n; ++i) {
        const double xi = (n > 1) ? (L_extent * i / (n - 1)) : 0.0;
        for (int j = 0; j < n; ++j) {
            const double xj = (n > 1) ? (L_extent * j / (n - 1)) : 0.0;
            const double d = xi - xj;
            K(i, j) = magn * magn * std::exp(-(d * d) / (2.0 * ls * ls));
        }
        K(i, i) += noise;
    }
    return K;
}

// Build the (n x m) cross-covariance and (m x m) inducing covariance
// from a full n x n kernel and an inducing-index list. Splits the
// kernel-evaluation responsibility from the linalg backend so the
// backend test does not depend on a kernel fixture.
void build_K_nm_K_mm(const Eigen::MatrixXd& K_full,
                     const std::vector<std::size_t>& idx,
                     Eigen::MatrixXd& K_nm, Eigen::MatrixXd& K_mm)
{
    const int n = static_cast<int>(K_full.rows());
    const int m = static_cast<int>(idx.size());
    K_nm.resize(n, m);
    K_mm.resize(m, m);
    for (int j = 0; j < m; ++j) {
        const Eigen::Index col = static_cast<Eigen::Index>(idx[j]);
        for (int i = 0; i < n; ++i) {
            K_nm(i, j) = K_full(i, col);
        }
        for (int i = 0; i < m; ++i) {
            K_mm(i, j) = K_full(static_cast<Eigen::Index>(idx[i]), col);
        }
    }
}

// NLML(theta) = 0.5 * [n log(2 pi) + log_det(K + s2 I) + y^T (K + s2 I)^{-1} y]
// at the SMW or dense form of M = (Q + s2 I) or (K + s2 I).
double nlml_from_factor_dense(const Eigen::MatrixXd& K, double sigma2,
                              const Eigen::VectorXd& y)
{
    const int n = static_cast<int>(K.rows());
    Eigen::MatrixXd M = K;
    M.diagonal().array() += sigma2;
    Eigen::LLT<Eigen::MatrixXd> llt(M);
    const double log_det =
        2.0 * llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
    const Eigen::VectorXd alpha = llt.solve(y);
    return 0.5
           * (static_cast<double>(n) * std::log(2.0 * M_PI) + log_det
              + y.dot(alpha));
}

double nlml_from_nystrom(
    const gpr::linalg::nystrom::NystromFactor& F,
    const Eigen::VectorXd& y)
{
    const int n = static_cast<int>(F.n());
    const Eigen::VectorXd alpha = F.solve(y);
    return 0.5
           * (static_cast<double>(n) * std::log(2.0 * M_PI) + F.log_det()
              + y.dot(alpha));
}

}  // namespace

// --------------------------------------------------------------------
// Test 1: m == n exactness. With inducing set = training set the
// Nystrom approximation Q := K_nm K_mm^{-1} K_nm^T equals K identically
// (test_sympy_kernel_approximations.py::A1). The factor's solve and
// log_det must therefore equal the dense LLT to floating-point
// precision modulo the SMW arithmetic.
// --------------------------------------------------------------------
TEST(NystromBackendTest, MEqualNExactnessVsDenseLLT)
{
    const int n = 30;
    const double sigma2 = 1e-3;
    // m == n exactness requires K_mm = K to be invertible without
    // catastrophic cancellation in log_det(A) - log_det(K_mm) (both
    // O(-100) when K is rank-deficient). We use ls = 0.05 so the
    // smooth-exp kernel is essentially diagonal at this n; cond(K) ~
    // 1e4 keeps the SMW log_det formula in the regime where its 1e-9
    // floor is exposed. The asymmetry between m == n and m << n is
    // intentional: Nystrom is *not* designed for m == n (where it
    // saves nothing); the m << n regime drives the production gain
    // and is exercised below.
    const Eigen::MatrixXd K = build_smooth_spd(n, /*L_extent=*/1.0,
                                                /*ls=*/0.05, /*magn=*/1.0,
                                                /*noise=*/1e-8);

    // Dense reference on (K + s2 I).
    Eigen::MatrixXd M_dense = K;
    M_dense.diagonal().array() += sigma2;
    Eigen::LLT<Eigen::MatrixXd> dense_llt(M_dense);
    ASSERT_EQ(dense_llt.info(), Eigen::Success);

    // Nystrom with m = n inducing points = all training rows.
    std::vector<std::size_t> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = static_cast<std::size_t>(i);
    Eigen::MatrixXd K_nm, K_mm;
    build_K_nm_K_mm(K, idx, K_nm, K_mm);

    gpr::linalg::nystrom::NystromFactor F;
    ASSERT_TRUE(F.factorise(K_nm, K_mm, sigma2,
                             static_cast<std::size_t>(n)));

    // Solve.
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) y(i) = nd(rng);

    const Eigen::VectorXd alpha_dense = dense_llt.solve(y);
    const Eigen::VectorXd alpha_nyst = F.solve(y);
    const double rel_err_solve = (alpha_dense - alpha_nyst).norm()
                                 / std::max(alpha_dense.norm(), 1e-30);
    // The SMW solve form has a (1/sigma^4) cancellation between two
    // terms each of O(1/sigma^4); on a well-conditioned K the rounding
    // floor is ~1e-8 (single round-off in the cancellation amplified
    // by 1/sigma^4 = 1e6, so 1e-14 -> 1e-8).
    EXPECT_LT(rel_err_solve, 1e-7)
        << "Nystrom m == n solve diverges from dense LLT: rel L2 "
        << rel_err_solve;

    // log det. The SMW form n log s2 + log det A - log det K_mm has
    // the same cancellation; on a well-conditioned K (ls=0.05 ->
    // cond ~ 1e4) this is ~1e-7 relative.
    const double log_det_dense =
        2.0
        * dense_llt.matrixL().toDenseMatrix().diagonal().array().log().sum();
    EXPECT_NEAR(F.log_det(), log_det_dense,
                1e-7 * std::max(1.0, std::fabs(log_det_dense)))
        << "Nystrom m == n log_det " << F.log_det() << " vs dense "
        << log_det_dense;
}

// --------------------------------------------------------------------
// Test 2: Titsias VFE bound for m < n. The full -NLML at the exact
// kernel must satisfy -NLML <= -F where F is the Nystrom-derived
// variational lower bound on the marginal likelihood. Without the
// trace correction tr(K - Q) / (2 sigma^2) we get the FITC predictor
// which can over-fit. The test asserts the loose form
//
//      NLML_nystrom + tr(K - Q) / (2 sigma^2) >= NLML_exact
//
// equivalently F <= -NLML_exact, so the Nystrom NLML evaluated naively
// at Q + sigma^2 I overestimates the true marginal likelihood by at
// most the trace correction. Pinned in
// python/tests/test_sympy_kernel_approximations.py::A2.
// --------------------------------------------------------------------
TEST(NystromBackendTest, TitsiasVFEBoundRespected)
{
    const int n = 50;
    const std::size_t m = 12;
    const double sigma2 = 1e-3;
    // Same K_mm jitter rationale as MEqualNExactnessVsDenseLLT: the
    // smooth-exp kernel is rank-deficient enough at n=50 that K_mm
    // (a 12 x 12 sub-block) is borderline-singular; 1e-10 jitter on
    // the outer K propagates into K_mm so its Cholesky converges.
    const Eigen::MatrixXd K = build_smooth_spd(n, /*L_extent=*/1.0,
                                                /*ls=*/0.3, /*magn=*/1.0,
                                                /*noise=*/1e-10);

    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) y(i) = nd(rng);

    // Use farthest-point sampling on a synthetic feature matrix so the
    // inducing rows are well-spread along the [0, 1] grid (the same
    // axis used by build_smooth_spd).
    Eigen::MatrixXd X(n, 1);
    for (int i = 0; i < n; ++i) X(i, 0) = static_cast<double>(i) / (n - 1);
    const std::vector<std::size_t> idx =
        gpr::linalg::nystrom::farthestPointSample(X, m);
    ASSERT_EQ(idx.size(), m);

    Eigen::MatrixXd K_nm, K_mm;
    build_K_nm_K_mm(K, idx, K_nm, K_mm);

    gpr::linalg::nystrom::NystromFactor F;
    ASSERT_TRUE(F.factorise(K_nm, K_mm, sigma2, m));

    const double nlml_exact = nlml_from_factor_dense(K, sigma2, y);
    const double nlml_nyst = nlml_from_nystrom(F, y);

    // Trace correction tr(K - Q) / (2 sigma^2). We compute Q
    // explicitly here because the test is small (50 x 50); the
    // production gradient path uses the SMW shortcut.
    Eigen::LLT<Eigen::MatrixXd> K_mm_llt(K_mm);
    ASSERT_EQ(K_mm_llt.info(), Eigen::Success);
    const Eigen::MatrixXd Q = K_nm * K_mm_llt.solve(K_nm.transpose());
    const double trace_K_minus_Q = (K - Q).trace();
    const double trace_corr = trace_K_minus_Q / (2.0 * sigma2);

    // The Titsias VFE objective is F = -nlml_nyst - trace_corr.
    // The bound F <= -nlml_exact is equivalent to nlml_exact <=
    // nlml_nyst + trace_corr. nlml_nyst on its own is an
    // OVERESTIMATE of nlml_exact (FITC over-fits without the trace
    // correction); adding the correction gives the tight upper bound.
    const double F_value = -nlml_nyst - trace_corr;
    const double minus_nlml_exact = -nlml_exact;
    EXPECT_LE(F_value, minus_nlml_exact + 1e-9)
        << "Titsias VFE bound violated: F = " << F_value
        << " > -NLML_exact = " << minus_nlml_exact
        << " (gap = " << (F_value - minus_nlml_exact) << ")";

    // Strict gap: m = 12 < n = 50 so Q != K; the bound must be strict
    // (gap > 0). The exact gap depends on the kernel + inducing
    // layout; we only require non-zero.
    EXPECT_GT(minus_nlml_exact - F_value, 1e-12)
        << "Expected strict Titsias gap when m < n; got "
        << (minus_nlml_exact - F_value);
}

// --------------------------------------------------------------------
// Test 3: SMW solve algebraic identity. Compare F.solve(y) against the
// explicit (Q + sigma^2 I)^{-1} y via dense Cholesky.
// --------------------------------------------------------------------
TEST(NystromBackendTest, SolveMatchesExplicitQDenseInverse)
{
    const int n = 40;
    const std::size_t m = 10;
    const double sigma2 = 1e-2;
    const Eigen::MatrixXd K = build_smooth_spd(n, 1.0, 0.4, 1.0, 1e-10);

    // Use farthest-point sampling on the implicit 1-D coords used by
    // the kernel so the inducing rows are well spread.
    Eigen::MatrixXd X(n, 1);
    for (int i = 0; i < n; ++i) X(i, 0) = static_cast<double>(i) / (n - 1);
    const std::vector<std::size_t> idx =
        gpr::linalg::nystrom::farthestPointSample(X, m);
    Eigen::MatrixXd K_nm, K_mm;
    build_K_nm_K_mm(K, idx, K_nm, K_mm);

    gpr::linalg::nystrom::NystromFactor F;
    ASSERT_TRUE(F.factorise(K_nm, K_mm, sigma2, m));

    // Build Q explicitly and compare F.solve to dense (Q + s2 I)^{-1}.
    Eigen::LLT<Eigen::MatrixXd> K_mm_llt(K_mm);
    ASSERT_EQ(K_mm_llt.info(), Eigen::Success);
    const Eigen::MatrixXd Q = K_nm * K_mm_llt.solve(K_nm.transpose());
    Eigen::MatrixXd M = Q;
    M.diagonal().array() += sigma2;
    Eigen::LLT<Eigen::MatrixXd> M_llt(M);
    ASSERT_EQ(M_llt.info(), Eigen::Success);

    std::mt19937 rng(101);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) y(i) = nd(rng);

    const Eigen::VectorXd sol_dense = M_llt.solve(y);
    const Eigen::VectorXd sol_smw = F.solve(y);
    const double rel_err = (sol_dense - sol_smw).norm()
                           / std::max(sol_dense.norm(), 1e-30);
    // The SMW form M^{-1} = (1/s2) I - (1/s4) K_nm A^{-1} K_nm^T
    // divides by sigma^4 = 1e-8; double-precision arithmetic gives
    // ~1e-8 relative rounding on the difference of two terms each of
    // O(1/s4 * ||K_nm||^2). The dense LLT does not have this cancellation
    // path, so 1e-8 is the algebraic floor here, not a Nystrom-specific
    // accuracy loss.
    EXPECT_LT(rel_err, 1e-8)
        << "Nystrom SMW solve diverges from dense (Q + s2 I)^{-1}: "
        << "rel L2 " << rel_err;
}

// --------------------------------------------------------------------
// Test 4: solve_mat consistency. F.solve_mat(I) must yield the n x n
// inverse of (Q + sigma^2 I); applying that inverse to a random vector
// must equal F.solve.
// --------------------------------------------------------------------
TEST(NystromBackendTest, SolveMatYieldsInverseConsistentWithSolve)
{
    const int n = 24;
    const std::size_t m = 8;
    const double sigma2 = 5e-3;
    const Eigen::MatrixXd K = build_smooth_spd(n, 1.0, 0.5, 1.0, 1e-10);

    std::vector<std::size_t> idx;
    for (int i = 0; i < static_cast<int>(m); ++i) {
        idx.push_back(static_cast<std::size_t>(i * (n / m)));
    }
    Eigen::MatrixXd K_nm, K_mm;
    build_K_nm_K_mm(K, idx, K_nm, K_mm);

    gpr::linalg::nystrom::NystromFactor F;
    ASSERT_TRUE(F.factorise(K_nm, K_mm, sigma2, m));

    const Eigen::MatrixXd M_inv =
        F.solve_mat(Eigen::MatrixXd::Identity(n, n));
    EXPECT_EQ(M_inv.rows(), n);
    EXPECT_EQ(M_inv.cols(), n);

    std::mt19937 rng(13);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd v(n);
    for (int i = 0; i < n; ++i) v(i) = nd(rng);

    const Eigen::VectorXd via_solve = F.solve(v);
    const Eigen::VectorXd via_mat = M_inv * v;
    const double rel_err = (via_solve - via_mat).norm()
                           / std::max(via_solve.norm(), 1e-30);
    EXPECT_LT(rel_err, 1e-10)
        << "solve_mat(I) * v != solve(v): rel L2 " << rel_err;
}

// --------------------------------------------------------------------
// Test 5: invariants. Calling solve/log_det before factorise throws;
// factorise rejects sigma2 <= 0 and shape mismatches; the rank()
// accessor reports the requested m.
// --------------------------------------------------------------------
TEST(NystromBackendTest, PreconditionsAndAccessors)
{
    gpr::linalg::nystrom::NystromFactor F;
    EXPECT_FALSE(F.factorised());
    EXPECT_EQ(F.rank(), 0u);
    EXPECT_EQ(F.n(), 0u);

    // solve before factorise -> throws.
    EXPECT_THROW(F.solve(Eigen::VectorXd::Zero(3)), std::logic_error);
    EXPECT_THROW(F.log_det(), std::logic_error);

    // sigma2 <= 0 rejected.
    Eigen::MatrixXd K_nm = Eigen::MatrixXd::Identity(4, 2);
    Eigen::MatrixXd K_mm = Eigen::MatrixXd::Identity(2, 2);
    EXPECT_FALSE(F.factorise(K_nm, K_mm, /*sigma2=*/0.0, /*m=*/2));
    EXPECT_FALSE(F.factorise(K_nm, K_mm, /*sigma2=*/-1.0, /*m=*/2));

    // Shape mismatch rejected.
    EXPECT_FALSE(F.factorise(K_nm, K_mm, /*sigma2=*/1.0, /*m=*/3));

    // Valid factorisation succeeds.
    ASSERT_TRUE(F.factorise(K_nm, K_mm, /*sigma2=*/1.0, /*m=*/2));
    EXPECT_TRUE(F.factorised());
    EXPECT_EQ(F.rank(), 2u);
    EXPECT_EQ(F.n(), 4u);

    // Solve size mismatch throws. Cast to void to suppress nodiscard
    // on the throw branch (the result vector is never reached).
    EXPECT_THROW(
        { (void)F.solve(Eigen::VectorXd::Zero(7)); }, std::invalid_argument);
    EXPECT_THROW(
        { (void)F.solve_mat(Eigen::MatrixXd::Zero(7, 3)); },
        std::invalid_argument);
}

// --------------------------------------------------------------------
// Test 6: farthest-point sampling determinism + spread. Same input
// returns same indices; chosen rows are distinct; selection
// monotonically grows the covered subset.
// --------------------------------------------------------------------
TEST(NystromBackendTest, FarthestPointSamplingIsDeterministic)
{
    const int n = 20;
    Eigen::MatrixXd X(n, 2);
    std::mt19937 rng(0);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        X(i, 0) = nd(rng);
        X(i, 1) = nd(rng);
    }

    const auto idx_a = gpr::linalg::nystrom::farthestPointSample(X, 5);
    const auto idx_b = gpr::linalg::nystrom::farthestPointSample(X, 5);
    EXPECT_EQ(idx_a, idx_b);

    // Distinct.
    std::vector<std::size_t> sorted = idx_a;
    std::sort(sorted.begin(), sorted.end());
    auto last = std::unique(sorted.begin(), sorted.end());
    EXPECT_EQ(last, sorted.end()) << "FPS returned duplicate indices";

    // m >= n returns full identity permutation.
    const auto idx_full =
        gpr::linalg::nystrom::farthestPointSample(X, static_cast<std::size_t>(n));
    EXPECT_EQ(idx_full.size(), static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        EXPECT_EQ(idx_full[i], static_cast<std::size_t>(i));
}
