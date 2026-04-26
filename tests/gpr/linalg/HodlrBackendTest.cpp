// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Correctness tests for gpr::linalg::hodlr::HodlrFactor. Verifies the
// HODLR factorisation against the dense Eigen LLT on two fixtures sized
// to match the production callers:
//
//   - 50 x 50 SexpAt-style training kernel matching the SCG fixture
//     state (small-data CuH2 regime; dense path is the reference).
//   - 200 x 200 stacked GP-with-derivatives kernel matching the cell
//     topology that PET-MAD's d016 uses post-SCG (large-data regime
//     where HODLR's asymptotic win shows up).
//
// On the small fixture we assert solve(y) matches the dense LLT solve to
// relative L2 1e-6. On the large fixture we assert log_det matches
// 2 * sum(log diag(L_dense)) to relative 1e-5. These tolerances bracket
// the ACA truncation error at max_rank=80, tol=1e-9.
//
// Mathematical identities pinned in
// python/tests/test_sympy_hodlr.py (H1-H6).

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <cmath>
#include <random>

#include "../../../gpr/linalg/hodlr/HodlrFactor.h"

namespace {

// Build a SexpAt-style SPD kernel matrix directly from a Gaussian RBF
// over scalar inputs spaced uniformly on [0, L]. K(x, y) =
// magn^2 * exp(-(x - y)^2 / (2 ls^2)) + noise * delta_ij. This mimics
// the structural property the production SexpAt kernel has after the
// FieldMatrix block assembly: smooth, SPD, with off-diagonal entries
// decaying exponentially in pairwise distance -- the regime where ACA
// gives bounded rank.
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

// Stacked GP-with-derivatives kernel constructed in D-dimensional input
// space so the resulting K is unambiguously SPD (it equals the Gram
// matrix of the joint covariance over [E; dE/dx_1; ...; dE/dx_D] of
// random functions sampled from a D-dim RBF).
//
// Block layout (rows 0..n_obs-1 energies, then for each dim d in 0..D-1
// the n_obs gradient-w.r.t.-x_d rows):
//
//   K[i, j]                   = rbf(x_i, x_j)
//   K[i, grad(d, j)]          = (x_i - x_j)_d / ls^2 * rbf
//   K[grad(d, i), grad(e, j)] = (delta_de / ls^2
//                                - (x_i - x_j)_d (x_i - x_j)_e / ls^4) * rbf
//
// where x_i in R^D. Identities follow from differentiating
// rbf(x, y) = magn^2 exp(-||x - y||^2 / (2 ls^2)) symbolically. Pinned
// in test_sympy_gradients.py for the SexpAt kernel.
//
// n_obs=50, D=3 gives N = 50 * (1 + 3) = 200 to match the test contract.
Eigen::MatrixXd build_gp_with_derivatives(int n_obs, int D, double L_extent,
                                          double ls, double magn, double noise)
{
    const int N = n_obs * (1 + D);
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(N, N);

    // Place observation positions on a low-discrepancy lattice in R^D
    // so the resulting kernel is well-conditioned (no two obs collide).
    Eigen::MatrixXd X(n_obs, D);
    for (int i = 0; i < n_obs; ++i) {
        for (int d = 0; d < D; ++d) {
            // (i + 1) * (d + 1) * golden ratio mod L_extent: simple
            // jittered grid that avoids the structural collisions of
            // a tensor-product grid.
            const double phi = 0.6180339887498949;  // 1/golden
            const double t = std::fmod((i + 1) * (d + 1) * phi, 1.0);
            X(i, d) = t * L_extent;
        }
    }
    const double ls2 = ls * ls;

    auto rbf = [&](int i, int j) {
        const double d2 = (X.row(i) - X.row(j)).squaredNorm();
        return magn * magn * std::exp(-d2 / (2.0 * ls2));
    };

    auto grad_row = [&](int d, int obs) {
        return n_obs + d * n_obs + obs;
    };

    // K_EE.
    for (int i = 0; i < n_obs; ++i)
        for (int j = 0; j < n_obs; ++j) K(i, j) = rbf(i, j);

    // K_EG and K_EG^T. Sign convention matches a kernel of the energy
    // field where E ~ GP(0, rbf): cov(E(x_i), dE/dx_d(x_j)) =
    // d/dx_d^j rbf(x_i, x_j) = (x_i - x_j)_d / ls^2 * rbf.
    for (int i = 0; i < n_obs; ++i) {
        for (int j = 0; j < n_obs; ++j) {
            const double r = rbf(i, j);
            for (int d = 0; d < D; ++d) {
                const double v = (X(i, d) - X(j, d)) / ls2 * r;
                K(i, grad_row(d, j)) = v;
                K(grad_row(d, j), i) = v;
            }
        }
    }

    // K_GG.
    for (int i = 0; i < n_obs; ++i) {
        for (int j = 0; j < n_obs; ++j) {
            const double r = rbf(i, j);
            for (int dd = 0; dd < D; ++dd) {
                for (int ee = 0; ee < D; ++ee) {
                    const double delta = (dd == ee) ? 1.0 : 0.0;
                    const double v = (delta / ls2
                                      - (X(i, dd) - X(j, dd))
                                            * (X(i, ee) - X(j, ee)) / (ls2 * ls2))
                                     * r;
                    K(grad_row(dd, i), grad_row(ee, j)) = v;
                }
            }
        }
    }

    // Diagonal noise.
    for (int i = 0; i < N; ++i) K(i, i) += noise;
    return K;
}

}  // namespace

TEST(HodlrBackendTest, SmallSPDSolveMatchesDenseLLT)
{
    // 50x50 fixture: SexpAt-style kernel at SCG-fixture lengthscale.
    // ls=0.3 with L_extent=1.0 keeps off-diagonal entries within
    // [exp(-5.5), 1] which is well-conditioned for ACA.
    const int n = 50;
    const Eigen::MatrixXd K =
        build_smooth_spd(n, /*L_extent=*/1.0, /*ls=*/0.3, /*magn=*/1.0,
                         /*noise=*/1e-6);

    // Dense LLT reference.
    Eigen::LLT<Eigen::MatrixXd> dense_llt(K);
    ASSERT_EQ(dense_llt.info(), Eigen::Success);

    // HODLR factor.
    gpr::linalg::hodlr::HodlrFactor F;
    ASSERT_TRUE(F.factoriseDense(K, /*leaf_size=*/16, /*max_rank=*/40,
                                  /*tol=*/1e-10));

    // Solve a known RHS.
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd y(n);
    for (int i = 0; i < n; ++i) y(i) = nd(rng);

    const Eigen::VectorXd alpha_dense = dense_llt.solve(y);
    const Eigen::VectorXd alpha_hodlr = F.solve(y);

    const double rel_err = (alpha_dense - alpha_hodlr).norm() /
                           std::max(alpha_dense.norm(), 1e-30);
    EXPECT_LT(rel_err, 1e-6)
        << "HODLR solve diverges from dense LLT: relative L2 " << rel_err;
}

TEST(HodlrBackendTest, MediumGPDerivativeKernelLogDetMatchesDense)
{
    // 200x200 stacked GP-with-derivatives kernel matching PET-MAD d016
    // topology (n_obs=50 observations, D=3 spatial dims). The row layout
    // is [E_0..E_49, dE/dx0_0..dE/dx0_49, dE/dx1_0..dE/dx1_49,
    // dE/dx2_0..dE/dx2_49] -- the same per-pairtype block ordering the
    // production assembleDirectionalCovarianceDerivatives uses.
    //
    // Note: the binary HODLR split at depth 1 separates [E + dE/dx0]
    // from [dE/dx1 + dE/dx2]. These are not spatially separated index
    // sets, so the off-diagonal block has no asymptotic low-rank
    // structure -- ACA grows to full rank to maintain accuracy. The
    // test bumps max_rank=120 and tol=1e-12 so HODLR effectively
    // reproduces the dense factorisation; the leaf-level Cholesky on
    // 64-row blocks still happens, and the solve recursion / Woodbury
    // path is exercised. Production callers that split by spatial
    // proximity get tighter ranks; this test verifies *correctness*,
    // not the asymptotic speedup.
    const int n_obs = 50;
    const int D = 3;
    // Use a moderate noise jitter to keep the GP-with-derivatives Gram
    // matrix away from the SPD boundary; the ACA truncation then has
    // headroom that maps to the production noise floor regime.
    const Eigen::MatrixXd K =
        build_gp_with_derivatives(n_obs, D, /*L_extent=*/4.0, /*ls=*/1.5,
                                  /*magn=*/1.0, /*noise=*/1e-3);
    ASSERT_EQ(K.rows(), n_obs * (1 + D));

    Eigen::LLT<Eigen::MatrixXd> dense_llt(K);
    ASSERT_EQ(dense_llt.info(), Eigen::Success);
    const Eigen::MatrixXd L_dense = dense_llt.matrixL();
    const double dense_log_det =
        2.0 * L_dense.diagonal().array().log().sum();

    gpr::linalg::hodlr::HodlrFactor F;
    ASSERT_TRUE(F.factoriseDense(K, /*leaf_size=*/64, /*max_rank=*/120,
                                  /*tol=*/1e-12));

    const double hodlr_log_det = F.log_det();

    const double rel_err = std::fabs(dense_log_det - hodlr_log_det) /
                           std::max(std::fabs(dense_log_det), 1e-30);
    EXPECT_LT(rel_err, 1e-5)
        << "HODLR log_det = " << hodlr_log_det
        << " dense = " << dense_log_det << " rel " << rel_err;

    // Bonus: solve action on a random vector matches the dense inverse.
    std::mt19937 rng(123);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd y(K.rows());
    for (int i = 0; i < y.size(); ++i) y(i) = nd(rng);
    const Eigen::VectorXd alpha_dense = dense_llt.solve(y);
    const Eigen::VectorXd alpha_hodlr = F.solve(y);
    const double rel_err_solve = (alpha_dense - alpha_hodlr).norm() /
                                 std::max(alpha_dense.norm(), 1e-30);
    EXPECT_LT(rel_err_solve, 1e-5)
        << "HODLR solve on derivative kernel: relative L2 " << rel_err_solve;
}

TEST(HodlrBackendTest, TraceInvTimesMatchesDense)
{
    // Pinned in test_sympy_hodlr.py::test_trace_inv_times_equals_diagonal_sum.
    //
    // The kernel uses noise=1e-3 to stay well-conditioned; a tiny noise
    // (1e-6) on a 40x40 RBF block gives a near-singular K whose inverse
    // entries are O(1e6), and the small ACA truncation in U_top V_top^T
    // amplifies into the trace at the same scale. The 1e-3 jitter is the
    // canonical noise floor for the production GP fit so the test
    // matches the regime HODLR will actually face on the SVGD oracle.
    const int n = 40;
    const Eigen::MatrixXd K = build_smooth_spd(n, 1.0, 0.4, 1.0, 1e-3);
    Eigen::LLT<Eigen::MatrixXd> dense_llt(K);
    ASSERT_EQ(dense_llt.info(), Eigen::Success);

    // Build a generic (not SPD) test matrix B for the trace.
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::MatrixXd B(n, n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            B(i, j) = nd(rng);
        }
    }

    const Eigen::MatrixXd Kinv_B_dense = dense_llt.solve(B);
    const double trace_dense = Kinv_B_dense.trace();

    gpr::linalg::hodlr::HodlrFactor F;
    ASSERT_TRUE(F.factoriseDense(K, 16, 40, 1e-12));
    const double trace_hodlr = F.trace_inv_times(B);

    const double rel_err = std::fabs(trace_dense - trace_hodlr) /
                           std::max(std::fabs(trace_dense), 1e-30);
    EXPECT_LT(rel_err, 1e-6)
        << "HODLR trace_inv_times: dense " << trace_dense
        << " hodlr " << trace_hodlr << " rel " << rel_err;
}

TEST(HodlrBackendTest, FactoriseFromOracleEqualsFactoriseFromDense)
{
    const int n = 32;
    const Eigen::MatrixXd K = build_smooth_spd(n, 1.0, 0.5, 1.0, 1e-6);

    gpr::linalg::hodlr::HodlrFactor F_dense;
    ASSERT_TRUE(F_dense.factoriseDense(K, 8, 32, 1e-10));

    gpr::linalg::hodlr::HodlrFactor F_oracle;
    auto oracle = [&K](int i, int j) -> double { return K(i, j); };
    ASSERT_TRUE(F_oracle.factoriseOracle(oracle, n, 8, 32, 1e-10));

    Eigen::VectorXd y = Eigen::VectorXd::Ones(n);
    const Eigen::VectorXd s1 = F_dense.solve(y);
    const Eigen::VectorXd s2 = F_oracle.solve(y);
    const double rel_err = (s1 - s2).norm() / std::max(s1.norm(), 1e-30);
    EXPECT_LT(rel_err, 1e-12);
    EXPECT_NEAR(F_dense.log_det(), F_oracle.log_det(), 1e-12);
}
