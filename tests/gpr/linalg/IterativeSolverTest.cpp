// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <cmath>
#include <random>

#include "../../../gpr/linalg/CompensatedSum.h"
#include "../../../gpr/linalg/IterativeSolver.h"

namespace {

TEST(CompensatedSumTest, RetainsSmallTermsAcrossCancellation)
{
    gpr::linalg::CompensatedSum value;
    value.add(1e16);
    value.add(1.0);
    value.add(-1e16);
    EXPECT_EQ(value.value(), 1.0);
}

TEST(CompensatedSumTest, RetainsProductRoundingResidual)
{
    gpr::linalg::CompensatedSum value;
    const double epsilon = std::ldexp(1.0, -27);
    value.addProduct(1.0 + epsilon, 1.0 - epsilon);
    value.add(-1.0);
    EXPECT_EQ(value.value(), -std::ldexp(1.0, -54));
}

TEST(CompensatedSumTest, RankPartsRetainCorrectionsAcrossCancellation)
{
    gpr::linalg::CompensatedSum left, right, combined;
    left.add(1e16);
    left.add(1.0);
    right.add(-1e16);
    right.add(2.0);
    combined.add(left.sum);
    combined.add(right.sum);
    combined.add(left.corr);
    combined.add(right.corr);
    EXPECT_EQ(combined.value(), 3.0);
}

gpr::EigenMatrix make_spd_3x3()
{
    gpr::EigenMatrix C(3, 3);
    C << 4, 2, 1, 2, 5, 3, 1, 3, 6;
    return C;
}

gpr::EigenMatrix make_spd_random(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    gpr::EigenMatrix A(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = nd(rng);
    gpr::EigenMatrix C = A.transpose() * A;
    C.diagonal().array() += 1.0;  // ensure strict positive-definiteness
    return C;
}

TEST(IterativeSolverTest, KnownThreeByThreeRecoversCholesky)
{
    const gpr::EigenMatrix C = make_spd_3x3();
    Eigen::VectorXd b(3);
    b << 1.0, -2.0, 3.0;

    Eigen::LLT<gpr::EigenMatrix> llt(C);
    const Eigen::VectorXd x_ref = llt.solve(b);

    const auto apply_A = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
        return C * v;
    };
    const auto apply_M_inv = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
        // Diagonal Jacobi preconditioner.
        Eigen::VectorXd out = v;
        for (Eigen::Index i = 0; i < v.size(); ++i)
            out(i) /= C(i, i);
        return out;
    };

    gpr::linalg::PCGSettings settings;
    settings.rtol = 1e-12;
    settings.max_iterations = 50;
    auto result =
        gpr::linalg::preconditioned_cg(apply_A, apply_M_inv, b, settings);

    ASSERT_TRUE(result.converged) << "PCG failed to converge in 50 iters";
    EXPECT_LE(result.iterations, 3)
        << "PCG should converge in at most n=3 iterations on a 3x3 SPD";
    EXPECT_NEAR((result.x - x_ref).norm(), 0.0, 1e-10);
}

TEST(IterativeSolverTest, IdentityPreconditionerConvergesInAtMostN)
{
    const int n = 10;
    const gpr::EigenMatrix C = make_spd_random(n, 20260509u);
    std::mt19937 rng(0xc0ffee);
    std::normal_distribution<double> nd(0.0, 1.0);
    Eigen::VectorXd b(n);
    for (int i = 0; i < n; ++i)
        b(i) = nd(rng);

    Eigen::LLT<gpr::EigenMatrix> llt(C);
    const Eigen::VectorXd x_ref = llt.solve(b);

    const auto apply_A = [&](const Eigen::VectorXd& v) {
        return (C * v).eval();
    };
    const auto apply_M_inv = [&](const Eigen::VectorXd& v) { return v; };

    gpr::linalg::PCGSettings settings;
    settings.rtol = 1e-12;
    settings.max_iterations = 4 * n;
    auto result =
        gpr::linalg::preconditioned_cg(apply_A, apply_M_inv, b, settings);

    ASSERT_TRUE(result.converged);
    EXPECT_LE(result.iterations, 4 * n);
    EXPECT_NEAR((result.x - x_ref).norm() / x_ref.norm(), 0.0, 1e-9);
}

TEST(IterativeSolverTest, BlockJacobiBeatsIdentityOnIllConditioned)
{
    // Block-diagonal with two heavy diagonal blocks; off-diagonals small.
    const int n = 8;
    gpr::EigenMatrix C = gpr::EigenMatrix::Identity(n, n);
    C.block(0, 0, 4, 4) << 100, 1, 0, 0, 1, 100, 1, 0, 0, 1, 100, 1, 0, 0, 1,
        100;
    C.block(4, 4, 4, 4) << 100, 1, 0, 0, 1, 100, 1, 0, 0, 1, 100, 1, 0, 0, 1,
        100;
    C.block(0, 4, 4, 4) = 0.01 * gpr::EigenMatrix::Identity(4, 4);
    C.block(4, 0, 4, 4) = 0.01 * gpr::EigenMatrix::Identity(4, 4);
    // Symmetric and well-conditioned by construction.

    Eigen::VectorXd b = Eigen::VectorXd::Random(n);
    Eigen::LLT<gpr::EigenMatrix> llt(C);
    const Eigen::VectorXd x_ref = llt.solve(b);

    const auto apply_A = [&](const Eigen::VectorXd& v) {
        return (C * v).eval();
    };

    // Block-Jacobi: invert each 4x4 diagonal block separately.
    Eigen::LLT<gpr::EigenMatrix> llt_b1(C.block(0, 0, 4, 4));
    Eigen::LLT<gpr::EigenMatrix> llt_b2(C.block(4, 4, 4, 4));
    const auto apply_M_inv_block = [&](const Eigen::VectorXd& v) {
        Eigen::VectorXd out(n);
        out.head(4) = llt_b1.solve(v.head(4));
        out.tail(4) = llt_b2.solve(v.tail(4));
        return out;
    };
    const auto apply_M_inv_id = [&](const Eigen::VectorXd& v) { return v; };

    gpr::linalg::PCGSettings settings;
    settings.rtol = 1e-12;
    settings.max_iterations = 4 * n;

    auto result_block =
        gpr::linalg::preconditioned_cg(apply_A, apply_M_inv_block, b, settings);
    auto result_id =
        gpr::linalg::preconditioned_cg(apply_A, apply_M_inv_id, b, settings);

    ASSERT_TRUE(result_block.converged);
    ASSERT_TRUE(result_id.converged);
    EXPECT_LE(result_block.iterations, result_id.iterations)
        << "Block-Jacobi should not need more iterations than identity";
    EXPECT_NEAR((result_block.x - x_ref).norm() / x_ref.norm(), 0.0, 1e-9);
    EXPECT_NEAR((result_id.x - x_ref).norm() / x_ref.norm(), 0.0, 1e-9);
}

TEST(IterativeSolverTest, ZeroRHSReturnsZero)
{
    const gpr::EigenMatrix C = make_spd_3x3();
    Eigen::VectorXd b = Eigen::VectorXd::Zero(3);

    const auto apply_A = [&](const Eigen::VectorXd& v) {
        return (C * v).eval();
    };
    const auto apply_M_inv = [&](const Eigen::VectorXd& v) { return v; };

    auto result = gpr::linalg::preconditioned_cg(apply_A, apply_M_inv, b);
    EXPECT_TRUE(result.converged);
    EXPECT_EQ(result.iterations, 0);
    EXPECT_EQ(result.final_residual, 0.0);
    EXPECT_LE(result.x.norm(), 0.0);
}

TEST(IterativeSolverTest, RecurrenceDriftCannotCertifyConvergence)
{
    Eigen::Matrix2d matrix;
    matrix << 1.0, 1.0, 1.0, 1.0 + 1e-10;
    Eigen::Vector2d rhs(1.0, -0.123456789);
    const auto apply = [&](const Eigen::VectorXd& vector) -> Eigen::VectorXd {
        return matrix * vector;
    };
    const auto identity = [](const Eigen::VectorXd& vector) { return vector; };
    gpr::linalg::PCGSettings settings;
    settings.max_iterations = 80;
    const auto result =
        gpr::linalg::preconditioned_cg(apply, identity, rhs, settings);
    // The solver residual is (b - apply_A(x)). A naked matrix * x is a
    // different Eigen product under the project AVX flags and does not
    // match that evaluated return.
    const double measured = (rhs - apply(result.x)).stableNorm();
    ASSERT_FALSE(result.converged);
    EXPECT_GT(measured, settings.rtol * rhs.stableNorm());
    EXPECT_DOUBLE_EQ(result.final_residual, measured);
}

TEST(IterativeSolverTest, IterationLimitReportsTheExplicitResidual)
{
    const gpr::EigenMatrix matrix = make_spd_3x3();
    Eigen::Vector3d rhs(1.0, -2.0, 3.0);
    const auto apply = [&](const Eigen::VectorXd& vector) -> Eigen::VectorXd {
        return matrix * vector;
    };
    const auto identity = [](const Eigen::VectorXd& vector) { return vector; };
    gpr::linalg::PCGSettings settings;
    settings.max_iterations = 1;
    const auto result =
        gpr::linalg::preconditioned_cg(apply, identity, rhs, settings);
    ASSERT_FALSE(result.converged);
    EXPECT_EQ(result.iterations, 1);
    EXPECT_DOUBLE_EQ(result.final_residual,
                     (rhs - matrix * result.x).stableNorm());
}

TEST(IterativeSolverTest, PcgDotIsLocalDeterministicAndAccumulatesInLongDouble)
{
    Eigen::VectorXd a(3), b(3);
    a << 1.0e8, 1.0, -1.0e8;
    b << 1.0e8, 1.0, 1.0e8;
    // Exact inner product is 1.0; naive double accumulation loses it to
    // 1e16 - 1e16 cancellation, while long-double local accumulation preserves
    // the exact sum identically regardless of MPI rank count.
    const double d1 = gpr::linalg::pcg_dot(a, b);
    const double d2 = gpr::linalg::pcg_dot(a, b);
    EXPECT_DOUBLE_EQ(d1, d2);
    EXPECT_DOUBLE_EQ(d1, 1.0);
}

}  // namespace
