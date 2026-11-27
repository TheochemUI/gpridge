// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <random>
#include <stdexcept>

#include "../../../gpr/linalg/TileCholesky.h"

namespace {

gpr::EigenMatrix make_spd(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    gpr::EigenMatrix A(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            A(i, j) = nd(rng);
    gpr::EigenMatrix C = A.transpose() * A;
    C.diagonal().array() += 1.0;
    return C;
}

TEST(TileCholeskyTest, SinglerankFactorMatchesEigen)
{
    const int n = 24;
    const int tile = 8;
    const gpr::EigenMatrix C = make_spd(n, 20260509u);

    gpr::linalg::TileCholesky tc(n, tile, 1, 0);
    tc.load(C);
    ASSERT_TRUE(tc.factor());

    const gpr::EigenMatrix L = tc.gather_L();
    const Eigen::LLT<gpr::EigenMatrix> ref(C);
    const gpr::EigenMatrix L_ref = ref.matrixL();
    EXPECT_NEAR((L - L_ref).norm() / L_ref.norm(), 0.0, 1e-10);
}

TEST(TileCholeskyTest, SinglerankSolveMatchesEigen)
{
    const int n = 16;
    const int tile = 4;
    const gpr::EigenMatrix C = make_spd(n, 0xdecaf);

    Eigen::VectorXd b = Eigen::VectorXd::Random(n);
    const Eigen::VectorXd x_ref = Eigen::LLT<gpr::EigenMatrix>(C).solve(b);

    gpr::linalg::TileCholesky tc(n, tile, 1, 0);
    tc.load(C);
    ASSERT_TRUE(tc.factor());

    Eigen::VectorXd y = tc.solve_lower(b);
    Eigen::VectorXd x = tc.solve_upper(y);
    EXPECT_NEAR((x - x_ref).norm() / x_ref.norm(), 0.0, 1e-10);
}

TEST(TileCholeskyTest, SinglerankFactorRespectsTrailingTile)
{
    // n not divisible by tile_size -- exercises rows_of() edge case.
    const int n = 17;
    const int tile = 5;
    const gpr::EigenMatrix C = make_spd(n, 1234567u);

    gpr::linalg::TileCholesky tc(n, tile, 1, 0);
    tc.load(C);
    ASSERT_TRUE(tc.factor());
    const gpr::EigenMatrix L = tc.gather_L();
    const gpr::EigenMatrix L_ref = Eigen::LLT<gpr::EigenMatrix>(C).matrixL();
    EXPECT_NEAR((L - L_ref).norm() / L_ref.norm(), 0.0, 1e-10);
}

TEST(TileCholeskyTest, NonPDReturnsFalse)
{
    const int n = 8;
    gpr::EigenMatrix C = gpr::EigenMatrix::Identity(n, n);
    C(3, 3) = -1.0;  // forces a negative diagonal mid-factor
    gpr::linalg::TileCholesky tc(n, 4, 1, 0);
    tc.load(C);
    EXPECT_FALSE(tc.factor());
}

// A rank outside [0, nprocs) owns no tiles. Construction used to succeed,
// and factor() then returned true without reading the matrix.
TEST(TileCholeskyTest, RejectsRankOutsideTheGroup)
{
    EXPECT_THROW(gpr::linalg::TileCholesky(8, 4, 1, 1), std::invalid_argument);
    EXPECT_THROW(gpr::linalg::TileCholesky(8, 4, 1, -1), std::invalid_argument);
    EXPECT_THROW(gpr::linalg::TileCholesky(8, 4, 2, 2), std::invalid_argument);
}

// Without MPI the panel broadcasts are compiled out, so a second rank
// factors only the rows it owns and gather_L copies tiles that were never
// filled. Construction must fail instead of reporting success.
#ifndef GPR_HAVE_MPI
TEST(TileCholeskyTest, RejectsMultipleRanksWithoutMpi)
{
    EXPECT_THROW(gpr::linalg::TileCholesky(8, 4, 2, 0), std::invalid_argument);
    EXPECT_THROW(gpr::linalg::TileCholesky(8, 4, 2, 1), std::invalid_argument);
}
#endif

}  // namespace
