// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>

#include "../../../gpr/linalg/Backend.h"
#include "../../../gpr/linalg/TeamFactor.h"
#include "../../../gpr/ml/PhaseTimers.h"

namespace {

using gpr::PhaseTimers;

TEST(PhaseTimersTest, RunTotalsSurviveThePerIterationReset)
{
    PhaseTimers::resetRun();
    PhaseTimers::objective_seconds = 1.5;
    PhaseTimers::objective_count = 3;
    PhaseTimers::assembly_seconds = 0.25;
    PhaseTimers::gradient_seconds = 0.5;
    PhaseTimers::factorization_seconds = 0.75;
    PhaseTimers::factorization_count = 2;
    PhaseTimers::cholesky_seconds = 0.125;
    PhaseTimers::variance_seconds = 2.0;
    PhaseTimers::variance_count = 4;
    PhaseTimers::reset();
    PhaseTimers::objective_seconds = 0.5;
    PhaseTimers::objective_count = 1;
    PhaseTimers::variance_seconds = 1.0;
    PhaseTimers::variance_count = 1;

    const PhaseTimers::Totals totals = PhaseTimers::runTotals();
    EXPECT_EQ(totals.objective_seconds, 2.0);
    EXPECT_EQ(totals.objective_count, 4);
    EXPECT_EQ(totals.assembly_seconds, 0.25);
    EXPECT_EQ(totals.gradient_seconds, 0.5);
    EXPECT_EQ(totals.factorization_seconds, 0.75);
    EXPECT_EQ(totals.factorization_count, 2);
    EXPECT_EQ(totals.cholesky_seconds, 0.125);
    EXPECT_EQ(totals.variance_seconds, 3.0);
    EXPECT_EQ(totals.variance_count, 5);

    PhaseTimers::resetRun();
    const PhaseTimers::Totals cleared = PhaseTimers::runTotals();
    EXPECT_EQ(cleared.objective_seconds, 0.0);
    EXPECT_EQ(cleared.objective_count, 0);
    EXPECT_EQ(cleared.variance_count, 0);
}

TEST(PhaseTimersTest, DenseFactorAndSolvesAddToTheKernelWalls)
{
    const Eigen::Index n = 256;
    gpr::EigenMatrix A = gpr::EigenMatrix::Random(n, n);
    const gpr::EigenMatrix C =
        A * A.transpose() + static_cast<double>(n) * gpr::EigenMatrix::Identity(n, n);
    gpr::linalg::teamFactorWallReset();
    gpr::linalg::teamSolveWallReset();

    gpr::EigenMatrix L;
    ASSERT_TRUE(gpr::linalg::cholesky(C, L));
    EXPECT_GT(gpr::linalg::teamFactorWallSeconds(), 0.0);

    const double before_solve = gpr::linalg::teamSolveWallSeconds();
    const gpr::EigenMatrix X =
        gpr::linalg::forward_solve_mat(L, gpr::EigenMatrix::Identity(n, n));
    EXPECT_GT(gpr::linalg::teamSolveWallSeconds(), before_solve);
    EXPECT_EQ(X.rows(), n);

    const double before_vector = gpr::linalg::teamSolveWallSeconds();
    const Eigen::VectorXd x =
        gpr::linalg::back_solve(L, Eigen::VectorXd::Ones(n));
    EXPECT_GT(gpr::linalg::teamSolveWallSeconds(), before_vector);
    EXPECT_EQ(x.size(), n);
}

}  // namespace
