// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "gpr/linalg/Backend.h"
#include "gpr/linalg/LinalgThreads.h"

TEST(KokkosBackend, RejectedCovarianceRetainsOutputAndCanBeShifted)
{
    gpr::EigenMatrix covariance(2, 2);
    covariance << 1.0, 2.0, 2.0, 1.0;
    gpr::EigenMatrix factor = gpr::EigenMatrix::Constant(3, 3, 7.0);
    bool accepted = true;
    ASSERT_NO_THROW(accepted = gpr::linalg::cholesky(covariance, factor));
    EXPECT_FALSE(accepted);
    ASSERT_EQ(factor.rows(), 3);
    ASSERT_EQ(factor.cols(), 3);
    EXPECT_TRUE((factor.array() == 7.0).all());

    covariance.diagonal().array() += 2.0;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    EXPECT_LT((factor * factor.transpose() - covariance).norm(), 1e-12);
}

TEST(KokkosBackend, EquilibrationPreservesPhysicalRowUnits)
{
    gpr::EigenMatrix correlation(3, 3);
    correlation << 1.0, 0.25, -0.125, 0.25, 1.0, 0.125, -0.125, 0.125, 1.0;
    Eigen::VectorXd units(3);
    units << std::ldexp(1.0, -200), 1.0, std::ldexp(1.0, 200);
    const gpr::EigenMatrix covariance =
        units.asDiagonal() * correlation * units.asDiagonal();
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    const gpr::EigenMatrix reconstructed = factor * factor.transpose();
    for (Eigen::Index i = 0; i < 3; ++i)
        for (Eigen::Index j = 0; j < 3; ++j)
            EXPECT_NEAR(reconstructed(i, j) / (units(i) * units(j)),
                        correlation(i, j), 1e-12);
}

TEST(KokkosBackend, SolvesAndInverseUseTheSuppliedPhysicalFactor)
{
    gpr::EigenMatrix covariance(3, 3);
    covariance << 4.0, 2.0, 1.0, 2.0, 5.0, 3.0, 1.0, 3.0, 6.0;
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    gpr::EigenMatrix rhs(3, 2);
    rhs << 1.0, -0.5, 2.0, 1.0, 3.0, 0.25;
    const auto forward = gpr::linalg::forward_solve_mat(factor, rhs);
    const auto back = gpr::linalg::back_solve_mat(factor, rhs);
    EXPECT_LT((factor * forward - rhs).norm(), 1e-12);
    EXPECT_LT((factor.transpose() * back - rhs).norm(), 1e-12);
    const Eigen::VectorXd vector = rhs.col(0);
    EXPECT_LT(
        (factor * gpr::linalg::forward_solve(factor, vector) - vector).norm(),
        1e-12);
    EXPECT_LT(
        (factor.transpose() * gpr::linalg::back_solve(factor, vector) - vector)
            .norm(),
        1e-12);
    EXPECT_LT((covariance * gpr::linalg::cholesky_inverse(factor) -
               gpr::EigenMatrix::Identity(3, 3))
                  .norm(),
              1e-12);
    factor *= 2.0;
    EXPECT_LT(
        (factor * gpr::linalg::forward_solve_mat(factor, rhs) - rhs).norm(),
        1e-12);
}

TEST(KokkosBackend, IncompatibleSolveShapesThrowWithoutDeviceAbort)
{
    const gpr::EigenMatrix rectangular = gpr::EigenMatrix::Ones(3, 2);
    const gpr::EigenMatrix rhs = gpr::EigenMatrix::Ones(3, 1);
    EXPECT_THROW(gpr::linalg::forward_solve_mat(rectangular, rhs),
                 std::invalid_argument);
    EXPECT_THROW(gpr::linalg::back_solve_mat(rectangular, rhs),
                 std::invalid_argument);
    const gpr::EigenMatrix factor = gpr::EigenMatrix::Identity(2, 2);
    EXPECT_THROW(gpr::linalg::forward_solve_mat(factor, rhs),
                 std::invalid_argument);
    EXPECT_THROW(gpr::linalg::back_solve_mat(factor, rhs),
                 std::invalid_argument);
}

TEST(KokkosBackend, OneThreadHostFactorMatchesEigen)
{
    // The panel factor rounds differently from Eigen's LLT even with one
    // worker. A single configured thread stays on LLT, the same predicate
    // as teamPanelKernels().
    const int threads = gpr::linalg::configuredLinalgThreads();
    const bool serial = gpr::linalg::librarySerialKernels();
    gpr::linalg::configureLinalgThreads(1);
    gpr::linalg::configureLibrarySerialKernels(false);
    constexpr int n = 8;
    gpr::EigenMatrix covariance(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            covariance(i, j) = std::exp(-0.35 * std::abs(i - j));
    gpr::EigenMatrix factor;
    ASSERT_TRUE(gpr::linalg::cholesky(covariance, factor));
    Eigen::LLT<gpr::EigenMatrix> eigen(covariance);
    ASSERT_EQ(eigen.info(), Eigen::Success);
    const gpr::EigenMatrix lower = eigen.matrixL();
    if (gpr::linalg::kokkosHostExecutionMemory()) {
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i)
                EXPECT_EQ(factor(i, j), lower(i, j)) << i << "," << j;
    } else {
        // Device cuSOLVER/rocSOLVER executes on GPU and may differ from host
        // Eigen LLT by 1-4 ULPs.
        for (int j = 0; j < n; ++j)
            for (int i = j; i < n; ++i)
                EXPECT_NEAR(factor(i, j), lower(i, j),
                            4.0 * std::numeric_limits<double>::epsilon() *
                                std::max(1.0, std::abs(lower(i, j))))
                    << i << "," << j;
    }
    gpr::linalg::configureLibrarySerialKernels(serial);
    gpr::linalg::configureLinalgThreads(threads);
}

TEST(KokkosBackend, SolverIntegerOverflowIsRejected)
{
    const auto too_large =
        static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
    EXPECT_THROW(gpr::linalg::detail::kokkosSolverExtent(too_large),
                 std::overflow_error);
}
