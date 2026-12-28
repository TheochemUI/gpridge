// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

#include "../../../gpr/linalg/Backend.h"

namespace gpr::linalg {

TEST(DenseFactorOperations, RejectsMismatchedDimensionsBeforeDispatch)
{
    const EigenMatrix rectangular = EigenMatrix::Identity(2, 3);
    const EigenMatrix square = EigenMatrix::Identity(2, 2);
    const EigenMatrix matrix = EigenMatrix::Ones(3, 2);
    const Eigen::VectorXd vector = Eigen::VectorXd::Ones(3);
    EXPECT_THROW(cholesky_inverse(rectangular), std::invalid_argument);
    EXPECT_THROW(log_det_cholesky(rectangular), std::invalid_argument);
    EXPECT_THROW(forward_solve(square, vector), std::invalid_argument);
    EXPECT_THROW(back_solve(square, vector), std::invalid_argument);
    EXPECT_THROW(forward_solve_mat(square, matrix), std::invalid_argument);
    EXPECT_THROW(back_solve_mat(square, matrix), std::invalid_argument);
}

TEST(DenseFactorOperations, SingularAndNonfinitePivotsHaveNoInverse)
{
    EigenMatrix lower = EigenMatrix::Identity(3, 3);
    for (const double value: {0.0, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        lower(1, 1) = value;
        EXPECT_THROW(cholesky_inverse(lower), std::runtime_error);
        EXPECT_THROW(log_det_cholesky(lower), std::runtime_error);
    }
}

TEST(DenseFactorOperations, EmptyColumnRangeRetainsTheRowCount)
{
    const EigenMatrix lower = EigenMatrix::Identity(2, 2);
    const EigenMatrix empty(2, 0);
    const auto forward = forward_solve_mat(lower, empty);
    const auto backward = back_solve_mat(lower, empty);
    EXPECT_EQ(forward.rows(), 2);
    EXPECT_EQ(forward.cols(), 0);
    EXPECT_EQ(backward.rows(), 2);
    EXPECT_EQ(backward.cols(), 0);
}

}  // namespace gpr::linalg
