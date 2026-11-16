// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>

#include "../../../gpr/linalg/Backend.h"
#include "../../../gpr/linalg/TriangularInverse.h"

namespace {

gpr::EigenMatrix random_spd(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal;
    gpr::EigenMatrix A(n, n + 3);
    for (Eigen::Index i = 0; i < A.size(); ++i) A.data()[i] = normal(rng);
    gpr::EigenMatrix C = A * A.transpose() / static_cast<double>(n);
    C.diagonal().array() += 1.0;
    return C;
}

gpr::EigenMatrix lower_factor(const gpr::EigenMatrix& C)
{
    Eigen::LLT<gpr::EigenMatrix> llt(C);
    EXPECT_EQ(llt.info(), Eigen::Success);
    return llt.matrixL();
}

// Floating-point bound for an O(n) dot-product chain on a well-conditioned
// matrix, in units of epsilon times the reference magnitude.
double rounding_bound(const gpr::EigenMatrix& reference, Eigen::Index n)
{
    return 4.0 * static_cast<double>(n) *
           std::numeric_limits<double>::epsilon() *
           reference.cwiseAbs().maxCoeff();
}

class TriangularInverseSizes : public ::testing::TestWithParam<int>
{
};

TEST_P(TriangularInverseSizes, InverseMatchesTriangularSolve)
{
    const int n = GetParam();
    const gpr::EigenMatrix L = lower_factor(random_spd(n, 11u + n));
    const gpr::EigenMatrix reference =
        L.triangularView<Eigen::Lower>().solve(gpr::EigenMatrix::Identity(n, n));
    const gpr::EigenMatrix inverse = gpr::linalg::lower_triangular_inverse(L);
    EXPECT_LE((inverse - reference).cwiseAbs().maxCoeff(),
              rounding_bound(reference, n));
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i) EXPECT_EQ(inverse(i, j), 0.0);
}

TEST_P(TriangularInverseSizes, PrecisionMatchesDenseFormula)
{
    const int n = GetParam();
    const gpr::EigenMatrix C = random_spd(n, 23u + n);
    const gpr::EigenMatrix L = lower_factor(C);
    const gpr::EigenMatrix L_inv =
        L.triangularView<Eigen::Lower>().solve(gpr::EigenMatrix::Identity(n, n));
    const gpr::EigenMatrix reference = L_inv.transpose() * L_inv;

    for (const gpr::EigenMatrix& precision :
         {gpr::linalg::structured_cholesky_inverse(L),
          gpr::linalg::cholesky_inverse(L)}) {
        EXPECT_LE((precision - reference).cwiseAbs().maxCoeff(),
                  rounding_bound(reference, n));
        EXPECT_LE((C * precision - gpr::EigenMatrix::Identity(n, n))
                      .cwiseAbs()
                      .maxCoeff(),
                  rounding_bound(C, n) * reference.cwiseAbs().maxCoeff());
    }
    const gpr::EigenMatrix structured =
        gpr::linalg::structured_cholesky_inverse(L);
    EXPECT_EQ((structured - structured.transpose()).cwiseAbs().maxCoeff(), 0.0);
}

TEST_P(TriangularInverseSizes, DiagonalMatchesColumnNormsOfInverse)
{
    const int n = GetParam();
    const gpr::EigenMatrix L = lower_factor(random_spd(n, 37u + n));
    const gpr::EigenMatrix L_inv =
        L.triangularView<Eigen::Lower>().solve(gpr::EigenMatrix::Identity(n, n));
    const Eigen::VectorXd reference = L_inv.colwise().squaredNorm().transpose();
    for (const Eigen::VectorXd& diagonal :
         {gpr::linalg::structured_cholesky_inverse_diagonal(L),
          gpr::linalg::cholesky_inverse_diagonal(L)}) {
        ASSERT_EQ(diagonal.size(), n);
        EXPECT_LE((diagonal - reference).cwiseAbs().maxCoeff(),
                  rounding_bound(reference, n));
    }
    const gpr::EigenMatrix precision =
        gpr::linalg::structured_cholesky_inverse(L);
    EXPECT_LE(
        (gpr::linalg::structured_cholesky_inverse_diagonal(L) -
         precision.diagonal())
            .cwiseAbs()
            .maxCoeff(),
        rounding_bound(precision, n));
}

// Odd sizes and sizes off a power of two exercise uneven recursion splits.
INSTANTIATE_TEST_SUITE_P(Orders, TriangularInverseSizes,
                         ::testing::Values(1, 2, 3, 7, 16, 33, 128, 301));

TEST(TriangularInverse, ReadsOnlyTheLowerTriangle)
{
    const int n = 37;
    const gpr::EigenMatrix L = lower_factor(random_spd(n, 5u));
    gpr::EigenMatrix polluted = L;
    for (int j = 1; j < n; ++j)
        for (int i = 0; i < j; ++i)
            polluted(i, j) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(gpr::linalg::lower_triangular_inverse(polluted),
              gpr::linalg::lower_triangular_inverse(L));
    EXPECT_EQ(gpr::linalg::structured_cholesky_inverse(polluted),
              gpr::linalg::structured_cholesky_inverse(L));
    EXPECT_EQ(gpr::linalg::structured_cholesky_inverse_diagonal(polluted),
              gpr::linalg::structured_cholesky_inverse_diagonal(L));
}

TEST(TriangularInverse, EmptyFactor)
{
    const gpr::EigenMatrix L(0, 0);
    EXPECT_EQ(gpr::linalg::structured_cholesky_inverse(L).size(), 0);
    EXPECT_EQ(gpr::linalg::structured_cholesky_inverse_diagonal(L).size(), 0);
    EXPECT_EQ(gpr::linalg::lower_triangular_inverse(L).size(), 0);
}

}  // namespace
